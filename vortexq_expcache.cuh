#pragma once
// VortexQ Dynamic Per-Expert VRAM LRU Cache for 6 GB GPUs (RTX 2060 sm_75, etc.)
// Keeps ALL dense weights + KV cache + DeltaNet states + top-S hot MoE experts per layer in VRAM,
// and streams only cache-miss experts (~0.6-0.8 MiB each) from mmap'd .vxq via a pinned DMA bounce buffer.
// 100% bit-exact with full-VRAM inference; 0 GiB extra host RAM required!

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct HostExpertView {
    int qtype = 0, rows_per_exp = 0, cols = 0;
    const uint8_t *h_s0 = nullptr, *h_s0_u8 = nullptr;
    const uint8_t *h_s1 = nullptr, *h_s1_u8 = nullptr;
    const uint8_t *h_i0 = nullptr, *h_i1 = nullptr;
    size_t s0_eb = 0, s0_u8_eb = 0, s1_eb = 0, s1_u8_eb = 0, i0_eb = 0, i1_eb = 0;

    size_t total_eb() const { return s0_eb + s0_u8_eb + s1_eb + s1_u8_eb + i0_eb + i1_eb; }

    void init(const uint8_t* base, const TensorMeta& m) {
        qtype = m.qtype;
        rows_per_exp = m.rows / Q4_E;
        cols = m.cols;
        size_t ng = (size_t)cols / GROUP_SIZE;
        bool is_u8 = (qtype & TYPE_U8_BIT) != 0;
        int bqt = qtype & ~TYPE_U8_BIT;

        size_t s_tot = is_u8 ? ((size_t)m.rows / 16) * sizeof(half) : (size_t)m.rows * ng * sizeof(half);
        size_t su8_tot = is_u8 ? (size_t)m.rows * ng : 0;
        s0_eb = is_u8 ? ((size_t)rows_per_exp / 16) * sizeof(half) : (size_t)rows_per_exp * ng * sizeof(half);
        s0_u8_eb = is_u8 ? (size_t)rows_per_exp * ng : 0;

        const uint8_t* p = base + m.offset;
        if (bqt == TYPE_VQ15) {
            size_t b_tot = (size_t)m.rows * ng * 16;
            i0_eb = (size_t)rows_per_exp * ng * 16;
            i1_eb = (size_t)rows_per_exp * ng * 8;
            h_s0 = p; p += s_tot;
            if (is_u8) { h_s0_u8 = p; p += su8_tot; }
            h_i0 = p; p += b_tot;
            h_i1 = p;
        } else if (bqt == TYPE_VQ2) {
            i0_eb = (size_t)rows_per_exp * ng * 32;
            h_s0 = p; p += s_tot;
            if (is_u8) { h_s0_u8 = p; p += su8_tot; }
            h_i0 = p;
        } else if (bqt == TYPE_VQ4) {
            size_t i_tot = (size_t)m.rows * ng * 32;
            s1_eb = s0_eb; s1_u8_eb = s0_u8_eb;
            i0_eb = (size_t)rows_per_exp * ng * 32;
            i1_eb = i0_eb;
            h_s0 = p; p += s_tot;
            if (is_u8) { h_s0_u8 = p; p += su8_tot; }
            h_s1 = p; p += s_tot;
            if (is_u8) { h_s1_u8 = p; p += su8_tot; }
            h_i0 = p; p += i_tot;
            h_i1 = p;
        }
    }

    QuantMatrix alloc_device_pool(int num_slots) const {
        QuantMatrix q;
        q.qtype = qtype;
        q.rows = num_slots * rows_per_exp;
        q.cols = cols;
        if (s0_eb) CUDA_CHECK(cudaMalloc(&q.s0, (size_t)num_slots * s0_eb));
        if (s0_u8_eb) CUDA_CHECK(cudaMalloc(&q.s0_u8, (size_t)num_slots * s0_u8_eb));
        if (s1_eb) CUDA_CHECK(cudaMalloc(&q.s1, (size_t)num_slots * s1_eb));
        if (s1_u8_eb) CUDA_CHECK(cudaMalloc(&q.s1_u8, (size_t)num_slots * s1_u8_eb));
        if (i0_eb) CUDA_CHECK(cudaMalloc(&q.i0, (size_t)num_slots * i0_eb));
        if (i1_eb) CUDA_CHECK(cudaMalloc(&q.i1, (size_t)num_slots * i1_eb));
        return q;
    }

    // Copy 1 expert from mmap'd file into VRAM slot via pinned bounce buffer
    void copy_expert(int exp_id, int slot, QuantMatrix& dst, uint8_t* bounce, cudaStream_t s) const {
        uint8_t* b = bounce;
        auto xfer = [&](void* d_base, const uint8_t* h_base, size_t eb) {
            if (!eb) return;
            memcpy(b, h_base + (size_t)exp_id * eb, eb);
            CUDA_CHECK(cudaMemcpyAsync((uint8_t*)d_base + (size_t)slot * eb, b, eb, cudaMemcpyHostToDevice, s));
            b += (eb + 63ULL) & ~63ULL;
        };
        xfer(dst.s0, h_s0, s0_eb);
        xfer(dst.s0_u8, h_s0_u8, s0_u8_eb);
        xfer(dst.s1, h_s1, s1_eb);
        xfer(dst.s1_u8, h_s1_u8, s1_u8_eb);
        xfer(dst.i0, h_i0, i0_eb);
        xfer(dst.i1, h_i1, i1_eb);
    }
};

struct LayerExpertLRU {
    HostExpertView gu, dn;
    int exp_to_slot[Q4_E];
    std::vector<int> slot_to_exp;
    std::vector<uint64_t> slot_lru;
};

struct ExpertCache {
    bool enabled = false;
    int num_slots = 0;  // S <= 256
    uint64_t tick = 0;
    uint64_t hits = 0, misses = 0;
    std::vector<LayerExpertLRU> layers;
    uint8_t* h_bounce = nullptr;    // Pinned DMA staging buffer (up to 64 experts x ~1.5 MiB)
    size_t bounce_stride = 0;
    int bounce_slots = 0;
    int* h_ids = nullptr;           // Pinned [256] for topk / u_exp sync
    int* h_n_unique = nullptr;      // Pinned [1]

    static size_t bytes_per_slot_all_layers(
        const uint8_t* mapped, const std::unordered_map<std::string, TensorMeta>& tmap, uint32_t num_layers) {
        size_t tot = 0;
        for (uint32_t l = 0; l < num_layers; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            HostExpertView gu, dn;
            gu.init(mapped, tmap.at(p + "moe.gu"));
            dn.init(mapped, tmap.at(p + "moe.dn"));
            tot += gu.total_eb() + dn.total_eb();
        }
        return tot;
    }

    void init(
        int S, uint32_t num_layers, const uint8_t* mapped,
        const std::unordered_map<std::string, TensorMeta>& tmap,
        std::vector<Qwen4Layer>& qlayers, cudaStream_t stream) {
        enabled = true;
        num_slots = std::max(16, std::min(Q4_E, S));
        layers.resize(num_layers);

        size_t max_exp_bytes = 0;
        for (uint32_t l = 0; l < num_layers; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            auto& lc = layers[l];
            lc.gu.init(mapped, tmap.at(p + "moe.gu"));
            lc.dn.init(mapped, tmap.at(p + "moe.dn"));
            max_exp_bytes = std::max(max_exp_bytes, lc.gu.total_eb() + lc.dn.total_eb() + 512);
            qlayers[l].moe_gu = lc.gu.alloc_device_pool(num_slots);
            qlayers[l].moe_dn = lc.dn.alloc_device_pool(num_slots);
            for (int e = 0; e < Q4_E; ++e) lc.exp_to_slot[e] = -1;
            lc.slot_to_exp.assign(num_slots, -1);
            lc.slot_lru.assign(num_slots, 0);
        }

        bounce_stride = (max_exp_bytes + 4095ULL) & ~4095ULL;
        bounce_slots = std::min(num_slots, 32);  // ~32-48 MiB pinned staging
        CUDA_CHECK(cudaMallocHost(&h_bounce, (size_t)bounce_slots * bounce_stride));
        CUDA_CHECK(cudaMallocHost(&h_ids, Q4_E * sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_n_unique, sizeof(int)));

        // Pre-warm slots 0..S-1 with experts 0..S-1 so initial cache is full
        for (uint32_t l = 0; l < num_layers; ++l) {
            auto& lc = layers[l];
            for (int s = 0; s < num_slots; ++s) {
                lc.exp_to_slot[s] = s;
                lc.slot_to_exp[s] = s;
                lc.slot_lru[s] = ++tick;
                int bidx = s % bounce_slots;
                if (s > 0 && bidx == 0) CUDA_CHECK(cudaStreamSynchronize(stream));
                uint8_t* b = h_bounce + (size_t)bidx * bounce_stride;
                lc.gu.copy_expert(s, s, qlayers[l].moe_gu, b, stream);
                lc.dn.copy_expert(s, s, qlayers[l].moe_dn, b + ((lc.gu.total_eb() + 511ULL) & ~511ULL), stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    // Resolve count expert IDs already copied into h_ids[0..count-1] -> VRAM slot IDs, streaming only misses!
    void resolve_and_load_from_host(int l, int count, int* d_ids, Qwen4Layer& ql, cudaStream_t stream) {
        auto& lc = layers[l];
        uint64_t pin_tick = ++tick;

        // Pass 1: mark hits as pinned for this step so they cannot be evicted
        int miss_pos[Q4_E];
        int n_miss = 0;
        for (int i = 0; i < count; ++i) {
            int e = h_ids[i];
            int s = lc.exp_to_slot[e];
            if (s >= 0) {
                lc.slot_lru[s] = pin_tick;
                h_ids[i] = s;
                hits++;
            } else {
                miss_pos[n_miss++] = i;
                misses++;
            }
        }

        // Pass 2: evict LRU unpinned slots and DMA-stream misses into VRAM
        int b_used = 0;
        for (int mi = 0; mi < n_miss; ++mi) {
            int idx = miss_pos[mi];
            int e = h_ids[idx];
            int existing = lc.exp_to_slot[e];
            if (existing >= 0) {
                lc.slot_lru[existing] = pin_tick;
                h_ids[idx] = existing;
                continue;
            }
            int victim = -1;
            uint64_t best_lru = UINT64_MAX;
            for (int s = 0; s < num_slots; ++s) {
                if (lc.slot_lru[s] < pin_tick && lc.slot_lru[s] < best_lru) {
                    best_lru = lc.slot_lru[s];
                    victim = s;
                }
            }
            int old_e = lc.slot_to_exp[victim];
            if (old_e >= 0) lc.exp_to_slot[old_e] = -1;
            lc.slot_to_exp[victim] = e;
            lc.exp_to_slot[e] = victim;
            lc.slot_lru[victim] = pin_tick;
            h_ids[idx] = victim;

            if (b_used >= bounce_slots) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                b_used = 0;
            }
            uint8_t* b = h_bounce + (size_t)(b_used++) * bounce_stride;
            lc.gu.copy_expert(e, victim, ql.moe_gu, b, stream);
            lc.dn.copy_expert(e, victim, ql.moe_dn, b + ((lc.gu.total_eb() + 511ULL) & ~511ULL), stream);
        }

        CUDA_CHECK(cudaMemcpyAsync(d_ids, h_ids, (size_t)count * sizeof(int), cudaMemcpyHostToDevice, stream));
    }

    // Map count expert IDs in d_ids[0..count-1] -> VRAM slot IDs in-place, streaming only misses!
    void resolve_and_load(int l, int count, int* d_ids, Qwen4Layer& ql, cudaStream_t stream) {
        CUDA_CHECK(cudaMemcpyAsync(h_ids, d_ids, (size_t)count * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        resolve_and_load_from_host(l, count, d_ids, ql, stream);
    }

    void resolve_and_load_batch(int l, const int* d_n_unique, int* d_u_exp, Qwen4Layer& ql, cudaStream_t stream) {
        CUDA_CHECK(cudaMemcpyAsync(h_n_unique, d_n_unique, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int nu = *h_n_unique;
        if (nu > 0) resolve_and_load(l, nu, d_u_exp, ql, stream);
    }

    void reset_stats() { hits = 0; misses = 0; }
};
