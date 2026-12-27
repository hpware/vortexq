// vq6_offload.cuh - VortexQ-6G: routed-expert offload for 6 GB GPUs.
//
// Every routed expert lives in exactly one home:
//   * VRAM "pinned" pool  : the globally hottest experts (calibrated frequency / bytes),
//   * host pinned pool    : everything else, mapped into the GPU address space (zero-copy).
// On top of that each layer owns a small VRAM "ring" cache. While layer l runs its experts,
// a side branch of the decode CUDA graph predicts layer l+1's experts from layer l's router
// input (pre-gating), copies the predicted cold ones into the ring, and patches the remap
// table. Mispredicted cold experts are read straight from host memory by the MoE kernels,
// so results are bit-identical to the all-in-VRAM engine. No host round trips per layer.
#pragma once
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <cstring>
#include <thread>
#include <atomic>
#include <chrono>
#include <unistd.h>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
static inline void vq_cpu_pause() { _mm_pause(); }
#elif defined(__aarch64__) || defined(__arm__)
static inline void vq_cpu_pause() { __asm__ __volatile__("yield" ::: "memory"); }
#else
static inline void vq_cpu_pause() { std::this_thread::yield(); }
#endif
#include <sys/mman.h>
#include <cuda.h>

#define VQ6_CU(call)                                                                              \
    do {                                                                                          \
        CUresult r_ = (call);                                                                     \
        if (r_ != CUDA_SUCCESS) {                                                                 \
            const char* s_ = nullptr; cuGetErrorString(r_, &s_);                                  \
            fprintf(stderr, "CUDA driver error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, s_ ? s_ : "?"); \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

constexpr int VQ6_MAX_PRED = 16;
constexpr int VQ6_MAX_RING = 64;
constexpr int VQ6_MAX_FAULT = 256;

// GPU -> host request mailbox for the SSD tier (pinned, mapped).
struct VQ6Mail {
    volatile int req;     // sequence number of the latest request (GPU writes)
    volatile int done;    // sequence number of the latest completed request (host writes)
    int n, pad;
    int items[3 * VQ6_MAX_FAULT];   // (layer, expert, cache slot)
};

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

// top-P of fp32 logits[256] (no softmax needed for ranking). One block of 256 threads.
__global__ void vq6_topp_kernel(const float* __restrict__ logits, int P, int* __restrict__ out_ids) {
    __shared__ float v[256];
    __shared__ float bv[8];
    __shared__ int bi[8];
    int t = threadIdx.x;
    v[t] = logits[t];
    __syncthreads();
    for (int k = 0; k < P; ++k) {
        float x = v[t];
        int idx = t;
        for (int m = 16; m > 0; m >>= 1) {
            float ox = __shfl_xor_sync(0xffffffffu, x, m);
            int oi = __shfl_xor_sync(0xffffffffu, idx, m);
            if (ox > x || (ox == x && oi < idx)) { x = ox; idx = oi; }
        }
        if ((t & 31) == 0) { bv[t >> 5] = x; bi[t >> 5] = idx; }
        __syncthreads();
        if (t == 0) {
            float b = bv[0]; int j = bi[0];
            for (int w = 1; w < 8; ++w) if (bv[w] > b || (bv[w] == b && bi[w] < j)) { b = bv[w]; j = bi[w]; }
            out_ids[k] = j;
            v[j] = -INFINITY;
        }
        __syncthreads();
    }
}

// Decide which predicted experts must be fetched into the layer's VRAM ring.
// remap[e] >= 0 : VRAM slot (slot < n_pin => pinned, else ring slot n_pin + r)
// remap[e] <  0 : host slot (-1 - remap[e])
// One thread. Ring replacement = LRU over "last tick predicted or used".
__global__ void vq6_assign_kernel(
    int* __restrict__ remap, const int* __restrict__ host_idx,
    int* __restrict__ ring_owner, unsigned* __restrict__ ring_tick,
    const int* __restrict__ pred, int P, int n_pin, int R, unsigned* __restrict__ tick_ctr,
    int* __restrict__ jobs /* [P] pairs (host_slot, vram_slot) or -1 */, unsigned long long* __restrict__ stats) {
    unsigned tick = ++(*tick_ctr);
    for (int k = 0; k < P; ++k) { jobs[2 * k] = -1; jobs[2 * k + 1] = -1; }
    if (R <= 0) return;
    for (int k = 0; k < P; ++k) {
        int e = pred[k];
        if (host_idx[e] < 0) continue;                                 // SSD tier: never staged in the ring
        int c = remap[e];
        if (c >= n_pin) { ring_tick[c - n_pin] = tick; continue; }   // already in ring: refresh
        if (c >= 0) continue;                                          // pinned
        // choose LRU victim not touched this tick
        int vr = -1; unsigned best = 0xffffffffu;
        for (int r = 0; r < R; ++r) {
            unsigned tr = ring_tick[r];
            if (tr == tick) continue;
            if (ring_owner[r] < 0) { vr = r; break; }
            if (tr < best) { best = tr; vr = r; }
        }
        if (vr < 0) break;
        int old = ring_owner[vr];
        if (old >= 0) remap[old] = -1 - host_idx[old];
        ring_owner[vr] = e;
        ring_tick[vr] = tick;
        remap[e] = n_pin + vr;
        jobs[2 * k] = host_idx[e];
        jobs[2 * k + 1] = n_pin + vr;
        if (stats) stats[3]++;
    }
}

// Batched/prefill path: after routing, stage the cold experts of the union into the ring (LRU),
// so the grouped MoE kernels read them from VRAM. One thread; up to R copy jobs.
__global__ void vq6_assign_union_kernel(
    int* __restrict__ remap, const int* __restrict__ host_idx,
    int* __restrict__ ring_owner, unsigned* __restrict__ ring_tick,
    const int* __restrict__ u_exp, const int* __restrict__ n_unique, int n_pin, int R,
    unsigned* __restrict__ tick_ctr, int* __restrict__ jobs, unsigned long long* __restrict__ stats) {
    unsigned tick = ++(*tick_ctr);
    int nu = *n_unique, nj = 0;
    for (int k = 0; k < R; ++k) { jobs[2 * k] = -1; jobs[2 * k + 1] = -1; }
    for (int k = 0; k < nu; ++k) { int c = remap[u_exp[k]]; if (c >= n_pin) ring_tick[c - n_pin] = tick; }
    for (int k = 0; k < nu && nj < R; ++k) {
        int e = u_exp[k];
        if (remap[e] >= 0 || host_idx[e] < 0) continue;
        int vr = -1; unsigned best = 0xffffffffu;
        for (int r = 0; r < R; ++r) {
            unsigned tr = ring_tick[r];
            if (tr == tick) continue;
            if (ring_owner[r] < 0) { vr = r; break; }
            if (tr < best) { best = tr; vr = r; }
        }
        if (vr < 0) break;
        int old = ring_owner[vr];
        if (old >= 0) remap[old] = -1 - host_idx[old];
        ring_owner[vr] = e; ring_tick[vr] = tick; remap[e] = n_pin + vr;
        jobs[2 * nj] = host_idx[e]; jobs[2 * nj + 1] = n_pin + vr; nj++;
    }
    if (stats) stats[3] += nj;
}

// Mark experts actually routed this step as recently used (keeps useful ring entries alive).
// dc_vram: the remap <= -VQ6_DCOFF range holds VRAM-resident elastic experts (--kv-grow): count them as pinned.
__global__ void vq6_touch_kernel(const int* __restrict__ remap, const int* __restrict__ topk, int n,
                                 int n_pin, unsigned* __restrict__ ring_tick, const unsigned* __restrict__ tick_ctr,
                                 unsigned long long* __restrict__ stats, int dc_vram = 0) {
    int i = threadIdx.x;
    if (i >= n) return;
    int c = remap[topk[i]];
    if (c >= n_pin) ring_tick[c - n_pin] = *tick_ctr;
    if (stats) atomicAdd(&stats[(dc_vram && c <= -VQ6_DCOFF) ? 0 : (c < 0 ? 2 : (c < n_pin ? 0 : 1))], 1ull);
}

struct VQ6CompTab {
    int n;
    const uint8_t* src[6];   // host pool base per component
    uint8_t* dst[6];         // VRAM pool base per component
    unsigned per[6];         // bytes per expert per component (multiple of 16)
};

// Copy jobs host(zero-copy) -> VRAM ring. grid = (CB, P), block = 256.
__global__ void __launch_bounds__(256) vq6_copy_kernel(const int* __restrict__ jobs, VQ6CompTab ta, VQ6CompTab tb) {
    int k = blockIdx.y;
    int hs = jobs[2 * k], vs = jobs[2 * k + 1];
    if (hs < 0) return;
    for (int m = 0; m < 2; ++m) {
        const VQ6CompTab& t = m ? tb : ta;
        for (int c = 0; c < t.n; ++c) {
            const int4* s = (const int4*)(t.src[c] + (size_t)hs * t.per[c]);
            int4* d = (int4*)(t.dst[c] + (size_t)vs * t.per[c]);
            int n4 = t.per[c] >> 4;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) d[i] = s[i];
        }
    }
}

// SSD tier: before a layer's MoE runs, make every routed SSD-tier expert resident in the shared host cache.
// Cache hits only refresh LRU ticks; misses pick an LRU victim (never one used by this call), patch the remap
// tables, then ask the host thread to pread the expert from the model file and spin until it is done.
// One thread. C >= the layer's SSD-tier expert count, so a victim always exists.
__global__ void vq6_fault_kernel(int l, int* __restrict__ remap, const int* __restrict__ host_idx,
                                 const int* __restrict__ ids, int n, const int* __restrict__ n_dev,
                                 int* __restrict__ owner, unsigned* __restrict__ tick_arr, unsigned* __restrict__ tick_ctr, int C,
                                 int* const* __restrict__ remaps, VQ6Mail* mb, int* __restrict__ seq) {
    if (n_dev) n = *n_dev;
    unsigned tick = ++(*tick_ctr);
    for (int i = 0; i < n; ++i) {
        int e = ids[i];
        if (host_idx[e] != -2) continue;
        int c = remap[e];
        if (c != VQ6_DISK) tick_arr[-VQ6_DCOFF - c] = tick;
    }
    int need = 0;
    for (int i = 0; i < n; ++i) {
        int e = ids[i];
        if (host_idx[e] != -2 || remap[e] != VQ6_DISK) continue;
        int v = -1; unsigned best = 0xffffffffu;
        for (int r = 0; r < C; ++r) {
            unsigned t = tick_arr[r];
            if (t == tick) continue;
            if (owner[r] < 0) { v = r; break; }
            if (t < best) { best = t; v = r; }
        }
        if (v < 0) __trap();
        int old = owner[v];
        if (old >= 0) remaps[old >> 8][old & 255] = VQ6_DISK;
        owner[v] = l * 256 + e; tick_arr[v] = tick; remap[e] = -VQ6_DCOFF - v;
        mb->items[3 * need] = l; mb->items[3 * need + 1] = e; mb->items[3 * need + 2] = v;
        need++;
    }
    if (need) {
        int s = ++(*seq);
        mb->n = need;
        __threadfence_system();
        mb->req = s;
        while (mb->done != s) __nanosleep(256);
        __threadfence_system();
    }
}

__global__ void vq6_trace_kernel(const int* __restrict__ src, int n, int* __restrict__ dst) {
    if (threadIdx.x < n) dst[threadIdx.x] = src[threadIdx.x];
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------
struct VQ6Mat {
    int qtype = 0, rows_e = 0, cols = 0;
    int ncomp = 0;
    size_t per[6] = {};       // bytes per expert per component
    size_t file_off[6] = {};  // file offset of component (all 256 experts)
    uint8_t* vbase[6] = {};   // VRAM pool (n_pin + R slots)
    uint8_t* hbase[6] = {};   // host pool (256 - n_pin slots), pinned+mapped (host ptr)
    uint8_t* hdev[6] = {};    // device-visible alias of hbase
    size_t expert_bytes() const { size_t s = 0; for (int c = 0; c < ncomp; ++c) s += per[c]; return s; }
};

struct VQ6Layer {
    VQ6Mat gu, dn;
    int n_pin = 0, n_disk = 0, cls = -1;
    std::vector<int> disk;     // expert ids left on SSD (read on demand)
    std::vector<int> pinned;   // expert ids pinned in VRAM (fixed tier)
    // --kv-grow elastic tier: VRAM experts whose memory KV growth can reclaim. Elastic slot j <-> remap -VQ6_DCOFF - j
    // while resident; once evicted it is an ordinary host expert in host slot nh + j.
    std::vector<int> elastic;  // expert ids, slot order (groups of G consecutive slots)
    int n_el = 0, G = 0, nh = 0, ppg = 0, eg0 = 0;   // G experts per eviction group, ppg VMM pages per group, first group
    uint8_t* ebase[2][6] = {}; // elastic VRAM base per (gu/dn, component)
    bool ebig[2][6] = {};      // component lives in VMM pages (else in the small never-freed arena)
    int* d_remap = nullptr;    // [256]
    int* d_host_idx = nullptr; // [256]
    int* d_ring_owner = nullptr;
    unsigned* d_ring_tick = nullptr;
    int* d_pred = nullptr;     // [VQ6_MAX_PRED]
    int* d_jobs = nullptr;     // [2*VQ6_MAX_PRED]
    int* d_ujobs = nullptr;    // [2*VQ6_MAX_RING] (copy-on-route jobs)
};

// Describe the component layout exactly as upload_qmat() reads it.
static void vq6_describe(VQ6Mat& m, const TensorMeta& t) {
    m.qtype = t.qtype; m.cols = t.cols; m.rows_e = t.rows / 256;
    size_t ng = (size_t)t.cols / GROUP_SIZE;
    bool u8 = (t.qtype & TYPE_U8_BIT) != 0;
    int bq = t.qtype & ~TYPE_U8_BIT;
    size_t R = (size_t)m.rows_e;
    std::vector<size_t> comps;  // per-expert bytes in file order
    auto scale_pair = [&]() { if (u8) { comps.push_back(R / 16 * 2); comps.push_back(R * ng); } else comps.push_back(R * ng * 2); };
    if (bq == TYPE_VQ15) { scale_pair(); comps.push_back(R * ng * 16); comps.push_back(R * ng * 8); }
    else if (bq == TYPE_VQ2) { scale_pair(); comps.push_back(R * ng * 32); }
    else if (bq == TYPE_VQ4) { scale_pair(); scale_pair(); comps.push_back(R * ng * 32); comps.push_back(R * ng * 32); }
    else { fprintf(stderr, "[VQ6] unsupported expert qtype %d\n", t.qtype); exit(1); }
    m.ncomp = (int)comps.size();
    size_t off = t.offset;
    for (int c = 0; c < m.ncomp; ++c) { m.per[c] = comps[c]; m.file_off[c] = off; off += comps[c] * 256; }
    if (off - t.offset != t.nbytes) { fprintf(stderr, "[VQ6] layout mismatch for %s\n", t.name.c_str()); exit(1); }
    for (int c = 0; c < m.ncomp; ++c) if (m.per[c] % 16) { fprintf(stderr, "[VQ6] unaligned component\n"); exit(1); }
}

// SSD-tier cache shared by all layers whose experts have the same layout.
struct VQ6DC {
    VQ6Mat gu, dn;           // hbase/hdev = cache pool bases
    int C = 0;
    int* d_owner = nullptr; unsigned* d_tick = nullptr; unsigned* d_ctr = nullptr;
};

// Fill QuantMatrix (VRAM pool bases) + ExpAlt (host bases, SSD-cache bases) in upload_qmat() field order.
static void vq6_bind(const VQ6Mat& m, QuantMatrix& q, ExpAlt& a, const VQ6Layer& L, unsigned long long* stats,
                     const VQ6Mat* dcm = nullptr) {
    q.qtype = m.qtype; q.rows = m.rows_e * 256; q.cols = m.cols;
    bool u8 = (m.qtype & TYPE_U8_BIT) != 0;
    int bq = m.qtype & ~TYPE_U8_BIT;
    a = ExpAlt{};
    a.remap = L.d_remap; a.n_pin = L.n_pin; a.stats = stats;
    int c = 0;
    auto take = [&](uint8_t*& qv, const uint8_t*& av) { qv = m.vbase[c]; av = m.hdev[c]; c++; };
    uint8_t* tmp;
    const uint8_t* atmp;
    auto take_half = [&](half*& qv, const half*& av) { take(tmp, atmp); qv = (half*)tmp; av = (const half*)atmp; };
    if (u8) { take_half(q.s0, a.s0); take(q.s0_u8, a.s0u8); } else take_half(q.s0, a.s0);
    if (bq == TYPE_VQ4) { if (u8) { take_half(q.s1, a.s1); take(q.s1_u8, a.s1u8); } else take_half(q.s1, a.s1); }
    take(q.i0, a.i0);
    if (bq == TYPE_VQ15 || bq == TYPE_VQ4) take(q.i1, a.i1);
    if (dcm) {
        int k = 0;
        auto h = [&]() { return (const half*)dcm->hdev[k++]; };
        auto b = [&]() { return (const uint8_t*)dcm->hdev[k++]; };
        a.ds0 = h(); if (u8) a.ds0u8 = b();
        if (bq == TYPE_VQ4) { a.ds1 = h(); if (u8) a.ds1u8 = b(); }
        a.di0 = b();
        if (bq == TYPE_VQ15 || bq == TYPE_VQ4) a.di1 = b();
    }
}

struct VQ6Offload {
    bool enabled = false;
    int L = 0, R = 16, P = 10, CB = 2;
    std::vector<VQ6Layer> layers;
    unsigned* d_tick = nullptr;
    unsigned long long* d_stats = nullptr;   // [3] pinned, ring, host
    size_t vram_bytes = 0, host_bytes = 0, pinned_bytes = 0, ring_bytes = 0;
    int total_pinned = 0;
    std::vector<float> score;   // [L*256] placement score (frequency per byte)
    // --kv-grow
    bool kvg = false;
    size_t gran = 0, el_big_bytes = 0, el_small_bytes = 0, el_host_bytes = 0;
    int total_el = 0;
    struct ElGroup { int l, g; float score; bool resident; std::vector<CUmemGenericAllocationHandle> h; };
    std::vector<ElGroup> egroups;
    std::vector<CUmemGenericAllocationHandle> free_h;
    size_t n_handles = 0, n_extra_handles = 0;
    CUmemAllocationProp vprop{}; CUmemAccessDesc vacc{};
    CUdeviceptr el_va = 0; size_t el_va_size = 0;
    unsigned long long n_evict = 0, n_restore = 0;
    // SSD tier
    size_t disk_budget = 0, disk_bytes = 0, dc_bytes = 0, ram_cap = 0;
    int dmax = 64, dc_slots = 0, total_disk = 0;
    std::vector<VQ6DC> dcs;
    int** d_remaps = nullptr; int* d_seq = nullptr;
    VQ6Mail* mail = nullptr; VQ6Mail* mail_d = nullptr;
    int disk_fd = -1;
    std::atomic<bool> stop{false};
    std::atomic<unsigned long long> disk_loads{0};
    std::thread disk_thread;

    // Choose pinned experts globally by frequency (per byte) under a VRAM byte budget.
    // freq: [L*256] (may be empty -> uniform, prefer edge layers last)
    void plan(const std::vector<float>& freq, size_t budget) {
        struct Cand { float score; int l, e; size_t b; };
        std::vector<Cand> cs;
        for (int l = 0; l < L; ++l) {
            size_t b = layers[l].gu.expert_bytes() + layers[l].dn.expert_bytes();
            for (int e = 0; e < 256; ++e) {
                float f = freq.empty() ? 1.0f : freq[(size_t)l * 256 + e];
                cs.push_back({f / (float)b, l, e, b});
            }
        }
        std::stable_sort(cs.begin(), cs.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
        score.assign((size_t)L * 256, 0.0f);
        for (auto& c : cs) score[(size_t)c.l * 256 + c.e] = c.score;
        size_t used = 0;
        for (auto& c : cs) {
            if (used + c.b > budget) continue;
            used += c.b;
            layers[c.l].pinned.push_back(c.e);
        }
        for (auto& ly : layers) { std::sort(ly.pinned.begin(), ly.pinned.end()); ly.n_pin = (int)ly.pinned.size(); total_pinned += ly.n_pin; }
        pinned_bytes = used;
        // Host RAM cap: whatever does not fit in pinned RAM (incl. the SSD-tier caches) goes to the SSD tier.
        if (ram_cap) {
            size_t host = 0, emax = 0;
            for (auto& ly : layers) { size_t b = ly.gu.expert_bytes() + ly.dn.expert_bytes(); host += (256 - ly.n_pin) * b; emax = std::max(emax, b); }
            size_t cache = (size_t)3 * std::max(dmax, dc_slots) * emax;   // up to 3 layout classes
            if (host + cache > ram_cap) disk_budget = std::max(disk_budget, host + cache - ram_cap);
        }
        // SSD tier: the coldest remaining experts stay in the model file (at most dmax per layer).
        if (disk_budget == 0) return;
        std::vector<char> pin((size_t)L * 256, 0);
        for (int l = 0; l < L; ++l) for (int e : layers[l].pinned) pin[(size_t)l * 256 + e] = 1;
        size_t dused = 0;
        for (auto it = cs.rbegin(); it != cs.rend(); ++it) {
            if (pin[(size_t)it->l * 256 + it->e]) continue;
            auto& ly = layers[it->l];
            if ((int)ly.disk.size() >= dmax || dused + it->b > disk_budget) continue;
            dused += it->b;
            ly.disk.push_back(it->e);
        }
        for (auto& ly : layers) { std::sort(ly.disk.begin(), ly.disk.end()); ly.n_disk = (int)ly.disk.size(); total_disk += ly.n_disk; }
        disk_bytes = dused;
    }

    void ring_cost(size_t& ring) const {
        ring = 0;
        for (auto& ly : layers) ring += (size_t)R * (ly.gu.expert_bytes() + ly.dn.expert_bytes());
    }

    // ---- --kv-grow: elastic expert tier backed by VMM pages that KV growth can take over ----
    void vmm_init() {
        int dev = 0; CUDA_CHECK(cudaGetDevice(&dev));
        vprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        vprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE; vprop.location.id = dev;
        VQ6_CU(cuMemGetAllocationGranularity(&gran, &vprop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        vacc.location = vprop.location; vacc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    // Components of at least 64 KiB per expert ("big") live in VMM pages; a layer's eviction group is the smallest
    // number of experts G whose big components fill whole pages. The small scale components stay in VRAM.
    // Move the coldest VRAM experts into the elastic tier until it spans >= need_pages pages.
    bool plan_elastic(size_t need_pages) {
        for (auto& ly : layers) {
            size_t G = 1, pages = 0;
            for (VQ6Mat* m : {&ly.gu, &ly.dn}) for (int c = 0; c < m->ncomp; ++c)
                if (m->per[c] >= 65536) G = std::lcm(G, gran / std::gcd(gran, m->per[c]));
            if (G > 64) continue;
            for (int mi = 0; mi < 2; ++mi) {
                const VQ6Mat& m = mi ? ly.dn : ly.gu;
                for (int c = 0; c < m.ncomp; ++c) {
                    ly.ebig[mi][c] = m.per[c] >= 65536;
                    if (ly.ebig[mi][c]) pages += G * m.per[c] / gran;
                }
            }
            ly.G = (int)G; ly.ppg = (int)pages;
        }
        struct P { float s; int l, e; };
        std::vector<P> ps;
        for (int l = 0; l < L; ++l) if (layers[l].G) for (int e : layers[l].pinned) ps.push_back({score[(size_t)l * 256 + e], l, e});
        std::stable_sort(ps.begin(), ps.end(), [](const P& a, const P& b) { return a.s < b.s; });
        std::vector<std::vector<int>> bucket(L);
        size_t pages = 0;
        for (auto& p : ps) {
            if (pages >= need_pages) break;
            auto& b = bucket[p.l];
            b.push_back(p.e);
            if ((int)b.size() % layers[p.l].G == 0) pages += layers[p.l].ppg;
        }
        if (pages < need_pages) return false;
        for (int l = 0; l < L; ++l) {
            auto& ly = layers[l]; auto& b = bucket[l];
            ly.eg0 = (int)egroups.size();
            if (!ly.G) continue;
            b.resize(b.size() / ly.G * ly.G);      // drop the hottest partial group: those stay fixed
            if (b.empty()) continue;
            std::reverse(b.begin(), b.end());      // slot order hottest first
            std::vector<char> el(256, 0);
            for (int e : b) el[e] = 1;
            std::vector<int> keep;
            for (int e : ly.pinned) if (!el[e]) keep.push_back(e);
            ly.pinned = keep; ly.n_pin = (int)keep.size();
            ly.elastic = b; ly.n_el = (int)b.size(); total_el += ly.n_el;
            size_t eb = ly.gu.expert_bytes() + ly.dn.expert_bytes();
            pinned_bytes -= (size_t)ly.n_el * eb;  // pinned_bytes = fixed tier only from here on
            el_host_bytes += (size_t)ly.n_el * eb;
            for (int g = 0; g < ly.n_el / ly.G; ++g) {
                float sc = 0;
                for (int k = 0; k < ly.G; ++k) sc += score[(size_t)l * 256 + b[g * ly.G + k]];
                egroups.push_back({l, g, sc, true, {}});
            }
        }
        return true;
    }
    template <class F> void for_group_pages(const ElGroup& gr, F f) {   // f(page va, page index in group)
        auto& ly = layers[gr.l];
        int k = 0;
        for (int mi = 0; mi < 2; ++mi) {
            const VQ6Mat& m = mi ? ly.dn : ly.gu;
            for (int c = 0; c < m.ncomp; ++c) {
                if (!ly.ebig[mi][c]) continue;
                size_t n = (size_t)ly.G * m.per[c];
                CUdeviceptr base = (CUdeviceptr)(ly.ebase[mi][c] + (size_t)gr.g * n);
                for (size_t o = 0; o < n; o += gran) f(base + o, k++);
            }
        }
    }
    void map_page(CUdeviceptr va, CUmemGenericAllocationHandle h) {
        VQ6_CU(cuMemMap(va, gran, 0, h, 0));
        VQ6_CU(cuMemSetAccess(va, gran, &vacc, 1));
    }
    CUmemGenericAllocationHandle take_page() {
        CUmemGenericAllocationHandle h;
        if (!free_h.empty()) { h = free_h.back(); free_h.pop_back(); }
        else { VQ6_CU(cuMemCreate(&h, gran, &vprop, 0)); n_handles++; }
        return h;
    }
    void give_page(CUmemGenericAllocationHandle h) {
        if (n_extra_handles) { VQ6_CU(cuMemRelease(h)); n_extra_handles--; n_handles--; }   // over-plan pages go back to the driver
        else free_h.push_back(h);
    }
    void group_map(ElGroup& gr) {
        gr.h.clear();
        for_group_pages(gr, [&](CUdeviceptr va, int) { auto h = take_page(); map_page(va, h); gr.h.push_back(h); });
    }
    // Host copy of a group (mat mi, component c): host slots nh + g*G ... of that component's host array.
    uint8_t* group_host(const ElGroup& gr, int mi, int c, size_t& n) {
        auto& ly = layers[gr.l]; const VQ6Mat& m = mi ? ly.dn : ly.gu;
        n = (size_t)ly.G * m.per[c];
        return m.hbase[c] + (size_t)(ly.nh + gr.g * ly.G) * m.per[c];
    }
    static bool lazy_comp(size_t per) { return per % 4096 == 0; }   // host pages registered only on eviction
    // Evict one elastic group: copy it to its host slots, point the remap at them, then unmap its pages.
    // The device must be idle (the serve/decode loops synchronize after every step).
    void evict_group(ElGroup& gr) {
        auto& ly = layers[gr.l];
        int j0 = gr.g * ly.G;
        for (int mi = 0; mi < 2; ++mi) {
            const VQ6Mat& m = mi ? ly.dn : ly.gu;
            for (int c = 0; c < m.ncomp; ++c) {
                size_t n; uint8_t* dst = group_host(gr, mi, c, n);
                if (lazy_comp(m.per[c])) CUDA_CHECK(cudaHostRegister(dst, n, cudaHostRegisterMapped | cudaHostRegisterPortable));
                CUDA_CHECK(cudaMemcpy(dst, ly.ebase[mi][c] + (size_t)j0 * m.per[c], n, cudaMemcpyDeviceToHost));
            }
        }
        std::vector<int> rm(256), hi(256);
        CUDA_CHECK(cudaMemcpy(rm.data(), ly.d_remap, 256 * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hi.data(), ly.d_host_idx, 256 * sizeof(int), cudaMemcpyDeviceToHost));
        for (int k = 0; k < ly.G; ++k) { int e = ly.elastic[j0 + k]; rm[e] = -1 - (ly.nh + j0 + k); hi[e] = ly.nh + j0 + k; }
        CUDA_CHECK(cudaMemcpy(ly.d_remap, rm.data(), 256 * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ly.d_host_idx, hi.data(), 256 * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        for_group_pages(gr, [&](CUdeviceptr va, int k) { VQ6_CU(cuMemUnmap(va, gran)); give_page(gr.h[k]); });
        gr.h.clear();
        gr.resident = false; n_evict++;
    }
    // Bring an evicted group back into VRAM and release its host copy.
    void restore_group(ElGroup& gr) {
        auto& ly = layers[gr.l];
        int j0 = gr.g * ly.G;
        group_map(gr);
        for (int mi = 0; mi < 2; ++mi) {
            const VQ6Mat& m = mi ? ly.dn : ly.gu;
            for (int c = 0; c < m.ncomp; ++c) {
                if (!ly.ebig[mi][c]) continue;   // small components never left VRAM
                size_t n; uint8_t* src = group_host(gr, mi, c, n);
                CUDA_CHECK(cudaMemcpy(ly.ebase[mi][c] + (size_t)j0 * m.per[c], src, n, cudaMemcpyHostToDevice));
            }
        }
        int RR = std::max(1, R);
        std::vector<int> rm(256), hi(256), own(RR);
        CUDA_CHECK(cudaMemcpy(rm.data(), ly.d_remap, 256 * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hi.data(), ly.d_host_idx, 256 * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(own.data(), ly.d_ring_owner, RR * sizeof(int), cudaMemcpyDeviceToHost));
        for (int k = 0; k < ly.G; ++k) {
            int e = ly.elastic[j0 + k];
            for (int r = 0; r < RR; ++r) if (own[r] == e) own[r] = -1;   // drop ring copies: the ring must not own it
            rm[e] = -VQ6_DCOFF - (j0 + k); hi[e] = -3;
        }
        CUDA_CHECK(cudaMemcpy(ly.d_remap, rm.data(), 256 * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ly.d_host_idx, hi.data(), 256 * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ly.d_ring_owner, own.data(), RR * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int mi = 0; mi < 2; ++mi) {
            const VQ6Mat& m = mi ? ly.dn : ly.gu;
            for (int c = 0; c < m.ncomp; ++c) {
                if (!lazy_comp(m.per[c])) continue;
                size_t n; uint8_t* p = group_host(gr, mi, c, n);
                CUDA_CHECK(cudaHostUnregister(p));
                madvise(p, n, MADV_DONTNEED);
            }
        }
        gr.resident = true; n_restore++;
    }
    // Make n VMM pages free, evicting the coldest resident groups first. Past the plan (should not happen:
    // the elastic tier spans at least the full KV size) new pages are created and returned to the driver later.
    void reserve_pages(size_t n) {
        while (free_h.size() < n) {
            int best = -1;
            for (int i = 0; i < (int)egroups.size(); ++i)
                if (egroups[i].resident && (best < 0 || egroups[i].score < egroups[best].score)) best = i;
            if (best >= 0) { evict_group(egroups[best]); continue; }
            CUmemGenericAllocationHandle h; VQ6_CU(cuMemCreate(&h, gran, &vprop, 0));
            n_handles++; n_extra_handles++; free_h.push_back(h);
            fprintf(stderr, "[VQ6 kv-grow] warning: KV page beyond the plan (%zu extra)\n", n_extra_handles);
        }
    }
    // Refill the elastic tier from free pages, hottest evicted group first, keeping `spare` pages free.
    void restore_groups(size_t spare) {
        while (true) {
            int best = -1;
            for (int i = 0; i < (int)egroups.size(); ++i)
                if (!egroups[i].resident && (best < 0 || egroups[i].score > egroups[best].score)) best = i;
            if (best < 0 || free_h.size() < spare + (size_t)layers[egroups[best].l].ppg) return;
            restore_group(egroups[best]);
        }
    }
    int resident_groups() const { int n = 0; for (auto& g : egroups) n += g.resident; return n; }
    // Elastic tier as an SSD-cache-style alternate base (remap <= -VQ6_DCOFF): same kernels, VRAM addresses.
    VQ6Mat el_mat(int l, bool dn) const { VQ6Mat m = dn ? layers[l].dn : layers[l].gu; for (int c = 0; c < m.ncomp; ++c) m.hdev[c] = layers[l].ebase[dn][c]; return m; }

    // Allocate pools and copy experts from the read-only mmap.
    void build(const uint8_t* mapped) {
        CUDA_CHECK(cudaMalloc(&d_tick, sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(d_tick, 0, sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&d_stats, 4 * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_stats, 0, 4 * sizeof(unsigned long long)));
        // One VRAM arena + one pinned host arena: exact accounting, no per-allocation rounding.
        auto al = [](size_t x) { return (x + 255) & ~(size_t)255; };
        // --kv-grow: page-aligned host arrays (separately registered ranges) that also reserve host slots
        // for the elastic experts; those pages are only committed when a group is evicted.
        auto hal = [&](size_t x) { return kvg ? (x + 4095) & ~(size_t)4095 : al(x); };
        size_t vtot = 0, htot = 0;
        for (auto& ly : layers) for (VQ6Mat* m : {&ly.gu, &ly.dn}) for (int c = 0; c < m->ncomp; ++c) {
            vtot += al((size_t)(ly.n_pin + R) * m->per[c]);
            htot += hal((size_t)(256 - ly.n_pin - ly.n_disk) * m->per[c]);
        }
        // SSD-tier cache classes (same expert layout -> one shared cache)
        auto same = [](const VQ6Mat& a, const VQ6Mat& b) {
            if (a.qtype != b.qtype || a.ncomp != b.ncomp) return false;
            for (int c = 0; c < a.ncomp; ++c) if (a.per[c] != b.per[c]) return false;
            return true;
        };
        for (auto& ly : layers) {
            if (!ly.n_disk) continue;
            int k = 0;
            for (; k < (int)dcs.size(); ++k) if (same(dcs[k].gu, ly.gu) && same(dcs[k].dn, ly.dn)) break;
            if (k == (int)dcs.size()) { dcs.emplace_back(); dcs[k].gu = ly.gu; dcs[k].dn = ly.dn; }
            ly.cls = k;
            dcs[k].C = std::max(dcs[k].C, std::max(ly.n_disk, dc_slots));
        }
        for (auto& d : dcs) for (VQ6Mat* m : {&d.gu, &d.dn}) for (int c = 0; c < m->ncomp; ++c) {
            htot += al((size_t)d.C * m->per[c]); dc_bytes += (size_t)d.C * m->per[c];
        }
        for (auto& d : dcs) vtot += al(d.C * sizeof(int)) + al(d.C * sizeof(unsigned)) + al(sizeof(unsigned));
        if (!dcs.empty()) vtot += al(L * sizeof(int*)) + al(sizeof(int));
        size_t small = al(256 * sizeof(int)) * 2 + al(std::max(1, R) * sizeof(int)) + al(std::max(1, R) * sizeof(unsigned))
                     + al(VQ6_MAX_PRED * sizeof(int)) + al(2 * VQ6_MAX_PRED * sizeof(int)) + al(2 * VQ6_MAX_RING * sizeof(int));
        vtot += small * L;
        uint8_t *varena = nullptr, *harena = nullptr, *harena_d = nullptr;
        CUDA_CHECK(cudaMalloc(&varena, vtot));
        if (htot && kvg) {
            harena = (uint8_t*)mmap(nullptr, htot, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (harena == (uint8_t*)MAP_FAILED) { perror("[VQ6] mmap host pool"); exit(1); }
            madvise(harena, htot, MADV_NOHUGEPAGE);
            harena_d = harena;   // registered memory is GPU-visible at its host address (checked at startup)
        } else if (htot) {
            CUDA_CHECK(cudaHostAlloc(&harena, htot, cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer((void**)&harena_d, harena, 0));
        }
        // Elastic tier: big components in VMM pages (one reserved range), small ones in a plain VRAM arena.
        uint8_t* earena = nullptr;
        if (kvg && total_el) {
            size_t big = 0, small = 0;
            for (auto& ly : layers) for (int mi = 0; mi < 2; ++mi) {
                const VQ6Mat& m = mi ? ly.dn : ly.gu;
                for (int c = 0; c < m.ncomp; ++c) (ly.ebig[mi][c] ? big : small) += ly.ebig[mi][c] ? (size_t)ly.n_el * m.per[c] : al((size_t)ly.n_el * m.per[c]);
            }
            VQ6_CU(cuMemAddressReserve(&el_va, big, gran, 0, 0));
            el_va_size = big;
            if (small) CUDA_CHECK(cudaMalloc(&earena, small));
            size_t bo = 0, so = 0;
            for (auto& ly : layers) for (int mi = 0; mi < 2; ++mi) {
                const VQ6Mat& m = mi ? ly.dn : ly.gu;
                for (int c = 0; c < m.ncomp; ++c) {
                    if (!ly.n_el) continue;
                    size_t n = (size_t)ly.n_el * m.per[c];
                    if (ly.ebig[mi][c]) { ly.ebase[mi][c] = (uint8_t*)(el_va + bo); bo += n; }
                    else { ly.ebase[mi][c] = earena + so; so += al(n); }
                }
            }
            el_big_bytes = big; el_small_bytes = small;
            for (auto& g : egroups) group_map(g);
        }
        size_t voff = 0, hoff = 0;
        auto vtake = [&](size_t n) { uint8_t* p = varena + voff; voff += al(n); return p; };
        vram_bytes = vtot; host_bytes = htot;
        std::vector<uint8_t> staging;
        for (int l = 0; l < L; ++l) {
            auto& ly = layers[l];
            int nv = ly.n_pin + R, nh = 256 - ly.n_pin - ly.n_disk;   // nh: host array slots (incl. elastic reserve)
            std::vector<int> remap(256), hidx(256, -1);
            std::vector<char> is_pin(256, 0);
            for (int i = 0; i < ly.n_pin; ++i) { is_pin[ly.pinned[i]] = 1; remap[ly.pinned[i]] = i; }
            for (int e : ly.disk) { is_pin[e] = 2; hidx[e] = -2; remap[e] = VQ6_DISK; }
            for (int j = 0; j < ly.n_el; ++j) { int e = ly.elastic[j]; is_pin[e] = 3; hidx[e] = -3; remap[e] = -VQ6_DCOFF - j; }
            int h = 0;
            for (int e = 0; e < 256; ++e) if (!is_pin[e]) { hidx[e] = h; remap[e] = -1 - h; h++; }
            ly.nh = h;
            for (VQ6Mat* m : {&ly.gu, &ly.dn}) {
                for (int c = 0; c < m->ncomp; ++c) {
                    size_t per = m->per[c];
                    m->vbase[c] = vtake((size_t)nv * per);
                    if (nh > 0) {
                        m->hbase[c] = harena + hoff; m->hdev[c] = harena_d + hoff;
                        hoff += hal((size_t)nh * per);
                    }
                    const uint8_t* src = mapped + m->file_off[c];
                    // pinned experts -> VRAM (gather through a host staging buffer)
                    staging.resize(std::max<size_t>(1, (size_t)ly.n_pin * per));
                    for (int i = 0; i < ly.n_pin; ++i) memcpy(staging.data() + (size_t)i * per, src + (size_t)ly.pinned[i] * per, per);
                    if (ly.n_pin) CUDA_CHECK(cudaMemcpy(m->vbase[c], staging.data(), (size_t)ly.n_pin * per, cudaMemcpyHostToDevice));
                    for (int e = 0; e < 256; ++e) if (hidx[e] >= 0) memcpy(m->hbase[c] + (size_t)hidx[e] * per, src + (size_t)e * per, per);
                    if (kvg && nh > 0) {   // lazy components: baseline host slots only; tiny ones: whole array now
                        size_t reg = lazy_comp(per) ? (size_t)ly.nh * per : hal((size_t)nh * per);
                        if (reg) CUDA_CHECK(cudaHostRegister(m->hbase[c], reg, cudaHostRegisterMapped | cudaHostRegisterPortable));
                    }
                    if (ly.n_el) {          // elastic experts -> their VMM / small-arena slots
                        int mi = (m == &ly.dn);
                        staging.resize((size_t)ly.n_el * per);
                        for (int j = 0; j < ly.n_el; ++j) memcpy(staging.data() + (size_t)j * per, src + (size_t)ly.elastic[j] * per, per);
                        CUDA_CHECK(cudaMemcpy(ly.ebase[mi][c], staging.data(), (size_t)ly.n_el * per, cudaMemcpyHostToDevice));
                    }
                }
            }
            ly.d_remap = (int*)vtake(256 * sizeof(int));
            ly.d_host_idx = (int*)vtake(256 * sizeof(int));
            CUDA_CHECK(cudaMemcpy(ly.d_remap, remap.data(), 256 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ly.d_host_idx, hidx.data(), 256 * sizeof(int), cudaMemcpyHostToDevice));
            std::vector<int> owner(std::max(1, R), -1);
            std::vector<unsigned> tick(std::max(1, R), 0u);
            ly.d_ring_owner = (int*)vtake(std::max(1, R) * sizeof(int));
            ly.d_ring_tick = (unsigned*)vtake(std::max(1, R) * sizeof(unsigned));
            CUDA_CHECK(cudaMemcpy(ly.d_ring_owner, owner.data(), std::max(1, R) * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ly.d_ring_tick, tick.data(), std::max(1, R) * sizeof(unsigned), cudaMemcpyHostToDevice));
            { int* pp = (int*)vtake(VQ6_MAX_PRED * sizeof(int)); if (!ly.d_pred) ly.d_pred = pp; }
            ly.d_jobs = (int*)vtake(2 * VQ6_MAX_PRED * sizeof(int));
            ly.d_ujobs = (int*)vtake(2 * VQ6_MAX_RING * sizeof(int));
            CUDA_CHECK(cudaMemset(ly.d_jobs, 0xff, 2 * VQ6_MAX_PRED * sizeof(int)));
        }
        if (dcs.empty()) return;
        for (auto& d : dcs) {
            for (VQ6Mat* m : {&d.gu, &d.dn}) for (int c = 0; c < m->ncomp; ++c) {
                m->hbase[c] = harena + hoff; m->hdev[c] = harena_d + hoff; hoff += al((size_t)d.C * m->per[c]);
            }
            d.d_owner = (int*)vtake(d.C * sizeof(int)); d.d_tick = (unsigned*)vtake(d.C * sizeof(unsigned)); d.d_ctr = (unsigned*)vtake(sizeof(unsigned));
            CUDA_CHECK(cudaMemset(d.d_owner, 0xff, d.C * sizeof(int)));
            CUDA_CHECK(cudaMemset(d.d_tick, 0, d.C * sizeof(unsigned)));
            CUDA_CHECK(cudaMemset(d.d_ctr, 0, sizeof(unsigned)));
        }
        d_remaps = (int**)vtake(L * sizeof(int*)); d_seq = (int*)vtake(sizeof(int));
        std::vector<int*> rp(L); for (int l = 0; l < L; ++l) rp[l] = layers[l].d_remap;
        CUDA_CHECK(cudaMemcpy(d_remaps, rp.data(), L * sizeof(int*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_seq, 0, sizeof(int)));
        CUDA_CHECK(cudaHostAlloc(&mail, sizeof(VQ6Mail), cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&mail_d, mail, 0));
        memset((void*)mail, 0, sizeof(VQ6Mail));
    }

    // Host side of the SSD tier: serve the GPU's fault requests with pread() from the model file.
    void start_disk(const char* path) {
        if (dcs.empty()) return;
        disk_fd = open(path, O_RDONLY);
        if (disk_fd < 0) { perror("[VQ6] open for SSD tier"); exit(1); }
        disk_thread = std::thread([this] {
            int last = 0;
            auto idle = std::chrono::steady_clock::now();
            while (!stop.load(std::memory_order_relaxed)) {
                int r = mail->req;
                if (r != last) {
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    int n = mail->n;
                    for (int i = 0; i < n; ++i) load_one(mail->items[3 * i], mail->items[3 * i + 1], mail->items[3 * i + 2]);
                    disk_loads += n;
                    __atomic_thread_fence(__ATOMIC_RELEASE);
                    mail->done = r; last = r;
                    idle = std::chrono::steady_clock::now();
                    continue;
                }
                if (std::chrono::steady_clock::now() - idle < std::chrono::milliseconds(50)) vq_cpu_pause();
                else usleep(50);
            }
        });
    }
    void load_one(int l, int e, int v) {
        const auto& ly = layers[l];
        const auto& d = dcs[ly.cls];
        for (int m = 0; m < 2; ++m) {
            const VQ6Mat& src = m ? ly.dn : ly.gu;
            const VQ6Mat& dst = m ? d.dn : d.gu;
            for (int c = 0; c < src.ncomp; ++c) {
                size_t per = src.per[c], got = 0;
                uint8_t* p = dst.hbase[c] + (size_t)v * per;
                off_t off = (off_t)(src.file_off[c] + (size_t)e * per);
                while (got < per) {
                    ssize_t k = pread(disk_fd, p + got, per - got, off + got);
                    if (k <= 0) { perror("[VQ6] SSD-tier pread"); exit(1); }
                    got += (size_t)k;
                }
            }
        }
    }
    ~VQ6Offload() { stop_disk(); }
    void stop_disk() { if (disk_thread.joinable()) { stop = true; disk_thread.join(); } }

    // SSD-tier fault check for layer l's routed experts (ids[0..n) or ids[0..*n_dev)).
    void emit_fault(int l, const int* ids, int n, const int* n_dev, cudaStream_t s) {
        auto& ly = layers[l];
        if (!enabled || !ly.n_disk) return;
        auto& d = dcs[ly.cls];
        vq6_fault_kernel<<<1, 1, 0, s>>>(l, ly.d_remap, ly.d_host_idx, ids, n, n_dev, d.d_owner, d.d_tick, d.d_ctr, d.C,
                                         d_remaps, mail_d, d_seq);
    }
    const VQ6Mat* dc_mat(int l, bool dn) const { auto& ly = layers[l]; return ly.cls < 0 ? nullptr : (dn ? &dcs[ly.cls].dn : &dcs[ly.cls].gu); }

    static VQ6CompTab comp_tab(const VQ6Mat& m) {
        VQ6CompTab t{};
        t.n = m.ncomp;
        for (int c = 0; c < m.ncomp; ++c) { t.src[c] = m.hdev[c]; t.dst[c] = m.vbase[c]; t.per[c] = (unsigned)m.per[c]; }
        return t;
    }

    // Side branch for layer `l` (predicting layer l's experts from an earlier router input x).
    void emit_prefetch(int l, const half* moe_gate_l, const half* x, float* d_scratch_logits, cudaStream_t s) {
        auto& ly = layers[l];
        fp16_gemv_kernel<<<Q4_E / 8, 256, 0, s>>>(Q4_E, Q4_H, moe_gate_l, x, d_scratch_logits);
        vq6_topp_kernel<<<1, 256, 0, s>>>(d_scratch_logits, P, ly.d_pred);
        if (R > 0) {
            vq6_assign_kernel<<<1, 1, 0, s>>>(ly.d_remap, ly.d_host_idx, ly.d_ring_owner, ly.d_ring_tick,
                                              ly.d_pred, P, ly.n_pin, R, d_tick, ly.d_jobs, d_stats);
            vq6_copy_kernel<<<dim3(CB, P), 256, 0, s>>>(ly.d_jobs, comp_tab(ly.gu), comp_tab(ly.dn));
        }
    }

    // Copy-on-route for grouped (multi-token) MoE: stage the routed union's cold experts into the ring.
    void emit_route_copy(int l, const int* u_exp, const int* n_unique, cudaStream_t s) {
        if (!enabled || R <= 0) return;
        auto& ly = layers[l];
        vq6_assign_union_kernel<<<1, 1, 0, s>>>(ly.d_remap, ly.d_host_idx, ly.d_ring_owner, ly.d_ring_tick,
                                                u_exp, n_unique, ly.n_pin, R, d_tick, ly.d_ujobs, nullptr);
        vq6_copy_kernel<<<dim3(CB, R), 256, 0, s>>>(ly.d_ujobs, comp_tab(ly.gu), comp_tab(ly.dn));
    }

    void read_stats(unsigned long long out[4]) {
        CUDA_CHECK(cudaMemcpy(out, d_stats, 4 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    }
    void reset_stats() { CUDA_CHECK(cudaMemset(d_stats, 0, 4 * sizeof(unsigned long long))); }
};

// --kv-grow KV cache: each full-attention K/V byte buffer reserves its whole virtual range up front, so kernel
// pointers and captured CUDA graphs never change; physical pages are mapped per slot as positions grow, taken
// from free pages or from the coldest elastic expert groups. The device must be idle when pages change.
struct VQ6KV {
    VQ6Offload* o = nullptr;
    std::vector<CUdeviceptr> bufs;   // reserved ranges of num_slots * stride bytes
    size_t stride = 0, bpt = 0;      // bytes per slot, bytes per token (per buffer)
    int pages_per_slot = 0;
    std::vector<int> mapped;         // pages mapped per slot (the same in every buffer)
    std::vector<std::vector<CUmemGenericAllocationHandle>> h;   // [slot][page * nbuf + buf]
    uint8_t* reserve(size_t bytes) {
        CUdeviceptr p; VQ6_CU(cuMemAddressReserve(&p, bytes, o->gran, 0, 0));
        bufs.push_back(p); return (uint8_t*)p;
    }
    int pages_for(int tokens) const {
        return (int)std::min<size_t>((size_t)pages_per_slot, ((size_t)std::max(tokens, 0) * bpt + o->gran - 1) / o->gran);
    }
    size_t pages_mapped() const { size_t n = 0; for (int m : mapped) n += (size_t)m * bufs.size(); return n; }
    // Back positions [0, end) of slot s.
    void ensure(int s, int end) {
        if (bufs.empty()) return;
        int need = pages_for(end);
        if (need <= mapped[s]) return;
        CUDA_CHECK(cudaDeviceSynchronize());
        o->reserve_pages((size_t)(need - mapped[s]) * bufs.size());
        for (int k = mapped[s]; k < need; ++k)
            for (size_t b = 0; b < bufs.size(); ++b) {
                auto hd = o->take_page();
                o->map_page(bufs[b] + (size_t)s * stride + (size_t)k * o->gran, hd);
                h[s].push_back(hd);
            }
        mapped[s] = need;
    }
    // Slot s keeps only positions [0, keep): later pages go back to the pool, which refills the elastic tier
    // (one growth step of pages stays free so the next ensure() does not evict right away).
    void release(int s, int keep) {
        if (bufs.empty()) return;
        int k0 = pages_for(keep);
        if (k0 < mapped[s]) {
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int k = mapped[s] - 1; k >= k0; --k)
                for (size_t b = bufs.size(); b-- > 0;) {
                    VQ6_CU(cuMemUnmap(bufs[b] + (size_t)s * stride + (size_t)k * o->gran, o->gran));
                    o->give_page(h[s].back()); h[s].pop_back();
                }
            mapped[s] = k0;
        }
        o->restore_groups(bufs.size());
    }
};

// Load a calibration frequency file: L*256 little-endian float32.
static std::vector<float> vq6_load_freq(const std::string& path, int L) {
    std::vector<float> f;
    if (path.empty()) return f;
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp) { fprintf(stderr, "[VQ6] cannot open %s, using uniform placement\n", path.c_str()); return f; }
    f.resize((size_t)L * 256);
    size_t n = fread(f.data(), sizeof(float), f.size(), fp);
    fclose(fp);
    if (n != f.size()) { fprintf(stderr, "[VQ6] short freq file, using uniform placement\n"); f.clear(); }
    return f;
}
