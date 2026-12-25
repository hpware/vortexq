// vq_ld_attn.cuh: long-context decode attention for the Qwen4 full-attention layers (INT4 KV).
//
// Replaces qwen4_flash_decode_split_kernel (grid 16 heads x 32 splits, one token per loop iteration with two
// __syncthreads and two dependent global loads, and each of the 8 query heads of a GQA group re-reading the
// same KV row). That kernel is latency bound: ~1 ms per layer at 8K tokens and ~10 ms per layer at 116K.
//
// The new path is bit-identical to the old one. It keeps the old split assignment (token t -> split t % 32),
// the old per-split sequential online-softmax recurrence, and the old fp32 operation order:
//   * qwen4_fd_scores_kernel: one thread per (token, KV group) computes the 8 scores of that group.
//     The 256-dim dot product replays the old reduction exactly: per 32-dim chunk the xor-butterfly tree
//     ((p0+p16)+(p8+p24))+... , then the left fold over the 8 warp partials, times 0.0625.
//     __fmul_rn/__fadd_rn keep the compiler from contracting products into FMAs (the old products went
//     through shuffles, so they were always rounded separately).
//   * qwen4_fd_accum_kernel: one CTA per (split, KV group). Per 32-token tile it computes the running max
//     with a warp scan (max is exact in any order), alpha = exp(m_prev - m) and p = exp(s - m) in parallel,
//     then replays acc = fmaf(acc, alpha, p * v) and l = fmaf(l, alpha, p) sequentially per split.
//   * qwen4_flash_decode_reduce_kernel (unchanged) combines the 32 splits.
// Grids are fixed (CUDA graphs); both kernels read seq_len from d_pos on the device.
#pragma once

static constexpr int FD_SC_BLOCKS = 112;   // 4 CTAs per SM on the 28-SM RTX 3060; grid-stride over 128-token tiles

__device__ __forceinline__ void fd_unpack16(const uint4& w, float ks, float* kf) {
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t byte = (ww[i] >> (8 * b)) & 0xFFu;
            kf[8 * i + 2 * b]     = ((float)(int)(byte & 0xFu) - 7.5f) * ks;
            kf[8 * i + 2 * b + 1] = ((float)(int)(byte >> 4) - 7.5f) * ks;
        }
    }
}

// One 32-dim chunk of the 8 dot products of a KV group: per head, the old xor-butterfly tree over the chunk,
// then the old left fold across chunks (acc = w0, acc += w1, ...).
template <bool FIRST>
__device__ __forceinline__ void fd_score_chunk(const uint4 w, float ks, const float* __restrict__ qc, float (&acc)[8]) {
    float kf[32];
    fd_unpack16(w, ks, kf);
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        float r[32];
        const float4* qv = reinterpret_cast<const float4*>(qc + h * 256);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 qq = qv[i];
            r[4 * i + 0] = __fmul_rn(qq.x, kf[4 * i + 0]);
            r[4 * i + 1] = __fmul_rn(qq.y, kf[4 * i + 1]);
            r[4 * i + 2] = __fmul_rn(qq.z, kf[4 * i + 2]);
            r[4 * i + 3] = __fmul_rn(qq.w, kf[4 * i + 3]);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) r[i] = __fadd_rn(r[i], r[i + 16]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = __fadd_rn(r[i], r[i + 8]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = __fadd_rn(r[i], r[i + 4]);
        r[0] = __fadd_rn(r[0], r[2]); r[1] = __fadd_rn(r[1], r[3]);
        r[0] = __fadd_rn(r[0], r[1]);
        acc[h] = FIRST ? r[0] : __fadd_rn(acc[h], r[0]);
    }
}

// grid = (FD_SC_BLOCKS, Q4_SA_NKV), block = 128. sc: [Q4_SA_NH][sc_stride] fp32 scores (already * 1/16).
__global__ void __launch_bounds__(128) qwen4_fd_scores_kernel(
    const half* __restrict__ q, const uint8_t* __restrict__ k_q_cache, const half* __restrict__ k_s_cache,
    const int* __restrict__ d_pos, float* __restrict__ sc, int sc_stride) {
    const int seq_len = (*d_pos) + 1;
    const int g = blockIdx.y;
    __shared__ __align__(16) float q_s[8 * 256];
    for (int i = threadIdx.x; i < 8 * 256; i += 128) q_s[i] = __half2float(q[(size_t)g * 8 * 256 + i]);
    __syncthreads();
    for (int t0 = blockIdx.x * 128; t0 < seq_len; t0 += gridDim.x * 128) {
        const int t = t0 + threadIdx.x;
        if (t >= seq_len) break;
        const size_t row = (size_t)t * Q4_SA_NKV + g;
        const uint4* kp = reinterpret_cast<const uint4*>(k_q_cache + row * 128);
        const float ks = __half2float(__ldg(k_s_cache + row));
        float acc[8];
        uint4 cur = __ldg(kp);
        uint4 nxt = __ldg(kp + 1);
        fd_score_chunk<true>(cur, ks, q_s, acc);
        #pragma unroll 1
        for (int c = 1; c < 8; ++c) {
            cur = nxt;
            if (c < 7) nxt = __ldg(kp + c + 1);
            fd_score_chunk<false>(cur, ks, q_s + 32 * c, acc);
        }
        #pragma unroll
        for (int h = 0; h < 8; ++h) sc[(size_t)(g * 8 + h) * sc_stride + t] = __fmul_rn(acc[h], 0.0625f);
    }
}

// One step of the old per-split recurrence for this thread's 2 dims x 8 heads (and l for head `lane` if do_l).
__device__ __forceinline__ void fd_accum_step(uint32_t vbyte, float vsc, const float* __restrict__ a_row,
                                              const float* __restrict__ p_row, bool do_l, int lane,
                                              float (&acc0)[8], float (&acc1)[8], float& l_sum) {
    const float v0 = ((float)(int)(vbyte & 0xFu) - 7.5f) * vsc;
    const float v1 = ((float)(int)((vbyte >> 4) & 0xFu) - 7.5f) * vsc;
    const float4 a_lo = *reinterpret_cast<const float4*>(a_row);
    const float4 a_hi = *reinterpret_cast<const float4*>(a_row + 4);
    const float4 p_lo = *reinterpret_cast<const float4*>(p_row);
    const float4 p_hi = *reinterpret_cast<const float4*>(p_row + 4);
    const float al[8] = {a_lo.x, a_lo.y, a_lo.z, a_lo.w, a_hi.x, a_hi.y, a_hi.z, a_hi.w};
    const float pp[8] = {p_lo.x, p_lo.y, p_lo.z, p_lo.w, p_hi.x, p_hi.y, p_hi.z, p_hi.w};
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        acc0[h] = fmaf(acc0[h], al[h], __fmul_rn(pp[h], v0));
        acc1[h] = fmaf(acc1[h], al[h], __fmul_rn(pp[h], v1));
    }
    if (do_l) l_sum = fmaf(l_sum, a_row[lane], p_row[lane]);
}

// grid = (FLASH_SPLITS, Q4_SA_NKV), block = 128. Thread i owns dims 2i and 2i+1 (byte i of a V row) for all 8
// local heads; warp w scans local heads 2w and 2w+1. Same outputs as qwen4_flash_decode_split_kernel.
__global__ void __launch_bounds__(128) qwen4_fd_accum_kernel(
    const float* __restrict__ sc, int sc_stride,
    const uint8_t* __restrict__ v_q_cache, const half* __restrict__ v_s_cache,
    const int* __restrict__ d_pos,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l) {
    const int seq_len = (*d_pos) + 1;
    const int s = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) float a_s[32][8];
    __shared__ __align__(16) float p_s[32][8];
    __shared__ float vs_s[32];
    const int n_j = (seq_len > s) ? (seq_len - s + FLASH_SPLITS - 1) / FLASH_SPLITS : 0;
    const int h0 = 2 * warp, h1 = 2 * warp + 1;
    const float* sc0 = sc + (size_t)(g * 8 + h0) * sc_stride + s;
    const float* sc1 = sc + (size_t)(g * 8 + h1) * sc_stride + s;
    constexpr int VJ = FLASH_SPLITS * Q4_SA_NKV * 128;   // bytes between tokens s+32j and s+32(j+1)
    const uint8_t* vp = v_q_cache + ((size_t)s * Q4_SA_NKV + g) * 128 + tid;
    const half* vsp = v_s_cache + (size_t)s * Q4_SA_NKV + g;
    const bool do_l = tid < 8;
    float acc0[8], acc1[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) { acc0[h] = 0.0f; acc1[h] = 0.0f; }
    float l_sum = 0.0f;
    float carry0 = -1e30f, carry1 = -1e30f;

    // Software pipeline: the V bytes, scores and V scales of tile J0+32 are loaded while tile J0 is computed.
    uint32_t vb[32];
    float x0, x1, vsn;
    auto load_tile = [&](int J0) {
        const int nv = min(32, n_j - J0);
        const uint8_t* p = vp + (size_t)J0 * VJ;
        if (nv == 32) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) vb[j] = __ldg(p + j * VJ);
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) vb[j] = (j < nv) ? __ldg(p + j * VJ) : 0u;
        }
        const bool valid = lane < nv;
        const size_t off = (size_t)FLASH_SPLITS * (J0 + lane);
        x0 = valid ? __ldg(sc0 + off) : -INFINITY;
        x1 = valid ? __ldg(sc1 + off) : -INFINITY;
        vsn = (warp == 0 && valid) ? __half2float(__ldg(vsp + off * Q4_SA_NKV)) : 0.0f;
    };
    if (n_j > 0) load_tile(0);
    for (int J0 = 0; J0 < n_j; J0 += 32) {
        const int nv = min(32, n_j - J0);
        uint32_t vc[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) vc[j] = vb[j];
        const float c0 = x0, c1 = x1;
        if (warp == 0) vs_s[lane] = vsn;
        if (J0 + 32 < n_j) load_tile(J0 + 32);
        // running max of the old sequential loop: m_j = max(m_{j-1}, s_j) (exact in any order)
        float m0 = c0, m1 = c1;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            float y0 = __shfl_up_sync(0xffffffffu, m0, o);
            float y1 = __shfl_up_sync(0xffffffffu, m1, o);
            if (lane >= o) { m0 = fmaxf(m0, y0); m1 = fmaxf(m1, y1); }
        }
        m0 = fmaxf(carry0, m0); m1 = fmaxf(carry1, m1);
        float mp0 = __shfl_up_sync(0xffffffffu, m0, 1);
        float mp1 = __shfl_up_sync(0xffffffffu, m1, 1);
        if (lane == 0) { mp0 = carry0; mp1 = carry1; }
        a_s[lane][h0] = __expf(mp0 - m0);
        p_s[lane][h0] = __expf(c0 - m0);
        a_s[lane][h1] = __expf(mp1 - m1);
        p_s[lane][h1] = __expf(c1 - m1);
        carry0 = __shfl_sync(0xffffffffu, m0, 31);
        carry1 = __shfl_sync(0xffffffffu, m1, 31);
        __syncthreads();
        if (nv == 32) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) fd_accum_step(vc[j], vs_s[j], a_s[j], p_s[j], do_l, tid, acc0, acc1, l_sum);
        } else {
            #pragma unroll 1
            for (int j = 0; j < nv; ++j) {
                uint32_t vv = vc[0];
                #pragma unroll
                for (int k = 1; k < 32; ++k) if (j == k) vv = vc[k];
                fd_accum_step(vv, vs_s[j], a_s[j], p_s[j], do_l, tid, acc0, acc1, l_sum);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        const size_t hs = (size_t)(g * 8 + h) * FLASH_SPLITS + s;
        *reinterpret_cast<float2*>(part_acc + hs * 256 + 2 * tid) = make_float2(acc0[h], acc1[h]);
    }
    if (do_l) part_l[(g * 8 + tid) * FLASH_SPLITS + s] = l_sum;
    if (lane == 0) {
        part_m[(g * 8 + h0) * FLASH_SPLITS + s] = carry0;
        part_m[(g * 8 + h1) * FLASH_SPLITS + s] = carry1;
    }
}

// One decode attention step: scores, per-split accumulation, split reduce + sigmoid gate (same output as
// split_kernel + reduce_kernel). sc must hold Q4_SA_NH * sc_stride floats, sc_stride >= max context.
static inline void launch_fd_attention(const half* q, const half* gate,
                                       const uint8_t* kq, const half* ks, const uint8_t* vq, const half* vs,
                                       const int* d_pos, float* sc, int sc_stride,
                                       float* part_acc, float* part_m, float* part_l, half* out, cudaStream_t stream) {
    qwen4_fd_scores_kernel<<<dim3(FD_SC_BLOCKS, Q4_SA_NKV), 128, 0, stream>>>(q, kq, ks, d_pos, sc, sc_stride);
    qwen4_fd_accum_kernel<<<dim3(FLASH_SPLITS, Q4_SA_NKV), 128, 0, stream>>>(sc, sc_stride, vq, vs, d_pos, part_acc, part_m, part_l);
    qwen4_flash_decode_reduce_kernel<<<Q4_SA_NH, 256, 0, stream>>>(gate, part_acc, part_m, part_l, out);
}
