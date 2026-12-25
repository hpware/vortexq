#pragma once
// Fast B=1 decode kernels for VortexQ Qwen4-35B-A3B (100% bit-exact with base kernels):
// 1. Fused VQ4 lm_head + per-CTA argmax (eliminates 2 MB d_logits round-trip + argmax_stage1)
// 2. Compile-time-K multi-row MoE VQ2/VQ4/VQ15 decode kernels with __shared__ x cache & ExpAlt support
// 3. Fused moe_combine + hc_inject_add (eliminates 40 kernels + d_y round-trip per token)
// 4. Fused hc_mix + rht256_i8 (eliminates 81 rht256_i8_kernel launches per token)

static constexpr int FAST_LM_CTAS = 112;  // 4 x 28 SMs on RTX 3060

// 1. Fused VQ4 lm_head (M=248320, K=2048) + argmax stage 1: LPR=8, RPL=2, __shared__ x_i8[128]
__global__ void __launch_bounds__(256) vq4_lm_head_argmax_stage1_kernel(
    int M,
    const half* __restrict__ s0_all, const half* __restrict__ s1_all,
    const uint32_t* __restrict__ i0_u32, const uint32_t* __restrict__ i1_u32,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    float* __restrict__ out_val, int* __restrict__ out_idx) {
    __shared__ int sm_cb[256];
    __shared__ int4 sm_x[128];
    __shared__ float sm_xsc[8];
    __shared__ float sm_bv[32];
    __shared__ int sm_bi[32];

    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    if (tid < 128) sm_x[tid] = x_i8_4[tid];
    if (tid < 8) sm_xsc[tid] = x_scales[tid];
    __syncthreads();

    // LPR = 8 lanes per row, G = 4 groups/warp, RPL = 2 rows/group -> 64 rows per CTA per stride
    int warp = tid >> 5, lane = tid & 31;
    int grp = lane >> 3, sub = lane & 7;
    int g_id = warp * 4 + grp;  // 0..31
    const int n_u32 = 128, n_groups = 16;

    float best_v = -1e30f;
    int best_i = 0;

    int stride = gridDim.x * 64;
    for (int row0 = blockIdx.x * 64 + g_id * 2; row0 < M; row0 += stride) {
        const half* rs0_a = s0_all + (size_t)row0 * n_groups;
        const half* rs1_a = s1_all + (size_t)row0 * n_groups;
        const uint32_t* ri0_a = i0_u32 + (size_t)row0 * n_u32;
        const uint32_t* ri1_a = i1_u32 + (size_t)row0 * n_u32;
        float acc0 = 0.0f, acc1 = 0.0f;

        #pragma unroll 4
        for (int idx = sub; idx < n_u32; idx += 8) {
            int4 xv = sm_x[idx];
            float xsc = sm_xsc[idx >> 4];
            int g = idx >> 3;

            uint32_t q0a = __ldg(ri0_a + idx), q1a = __ldg(ri1_a + idx);
            float sa0 = __half2float(__ldg(rs0_a + g)) * xsc;
            float sa1 = __half2float(__ldg(rs1_a + g)) * xsc;
            int d0a = dp4a(sm_cb[q0a & 255], xv.x, dp4a(sm_cb[(q0a >> 8) & 255], xv.y,
                      dp4a(sm_cb[(q0a >> 16) & 255], xv.z, dp4a(sm_cb[q0a >> 24], xv.w, 0))));
            int d1a = dp4a(sm_cb[q1a & 255], xv.x, dp4a(sm_cb[(q1a >> 8) & 255], xv.y,
                      dp4a(sm_cb[(q1a >> 16) & 255], xv.z, dp4a(sm_cb[q1a >> 24], xv.w, 0))));
            acc0 = fmaf(sa0, (float)d0a, fmaf(sa1, (float)d1a, acc0));

            if (row0 + 1 < M) {
                uint32_t q0b = __ldg(ri0_a + n_u32 + idx), q1b = __ldg(ri1_a + n_u32 + idx);
                float sb0 = __half2float(__ldg(rs0_a + n_groups + g)) * xsc;
                float sb1 = __half2float(__ldg(rs1_a + n_groups + g)) * xsc;
                int d0b = dp4a(sm_cb[q0b & 255], xv.x, dp4a(sm_cb[(q0b >> 8) & 255], xv.y,
                          dp4a(sm_cb[(q0b >> 16) & 255], xv.z, dp4a(sm_cb[q0b >> 24], xv.w, 0))));
                int d1b = dp4a(sm_cb[q1b & 255], xv.x, dp4a(sm_cb[(q1b >> 8) & 255], xv.y,
                          dp4a(sm_cb[(q1b >> 16) & 255], xv.z, dp4a(sm_cb[q1b >> 24], xv.w, 0))));
                acc1 = fmaf(sb0, (float)d0b, fmaf(sb1, (float)d1b, acc1));
            }
        }
        // Reduce across LPR=8 lanes (m = 4, 2, 1)
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        if (sub == 0) {
            float v0 = acc0 * cb4_scale;
            if (v0 > best_v) { best_v = v0; best_i = row0; }
            if (row0 + 1 < M) {
                float v1 = acc1 * cb4_scale;
                if (v1 > best_v) { best_v = v1; best_i = row0 + 1; }
            }
        }
    }

    if (sub == 0) { sm_bv[g_id] = best_v; sm_bi[g_id] = best_i; }
    __syncthreads();
    if (tid < 32) {
        float v = sm_bv[tid];
        int idx = sm_bi[tid];
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, m);
            int oi = __shfl_xor_sync(0xffffffffu, idx, m);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (tid == 0) { out_val[blockIdx.x] = v; out_idx[blockIdx.x] = idx; }
    }
}

__global__ void __launch_bounds__(128) vq4_lm_head_argmax_stage2_kernel(
    const float* __restrict__ in_val, const int* __restrict__ in_idx, int n_ctas, int* __restrict__ out_tok) {
    int tid = threadIdx.x;
    __shared__ float sv[128];
    __shared__ int si[128];
    sv[tid] = (tid < n_ctas) ? in_val[tid] : -1e30f;
    si[tid] = (tid < n_ctas) ? in_idx[tid] : 0;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            float ov = sv[tid + s]; int oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0) *out_tok = si[0];
}

// 2a. Fast compile-time-K multi-row MoE VQ2 decode kernel (__shared__ x_i8 + ExpAlt)
template <bool U8S, int K, int LPR, int RPL>
__global__ void __launch_bounds__(256) moe_vq2_dec2_kernel(
    ExpAlt alt, int M, bool per_slot_x,
    const int* __restrict__ topk_ids,
    const half* __restrict__ scales_all, const uint32_t* __restrict__ idx_all,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    half* __restrict__ out_all, const uint8_t* __restrict__ s0_u8_all) {
    constexpr int NU = K / 16, NG = K / 128, NB = K / 256, G = 32 / LPR, RPW = G * RPL;
    __shared__ int sm_cb[256];
    __shared__ int4 sm_x[NU];
    __shared__ float sm_xsc[NB];

    int tid = threadIdx.x;
    int slot = blockIdx.y;
    const int4* x4 = per_slot_x ? (x_i8_4 + (size_t)slot * NU) : x_i8_4;
    const float* xsc_p = per_slot_x ? (x_scales + (size_t)slot * NB) : x_scales;
    sm_cb[tid] = cb4_i1[tid];
    if (tid < NU) sm_x[tid] = x4[tid];
    if (tid < NB) sm_xsc[tid] = xsc_p[tid];
    __syncthreads();

    int expert = topk_ids[slot];
    if (alt.remap) {
        int c_ = __ldg(alt.remap + expert);
        if (c_ < 0) {
            if (c_ <= -VQ6_DCOFF) { expert = -VQ6_DCOFF - c_; scales_all = alt.ds0; idx_all = (const uint32_t*)alt.di0; s0_u8_all = alt.ds0u8; }
            else { expert = -1 - c_; scales_all = alt.s0; idx_all = (const uint32_t*)alt.i0; s0_u8_all = alt.s0u8; }
        } else expert = c_;
    }

    int warp = tid >> 5, lane = tid & 31, grp = lane / LPR, sub = lane % LPR;
    int row0 = (blockIdx.x * 8 + warp) * RPW + grp * RPL;
    if (row0 >= M) return;

    size_t g_row0 = (size_t)expert * M + row0;
    const half* rs0 = U8S ? nullptr : (scales_all + g_row0 * NG);
    const uint8_t* rsu0 = U8S ? (s0_u8_all + g_row0 * NG) : nullptr;
    float out_scale = U8S ? (cb4_scale * __half2float(__ldg(scales_all + (g_row0 >> 4))) * (1.0f / 255.0f)) : cb4_scale;
    const uint32_t* ri0 = idx_all + g_row0 * NU;

    float acc[RPL];
    #pragma unroll
    for (int r = 0; r < RPL; ++r) acc[r] = 0.0f;

    #pragma unroll
    for (int idx = sub; idx < NU; idx += LPR) {
        int4 xv = sm_x[idx];
        float xsc = sm_xsc[idx >> 4];
        int g = idx >> 3;
        #pragma unroll
        for (int r = 0; r < RPL; ++r) {
            uint32_t q = __ldg(ri0 + (size_t)r * NU + idx);
            float s = (U8S ? (float)__ldg(rsu0 + (size_t)r * NG + g) : __half2float(__ldg(rs0 + (size_t)r * NG + g))) * xsc;
            int d = dp4a(sm_cb[q & 255], xv.x, dp4a(sm_cb[(q >> 8) & 255], xv.y,
                    dp4a(sm_cb[(q >> 16) & 255], xv.z, dp4a(sm_cb[q >> 24], xv.w, 0))));
            acc[r] = fmaf(s, (float)d, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < RPL; ++r) {
        #pragma unroll
        for (int m = LPR >> 1; m > 0; m >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], m);
    }
    if (sub == 0) {
        half* dst = out_all + (size_t)slot * M;
        #pragma unroll
        for (int r = 0; r < RPL; ++r) if (row0 + r < M) dst[row0 + r] = __float2half(acc[r] * out_scale);
    }
}

// 2b. Fast compile-time-K multi-row MoE VQ4 decode kernel (__shared__ x_i8 + ExpAlt)
template <bool U8S, int K, int LPR, int RPL>
__global__ void __launch_bounds__(256) moe_vq4_dec2_kernel(
    ExpAlt alt, int M, bool per_slot_x,
    const int* __restrict__ topk_ids,
    const half* __restrict__ s0_all, const half* __restrict__ s1_all,
    const uint32_t* __restrict__ i0_all, const uint32_t* __restrict__ i1_all,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    half* __restrict__ out_all,
    const uint8_t* __restrict__ s0_u8_all, const uint8_t* __restrict__ s1_u8_all) {
    constexpr int NU = K / 16, NG = K / 128, NB = K / 256, G = 32 / LPR, RPW = G * RPL;
    __shared__ int sm_cb[256];
    __shared__ int4 sm_x[NU];
    __shared__ float sm_xsc[NB];

    int tid = threadIdx.x;
    int slot = blockIdx.y;
    const int4* x4 = per_slot_x ? (x_i8_4 + (size_t)slot * NU) : x_i8_4;
    const float* xsc_p = per_slot_x ? (x_scales + (size_t)slot * NB) : x_scales;
    sm_cb[tid] = cb4_i1[tid];
    if (tid < NU) sm_x[tid] = x4[tid];
    if (tid < NB) sm_xsc[tid] = xsc_p[tid];
    __syncthreads();

    int expert = topk_ids[slot];
    if (alt.remap) {
        int c_ = __ldg(alt.remap + expert);
        if (c_ < 0) {
            if (c_ <= -VQ6_DCOFF) { expert = -VQ6_DCOFF - c_; s0_all = alt.ds0; s1_all = alt.ds1; i0_all = (const uint32_t*)alt.di0; i1_all = (const uint32_t*)alt.di1; s0_u8_all = alt.ds0u8; s1_u8_all = alt.ds1u8; }
            else { expert = -1 - c_; s0_all = alt.s0; s1_all = alt.s1; i0_all = (const uint32_t*)alt.i0; i1_all = (const uint32_t*)alt.i1; s0_u8_all = alt.s0u8; s1_u8_all = alt.s1u8; }
        } else expert = c_;
    }

    int warp = tid >> 5, lane = tid & 31, grp = lane / LPR, sub = lane % LPR;
    int row0 = (blockIdx.x * 8 + warp) * RPW + grp * RPL;
    if (row0 >= M) return;

    size_t g_row0 = (size_t)expert * M + row0;
    const half* rs0 = U8S ? nullptr : (s0_all + g_row0 * NG);
    const half* rs1 = U8S ? nullptr : (s1_all + g_row0 * NG);
    const uint8_t* rsu0 = U8S ? (s0_u8_all + g_row0 * NG) : nullptr;
    const uint8_t* rsu1 = U8S ? (s1_u8_all + g_row0 * NG) : nullptr;
    float bm0 = U8S ? (__half2float(__ldg(s0_all + (g_row0 >> 4))) * (1.0f / 255.0f)) : 1.0f;
    float bm1 = U8S ? (__half2float(__ldg(s1_all + (g_row0 >> 4))) * (1.0f / 255.0f)) : 1.0f;
    const uint32_t* ri0 = i0_all + g_row0 * NU;
    const uint32_t* ri1 = i1_all + g_row0 * NU;

    float acc[RPL];
    #pragma unroll
    for (int r = 0; r < RPL; ++r) acc[r] = 0.0f;

    #pragma unroll
    for (int idx = sub; idx < NU; idx += LPR) {
        int4 xv = sm_x[idx];
        float xsc = sm_xsc[idx >> 4];
        int g = idx >> 3;
        #pragma unroll
        for (int r = 0; r < RPL; ++r) {
            uint32_t q0 = __ldg(ri0 + (size_t)r * NU + idx);
            uint32_t q1 = __ldg(ri1 + (size_t)r * NU + idx);
            float sa0 = (U8S ? ((float)__ldg(rsu0 + (size_t)r * NG + g) * bm0) : __half2float(__ldg(rs0 + (size_t)r * NG + g))) * xsc;
            float sa1 = (U8S ? ((float)__ldg(rsu1 + (size_t)r * NG + g) * bm1) : __half2float(__ldg(rs1 + (size_t)r * NG + g))) * xsc;
            int d0 = dp4a(sm_cb[q0 & 255], xv.x, dp4a(sm_cb[(q0 >> 8) & 255], xv.y,
                     dp4a(sm_cb[(q0 >> 16) & 255], xv.z, dp4a(sm_cb[q0 >> 24], xv.w, 0))));
            int d1 = dp4a(sm_cb[q1 & 255], xv.x, dp4a(sm_cb[(q1 >> 8) & 255], xv.y,
                     dp4a(sm_cb[(q1 >> 16) & 255], xv.z, dp4a(sm_cb[q1 >> 24], xv.w, 0))));
            acc[r] = fmaf(sa0, (float)d0, fmaf(sa1, (float)d1, acc[r]));
        }
    }
    #pragma unroll
    for (int r = 0; r < RPL; ++r) {
        #pragma unroll
        for (int m = LPR >> 1; m > 0; m >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], m);
    }
    if (sub == 0) {
        half* dst = out_all + (size_t)slot * M;
        #pragma unroll
        for (int r = 0; r < RPL; ++r) if (row0 + r < M) dst[row0 + r] = __float2half(acc[r] * cb4_scale);
    }
}

// 2c. Fast compile-time-K multi-row MoE VQ15 decode kernel (__shared__ x_i8 + ExpAlt; 100% lane utilization on K=512!)
template <bool U8S, int K, int LPR, int RPL>
__global__ void __launch_bounds__(256) moe_vq15_dec2_kernel(
    ExpAlt alt, int M, bool per_slot_x,
    const int* __restrict__ topk_ids,
    const half* __restrict__ scales_all,
    const uint32_t* __restrict__ base_all,
    const uint16_t* __restrict__ sym_all,
    const int2* __restrict__ cb8_i2, float cb8_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    half* __restrict__ out_all, const uint8_t* __restrict__ s0_u8_all) {
    constexpr int NU = K / 32, NX = K / 16, NG = K / 128, NB = K / 256, G = 32 / LPR, RPW = G * RPL;
    __shared__ int2 sm_cb[256];
    __shared__ int4 sm_x[NX];
    __shared__ float sm_xsc[NB];

    int tid = threadIdx.x;
    int slot = blockIdx.y;
    const int4* x4 = per_slot_x ? (x_i8_4 + (size_t)slot * NX) : x_i8_4;
    const float* xsc_p = per_slot_x ? (x_scales + (size_t)slot * NB) : x_scales;
    sm_cb[tid] = cb8_i2[tid];
    if (tid < NX) sm_x[tid] = x4[tid];
    if (tid < NB) sm_xsc[tid] = xsc_p[tid];
    __syncthreads();

    int expert = topk_ids[slot];
    if (alt.remap) {
        int c_ = __ldg(alt.remap + expert);
        if (c_ < 0) {
            if (c_ <= -VQ6_DCOFF) { expert = -VQ6_DCOFF - c_; scales_all = alt.ds0; base_all = (const uint32_t*)alt.di0; sym_all = (const uint16_t*)alt.di1; s0_u8_all = alt.ds0u8; }
            else { expert = -1 - c_; scales_all = alt.s0; base_all = (const uint32_t*)alt.i0; sym_all = (const uint16_t*)alt.i1; s0_u8_all = alt.s0u8; }
        } else expert = c_;
    }

    int warp = tid >> 5, lane = tid & 31, grp = lane / LPR, sub = lane % LPR;
    int row0 = (blockIdx.x * 8 + warp) * RPW + grp * RPL;
    if (row0 >= M) return;

    size_t g_row0 = (size_t)expert * M + row0;
    const half* rs0 = U8S ? nullptr : (scales_all + g_row0 * NG);
    const uint8_t* rsu0 = U8S ? (s0_u8_all + g_row0 * NG) : nullptr;
    float out_scale = U8S ? (cb8_scale * __half2float(__ldg(scales_all + (g_row0 >> 4))) * (1.0f / 255.0f)) : cb8_scale;
    const uint32_t* rb0 = base_all + g_row0 * NU;
    const uint16_t* ry0 = sym_all + g_row0 * NU;

    float acc[RPL];
    #pragma unroll
    for (int r = 0; r < RPL; ++r) acc[r] = 0.0f;

    #pragma unroll
    for (int idx = sub; idx < NU; idx += LPR) {
        int4 xa = sm_x[idx * 2 + 0], xb = sm_x[idx * 2 + 1];
        int xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float xsc = sm_xsc[idx >> 3];
        int g = idx >> 2;
        #pragma unroll
        for (int r = 0; r < RPL; ++r) {
            uint32_t b4 = __ldg(rb0 + (size_t)r * NU + idx);
            uint16_t y4 = __ldg(ry0 + (size_t)r * NU + idx);
            float s = (U8S ? (float)__ldg(rsu0 + (size_t)r * NG + g) : __half2float(__ldg(rs0 + (size_t)r * NG + g))) * xsc;
            int iv = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t fl, fh;
                int2 c = sm_cb[(b4 >> (k * 8)) & 255u];
                h8_flips((y4 >> (k * 4)) & 15u, fl, fh);
                iv = dp4a((int)((uint32_t)c.x ^ fl), xs[2 * k], iv);
                iv = dp4a((int)((uint32_t)c.y ^ fh), xs[2 * k + 1], iv);
            }
            acc[r] = fmaf(s, (float)iv, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < RPL; ++r) {
        #pragma unroll
        for (int m = LPR >> 1; m > 0; m >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], m);
    }
    if (sub == 0) {
        half* dst = out_all + (size_t)slot * M;
        #pragma unroll
        for (int r = 0; r < RPL; ++r) if (row0 + r < M) dst[row0 + r] = __float2half(acc[r] * out_scale);
    }
}

// 3. Fused moe_combine + hc_inject_add (eliminates 40 kernels + d_y round-trip per token)
// grid=(Q4_H/256=8), block=256
__global__ void __launch_bounds__(256) moe_combine_hc_inject_add_kernel(
    const half* __restrict__ exp_out, const float* __restrict__ topk_w,
    const half* __restrict__ sh_out, const float* __restrict__ sh_gl,
    const float* __restrict__ inj, half* __restrict__ hc) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= Q4_H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < Q4_TOPK; ++k) acc = fmaf(topk_w[k], __half2float(exp_out[(size_t)k * Q4_H + i]), acc);
    float sg = 1.0f / (1.0f + __expf(-(*sh_gl)));
    float y = fmaf(sg, __half2float(sh_out[i]), acc);
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        hc[s * Q4_H + i] = __float2half(fmaf(inj[s], y, __half2float(hc[s * Q4_H + i])));
    }
}

// 4. Fused hc_mix + rht256_i8 (writes both d_x [for fp16 router/in_a] AND d_x_i8/d_x_sc!)
// grid=(Q4_H/256=8), block=32
__global__ void __launch_bounds__(32) hc_mix_rht256_i8_kernel(
    const half* __restrict__ hn, const half* __restrict__ up,
    const float* __restrict__ signs,
    half* __restrict__ out_x, int2* __restrict__ out_i8, float* __restrict__ out_sc) {
    int blk = blockIdx.x, lane = threadIdx.x;
    int base = blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = base + j;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < Q4_HC; ++s) {
            float u = __half2float(up[s * Q4_H + i]);
            acc = fmaf(1.0f / (1.0f + __expf(-u)), __half2float(hn[s * Q4_H + i]), acc);
        }
        half h = __float2half(acc);
        out_x[i] = h;
        v[j] = __half2float(h) * signs[lane * 8 + j];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8, out_sc);
}
