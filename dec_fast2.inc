#pragma once
// Fast B=1 decode kernels for VortexQ Qwen4-35B-A3B (100% bit-exact with base kernels):
// 1. Pure-__ldg compile-time-K multi-row MoE VQ2/VQ4/VQ15 decode kernels (LPR=8 on K=512, LPR=16 on K=2048)
// 2. Fused hc_mix + rht256_i8 (eliminates 81 rht256_i8_kernel launches per token)
// 3. Fused moe_combine + hc_inject_add (eliminates 40 kernels + d_y round-trip per token)
// 4. Fused qwen4_group_rmsnorm + rht256_i8 (eliminates 81 rht256_i8_kernel launches per token)

// 1a. Pure-__ldg compile-time-K multi-row MoE VQ2 decode kernel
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
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    __syncthreads();

    int slot = blockIdx.y;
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
    const int4* x4 = per_slot_x ? (x_i8_4 + (size_t)slot * NU) : x_i8_4;
    const float* xsc_p = per_slot_x ? (x_scales + (size_t)slot * NB) : x_scales;

    float acc[RPL];
    #pragma unroll
    for (int r = 0; r < RPL; ++r) acc[r] = 0.0f;

    #pragma unroll 4
    for (int idx = sub; idx < NU; idx += LPR) {
        int4 xv = __ldg(x4 + idx);
        float xsc = __ldg(xsc_p + (idx >> 4));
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

// 1b. Pure-__ldg compile-time-K multi-row MoE VQ4 decode kernel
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
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    __syncthreads();

    int slot = blockIdx.y;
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
    const int4* x4 = per_slot_x ? (x_i8_4 + (size_t)slot * NU) : x_i8_4;
    const float* xsc_p = per_slot_x ? (x_scales + (size_t)slot * NB) : x_scales;

    float acc[RPL];
    #pragma unroll
    for (int r = 0; r < RPL; ++r) acc[r] = 0.0f;

    #pragma unroll 4
    for (int idx = sub; idx < NU; idx += LPR) {
        int4 xv = __ldg(x4 + idx);
        float xsc = __ldg(xsc_p + (idx >> 4));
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

// 1c. Pure-__ldg compile-time-K multi-row MoE VQ15 decode kernel (100% lane utilization on K=512!)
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
    int tid = threadIdx.x;
    sm_cb[tid] = cb8_i2[tid];
    __syncthreads();

    int slot = blockIdx.y;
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
    const int4* x4 = per_slot_x ? (x_i8_4 + (size_t)slot * NX) : x_i8_4;
    const float* xsc_p = per_slot_x ? (x_scales + (size_t)slot * NB) : x_scales;

    float acc[RPL];
    #pragma unroll
    for (int r = 0; r < RPL; ++r) acc[r] = 0.0f;

    #pragma unroll 4
    for (int idx = sub; idx < NU; idx += LPR) {
        int4 xa = __ldg(x4 + idx * 2 + 0), xb = __ldg(x4 + idx * 2 + 1);
        int xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float xsc = __ldg(xsc_p + (idx >> 3));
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

// 2. Fused hc_mix + rht256_i8 (exact 0.25f scale! writes d_x AND d_x_i8/d_x_sc)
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
        half h = __float2half(acc * 0.25f);
        out_x[i] = h;
        v[j] = __half2float(h) * signs[lane * 8 + j];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8, out_sc);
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
    float y = __half2float(__float2half(fmaf(sg, __half2float(sh_out[i]), acc)));
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        hc[s * Q4_H + i] = __float2half(__half2float(hc[s * Q4_H + i]) + inj[s] * y);
    }
}

// 4. Fused qwen4_group_rmsnorm (4 streams x 2048) + rht256_i8 (8 blocks/stream = 32 blocks total)
// grid=(Q4_HC=4), block=256 (8 warps per stream, each warp owns one 256-elem RHT block!)
__global__ void __launch_bounds__(256) qwen4_group_rmsnorm_rht256_i8_kernel(
    const half* __restrict__ x, const float* __restrict__ weight, float eps,
    const float* __restrict__ signs,
    half* __restrict__ out_hn, int2* __restrict__ out_i8, float* __restrict__ out_sc) {
    int g = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    const half* xg = x + g * Q4_H;
    const float* wg = weight + g * Q4_H;
    half* yg = out_hn + g * Q4_H;

    // Each warp owns 256 contiguous elements [warp*256 .. warp*256+255], lane owns 8 elems!
    int base = warp * 256 + lane * 8;
    float xv[8], ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float val = __half2float(xg[base + j]);
        xv[j] = val;
        ss = fmaf(val, val, ss);
    }
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    __shared__ float red[8];
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) * (1.0f / (float)Q4_H) + eps);

    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        half h = __float2half(xv[j] * inv * (1.0f + wg[base + j]));
        yg[base + j] = h;
        v[j] = __half2float(h) * signs[lane * 8 + j];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, g * 8 + warp, out_i8, out_sc);
}
