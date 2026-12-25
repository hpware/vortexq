#pragma once
// Batched Prefill Kernels (B <= 32 tokens/chunk) for VortexQ Qwen4-35B-A3B
// Reads every VQ4 backbone/attention/HC/shared-expert weight ONCE per B tokens,
// keeps DeltaNet state in registers across the entire chunk (64x less HBM traffic),
// and groups active MoE experts across the batch so shared experts are read ONCE!

static constexpr int PF_MAX_B = 32;
// Row loop over a batch: fully unrolled (register-resident accumulators) when MAXB is a small
// compile-time bound (multi-slot decode, B<=4); plain runtime loop for prefill chunks (MAXB=32).
#define VQ6_BLOOP(b, B, MAXB) _Pragma("unroll") for (int b = 0; b < ((MAXB) <= 16 ? (MAXB) : (B)); ++b) if (b < (B))   // sfx: MAXB 16 = static loop (registers, no local-memory spill)

// Batched RHT-256 + int8 quantization: grid=(K/256, B), block=32
__global__ void rht256_i8_batch_kernel(
    const half* __restrict__ x_all, int K, const float* __restrict__ signs,
    int2* __restrict__ out_i8, float* __restrict__ out_sc) {
    int blk = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int nblk = K >> 8;
    const half* x = x_all + (size_t)b * K + blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __half2float(x[j]) * signs[lane * 8 + j];
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8 + (size_t)b * nblk * 32, out_sc + (size_t)b * nblk);
}

// Batched Group RMSNorm ((1 + w)): grid=(Q4_HC, B), block=256
__global__ void qwen4_group_rmsnorm_batch_kernel(
    const half* __restrict__ x_all, const float* __restrict__ w, int D, float eps, half* __restrict__ out_all) {
    int g = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const half* xg = x_all + ((size_t)b * Q4_HC + g) * D;
    const float* wg = w + g * D;
    half* yg = out_all + ((size_t)b * Q4_HC + g) * D;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) { float v = __half2float(xg[i]); ss = fmaf(v, v, ss); }
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / (float)D + eps);
    for (int i = tid; i < D; i += 256) yg[i] = __float2half(__half2float(xg[i]) * inv * (1.0f + wg[i]));
}

// Batched HC silu(x/4) + RHT256: grid=(1, B), block=32
__global__ void hc_silu_div4_rht256_i8_batch_kernel(
    const half* __restrict__ in_down, const float* __restrict__ signs,
    int2* __restrict__ out_i8, float* __restrict__ out_sc) {
    int b = blockIdx.y, lane = threadIdx.x;
    const half* src = in_down + (size_t)b * Q4_HC_LR + lane * 8;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __half2float(src[j]) * 0.25f;
        v[j] = (x / (1.0f + __expf(-x))) * signs[lane * 8 + j];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, 0, out_i8 + (size_t)b * 32, out_sc + b);
}

// Batched HC mix: grid=(Q4_H/256, B), block=256
__global__ void hc_mix_batch_kernel(const half* __restrict__ hn_all, const half* __restrict__ up_all, half* __restrict__ out_x) {
    int i = blockIdx.x * 256 + threadIdx.x, b = blockIdx.y;
    if (i >= Q4_H) return;
    const half* hn = hn_all + (size_t)b * Q4_HCH;
    const half* up = up_all + (size_t)b * Q4_HCH;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        float u = __half2float(up[s * Q4_H + i]);
        acc = fmaf(1.0f / (1.0f + __expf(-u)), __half2float(hn[s * Q4_H + i]), acc);
    }
    out_x[(size_t)b * Q4_H + i] = __float2half(acc * 0.25f);
}

// Batched HC inject weights: grid=(Q4_HC, B), block=256
__global__ void hc_inject_weights_batch_kernel(
    const half* __restrict__ hn_all, const half* __restrict__ inj_w, float* __restrict__ out_inj) {
    int s = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const half* hn = hn_all + (size_t)b * Q4_HCH;
    const half* wr = inj_w + s * Q4_HCH;
    __shared__ float red[8];
    float acc = 0.0f;
    for (int i = tid; i < Q4_HCH; i += 256) acc = fmaf(__half2float(hn[i]), __half2float(wr[i]), acc);
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = (red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * 0.25f;
        out_inj[b * Q4_HC + s] = 2.0f / (1.0f + __expf(-sum));
    }
}

// Batched HC inject add: grid=(Q4_H/256, B), block=256
__global__ void hc_inject_add_batch_kernel(half* __restrict__ hc_all, const half* __restrict__ y_all, const float* __restrict__ inj_all) {
    int i = blockIdx.x * 256 + threadIdx.x, b = blockIdx.y;
    if (i >= Q4_H) return;
    half* hc = hc_all + (size_t)b * Q4_HCH;
    float yv = __half2float(y_all[(size_t)b * Q4_H + i]);
    const float* inj = inj_all + b * Q4_HC;
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        hc[s * Q4_H + i] = __float2half(fmaf(yv, inj[s], __half2float(hc[s * Q4_H + i])));
    }
}

// Batched FP16 GEMM: Y[B, M] = X[B, K] @ W[M, K]^T (loads W ONCE for all B tokens!)
// grid=((M+7)/8), block=256
template <int MAXB = PF_MAX_B>
__global__ void fp16_gemm_batch_kernel(
    int B, int M, int K, const half* __restrict__ W, const half* __restrict__ x_all, float* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    const half* wr = W + (size_t)row * K;
    float acc[MAXB];
    #pragma unroll
    for (int b = 0; b < MAXB; ++b) acc[b] = 0.0f;
    for (int i = lane; i < K; i += 32) {
        float wv = __half2float(__ldg(wr + i));
        VQ6_BLOOP(b, B, MAXB) acc[b] = fmaf(wv, __half2float(__ldg(x_all + (size_t)b * K + i)), acc[b]);
    }
    VQ6_BLOOP(b, B, MAXB) {
        float a = acc[b];
        for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
        if (lane == 0) out_all[(size_t)b * M + row] = a;
    }
}

// Batched VQ4 dp4a GEMM: reads VQ4 weights ONCE for all B <= 16 tokens!
// grid=((M+7)/8), block=256 (1 row/warp, B tokens in registers)
template <typename OutT = half, int MAXB = PF_MAX_B>
__global__ void __launch_bounds__(256) vq4_dp4a_batch_kernel(
    int B, int M, int K,
    const half* __restrict__ s0_all, const half* __restrict__ s1_all,
    const uint32_t* __restrict__ i0_u32, const uint32_t* __restrict__ i1_u32,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_all, const float* __restrict__ x_sc_all,
    OutT* __restrict__ out_all) {
    __shared__ int sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    __syncthreads();
    int warp = tid >> 5, lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    int n_u32 = K >> 4, n_groups = K >> 7, n_blks = K >> 8;
    const half* rs0 = s0_all + (size_t)row * n_groups;
    const half* rs1 = s1_all + (size_t)row * n_groups;
    const uint32_t* ri0 = i0_u32 + (size_t)row * n_u32;
    const uint32_t* ri1 = i1_u32 + (size_t)row * n_u32;

    float acc[MAXB];
    #pragma unroll
    for (int b = 0; b < MAXB; ++b) acc[b] = 0.0f;

    for (int idx = lane; idx < n_u32; idx += 32) {
        int g = idx >> 3, blk = idx >> 4;
        uint32_t q0 = __ldg(ri0 + idx), q1 = __ldg(ri1 + idx);
        float s0 = __half2float(__ldg(rs0 + g));
        float s1 = __half2float(__ldg(rs1 + g));
        int c00 = sm_cb[q0 & 255], c01 = sm_cb[(q0 >> 8) & 255], c02 = sm_cb[(q0 >> 16) & 255], c03 = sm_cb[q0 >> 24];
        int c10 = sm_cb[q1 & 255], c11 = sm_cb[(q1 >> 8) & 255], c12 = sm_cb[(q1 >> 16) & 255], c13 = sm_cb[q1 >> 24];
        VQ6_BLOOP(b, B, MAXB) {
            int4 xv = __ldg(x_i8_all + (size_t)b * n_u32 + idx);
            float xsc = __ldg(x_sc_all + (size_t)b * n_blks + blk);
            int d0 = dp4a(c00, xv.x, dp4a(c01, xv.y, dp4a(c02, xv.z, dp4a(c03, xv.w, 0))));
            int d1 = dp4a(c10, xv.x, dp4a(c11, xv.y, dp4a(c12, xv.z, dp4a(c13, xv.w, 0))));
            acc[b] = fmaf(s0 * xsc, (float)d0, fmaf(s1 * xsc, (float)d1, acc[b]));
        }
    }
    VQ6_BLOOP(b, B, MAXB) {
        float a = acc[b];
        for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
        if (lane == 0) out_all[(size_t)b * M + row] = (OutT)(a * cb4_scale);
    }
}

// Batched top-8 router: grid=(B), block=256
__global__ void moe_topk8_router_batch_kernel(
    const float* __restrict__ logits_all, int* __restrict__ topk_ids_all, float* __restrict__ topk_w_all) {
    int b = blockIdx.x, tid = threadIdx.x;
    __shared__ float s_val[256];
    s_val[tid] = logits_all[(size_t)b * 256 + tid];
    __syncthreads();
    if (tid == 0) {
        float mx = s_val[0];
        for (int i = 1; i < 256; ++i) mx = fmaxf(mx, s_val[i]);
        float sum_all = 0.0f;
        for (int i = 0; i < 256; ++i) { s_val[i] = expf(s_val[i] - mx); sum_all += s_val[i]; }
        float sum_top = 0.0f;
        int* ids = topk_ids_all + b * Q4_TOPK;
        float* ws = topk_w_all + b * Q4_TOPK;
        for (int k = 0; k < Q4_TOPK; ++k) {
            int bi = 0; float bv = -1.0f;
            for (int i = 0; i < 256; ++i) if (s_val[i] > bv) { bv = s_val[i]; bi = i; }
            ids[k] = bi; ws[k] = bv / sum_all; sum_top += ws[k]; s_val[bi] = -2.0f;
        }
        for (int k = 0; k < Q4_TOPK; ++k) ws[k] /= fmaxf(sum_top, 1e-8f);
    }
}

// Group active (b, slot) pairs by expert_id on GPU (1 CTA of 1 thread, <5 us for B<=16!)
__global__ void moe_group_experts_kernel(
    int B, const int* __restrict__ topk_ids_all,
    int* __restrict__ u_exp, int* __restrict__ u_off, int* __restrict__ u_cnt,
    int* __restrict__ g_bs, int* __restrict__ d_n_unique) {
    int total = B * Q4_TOPK;
    int counts[256];
    for (int e = 0; e < 256; ++e) counts[e] = 0;
    for (int i = 0; i < total; ++i) counts[topk_ids_all[i]]++;
    int nu = 0, off = 0;
    int e_to_pos[256];
    for (int e = 0; e < 256; ++e) {
        if (counts[e] > 0) {
            u_exp[nu] = e;
            u_off[nu] = off;
            u_cnt[nu] = counts[e];
            e_to_pos[e] = off;
            off += counts[e];
            nu++;
        }
    }
    for (int i = 0; i < total; ++i) {
        int e = topk_ids_all[i];
        g_bs[e_to_pos[e]++] = i;  // i = b * Q4_TOPK + slot
    }
    *d_n_unique = nu;
}

// Grouped MoE VQ15 dp4a GEMM: reads each unique active expert ONCE for all tokens routed to it!
// grid=((M+7)/8, B*Q4_TOPK), block=256
template <bool U8S = false, int MAXB = PF_MAX_B>
__global__ void __launch_bounds__(256) moe_vq15_dp4a_grouped_kernel(
    ExpAlt alt,
    int M, int K, bool per_bs_x,
    const int* __restrict__ d_n_unique,
    const int* __restrict__ u_exp, const int* __restrict__ u_off, const int* __restrict__ u_cnt,
    const int* __restrict__ g_bs,
    const half* __restrict__ scales_all, const uint32_t* __restrict__ base_all, const uint16_t* __restrict__ sym_all,
    const int2* __restrict__ cb8_i2, float cb8_scale,
    const int4* __restrict__ x_i8_all, const float* __restrict__ x_sc_all,
    half* __restrict__ out_all, const uint8_t* __restrict__ s0_u8_all = nullptr) {
    int uid = blockIdx.y;
    if (uid >= *d_n_unique) return;
    __shared__ int2 sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb8_i2[tid];
    __syncthreads();

    int warp = tid >> 5, lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    int expert = u_exp[uid];
    if (alt.remap) { int c_ = __ldg(alt.remap + expert); if (c_ < 0) { if (c_ <= -VQ6_DCOFF) { expert = -VQ6_DCOFF - c_; scales_all = alt.ds0; base_all = (const uint32_t*)alt.di0; sym_all = (const uint16_t*)alt.di1; s0_u8_all = alt.ds0u8; } else { expert = -1 - c_; scales_all = alt.s0; base_all = (const uint32_t*)alt.i0; sym_all = (const uint16_t*)alt.i1; s0_u8_all = alt.s0u8; } } else expert = c_; }

    int off = u_off[uid];
    int cnt = min(MAXB, u_cnt[uid]);
    int n_u32 = K >> 5, n_groups = K >> 7, n_x4 = K >> 4, n_blks = K >> 8;

    size_t g_row = (size_t)expert * M + row;
    const half* rs = U8S ? nullptr : (scales_all + g_row * n_groups);
    const uint8_t* rsu = U8S ? (s0_u8_all + g_row * n_groups) : nullptr;
    float out_scale = U8S ? (cb8_scale * __half2float(__ldg(scales_all + (g_row >> 4))) * (1.0f / 255.0f)) : cb8_scale;
    const uint32_t* rb = base_all + g_row * n_u32;
    const uint16_t* ry = sym_all + g_row * n_u32;

    int bs_list[MAXB];
    float acc[MAXB];
    VQ6_BLOOP(j, cnt, MAXB) { bs_list[j] = g_bs[off + j]; acc[j] = 0.0f; }

    for (int idx = lane; idx < n_u32; idx += 32) {
        uint32_t b4 = __ldg(rb + idx);
        uint16_t y4 = __ldg(ry + idx);
        float s = U8S ? (float)__ldg(rsu + (idx >> 2)) : __half2float(__ldg(rs + (idx >> 2)));
        int w_packed[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t fl, fh;
            int2 c = sm_cb[(b4 >> (k * 8)) & 255u];
            h8_flips((y4 >> (k * 4)) & 15u, fl, fh);
            w_packed[2 * k + 0] = (int)((uint32_t)c.x ^ fl);
            w_packed[2 * k + 1] = (int)((uint32_t)c.y ^ fh);
        }
        VQ6_BLOOP(j, cnt, MAXB) {
            int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
            const int4* x4 = x_i8_all + (size_t)x_idx * n_x4;
            int4 xa = __ldg(x4 + idx * 2 + 0), xb = __ldg(x4 + idx * 2 + 1);
            float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 3));
            int d = dp4a(w_packed[0], xa.x, dp4a(w_packed[1], xa.y, dp4a(w_packed[2], xa.z, dp4a(w_packed[3], xa.w, 0))));
            d = dp4a(w_packed[4], xb.x, dp4a(w_packed[5], xb.y, dp4a(w_packed[6], xb.z, dp4a(w_packed[7], xb.w, d))));
            acc[j] = fmaf(s * xsc, (float)d, acc[j]);
        }
    }
    VQ6_BLOOP(j, cnt, MAXB) {
        float a = acc[j];
        for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
        if (lane == 0) out_all[(size_t)bs_list[j] * M + row] = __float2half(a * out_scale);
    }
}

// Grouped MoE VQ2 dp4a GEMM (edge layers 0 and 39)
template <bool U8S = false, int MAXB = PF_MAX_B>
__global__ void __launch_bounds__(256) moe_vq2_dp4a_grouped_kernel(
    ExpAlt alt,
    int M, int K, bool per_bs_x,
    const int* __restrict__ d_n_unique,
    const int* __restrict__ u_exp, const int* __restrict__ u_off, const int* __restrict__ u_cnt,
    const int* __restrict__ g_bs,
    const half* __restrict__ scales_all, const uint32_t* __restrict__ idx_all,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_all, const float* __restrict__ x_sc_all,
    half* __restrict__ out_all, const uint8_t* __restrict__ s0_u8_all = nullptr) {
    int uid = blockIdx.y;
    if (uid >= *d_n_unique) return;
    __shared__ int sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    __syncthreads();

    int warp = tid >> 5, lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    int expert = u_exp[uid], off = u_off[uid], cnt = min(MAXB, u_cnt[uid]);
    if (alt.remap) { int c_ = __ldg(alt.remap + expert); if (c_ < 0) { if (c_ <= -VQ6_DCOFF) { expert = -VQ6_DCOFF - c_; scales_all = alt.ds0; idx_all = (const uint32_t*)alt.di0; s0_u8_all = alt.ds0u8; } else { expert = -1 - c_; scales_all = alt.s0; idx_all = (const uint32_t*)alt.i0; s0_u8_all = alt.s0u8; } } else expert = c_; }

    int n_u32 = K >> 4, n_groups = K >> 7, n_blks = K >> 8;
    size_t g_row = (size_t)expert * M + row;
    const half* rs = U8S ? nullptr : (scales_all + g_row * n_groups);
    const uint8_t* rsu = U8S ? (s0_u8_all + g_row * n_groups) : nullptr;
    float out_scale = U8S ? (cb4_scale * __half2float(__ldg(scales_all + (g_row >> 4))) * (1.0f / 255.0f)) : cb4_scale;
    const uint32_t* ri = idx_all + g_row * n_u32;

    int bs_list[MAXB];
    float acc[MAXB];
    VQ6_BLOOP(j, cnt, MAXB) { bs_list[j] = g_bs[off + j]; acc[j] = 0.0f; }

    for (int idx = lane; idx < n_u32; idx += 32) {
        uint32_t q = __ldg(ri + idx);
        float s = U8S ? (float)__ldg(rsu + (idx >> 3)) : __half2float(__ldg(rs + (idx >> 3)));
        int c0 = sm_cb[q & 255], c1 = sm_cb[(q >> 8) & 255], c2 = sm_cb[(q >> 16) & 255], c3 = sm_cb[q >> 24];
        VQ6_BLOOP(j, cnt, MAXB) {
            int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
            int4 xv = __ldg(x_i8_all + (size_t)x_idx * n_u32 + idx);
            float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 4));
            int d = dp4a(c0, xv.x, dp4a(c1, xv.y, dp4a(c2, xv.z, dp4a(c3, xv.w, 0))));
            acc[j] = fmaf(s * xsc, (float)d, acc[j]);
        }
    }
    VQ6_BLOOP(j, cnt, MAXB) {
        float a = acc[j];
        for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
        if (lane == 0) out_all[(size_t)bs_list[j] * M + row] = __float2half(a * out_scale);
    }
}

// Batched Conv1D(k=4) + SiLU for Linear Attention across B tokens (1 launch instead of B!)
// grid=(Q4_LA_QKV / 256), block=256
__global__ void la_conv1d_silu_batch_kernel(
    int B, const half* __restrict__ qkv_in_all, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, half* __restrict__ qkv_out_all,
    float* __restrict__ snap_conv = nullptr) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= Q4_LA_QKV) return;
    const float* w = conv_w + c * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float s0 = conv_state[0 * Q4_LA_QKV + c];
    float s1 = conv_state[1 * Q4_LA_QKV + c];
    float s2 = conv_state[2 * Q4_LA_QKV + c];
    for (int b = 0; b < B; ++b) {
        float x = __half2float(qkv_in_all[(size_t)b * Q4_LA_QKV + c]);
        float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1; s1 = s2; s2 = x;
        qkv_out_all[(size_t)b * Q4_LA_QKV + c] = __float2half(y / (1.0f + __expf(-y)));
        if (snap_conv && b + 1 < B) {
            float* sc = snap_conv + (size_t)b * 3 * Q4_LA_QKV;
            sc[0 * Q4_LA_QKV + c] = s0;
            sc[1 * Q4_LA_QKV + c] = s1;
            sc[2 * Q4_LA_QKV + c] = s2;
        }
    }
    conv_state[0 * Q4_LA_QKV + c] = s0;
    conv_state[1 * Q4_LA_QKV + c] = s1;
    conv_state[2 * Q4_LA_QKV + c] = s2;
}

// Batched Register-Resident Gated DeltaNet across B tokens:
// Loads S[128, 128] ONCE into registers, steps all B tokens in-register, stores S ONCE!
// Loops over dk are fully unrolled so s_reg stays in registers (partial unrolling put it in local memory).
// grid=(Q4_LA_VH=32), block=128
__global__ void __launch_bounds__(128) gated_delta_rule_batch_kernel(
    int B,
    const half* __restrict__ qkv_all, const half* __restrict__ z_all,
    const float* __restrict__ a_all, const float* __restrict__ b_all,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w, float eps,
    float* __restrict__ state, half* __restrict__ out_all,
    float* __restrict__ snap_state = nullptr) {
    int vh = blockIdx.x;
    int kh = vh >> 1;
    int dv = threadIdx.x;
    int warp = dv >> 5, lane = dv & 31;
    __shared__ float sq[128], sk[128], red[4];

    float* S = state + (size_t)vh * 128 * 128;
    float s_reg[128];
    #pragma unroll
    for (int dk = 0; dk < 128; ++dk) s_reg[dk] = S[dk * 128 + dv];

    float A_exp = __expf(A_log[vh]);
    float dt_b = dt_bias[vh];
    float nw = norm_w[dv];

    for (int b = 0; b < B; ++b) {
        const half* qkv = qkv_all + (size_t)b * Q4_LA_QKV;
        const half* z = z_all + (size_t)b * Q4_LA_V;
        float qv = __half2float(qkv[kh * 128 + dv]);
        float kv = __half2float(qkv[Q4_LA_K + kh * 128 + dv]);
        float vv = __half2float(qkv[2 * Q4_LA_K + vh * 128 + dv]);

        float q2 = qv * qv, k2 = kv * kv;
        for (int m = 16; m > 0; m >>= 1) {
            q2 += __shfl_xor_sync(0xffffffffu, q2, m);
            k2 += __shfl_xor_sync(0xffffffffu, k2, m);
        }
        if (lane == 0) red[warp] = q2;
        __syncthreads();
        float q_inv = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f) * 0.0883883476f;
        __syncthreads();
        if (lane == 0) red[warp] = k2;
        __syncthreads();
        float k_inv = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f);
        sq[dv] = qv * q_inv;
        sk[dv] = kv * k_inv;
        __syncthreads();

        float beta = 1.0f / (1.0f + __expf(-b_all[(size_t)b * Q4_LA_VH + vh]));
        float ax = a_all[(size_t)b * Q4_LA_VH + vh] + dt_b;
        float sp = (ax > 20.0f) ? ax : log1pf(__expf(ax));
        float decay = __expf(-A_exp * sp);

        float kv_mem = 0.0f;
        #pragma unroll
        for (int dk = 0; dk < 128; ++dk) {
            float sv = s_reg[dk] * decay;
            s_reg[dk] = sv;
            kv_mem = fmaf(sv, sk[dk], kv_mem);
        }
        float delta = (vv - kv_mem) * beta;
        float o_val = 0.0f;
        #pragma unroll
        for (int dk = 0; dk < 128; ++dk) {
            float sv = fmaf(sk[dk], delta, s_reg[dk]);
            s_reg[dk] = sv;
            o_val = fmaf(sv, sq[dk], o_val);
        }

        float o2 = o_val * o_val;
        for (int m = 16; m > 0; m >>= 1) o2 += __shfl_xor_sync(0xffffffffu, o2, m);
        if (lane == 0) red[warp] = o2;
        __syncthreads();
        float rms_inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps);
        float zv = __half2float(z[vh * 128 + dv]);
        float g = 1.0f / (1.0f + __expf(-zv));
        out_all[(size_t)b * Q4_LA_V + vh * 128 + dv] = __float2half(o_val * rms_inv * nw * g);
        if (snap_state && b + 1 < B) {
            float* ss = snap_state + (size_t)b * Q4_LA_VH * 128 * 128 + (size_t)vh * 128 * 128;
            #pragma unroll
            for (int dk = 0; dk < 128; ++dk) ss[dk * 128 + dv] = s_reg[dk];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dk = 0; dk < 128; ++dk) S[dk * 128 + dv] = s_reg[dk];
}

// MTP input fusion: out_hc[s * Q4_H + i] = e_proj[i] + h_proj[s * Q4_H + i] (s=0..3)
__global__ void mtp_fuse_add_kernel(
    const half* __restrict__ e_proj, const half* __restrict__ h_proj, half* __restrict__ out_hc) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= Q4_H) return;
    float ep = __half2float(e_proj[i]);
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        out_hc[s * Q4_H + i] = __float2half(ep + __half2float(h_proj[s * Q4_H + i]));
    }
}

// Single-stream (1 + w) RMSNorm for MTP embedding [Q4_H]
__global__ void mtp_rmsnorm_1p_kernel(
    const half* __restrict__ x, const float* __restrict__ w, int D, float eps, half* __restrict__ out) {
    int tid = threadIdx.x;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) { float v = __half2float(x[i]); ss = fmaf(v, v, ss); }
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / (float)D + eps);
    for (int i = tid; i < D; i += 256) out[i] = __float2half(__half2float(x[i]) * inv * (1.0f + w[i]));
}

// Grouped MoE VQ4 dp4a GEMM (RCO high-precision down_proj / sensitive layers)
template <bool U8S = false, int MAXB = PF_MAX_B>
__global__ void __launch_bounds__(256) moe_vq4_dp4a_grouped_kernel(
    ExpAlt alt,
    int M, int K, bool per_bs_x,
    const int* __restrict__ d_n_unique,
    const int* __restrict__ u_exp, const int* __restrict__ u_off, const int* __restrict__ u_cnt,
    const int* __restrict__ g_bs,
    const half* __restrict__ s0_all, const half* __restrict__ s1_all,
    const uint32_t* __restrict__ i0_all, const uint32_t* __restrict__ i1_all,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_all, const float* __restrict__ x_sc_all,
    half* __restrict__ out_all,
    const uint8_t* __restrict__ s0_u8_all = nullptr, const uint8_t* __restrict__ s1_u8_all = nullptr) {
    int uid = blockIdx.y;
    if (uid >= *d_n_unique) return;
    __shared__ int sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    __syncthreads();

    int warp = tid >> 5, lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    int expert = u_exp[uid], off = u_off[uid], cnt = min(MAXB, u_cnt[uid]);
    if (alt.remap) { int c_ = __ldg(alt.remap + expert); if (c_ < 0) { if (c_ <= -VQ6_DCOFF) { expert = -VQ6_DCOFF - c_; s0_all = alt.ds0; s1_all = alt.ds1; i0_all = (const uint32_t*)alt.di0; i1_all = (const uint32_t*)alt.di1; s0_u8_all = alt.ds0u8; s1_u8_all = alt.ds1u8; } else { expert = -1 - c_; s0_all = alt.s0; s1_all = alt.s1; i0_all = (const uint32_t*)alt.i0; i1_all = (const uint32_t*)alt.i1; s0_u8_all = alt.s0u8; s1_u8_all = alt.s1u8; } } else expert = c_; }

    int n_u32 = K >> 4, n_groups = K >> 7, n_blks = K >> 8;
    size_t g_row = (size_t)expert * M + row;
    size_t row_off_g = g_row * n_groups;
    size_t row_off_u = g_row * n_u32;
    const half* rs0 = U8S ? nullptr : (s0_all + row_off_g);
    const half* rs1 = U8S ? nullptr : (s1_all + row_off_g);
    const uint8_t* rsu0 = U8S ? (s0_u8_all + row_off_g) : nullptr;
    const uint8_t* rsu1 = U8S ? (s1_u8_all + row_off_g) : nullptr;
    float bm0 = U8S ? (__half2float(__ldg(s0_all + (g_row >> 4))) * (1.0f / 255.0f)) : 1.0f;
    float bm1 = U8S ? (__half2float(__ldg(s1_all + (g_row >> 4))) * (1.0f / 255.0f)) : 1.0f;
    const uint32_t* ri0 = i0_all + row_off_u;
    const uint32_t* ri1 = i1_all + row_off_u;

    int bs_list[MAXB];
    float acc[MAXB];
    VQ6_BLOOP(j, cnt, MAXB) { bs_list[j] = g_bs[off + j]; acc[j] = 0.0f; }

    for (int idx = lane; idx < n_u32; idx += 32) {
        int g = idx >> 3;
        uint32_t q0 = __ldg(ri0 + idx), q1 = __ldg(ri1 + idx);
        float s0 = U8S ? ((float)__ldg(rsu0 + g) * bm0) : __half2float(__ldg(rs0 + g));
        float s1 = U8S ? ((float)__ldg(rsu1 + g) * bm1) : __half2float(__ldg(rs1 + g));
        int c00 = sm_cb[q0 & 255], c01 = sm_cb[(q0 >> 8) & 255], c02 = sm_cb[(q0 >> 16) & 255], c03 = sm_cb[q0 >> 24];
        int c10 = sm_cb[q1 & 255], c11 = sm_cb[(q1 >> 8) & 255], c12 = sm_cb[(q1 >> 16) & 255], c13 = sm_cb[q1 >> 24];
        VQ6_BLOOP(j, cnt, MAXB) {
            int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
            int4 xv = __ldg(x_i8_all + (size_t)x_idx * n_u32 + idx);
            float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 4));
            int d0 = dp4a(c00, xv.x, dp4a(c01, xv.y, dp4a(c02, xv.z, dp4a(c03, xv.w, 0))));
            int d1 = dp4a(c10, xv.x, dp4a(c11, xv.y, dp4a(c12, xv.z, dp4a(c13, xv.w, 0))));
            acc[j] = fmaf(s0 * xsc, (float)d0, fmaf(s1 * xsc, (float)d1, acc[j]));
        }
    }
    VQ6_BLOOP(j, cnt, MAXB) {
        float a = acc[j];
        for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
        if (lane == 0) out_all[(size_t)bs_list[j] * M + row] = __float2half(a * cb4_scale);
    }
}

// Batched Shared SwiGLU + RHT256: grid=(2, B), block=32
__global__ void shared_swiglu_rht256_i8_batch_kernel(
    const half* __restrict__ sh_g, const half* __restrict__ sh_u, const float* __restrict__ signs,
    int2* __restrict__ out_i8, float* __restrict__ out_sc) {
    int blk = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int off = b * Q4_MOE_I + blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = __half2float(sh_g[off + j]);
        float u = __half2float(sh_u[off + j]);
        v[j] = (g / (1.0f + __expf(-g))) * u * signs[lane * 8 + j];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8 + (size_t)b * 64, out_sc + b * 2);
}

// Batched MoE Combine: grid=(Q4_H/256, B), block=256
__global__ void moe_combine_batch_kernel(
    const half* __restrict__ exp_out, const float* __restrict__ topk_w,
    const half* __restrict__ sh_out, const float* __restrict__ sh_gl, half* __restrict__ out_y) {
    int i = blockIdx.x * 256 + threadIdx.x, b = blockIdx.y;
    if (i >= Q4_H) return;
    float acc = 0.0f;
    for (int k = 0; k < Q4_TOPK; ++k)
        acc = fmaf(topk_w[b * Q4_TOPK + k], __half2float(exp_out[((size_t)b * Q4_TOPK + k) * Q4_H + i]), acc);
    float sg = 1.0f / (1.0f + __expf(-sh_gl[b]));
    out_y[(size_t)b * Q4_H + i] = __float2half(fmaf(sg, __half2float(sh_out[(size_t)b * Q4_H + i]), acc));
}
