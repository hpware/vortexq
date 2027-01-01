#pragma once
// VortexQ DFlash2 Parallel Block-Diffusion Speculative Decoder (RadixArk/Qwen4-35B-A3B-Dflash2)
// 5 dense causal GQA + dynamic grouped-conv layers (~142 MiB VQ4 + 10 MiB FP16 sliding-window KV).
// Drafts 7 tokens in parallel in ONE forward pass (block_size=8, AL=4.6-5.8 tok/step, 100% lossless).

static constexpr int DF_LAYERS = 5;
static constexpr int DF_H = 2048;
static constexpr int DF_I = 6144;
static constexpr int DF_NH = 16;
static constexpr int DF_NKV = 2;
static constexpr int DF_HD = 128;
static constexpr int DF_WIN = 2048;
static constexpr int DF_B = 8;
static constexpr int DF_G = 128;       // DF_H / conv_group_size(16) = 128 groups
static constexpr int DF_CONV_C = 512;  // 2 sides * 2 taps * 128 groups
static constexpr int DF_MASK_ID = 248077;
static constexpr float DF_ROPE_THETA = 10000000.0f;
static constexpr int DF_TAP_LAYERS[DF_LAYERS] = {19, 23, 27, 31, 35};

// Capture 2048-dim hidden state from target layer into h_cat[b, tap_idx * 2048 + i]
// tap_mode: 0 = direct 2048-dim vec (e.g. hc_mix), 1 = mean of 4 HC streams, 2 = stream 0 of HC
__global__ void df_tap_capture_kernel(
    int B, int tap_idx, int tap_mode,
    const half* __restrict__ src_hc, const half* __restrict__ src_x,
    half* __restrict__ h_cat) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    if (i >= DF_H) return;
    float v = 0.0f;
    if (tap_mode == 0) {
        v = __half2float(src_x[(size_t)b * DF_H + i]);
    } else if (tap_mode == 1) {
        const half* hc = src_hc + (size_t)b * (4 * DF_H);
        v = 0.25f * (__half2float(hc[i]) + __half2float(hc[DF_H + i]) +
                     __half2float(hc[2 * DF_H + i]) + __half2float(hc[3 * DF_H + i]));
    } else {
        v = __half2float(src_hc[(size_t)b * (4 * DF_H) + i]);
    }
    h_cat[(size_t)b * (DF_LAYERS * DF_H) + (size_t)tap_idx * DF_H + i] = __float2half(v);
}

// Plain RMSNorm (w, NOT 1+w!) across B tokens: grid=(B), block=256 (FP32 input -> FP16 output, or FP16 -> FP16)
template <typename InT>
__global__ void df_rmsnorm_batch_kernel(
    const InT* __restrict__ x_all, const float* __restrict__ w, int D, float eps, half* __restrict__ out_all) {
    int b = blockIdx.x, tid = threadIdx.x;
    const InT* x = x_all + (size_t)b * D;
    half* y = out_all + (size_t)b * D;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = std::is_same_v<InT, float> ? (float)x[i] : __half2float((half)x[i]);
        ss = fmaf(v, v, ss);
    }
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / (float)D + eps);
    for (int i = tid; i < D; i += 256) {
        float v = std::is_same_v<InT, float> ? (float)x[i] : __half2float((half)x[i]);
        y[i] = __float2half(v * inv * w[i]);
    }
}

// Dynamic 2-tap grouped causal conv (side 0 = input prepare, side 1 = output finish + residual add)
// grid=(DF_H/256, DF_B), block=256
__global__ void df_conv_prepare_kernel(
    const half* __restrict__ x_in, const half* __restrict__ coef, const half* __restrict__ base,
    half* __restrict__ y_out) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (c >= DF_H) return;
    int g = c >> 4;  // group_size = 16
    const half* ct = coef + (size_t)t * DF_CONV_C;
    float w0 = __half2float(base[0 * DF_H + c]) + __half2float(ct[0 * DF_G + g]);
    float acc = w0 * __half2float(x_in[(size_t)t * DF_H + c]);
    if (t >= 1) {
        float w1 = __half2float(base[1 * DF_H + c]) + __half2float(ct[1 * DF_G + g]);
        acc = fmaf(w1, __half2float(x_in[(size_t)(t - 1) * DF_H + c]), acc);
    }
    y_out[(size_t)t * DF_H + c] = __float2half(acc);
}

__global__ void df_conv_finish_add_kernel(
    const half* __restrict__ x_in, const half* __restrict__ coef, const half* __restrict__ base,
    float* __restrict__ residual) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (c >= DF_H) return;
    int g = c >> 4;
    const half* ct = coef + (size_t)t * DF_CONV_C;
    const half* b1 = base + 2 * DF_H;  // side 1 base kernel [2, DF_H]
    float w0 = __half2float(b1[0 * DF_H + c]) + __half2float(ct[2 * DF_G + g]);
    float acc = w0 * __half2float(x_in[(size_t)t * DF_H + c]);
    if (t >= 1) {
        float w1 = __half2float(b1[1 * DF_H + c]) + __half2float(ct[3 * DF_G + g]);
        acc = fmaf(w1, __half2float(x_in[(size_t)(t - 1) * DF_H + c]), acc);
    }
    residual[(size_t)t * DF_H + c] += acc;
}

// Plain per-head RMSNorm (128-dim) + full Neox RoPE (theta=10M) for Q/K; optionally writes KV ring cache
// grid=(n_heads, B), block=128
__global__ void df_qk_norm_rope_kernel(
    half* __restrict__ x_all, const float* __restrict__ w, int n_heads,
    int start_pos, float eps, float theta) {
    int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    half* xh = x_all + ((size_t)b * n_heads + h) * DF_HD;
    __shared__ float sm[DF_HD], red[4];
    float v = __half2float(xh[d]);
    float ss = v * v;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)DF_HD + eps);
    sm[d] = v * inv * w[d];
    __syncthreads();
    // Full Neox RoPE: pair (d, d+64) for d < 64
    int pos = start_pos + b;
    if (d < 64) {
        float freq = 1.0f / powf(theta, (float)(2 * d) / (float)DF_HD);
        float ang = (float)pos * freq;
        float cs = cosf(ang), sn = sinf(ang);
        float x0 = sm[d], x1 = sm[d + 64];
        xh[d] = __float2half(x0 * cs - x1 * sn);
        xh[d + 64] = __float2half(x1 * cs + x0 * sn);
    }
}

// Store K, V into 2048-slot FP16 sliding-window ring buffer: grid=(B), block=256
__global__ void df_kv_ring_store_kernel(
    const half* __restrict__ k_all, const half* __restrict__ v_all,
    half* __restrict__ k_ring, half* __restrict__ v_ring, int start_pos) {
    int b = blockIdx.x, tid = threadIdx.x;  // 256 = DF_NKV * DF_HD
    int slot = (start_pos + b) & (DF_WIN - 1);
    k_ring[(size_t)slot * (DF_NKV * DF_HD) + tid] = k_all[(size_t)b * (DF_NKV * DF_HD) + tid];
    v_ring[(size_t)slot * (DF_NKV * DF_HD) + tid] = v_all[(size_t)b * (DF_NKV * DF_HD) + tid];
}

// Causal GQA attention for B=8 draft block attending to ctx_ring[ctx_start..ctx_len-1] + draft_kv[0..t]
// grid=(DF_NH=16, DF_B=8), block=128
__global__ void df_causal_attn_kernel(
    const half* __restrict__ q_all, const half* __restrict__ kd_all, const half* __restrict__ vd_all,
    const half* __restrict__ k_ring, const half* __restrict__ v_ring,
    int ctx_start, int ctx_end, half* __restrict__ out_all) {
    int qh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    int kvh = qh / (DF_NH / DF_NKV);  // 8 Q heads per KV head
    int warp = d >> 5, lane = d & 31;
    __shared__ float sq[DF_HD], red[4];

    const half* qh_p = q_all + ((size_t)t * DF_NH + qh) * DF_HD;
    sq[d] = __half2float(qh_p[d]) * 0.0883883476f;  // 1/sqrt(128)
    __syncthreads();

    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;

    // 1. Attend over cached context KV in sliding window [ctx_start, ctx_end)
    for (int p = ctx_start; p < ctx_end; ++p) {
        int slot = p & (DF_WIN - 1);
        const half* kp = k_ring + ((size_t)slot * DF_NKV + kvh) * DF_HD;
        const half* vp = v_ring + ((size_t)slot * DF_NKV + kvh) * DF_HD;
        float dot = sq[d] * __half2float(kp[d]);
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if (lane == 0) red[warp] = dot;
        __syncthreads();
        float score = red[0] + red[1] + red[2] + red[3];
        float mn = fmaxf(m_max, score);
        float a = __expf(m_max - mn);
        float b = __expf(score - mn);
        acc = fmaf(acc, a, b * __half2float(vp[d]));
        l_sum = fmaf(l_sum, a, b);
        m_max = mn;
        __syncthreads();
    }

    // 2. Attend causally over draft block [0..t]
    for (int j = 0; j <= t; ++j) {
        const half* kp = kd_all + ((size_t)j * DF_NKV + kvh) * DF_HD;
        const half* vp = vd_all + ((size_t)j * DF_NKV + kvh) * DF_HD;
        float dot = sq[d] * __half2float(kp[d]);
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if (lane == 0) red[warp] = dot;
        __syncthreads();
        float score = red[0] + red[1] + red[2] + red[3];
        float mn = fmaxf(m_max, score);
        float a = __expf(m_max - mn);
        float b = __expf(score - mn);
        acc = fmaf(acc, a, b * __half2float(vp[d]));
        l_sum = fmaf(l_sum, a, b);
        m_max = mn;
        __syncthreads();
    }

    out_all[((size_t)t * DF_NH + qh) * DF_HD + d] = __float2half(acc / fmaxf(l_sum, 1e-8f));
}

// Batched SwiGLU + RHT-256 -> int8 for DFlash2 MLP (DF_I=6144): grid=(DF_I/256=24, B), block=32
__global__ void df_swiglu_rht256_i8_batch_kernel(
    const half* __restrict__ g_all, const half* __restrict__ u_all, const float* __restrict__ signs,
    int2* __restrict__ out_i8, float* __restrict__ out_sc) {
    int blk = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int nblk = DF_I >> 8;
    int off = b * DF_I + blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = __half2float(g_all[off + j]);
        float u = __half2float(u_all[off + j]);
        v[j] = (g / (1.0f + __expf(-g))) * u * signs[lane * 8 + j];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8 + (size_t)b * nblk * 32, out_sc + (size_t)b * nblk);
}

// Simple embed lookup (stream 0 of embed_vq2_hc4 -> [B, DF_H] FP32 residual): grid=(DF_H/256, B), block=32
__global__ void df_embed_batch_kernel(
    const int* __restrict__ tok_ids, const half* __restrict__ emb_s0, const uint8_t* __restrict__ emb_i0,
    const half2* __restrict__ cb4_h2, const float* __restrict__ signs, float* __restrict__ out_all) {
    int blk = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int tid = tok_ids[b];
    const half* rs = emb_s0 + (size_t)tid * (DF_H / GROUP_SIZE);
    const uint8_t* ri = emb_i0 + (size_t)tid * (DF_H / 4);
    int g0 = (blk * 256 + lane * 8) / GROUP_SIZE;
    float sc = __half2float(rs[g0]);
    int idx0 = (blk * 256 + lane * 8) / 4;
    half2 a0 = cb4_h2[ri[idx0] * 2 + 0], a1 = cb4_h2[ri[idx0] * 2 + 1];
    half2 b0 = cb4_h2[ri[idx0 + 1] * 2 + 0], b1 = cb4_h2[ri[idx0 + 1] * 2 + 1];
    float v[8] = {
        __half2float(a0.x) * sc, __half2float(a0.y) * sc, __half2float(a1.x) * sc, __half2float(a1.y) * sc,
        __half2float(b0.x) * sc, __half2float(b0.y) * sc, __half2float(b1.x) * sc, __half2float(b1.y) * sc
    };
    fwht256_warp(v, lane);
    float* dst = out_all + (size_t)b * DF_H + blk * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = v[j] * signs[lane * 8 + j];
}

__global__ void df_embed_vq4_batch_kernel(
    const int* __restrict__ tok_ids,
    const half* __restrict__ emb_s0, const half* __restrict__ emb_s1,
    const uint8_t* __restrict__ emb_i0, const uint8_t* __restrict__ emb_i1,
    const half2* __restrict__ cb4_h2, const float* __restrict__ signs, float* __restrict__ out_all) {
    int blk = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int tid = tok_ids[b];
    const half* rs0 = emb_s0 + (size_t)tid * (DF_H / GROUP_SIZE);
    const half* rs1 = emb_s1 + (size_t)tid * (DF_H / GROUP_SIZE);
    const uint8_t* ri0 = emb_i0 + (size_t)tid * (DF_H / 4);
    const uint8_t* ri1 = emb_i1 + (size_t)tid * (DF_H / 4);
    int g0 = (blk * 256 + lane * 8) / GROUP_SIZE;
    float s0 = __half2float(rs0[g0]), s1 = __half2float(rs1[g0]);
    int idx0 = (blk * 256 + lane * 8) / 4;
    half2 a0 = cb4_h2[ri0[idx0] * 2 + 0], a1 = cb4_h2[ri0[idx0] * 2 + 1];
    half2 b0 = cb4_h2[ri0[idx0 + 1] * 2 + 0], b1 = cb4_h2[ri0[idx0 + 1] * 2 + 1];
    half2 c0 = cb4_h2[ri1[idx0] * 2 + 0], c1 = cb4_h2[ri1[idx0] * 2 + 1];
    half2 d0 = cb4_h2[ri1[idx0 + 1] * 2 + 0], d1 = cb4_h2[ri1[idx0 + 1] * 2 + 1];
    float v[8] = {
        __half2float(a0.x) * s0 + __half2float(c0.x) * s1,
        __half2float(a0.y) * s0 + __half2float(c0.y) * s1,
        __half2float(a1.x) * s0 + __half2float(c1.x) * s1,
        __half2float(a1.y) * s0 + __half2float(c1.y) * s1,
        __half2float(b0.x) * s0 + __half2float(d0.x) * s1,
        __half2float(b0.y) * s0 + __half2float(d0.y) * s1,
        __half2float(b1.x) * s0 + __half2float(d1.x) * s1,
        __half2float(b1.y) * s0 + __half2float(d1.y) * s1
    };
    fwht256_warp(v, lane);
    float* dst = out_all + (size_t)b * DF_H + blk * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = v[j] * signs[lane * 8 + j];
}

__global__ void df_embed_bf16_batch_kernel(
    const int* __restrict__ tok_ids, const uint16_t* __restrict__ emb_bf16, float* __restrict__ out_all) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    if (col >= DF_H) return;
    int tid = tok_ids[b];
    uint16_t u = __ldg(emb_bf16 + (size_t)tid * DF_H + col);
    out_all[(size_t)b * DF_H + col] = __uint_as_float((uint32_t)u << 16);
}

// Fused batched Q8 lm_head + per-CTA argmax for B <= 8 tokens (K = 2048).
__global__ void __launch_bounds__(256) q8_dp4a_batch_argmax_stage1_kernel(
    int B, int M,
    const half* __restrict__ s0_all, const int4* __restrict__ q_i8,
    const int4* __restrict__ x_i8_4_all, const float* __restrict__ x_scales_all,
    float* __restrict__ out_val, int* __restrict__ out_idx) {
    __shared__ int4 sm_x[8][128];
    __shared__ float sm_xsc[8][8];
    __shared__ float sm_mv[8][8];
    __shared__ int sm_mi[8][8];

    int tid = threadIdx.x;
    for (int idx = tid; idx < B * 128; idx += 256) sm_x[idx >> 7][idx & 127] = x_i8_4_all[idx];
    if (tid < B * 8) sm_xsc[tid >> 3][tid & 7] = x_scales_all[tid];
    __syncthreads();

    int warp = tid >> 5, lane = tid & 31;
    float best_v[8];
    int best_i[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) { best_v[b] = -1e30f; best_i[b] = 0; }

    const int n_u32 = 128;
    const int n_groups = 16;
    int stride = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + warp; row < M; row += stride) {
        const half* rs0 = s0_all + (size_t)row * n_groups;
        const int4* rq = q_i8 + (size_t)row * n_u32;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 wv = __ldg(rq + idx);
            float sa0 = __half2float(__ldg(rs0 + (idx >> 3)));
            int sg = idx >> 4;
            for (int b = 0; b < B; ++b) {
                int4 xv = sm_x[b][idx];
                int d = dp4a(wv.x, xv.x, dp4a(wv.y, xv.y, dp4a(wv.z, xv.z, dp4a(wv.w, xv.w, 0))));
                acc[b] = fmaf(sa0 * sm_xsc[b][sg], (float)d, acc[b]);
            }
        }
        for (int b = 0; b < B; ++b) {
            float v = acc[b];
            for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (lane == 0 && v > best_v[b]) { best_v[b] = v; best_i[b] = row; }
        }
    }
    if (lane == 0) {
        for (int b = 0; b < B; ++b) { sm_mv[b][warp] = best_v[b]; sm_mi[b][warp] = best_i[b]; }
    }
    __syncthreads();
    if (tid < B) {
        float bv = sm_mv[tid][0];
        int bi = sm_mi[tid][0];
        for (int w = 1; w < 8; ++w) if (sm_mv[tid][w] > bv) { bv = sm_mv[tid][w]; bi = sm_mi[tid][w]; }
        out_val[(size_t)tid * gridDim.x + blockIdx.x] = bv;
        out_idx[(size_t)tid * gridDim.x + blockIdx.x] = bi;
    }
}

static constexpr int DF_LM_CTAS = 128;

// Fused batched VQ4 lm_head + per-CTA argmax for B <= 8 tokens (K = 2048).
// Reads lm_head ONCE for all B tokens (~0.9ms instead of ~6.3ms for 8x GEMV!).
__global__ void __launch_bounds__(256) vq4_dp4a_batch_argmax_stage1_kernel(
    int B, int M,
    const half* __restrict__ s0_all, const half* __restrict__ s1_all,
    const uint32_t* __restrict__ i0_u32, const uint32_t* __restrict__ i1_u32,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_4_all, const float* __restrict__ x_scales_all,
    float* __restrict__ out_val, int* __restrict__ out_idx) {
    __shared__ int sm_cb[256];
    __shared__ int4 sm_x[8][128];
    __shared__ float sm_xsc[8][8];
    __shared__ float sm_mv[8][8];
    __shared__ int sm_mi[8][8];

    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    for (int idx = tid; idx < B * 128; idx += 256) {
        int b = idx >> 7;
        int j = idx & 127;
        sm_x[b][j] = x_i8_4_all[idx];
    }
    if (tid < B * 8) {
        sm_xsc[tid >> 3][tid & 7] = x_scales_all[tid];
    }
    __syncthreads();

    int warp = tid >> 5, lane = tid & 31;
    float best_v[8];
    int best_i[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) { best_v[b] = -1e30f; best_i[b] = 0; }

    const int n_u32 = 128;    // K / 16 (K = 2048)
    const int n_groups = 16;  // K / 128
    int stride = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + warp; row < M; row += stride) {
        const half* rs0 = s0_all + (size_t)row * n_groups;
        const half* rs1 = s1_all + (size_t)row * n_groups;
        const uint32_t* ri0 = i0_u32 + (size_t)row * n_u32;
        const uint32_t* ri1 = i1_u32 + (size_t)row * n_u32;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int idx = lane; idx < n_u32; idx += 32) {
            int g = idx >> 3;
            int sg = idx >> 4;
            uint32_t q0 = __ldg(ri0 + idx), q1 = __ldg(ri1 + idx);
            float sa0 = __half2float(__ldg(rs0 + g));
            float sa1 = __half2float(__ldg(rs1 + g));
            int c0x = sm_cb[q0 & 255], c0y = sm_cb[(q0 >> 8) & 255],
                c0z = sm_cb[(q0 >> 16) & 255], c0w = sm_cb[q0 >> 24];
            int c1x = sm_cb[q1 & 255], c1y = sm_cb[(q1 >> 8) & 255],
                c1z = sm_cb[(q1 >> 16) & 255], c1w = sm_cb[q1 >> 24];

            for (int b = 0; b < B; ++b) {
                int4 xv = sm_x[b][idx];
                float xsc = sm_xsc[b][sg];
                int d0 = dp4a(c0x, xv.x, dp4a(c0y, xv.y, dp4a(c0z, xv.z, dp4a(c0w, xv.w, 0))));
                int d1 = dp4a(c1x, xv.x, dp4a(c1y, xv.y, dp4a(c1z, xv.z, dp4a(c1w, xv.w, 0))));
                acc[b] = fmaf(sa0 * xsc, (float)d0, fmaf(sa1 * xsc, (float)d1, acc[b]));
            }
        }
        for (int b = 0; b < B; ++b) {
            float v = acc[b];
            for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (lane == 0) {
                v *= cb4_scale;
                if (v > best_v[b]) { best_v[b] = v; best_i[b] = row; }
            }
        }
    }

    if (lane == 0) {
        for (int b = 0; b < B; ++b) {
            sm_mv[b][warp] = best_v[b];
            sm_mi[b][warp] = best_i[b];
        }
    }
    __syncthreads();
    if (tid < B) {
        float bv = sm_mv[tid][0];
        int bi = sm_mi[tid][0];
        for (int w = 1; w < 8; ++w) {
            if (sm_mv[tid][w] > bv) { bv = sm_mv[tid][w]; bi = sm_mi[tid][w]; }
        }
        out_val[(size_t)tid * gridDim.x + blockIdx.x] = bv;
        out_idx[(size_t)tid * gridDim.x + blockIdx.x] = bi;
    }
}

__global__ void df_batch_argmax_stage2_kernel(
    const float* __restrict__ in_val, const int* __restrict__ in_idx, int n_ctas, int* __restrict__ out_toks) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float sv[128];
    __shared__ int si[128];
    sv[tid] = (tid < n_ctas) ? in_val[(size_t)b * n_ctas + tid] : -1e30f;
    si[tid] = (tid < n_ctas) ? in_idx[(size_t)b * n_ctas + tid] : 0;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out_toks[b] = si[0];
}

struct DFlash2Layer {
    float *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    QuantMatrix wq, wk, wv, wo;
    half *attn_conv_base = nullptr, *mlp_conv_base = nullptr;
    QuantMatrix attn_conv_proj, mlp_conv_proj;
    QuantMatrix mlp_gate, mlp_up, mlp_down;
};

struct DFlash2Head {
    bool loaded = false;
    int tap_mode = 1;  // 0=hc_mix(l+1), 1=mean(hc(l)), 2=hc[0](l)
    int* d_cb4_i1 = nullptr;
    float cb4_scale = 0.0f;
    float rms_eps = 1e-6f;
    QuantMatrix fc;
    float *hidden_norm = nullptr, *norm = nullptr;
    DFlash2Layer layers[DF_LAYERS];
    half *k_ring[DF_LAYERS] = {}, *v_ring[DF_LAYERS] = {};
    // Scratch buffers (for B <= 32 ctx commit & B = 8 draft)
    float *d_x = nullptr;
    half *d_h_cat = nullptr, *d_ctx_h = nullptr, *d_xn = nullptr, *d_xc = nullptr;
    half *d_conv_c = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_ao = nullptr, *d_tmp = nullptr;
    half *d_mg = nullptr, *d_mu = nullptr;
    int2 *d_i8 = nullptr;
    float *d_sc = nullptr;
    int *d_tok_ids = nullptr;
    float *d_lm_am_v = nullptr;
    int *d_lm_am_i = nullptr;
    int *d_lm_toks = nullptr;
    // 7-step zero-recompute DeltaNet/Conv/PLE rollback buffers for B=8 verify!
    std::vector<float*> spec_la_state, spec_la_conv;
    float* spec_ple_conv = nullptr;
    int ctx_len = 0;

    bool load(const std::string& path, const std::vector<Qwen4Layer>& target_layers) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { perror("open dflash2"); return false; }
        struct stat st{}; fstat(fd, &st);
        const uint8_t* mb = (const uint8_t*)mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        VXQHeader hdr{}; memcpy(&hdr, mb, sizeof(VXQHeader));
        rms_eps = hdr.rms_norm_eps;

        const uint16_t* cb_raw = (const uint16_t*)(mb + hdr.codebook_offset);
        float cb_f[1024], cb_max = 0.0f;
        for (int i = 0; i < 1024; ++i) { half h; memcpy(&h, &cb_raw[i], 2); cb_f[i] = __half2float(h); cb_max = std::max(cb_max, std::fabs(cb_f[i])); }
        cb4_scale = cb_max / 127.0f;
        int cb_i1_h[256];
        for (int i = 0; i < 256; ++i) {
            uint32_t w = 0;
            for (int j = 0; j < 4; ++j) w |= ((uint32_t)(std::max(-127, std::min(127, (int)std::lrintf(cb_f[i*4+j]/cb4_scale))) & 0xFF)) << (j*8);
            cb_i1_h[i] = (int)w;
        }
        CUDA_CHECK(cudaMalloc(&d_cb4_i1, 256 * 4));
        CUDA_CHECK(cudaMemcpy(d_cb4_i1, cb_i1_h, 256 * 4, cudaMemcpyHostToDevice));

        uint64_t dlen = 0; memcpy(&dlen, mb + hdr.dir_offset, 8);
        auto metas = parse_tensor_dir((const char*)(mb + hdr.dir_offset + 8), (size_t)dlen);
        std::unordered_map<std::string, TensorMeta> tm;
        for (auto& m : metas) tm[m.name] = m;

        fc = upload_qmat(mb, tm.at("fc"));
        hidden_norm = upload_raw<float>(mb, tm.at("hidden_norm"));
        norm = upload_raw<float>(mb, tm.at("norm"));
        for (int l = 0; l < DF_LAYERS; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            auto& dl = layers[l];
            dl.in_norm = upload_raw<float>(mb, tm.at(p + "in_norm"));
            dl.post_norm = upload_raw<float>(mb, tm.at(p + "post_norm"));
            dl.q_norm = upload_raw<float>(mb, tm.at(p + "q_norm"));
            dl.k_norm = upload_raw<float>(mb, tm.at(p + "k_norm"));
            dl.wq = upload_qmat(mb, tm.at(p + "wq"));
            dl.wk = upload_qmat(mb, tm.at(p + "wk"));
            dl.wv = upload_qmat(mb, tm.at(p + "wv"));
            dl.wo = upload_qmat(mb, tm.at(p + "wo"));
            dl.attn_conv_base = upload_raw<half>(mb, tm.at(p + "attn_conv.base"));
            dl.attn_conv_proj = upload_qmat(mb, tm.at(p + "attn_conv.proj"));
            dl.mlp_conv_base = upload_raw<half>(mb, tm.at(p + "mlp_conv.base"));
            dl.mlp_conv_proj = upload_qmat(mb, tm.at(p + "mlp_conv.proj"));
            dl.mlp_gate = upload_qmat(mb, tm.at(p + "mlp.gate"));
            dl.mlp_up = upload_qmat(mb, tm.at(p + "mlp.up"));
            dl.mlp_down = upload_qmat(mb, tm.at(p + "mlp.down"));
            CUDA_CHECK(cudaMalloc(&k_ring[l], (size_t)DF_WIN * DF_NKV * DF_HD * 2));
            CUDA_CHECK(cudaMalloc(&v_ring[l], (size_t)DF_WIN * DF_NKV * DF_HD * 2));
        }

        // Scratch buffers (handles up to PF_MAX_B=32 ctx tokens and DF_B=8 draft tokens)
        CUDA_CHECK(cudaMalloc(&d_h_cat, (size_t)PF_MAX_B * DF_LAYERS * DF_H * 2));
        CUDA_CHECK(cudaMalloc(&d_ctx_h, (size_t)PF_MAX_B * DF_H * 2));
        CUDA_CHECK(cudaMalloc(&d_x, (size_t)DF_B * DF_H * 4));
        CUDA_CHECK(cudaMalloc(&d_xn, (size_t)DF_B * DF_H * 2));
        CUDA_CHECK(cudaMalloc(&d_xc, (size_t)DF_B * DF_H * 2));
        CUDA_CHECK(cudaMalloc(&d_conv_c, (size_t)DF_B * DF_CONV_C * 2));
        CUDA_CHECK(cudaMalloc(&d_q, (size_t)DF_B * DF_NH * DF_HD * 2));
        CUDA_CHECK(cudaMalloc(&d_k, (size_t)PF_MAX_B * DF_NKV * DF_HD * 2));
        CUDA_CHECK(cudaMalloc(&d_v, (size_t)PF_MAX_B * DF_NKV * DF_HD * 2));
        CUDA_CHECK(cudaMalloc(&d_ao, (size_t)DF_B * DF_NH * DF_HD * 2));
        CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)DF_B * DF_H * 2));
        CUDA_CHECK(cudaMalloc(&d_mg, (size_t)DF_B * DF_I * 2));
        CUDA_CHECK(cudaMalloc(&d_mu, (size_t)DF_B * DF_I * 2));
        CUDA_CHECK(cudaMalloc(&d_i8, (size_t)PF_MAX_B * (DF_LAYERS * DF_H)));
        CUDA_CHECK(cudaMalloc(&d_sc, (size_t)PF_MAX_B * ((DF_LAYERS * DF_H) / 256) * 4));
        CUDA_CHECK(cudaMalloc(&d_tok_ids, DF_B * 4));
        CUDA_CHECK(cudaMalloc(&d_lm_am_v, (size_t)DF_B * DF_LM_CTAS * 4));
        CUDA_CHECK(cudaMalloc(&d_lm_am_i, (size_t)DF_B * DF_LM_CTAS * 4));
        CUDA_CHECK(cudaMalloc(&d_lm_toks, DF_B * 4));

        // 7-step rollback buffers (allocated in GPU if free >= 500 MiB else pinned host RAM)
        size_t free_m = 0, tot_m = 0; cudaMemGetInfo(&free_m, &tot_m);
        bool rb_gpu = (free_m > (size_t)520 * 1024 * 1024);
        spec_la_state.assign(target_layers.size(), nullptr);
        spec_la_conv.assign(target_layers.size(), nullptr);
        for (size_t l = 0; l < target_layers.size(); ++l) {
            if (!target_layers[l].is_full_attn) {
                size_t sb = (size_t)(DF_B - 1) * Q4_LA_VH * 128 * 128 * sizeof(float);
                size_t cb = (size_t)(DF_B - 1) * 3 * Q4_LA_QKV * sizeof(float);
                if (rb_gpu) { CUDA_CHECK(cudaMalloc(&spec_la_state[l], sb)); CUDA_CHECK(cudaMalloc(&spec_la_conv[l], cb)); }
                else { CUDA_CHECK(cudaMallocHost(&spec_la_state[l], sb)); CUDA_CHECK(cudaMallocHost(&spec_la_conv[l], cb)); }
            }
        }
        size_t pb = (size_t)(DF_B - 1) * 9 * Q4_HCH * sizeof(float);
        if (rb_gpu) CUDA_CHECK(cudaMalloc(&spec_ple_conv, pb));
        else CUDA_CHECK(cudaMallocHost(&spec_ple_conv, pb));

        munmap((void*)mb, (size_t)st.st_size);
        close(fd);
        loaded = true;
        return true;
    }

    // Materialize B committed tokens' target hidden taps (d_h_cat[0..B-1]) into the 5-layer KV ring
    void commit_ctx(int start_pos, int B, const float* d_signs, cudaStream_t stream) {
        rht256_i8_batch_kernel<<<dim3((DF_LAYERS * DF_H) / 256, B), 32, 0, stream>>>(
            d_h_cat, DF_LAYERS * DF_H, d_signs, d_i8, d_sc);
        launch_vq4_batch(B, fc, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_ctx_h, stream);
        df_rmsnorm_batch_kernel<<<B, 256, 0, stream>>>(d_ctx_h, hidden_norm, DF_H, rms_eps, d_ctx_h);
        rht256_i8_batch_kernel<<<dim3(DF_H / 256, B), 32, 0, stream>>>(d_ctx_h, DF_H, d_signs, d_i8, d_sc);
        for (int l = 0; l < DF_LAYERS; ++l) {
            launch_vq4_batch(B, layers[l].wk, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_k, stream);
            launch_vq4_batch(B, layers[l].wv, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_v, stream);
            df_qk_norm_rope_kernel<<<dim3(DF_NKV, B), DF_HD, 0, stream>>>(
                d_k, layers[l].k_norm, DF_NKV, start_pos, rms_eps, DF_ROPE_THETA);
            df_kv_ring_store_kernel<<<B, DF_NKV * DF_HD, 0, stream>>>(d_k, d_v, k_ring[l], v_ring[l], start_pos);
        }
        ctx_len = start_pos + B;
    }

    // Draft 7 tokens in parallel in ONE forward pass (block_size=8: [anchor, MASK x 7])
    void draft_block(
        int anchor_tok, int anchor_pos,
        const QuantMatrix& d_embed, const half2* d_cb4_h2, const float* d_signs,
        const QuantMatrix& d_lm_head, const int* main_cb4_i1, float main_cb4_scale,
        float* d_logits, float* d_am_val, int* d_am_idx, int* d_token_id,
        cudaStream_t stream, int out_drafts[7]) {
        int h_ids[DF_B] = {anchor_tok, DF_MASK_ID, DF_MASK_ID, DF_MASK_ID, DF_MASK_ID, DF_MASK_ID, DF_MASK_ID, DF_MASK_ID};
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, h_ids, DF_B * 4, cudaMemcpyHostToDevice, stream));
        int emb_bqt = d_embed.qtype & ~TYPE_U8_BIT;
        if (emb_bqt == TYPE_BF16) {
            df_embed_bf16_batch_kernel<<<dim3((DF_H + 255) / 256, DF_B), 256, 0, stream>>>(
                d_tok_ids, (const uint16_t*)d_embed.raw, d_x);
        } else if (emb_bqt == TYPE_VQ4) {
            df_embed_vq4_batch_kernel<<<dim3(DF_H / 256, DF_B), 32, 0, stream>>>(
                d_tok_ids, d_embed.s0, d_embed.s1, d_embed.i0, d_embed.i1, d_cb4_h2, d_signs, d_x);
        } else {
            df_embed_batch_kernel<<<dim3(DF_H / 256, DF_B), 32, 0, stream>>>(
                d_tok_ids, d_embed.s0, d_embed.i0, d_cb4_h2, d_signs, d_x);
        }

        int ctx_end = ctx_len;
        int ctx_start = std::max(0, ctx_end - DF_WIN);

        for (int l = 0; l < DF_LAYERS; ++l) {
            auto& dl = layers[l];
            // 1. Attention sublayer with dynamic grouped conv
            df_rmsnorm_batch_kernel<<<DF_B, 256, 0, stream>>>(d_x, dl.in_norm, DF_H, rms_eps, d_xn);
            rht256_i8_batch_kernel<<<dim3(DF_H / 256, DF_B), 32, 0, stream>>>(d_xn, DF_H, d_signs, d_i8, d_sc);
            launch_vq4_batch(DF_B, dl.attn_conv_proj, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_conv_c, stream);
            df_conv_prepare_kernel<<<dim3(DF_H / 256, DF_B), 256, 0, stream>>>(d_xn, d_conv_c, dl.attn_conv_base, d_xc);

            rht256_i8_batch_kernel<<<dim3(DF_H / 256, DF_B), 32, 0, stream>>>(d_xc, DF_H, d_signs, d_i8, d_sc);
            launch_vq4_batch(DF_B, dl.wq, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_q, stream);
            launch_vq4_batch(DF_B, dl.wk, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_k, stream);
            launch_vq4_batch(DF_B, dl.wv, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_v, stream);
            df_qk_norm_rope_kernel<<<dim3(DF_NH, DF_B), DF_HD, 0, stream>>>(
                d_q, dl.q_norm, DF_NH, anchor_pos, rms_eps, DF_ROPE_THETA);
            df_qk_norm_rope_kernel<<<dim3(DF_NKV, DF_B), DF_HD, 0, stream>>>(
                d_k, dl.k_norm, DF_NKV, anchor_pos, rms_eps, DF_ROPE_THETA);
            df_causal_attn_kernel<<<dim3(DF_NH, DF_B), DF_HD, 0, stream>>>(
                d_q, d_k, d_v, k_ring[l], v_ring[l], ctx_start, ctx_end, d_ao);
            rht256_i8_batch_kernel<<<dim3(DF_H / 256, DF_B), 32, 0, stream>>>(d_ao, DF_H, d_signs, d_i8, d_sc);
            launch_vq4_batch(DF_B, dl.wo, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_tmp, stream);
            df_conv_finish_add_kernel<<<dim3(DF_H / 256, DF_B), 256, 0, stream>>>(d_tmp, d_conv_c, dl.attn_conv_base, d_x);

            // 2. MLP sublayer with dynamic grouped conv
            df_rmsnorm_batch_kernel<<<DF_B, 256, 0, stream>>>(d_x, dl.post_norm, DF_H, rms_eps, d_xn);
            rht256_i8_batch_kernel<<<dim3(DF_H / 256, DF_B), 32, 0, stream>>>(d_xn, DF_H, d_signs, d_i8, d_sc);
            launch_vq4_batch(DF_B, dl.mlp_conv_proj, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_conv_c, stream);
            df_conv_prepare_kernel<<<dim3(DF_H / 256, DF_B), 256, 0, stream>>>(d_xn, d_conv_c, dl.mlp_conv_base, d_xc);

            rht256_i8_batch_kernel<<<dim3(DF_H / 256, DF_B), 32, 0, stream>>>(d_xc, DF_H, d_signs, d_i8, d_sc);
            launch_vq4_batch(DF_B, dl.mlp_gate, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_mg, stream);
            launch_vq4_batch(DF_B, dl.mlp_up, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_mu, stream);
            df_swiglu_rht256_i8_batch_kernel<<<dim3(DF_I / 256, DF_B), 32, 0, stream>>>(d_mg, d_mu, d_signs, d_i8, d_sc);
            launch_vq4_batch(DF_B, dl.mlp_down, d_cb4_i1, cb4_scale, (const int4*)d_i8, d_sc, d_tmp, stream);
            df_conv_finish_add_kernel<<<dim3(DF_H / 256, DF_B), 256, 0, stream>>>(d_tmp, d_conv_c, dl.mlp_conv_base, d_x);
        }

        // Final norm on positions 1..7 -> fused batched lm_head + argmax (1x weight read!)
        df_rmsnorm_batch_kernel<<<DF_B, 256, 0, stream>>>(d_x, norm, DF_H, rms_eps, d_xn);
        int V = d_lm_head.rows;
        rht256_i8_batch_kernel<<<dim3(DF_H / 256, DF_B - 1), 32, 0, stream>>>(
            d_xn + DF_H, DF_H, d_signs, d_i8, d_sc);
        int lm_bqt = d_lm_head.qtype & ~TYPE_U8_BIT;
        if (lm_bqt == TYPE_Q8) {
            q8_dp4a_batch_argmax_stage1_kernel<<<DF_LM_CTAS, 256, 0, stream>>>(
                DF_B - 1, V, d_lm_head.s0, (const int4*)d_lm_head.i0,
                (const int4*)d_i8, d_sc, d_lm_am_v, d_lm_am_i);
            df_batch_argmax_stage2_kernel<<<DF_B - 1, 128, 0, stream>>>(d_lm_am_v, d_lm_am_i, DF_LM_CTAS, d_lm_toks);
        } else if (lm_bqt == TYPE_VQ4) {
            vq4_dp4a_batch_argmax_stage1_kernel<<<DF_LM_CTAS, 256, 0, stream>>>(
                DF_B - 1, V, d_lm_head.s0, d_lm_head.s1, (const uint32_t*)d_lm_head.i0, (const uint32_t*)d_lm_head.i1,
                main_cb4_i1, main_cb4_scale, (const int4*)d_i8, d_sc, d_lm_am_v, d_lm_am_i);
            df_batch_argmax_stage2_kernel<<<DF_B - 1, 128, 0, stream>>>(d_lm_am_v, d_lm_am_i, DF_LM_CTAS, d_lm_toks);
        } else {
            // Generic fallback for TYPE_VQ6 / TYPE_BF16 lm_head
            for (int b = 0; b < DF_B - 1; ++b) {
                launch_lmhead(d_lm_head, V, main_cb4_i1, main_cb4_scale,
                              (const int4*)(d_i8 + (size_t)b * (DF_H / 8)), d_sc + (size_t)b * (DF_H / 256),
                              d_logits, stream);
                argmax_stage1_kernel<<<128, 256, 0, stream>>>(d_logits, V, d_am_val, d_am_idx);
                argmax_stage2_kernel<<<1, 32, 0, stream>>>(d_am_val, d_am_idx, d_lm_toks + b);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(out_drafts, d_lm_toks, (DF_B - 1) * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
};
