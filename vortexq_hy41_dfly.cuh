#pragma once
// VortexQ v8 Batched Engine + Tencent DFly2.1 Native Parallel Speculative Drafter for Hy4.1-flash
// - Weight-stationary register-tiled Q8/FP16 GEMM (B=1, 7, 8)
// - Deduplicated half-warp MoE kernel (zero wasted lanes on K=1536, ~2x MoE dedup at B=8)
// - DFly2.1 (5 dense MLA layers sharing target KV caches [25, 29, 33, 37, 41],
//            MTP fuse012, low-rank LogitCorrection with fused Q8 add+argmax)
// - Single mega CUDA Graph executes Draft(7) + Verify(8) with zero intermediate host syncs!

constexpr int HY_SWA_CAP     = 1024;  // Power-of-2 ring buffer (> 512 + 8) for safe speculative rollback
constexpr int HY_B_MAX       = 8;     // Max verify / prefill batch size
constexpr int DFLY_LAYERS    = 5;
constexpr int DFLY_NH        = 32;
constexpr int DFLY_INTER     = 9216;
constexpr int DFLY_QWIDTH    = 7;     // sample_from_anchor=true -> 7 query slots produce 7 drafts
constexpr int DFLY_VWIDTH    = 8;     // [bonus, draft_0 .. draft_6]
constexpr int DFLY_MASK_ID   = 120009;
constexpr int DFLY_LC_INTER  = 3072;
constexpr int DFLY_LC_RANK   = 128;

static constexpr int DFLY_TARGET_KV[DFLY_LAYERS] = {25, 29, 33, 37, 41};

// ============================================================================
// Batched Embedding, RHT-256, RMSNorm, iHC Kernels
// ============================================================================
__global__ void embed_q8_hc4_batch_kernel(
    const int* __restrict__ d_token_ids, const half* __restrict__ s0_all, const int8_t* __restrict__ q_all,
    const float* __restrict__ signs, half* __restrict__ hc_out_all) {
    int blk = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int token_id = d_token_ids[b];
    int ng = HY_H >> 7;
    int g = blk * 2 + (lane >> 4);
    float s0 = __half2float(__ldg(s0_all + (size_t)token_id * ng + g));
    const int8_t* qp = q_all + (size_t)token_id * HY_H + blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = (float)__ldg(qp + r) * s0;
    fwht256_warp(v, lane);
    half* hc_out = hc_out_all + (size_t)b * HY_HCH;
    int base_col = blk * 256 + lane * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        half hv = __float2half(v[r] * signs[lane * 8 + r]);
        hc_out[0 * HY_H + base_col + r] = hv;
        hc_out[1 * HY_H + base_col + r] = hv;
        hc_out[2 * HY_H + base_col + r] = hv;
        hc_out[3 * HY_H + base_col + r] = hv;
    }
}

__global__ void embed_bf16_hc4_batch_kernel(
    const int* __restrict__ d_token_ids, const uint16_t* __restrict__ emb_bf16, half* __restrict__ hc_out_all) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (tid >= HY_H) return;
    int token_id = d_token_ids[b];
    half hv = __float2half(bf16_to_f32(__ldg(emb_bf16 + (size_t)token_id * HY_H + tid)));
    half* hc_out = hc_out_all + (size_t)b * HY_HCH;
    hc_out[0 * HY_H + tid] = hv;
    hc_out[1 * HY_H + tid] = hv;
    hc_out[2 * HY_H + tid] = hv;
    hc_out[3 * HY_H + tid] = hv;
}

// Flat [B, HY_H] embedding lookup (used for DFly2.1 block input & LogitCorrection prev_embed)
__global__ void embed_q8_flat_batch_kernel(
    const int* __restrict__ d_token_ids, const half* __restrict__ s0_all, const int8_t* __restrict__ q_all,
    const float* __restrict__ signs, half* __restrict__ out_all) {
    int blk = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int token_id = d_token_ids[b];
    int ng = HY_H >> 7;
    int g = blk * 2 + (lane >> 4);
    float s0 = __half2float(__ldg(s0_all + (size_t)token_id * ng + g));
    const int8_t* qp = q_all + (size_t)token_id * HY_H + blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = (float)__ldg(qp + r) * s0;
    fwht256_warp(v, lane);
    half* dst = out_all + (size_t)b * HY_H + blk * 256 + lane * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) dst[r] = __float2half(v[r] * signs[lane * 8 + r]);
}

__global__ void embed_bf16_flat_batch_kernel(
    const int* __restrict__ d_token_ids, const uint16_t* __restrict__ emb_bf16, half* __restrict__ out_all) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (tid >= HY_H) return;
    int token_id = d_token_ids[b];
    out_all[(size_t)b * HY_H + tid] = __float2half(bf16_to_f32(__ldg(emb_bf16 + (size_t)token_id * HY_H + tid)));
}

__global__ void rmsnorm_batch_kernel(
    const half* __restrict__ x_all, const float* __restrict__ w, int dim, float eps, half* __restrict__ out_all) {
    __shared__ float smem[8];
    int b = blockIdx.x, tid = threadIdx.x;
    const half* x = x_all + (size_t)b * dim;
    half* out = out_all + (size_t)b * dim;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) { float v = __half2float(x[i]); sq += v * v; }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < dim; i += 256) {
        float val = __half2float(x[i]) * inv;
        if (w) val *= w[i];
        out[i] = __float2half(val);
    }
}

__global__ void rht256_i8_batch_kernel(
    int K, const half* __restrict__ x_all, const float* __restrict__ signs,
    int2* __restrict__ out_i8_all, float* __restrict__ out_scale_all) {
    int blk = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int nblk = K >> 8;
    const half* x = x_all + (size_t)b * K + blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = __half2float(x[r]) * signs[lane * 8 + r];
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8_all + (size_t)b * nblk * 32, out_scale_all + (size_t)b * nblk);
}

__global__ void ihc_pre_batch_kernel(
    const half* __restrict__ H_all, const float* __restrict__ hc_fn,
    const float* __restrict__ hc_base, const float* __restrict__ hc_scale,
    half* __restrict__ out_all, float* __restrict__ post_all) {
    __shared__ float smem[8], sm_mix[8], sm_pre[4];
    int b = blockIdx.x, tid = threadIdx.x;
    const half* H = H_all + (size_t)b * HY_HCH;
    half* out = out_all + (size_t)b * HY_H;
    float* post_out = post_all + (size_t)b * HY_HC;

    float sq = 0.0f;
    for (int i = tid; i < HY_HCH; i += 256) { float v = __half2float(H[i]); sq += v * v; }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float)HY_HCH + HY_RMS_EPS);
    }
    __syncthreads();
    float inv = smem[0];

    int warp = tid >> 5, lane = tid & 31;
    const float* fn_row = hc_fn + (size_t)warp * HY_HCH;
    float acc = 0.0f;
    for (int i = lane; i < HY_HCH; i += 32) acc = fmaf(__ldg(fn_row + i), __half2float(H[i]) * inv, acc);
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) sm_mix[warp] = acc;
    __syncthreads();

    if (tid < 4) {
        float p = 1.0f / (1.0f + __expf(-(sm_mix[tid] * hc_scale[0] + hc_base[tid])));
        sm_pre[tid] = p + HY_HC_EPS;
        float q = 1.0f / (1.0f + __expf(-(sm_mix[4 + tid] * hc_scale[1] + hc_base[4 + tid])));
        post_out[tid] = HY_HC_MAG * q + HY_HC_EPS;
    }
    __syncthreads();

    float p0 = sm_pre[0], p1 = sm_pre[1], p2 = sm_pre[2], p3 = sm_pre[3];
    for (int d = tid; d < HY_H; d += 256) {
        float s = p0 * __half2float(H[0 * HY_H + d]) + p1 * __half2float(H[1 * HY_H + d])
                + p2 * __half2float(H[2 * HY_H + d]) + p3 * __half2float(H[3 * HY_H + d]);
        out[d] = __float2half(s);
    }
}

__global__ void ihc_post_batch_kernel(
    half* __restrict__ H_all, const half* __restrict__ block_out_all, const float* __restrict__ post_all) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= HY_H) return;
    half* H = H_all + (size_t)b * HY_HCH;
    const float* post = post_all + (size_t)b * HY_HC;
    float x = __half2float(block_out_all[(size_t)b * HY_H + d]);
    #pragma unroll
    for (int s = 0; s < HY_HC; ++s) {
        H[s * HY_H + d] = __float2half(__half2float(H[s * HY_H + d]) + post[s] * x);
    }
}

__global__ void ihc_head_batch_kernel(
    const half* __restrict__ H_all, const float* __restrict__ hc_fn,
    const float* __restrict__ hc_base, const float* __restrict__ hc_scale,
    half* __restrict__ out_all) {
    __shared__ float smem[8], sm_pre[4];
    int b = blockIdx.x, tid = threadIdx.x;
    const half* H = H_all + (size_t)b * HY_HCH;
    half* out = out_all + (size_t)b * HY_H;
    float sq = 0.0f;
    for (int i = tid; i < HY_HCH; i += 256) { float v = __half2float(H[i]); sq += v * v; }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float)HY_HCH + HY_RMS_EPS);
    }
    __syncthreads();
    float inv = smem[0];

    int warp = tid >> 5, lane = tid & 31;
    if (warp < 4) {
        const float* fn_row = hc_fn + (size_t)warp * HY_HCH;
        float acc = 0.0f;
        for (int i = lane; i < HY_HCH; i += 32) acc = fmaf(__ldg(fn_row + i), __half2float(H[i]) * inv, acc);
        for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
        if (lane == 0) {
            float p = 1.0f / (1.0f + __expf(-(acc * hc_scale[0] + hc_base[warp])));
            sm_pre[warp] = p + HY_HC_EPS;
        }
    }
    __syncthreads();

    float p0 = sm_pre[0], p1 = sm_pre[1], p2 = sm_pre[2], p3 = sm_pre[3];
    for (int d = tid; d < HY_H; d += 256) {
        float s = p0 * __half2float(H[0 * HY_H + d]) + p1 * __half2float(H[1 * HY_H + d])
                + p2 * __half2float(H[2 * HY_H + d]) + p3 * __half2float(H[3 * HY_H + d]);
        out[d] = __float2half(s);
    }
}

// ============================================================================
// Weight-Stationary Register-Tiled Q8 & FP16 GEMM (Reads weights ONCE for NB tokens!)
// ============================================================================
template <typename OutT, int NB>
__global__ void __launch_bounds__(256) q8_dp4a_gemm_kernel(
    int M, int K, const half* __restrict__ s0, const int4* __restrict__ q_i8,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all, OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int n_u32 = K >> 4, ng = K >> 7, nblk = K >> 8;
    const half* rs0 = s0 + (size_t)row0 * ng;
    const int4* rq0 = q_i8 + (size_t)row0 * n_u32;
    bool has1 = (row0 + 1 < M);

    float acc0[NB], acc1[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    for (int idx = lane; idx < n_u32; idx += 32) {
        int4 w0 = __ldg(rq0 + idx);
        float ws0 = __half2float(__ldg(rs0 + (idx >> 3)));
        int4 w1;
        float ws1 = 0.0f;
        if (has1) {
            w1 = __ldg(rq0 + n_u32 + idx);
            ws1 = __half2float(__ldg(rs0 + ng + (idx >> 3)));
        }
        int xblk = idx >> 4;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            int4 xv = __ldg(x4_all + (size_t)b * n_u32 + idx);
            float xs = __ldg(xsc_all + (size_t)b * nblk + xblk);
            int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
            acc0[b] = fmaf(ws0 * xs, (float)d0, acc0[b]);
            if (has1) {
                int d1 = dp4a(w1.x, xv.x, dp4a(w1.y, xv.y, dp4a(w1.z, xv.z, dp4a(w1.w, xv.w, 0))));
                acc1[b] = fmaf(ws1 * xs, (float)d1, acc1[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        for (int m = 16; m > 0; m >>= 1) {
            acc0[b] += __shfl_xor_sync(0xffffffffu, acc0[b], m);
            if (has1) acc1[b] += __shfl_xor_sync(0xffffffffu, acc1[b], m);
        }
        if (lane == 0) {
            if constexpr (std::is_same<OutT, half>::value) {
                out_all[(size_t)b * M + row0] = __float2half(acc0[b]);
                if (has1) out_all[(size_t)b * M + row0 + 1] = __float2half(acc1[b]);
            } else {
                out_all[(size_t)b * M + row0] = acc0[b];
                if (has1) out_all[(size_t)b * M + row0 + 1] = acc1[b];
            }
        }
    }
}

template <typename OutT, int NB>
__global__ void __launch_bounds__(256) fp16_gemm_kernel(
    int M, int K, const int4* __restrict__ w8, const int4* __restrict__ x8_all, OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int k8 = K >> 3;
    const int4* rw0 = w8 + (size_t)row0 * k8;
    bool has1 = (row0 + 1 < M);

    float acc0[NB], acc1[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    for (int i = lane; i < k8; i += 32) {
        union { int4 v; half2 h[4]; } w0v, w1v, xv;
        w0v.v = __ldg(rw0 + i);
        if (has1) w1v.v = __ldg(rw0 + k8 + i);
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            xv.v = __ldg(x8_all + (size_t)b * k8 + i);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xv.h[j]);
                float2 wf0 = __half22float2(w0v.h[j]);
                acc0[b] = fmaf(wf0.x, xf.x, fmaf(wf0.y, xf.y, acc0[b]));
                if (has1) {
                    float2 wf1 = __half22float2(w1v.h[j]);
                    acc1[b] = fmaf(wf1.x, xf.x, fmaf(wf1.y, xf.y, acc1[b]));
                }
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        for (int m = 16; m > 0; m >>= 1) {
            acc0[b] += __shfl_xor_sync(0xffffffffu, acc0[b], m);
            if (has1) acc1[b] += __shfl_xor_sync(0xffffffffu, acc1[b], m);
        }
        if (lane == 0) {
            if constexpr (std::is_same<OutT, half>::value) {
                out_all[(size_t)b * M + row0] = __float2half(acc0[b]);
                if (has1) out_all[(size_t)b * M + row0 + 1] = __float2half(acc1[b]);
            } else {
                out_all[(size_t)b * M + row0] = acc0[b];
                if (has1) out_all[(size_t)b * M + row0 + 1] = acc1[b];
            }
        }
    }
}

// ============================================================================
// Batched MLA: RoPE, KV Store, Q-Absorb, Causal Attention, Coalesced dp4a V-Proj
// ============================================================================
__global__ void hy_interleaved_rope_q_batch_kernel(
    half* __restrict__ q_all, int n_head, const int* __restrict__ d_base_pos, float rope_theta) {
    int h = blockIdx.x, b = blockIdx.y, i = threadIdx.x;
    if (h >= n_head || i >= 32) return;
    int pos = *d_base_pos + b;
    float freq = powf(rope_theta, -2.0f * (float)i / (float)HY_QK_ROPE);
    float ang = (float)pos * freq;
    float c = cosf(ang), s = sinf(ang);
    half* qp = q_all + ((size_t)b * n_head + h) * HY_QK_DIM + HY_QK_NOPE;
    float x0 = __half2float(qp[2 * i]);
    float x1 = __half2float(qp[2 * i + 1]);
    qp[2 * i]     = __float2half(x0 * c - x1 * s);
    qp[2 * i + 1] = __float2half(x0 * s + x1 * c);
}

// Writes normalized RHT-256 kv_cmpr + RoPE k_pe for token b at (base_pos + b).
// If direct_linear == 1 (DFly scratch kv[7, 576]), writes to slot b; else writes to target KV cache!
__global__ void hy_kv_norm_rot_store_batch_kernel(
    const half* __restrict__ kv_a_all, const float* __restrict__ kv_norm_w, const float* __restrict__ signs,
    const int* __restrict__ d_base_pos, int is_swa, int direct_linear, float rope_theta,
    half* __restrict__ kv_cache_base) {
    __shared__ float sm_kv[512];
    __shared__ float sm_red[8];
    int b = blockIdx.x, tid = threadIdx.x;
    int pos = *d_base_pos + b;
    int slot = direct_linear ? b : (is_swa ? (pos & (HY_SWA_CAP - 1)) : pos);
    const half* kv_a = kv_a_all + (size_t)b * HY_KV_STRIDE;
    half* kv_cache_slot = kv_cache_base + (size_t)slot * HY_KV_STRIDE;

    float sq = 0.0f;
    for (int i = tid; i < 512; i += 256) {
        float v = __half2float(kv_a[i]);
        sm_kv[i] = v;
        sq += v * v;
    }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if ((tid & 31) == 0) sm_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += sm_red[k];
        sm_red[0] = rsqrtf(tot / 512.0f + HY_RMS_EPS);
    }
    __syncthreads();
    float inv = sm_red[0];
    for (int i = tid; i < 512; i += 256) sm_kv[i] = sm_kv[i] * inv * kv_norm_w[i];
    __syncthreads();

    int warp = tid >> 5, lane = tid & 31;
    if (warp < 2) {
        float v[8];
        int base = warp * 256 + lane * 8;
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = sm_kv[base + r] * signs[lane * 8 + r];
        fwht256_warp(v, lane);
        #pragma unroll
        for (int r = 0; r < 8; ++r) kv_cache_slot[base + r] = __float2half(v[r]);
    }
    if (warp == 2) {
        float freq = powf(rope_theta, -2.0f * (float)lane / (float)HY_QK_ROPE);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = __half2float(kv_a[512 + 2 * lane]);
        float x1 = __half2float(kv_a[512 + 2 * lane + 1]);
        kv_cache_slot[512 + 2 * lane]     = __float2half(x0 * c - x1 * s);
        kv_cache_slot[512 + 2 * lane + 1] = __float2half(x0 * s + x1 * c);
    }
}

// Weight-stationary Q-absorb for NB tokens (reads W_kb ONCE for all NB tokens!)
template <int NB>
__global__ void __launch_bounds__(128) mla_q_absorb_q8_batch_kernel(
    int n_head, const half* __restrict__ q_all, const half* __restrict__ kvb_s0,
    const uint32_t* __restrict__ kvb_u32, half* __restrict__ q_abs_rot) {
    __shared__ float sm_qn[NB][HY_QK_NOPE];
    int h = blockIdx.x, tid = threadIdx.x;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const half* qb = q_all + ((size_t)b * n_head + h) * HY_QK_DIM;
        sm_qn[b][tid] = __half2float(qb[tid]);
        if (tid < HY_QK_NOPE - 128) sm_qn[b][tid + 128] = __half2float(qb[tid + 128]);
    }
    __syncthreads();

    int row_base = h * (HY_QK_NOPE + HY_V_DIM);
    int g = tid >> 5;
    float a0[NB], a1[NB], a2[NB], a3[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; a2[b] = 0.0f; a3[b] = 0.0f; }

    for (int j = 0; j < HY_QK_NOPE; ++j) {
        int r = row_base + j;
        float sc = __half2float(__ldg(kvb_s0 + (size_t)r * 4 + g));
        uint32_t w4 = __ldg(kvb_u32 + (size_t)r * 128 + tid);
        float f0 = (float)(int8_t)(w4 & 0xFF);
        float f1 = (float)(int8_t)((w4 >> 8) & 0xFF);
        float f2 = (float)(int8_t)((w4 >> 16) & 0xFF);
        float f3 = (float)(int8_t)((w4 >> 24) & 0xFF);
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            float qv = sm_qn[b][j] * sc;
            a0[b] = fmaf(qv, f0, a0[b]);
            a1[b] = fmaf(qv, f1, a1[b]);
            a2[b] = fmaf(qv, f2, a2[b]);
            a3[b] = fmaf(qv, f3, a3[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        half2* dst2 = (half2*)(q_abs_rot + ((size_t)b * n_head + h) * HY_KV_RANK);
        dst2[2 * tid + 0] = __float22half2_rn(make_float2(a0[b], a1[b]));
        dst2[2 * tid + 1] = __float22half2_rn(make_float2(a2[b], a3[b]));
    }
}

// Batched causal MLA attention (target layers, SWA or Full) with learnable sink
// Grid = (n_head, B), Block = (256)
__global__ void __launch_bounds__(256) mla_attn_sink_batch_kernel(
    int n_head, const half* __restrict__ q_abs_rot, const half* __restrict__ q_all,
    const half* __restrict__ kv_cache, const float* __restrict__ sinks,
    const int* __restrict__ d_base_pos, int is_swa, half* __restrict__ o_lat_rot) {
    __shared__ float2 sm_qabs[256];
    __shared__ float2 sm_qpe[32];
    __shared__ float sm_red[8];
    int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    sm_qabs[tid] = __half22float2(((const half2*)(q_abs_rot + ((size_t)b * n_head + h) * 512))[tid]);
    if (tid < 32) sm_qpe[tid] = __half22float2(((const half2*)(q_all + ((size_t)b * n_head + h) * 256 + HY_QK_NOPE))[tid]);
    __syncthreads();

    int pos = *d_base_pos + b;
    int t_start = is_swa ? max(0, pos - HY_SWA_WIN + 1) : 0;
    float scale = 0.0625f;
    float m_max = sinks[h];
    float denom = 1.0f;
    float2 o = make_float2(0.0f, 0.0f);
    float2 qa = sm_qabs[tid];
    float2 qp = (tid < 32) ? sm_qpe[tid] : make_float2(0.0f, 0.0f);

    for (int t = t_start; t <= pos; ++t) {
        int slot = is_swa ? (t & (HY_SWA_CAP - 1)) : t;
        const half2* kv2 = (const half2*)(kv_cache + (size_t)slot * HY_KV_STRIDE);
        float2 vf = __half22float2(__ldg(kv2 + tid));
        float dot = fmaf(qa.x, vf.x, qa.y * vf.y);
        if (tid < 32) {
            float2 kp = __half22float2(__ldg(kv2 + 256 + tid));
            dot = fmaf(qp.x, kp.x, fmaf(qp.y, kp.y, dot));
        }
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if ((tid & 31) == 0) sm_red[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) tot += sm_red[k];
            sm_red[0] = tot * scale;
        }
        __syncthreads();
        float s = sm_red[0];
        if (s > m_max) {
            float corr = __expf(m_max - s);
            o.x = fmaf(o.x, corr, vf.x);
            o.y = fmaf(o.y, corr, vf.y);
            denom = denom * corr + 1.0f;
            m_max = s;
        } else {
            float w = __expf(s - m_max);
            denom += w;
            o.x = fmaf(w, vf.x, o.x);
            o.y = fmaf(w, vf.y, o.y);
        }
    }
    float inv_d = 1.0f / denom;
    ((half2*)(o_lat_rot + ((size_t)b * n_head + h) * 512))[tid] = __float22half2_rn(make_float2(o.x * inv_d, o.y * inv_d));
}

// Dual-source causal MLA attention for DFly2.1: attends to target_kv[0 .. base_pos - 1] + draft_kv[0 .. b]
// Grid = (DFLY_NH=32, DFLY_QWIDTH=7), Block = (256)
__global__ void __launch_bounds__(256) dfly_mla_attn_sink_kernel(
    const half* __restrict__ q_abs_rot, const half* __restrict__ q_all,
    const half* __restrict__ target_kv_cache, const half* __restrict__ draft_kv,
    const float* __restrict__ sinks, const int* __restrict__ d_base_pos,
    half* __restrict__ o_lat_rot) {
    __shared__ float2 sm_qabs[256];
    __shared__ float2 sm_qpe[32];
    __shared__ float sm_red[8];
    int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    sm_qabs[tid] = __half22float2(((const half2*)(q_abs_rot + ((size_t)b * DFLY_NH + h) * 512))[tid]);
    if (tid < 32) sm_qpe[tid] = __half22float2(((const half2*)(q_all + ((size_t)b * DFLY_NH + h) * 256 + HY_QK_NOPE))[tid]);
    __syncthreads();

    int ctx_len = *d_base_pos;
    int total_k = ctx_len + b + 1;
    float scale = 0.0625f;
    float m_max = sinks[h];
    float denom = 1.0f;
    float2 o = make_float2(0.0f, 0.0f);
    float2 qa = sm_qabs[tid];
    float2 qp = (tid < 32) ? sm_qpe[tid] : make_float2(0.0f, 0.0f);

    for (int t = 0; t < total_k; ++t) {
        const half2* kv2 = (t < ctx_len)
            ? (const half2*)(target_kv_cache + (size_t)t * HY_KV_STRIDE)
            : (const half2*)(draft_kv + (size_t)(t - ctx_len) * HY_KV_STRIDE);
        float2 vf = __half22float2(__ldg(kv2 + tid));
        float dot = fmaf(qa.x, vf.x, qa.y * vf.y);
        if (tid < 32) {
            float2 kp = __half22float2(__ldg(kv2 + 256 + tid));
            dot = fmaf(qp.x, kp.x, fmaf(qp.y, kp.y, dot));
        }
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if ((tid & 31) == 0) sm_red[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) tot += sm_red[k];
            sm_red[0] = tot * scale;
        }
        __syncthreads();
        float s = sm_red[0];
        if (s > m_max) {
            float corr = __expf(m_max - s);
            o.x = fmaf(o.x, corr, vf.x);
            o.y = fmaf(o.y, corr, vf.y);
            denom = denom * corr + 1.0f;
            m_max = s;
        } else {
            float w = __expf(s - m_max);
            denom += w;
            o.x = fmaf(w, vf.x, o.x);
            o.y = fmaf(w, vf.y, o.y);
        }
    }
    float inv_d = 1.0f / denom;
    ((half2*)(o_lat_rot + ((size_t)b * DFLY_NH + h) * 512))[tid] = __float22half2_rn(make_float2(o.x * inv_d, o.y * inv_d));
}

// Weight-stationary coalesced dp4a V-proj + Gated MLA output for NB tokens!
// Grid = (n_head, 4), Block = (256)
template <int NB>
__global__ void __launch_bounds__(256) mla_v_proj_gate_q8_batch_kernel(
    int n_head, const half* __restrict__ o_lat_rot, const half* __restrict__ kvb_s0,
    const int4* __restrict__ kvb_q4, const half* __restrict__ gate, half* __restrict__ attn_out) {
    __shared__ int4 sm_o4[NB][32];
    __shared__ float sm_osc[NB][4];
    int h = blockIdx.x, by = blockIdx.y, tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;

    // 8 warps quantize 4 tokens in parallel per iteration (2 warps per token -> 256 elems/warp)
    for (int b0 = 0; b0 < NB; b0 += 4) {
        int b = b0 + (warp >> 1);
        int sub = warp & 1;
        if (b < NB) {
            union { int4 v; half h[8]; } ld;
            ld.v = __ldg((const int4*)(o_lat_rot + ((size_t)b * n_head + h) * 512 + sub * 256) + lane);
            float v[8];
            float mx = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) { v[r] = __half2float(ld.h[r]); mx = fmaxf(mx, fabsf(v[r])); }
            #pragma unroll
            for (int m = 8; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
            float sc = fmaxf(mx / 127.0f, 1e-8f);
            float inv = 1.0f / sc;
            if ((lane & 15) == 0) sm_osc[b][sub * 2 + (lane >> 4)] = sc;
            uint32_t w0 = 0, w1 = 0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int q0 = max(-127, min(127, __float2int_rn(v[r] * inv)));
                int q1 = max(-127, min(127, __float2int_rn(v[r + 4] * inv)));
                w0 |= ((uint32_t)(q0 & 0xFF)) << (r * 8);
                w1 |= ((uint32_t)(q1 & 0xFF)) << (r * 8);
            }
            ((int2*)sm_o4[b])[sub * 32 + lane] = make_int2((int)w0, (int)w1);
        }
    }
    __syncthreads();

    int g = lane >> 3;
    int row_head = h * (HY_QK_NOPE + HY_V_DIM) + HY_QK_NOPE;
    int4 xv[NB];
    float xsc[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { xv[b] = sm_o4[b][lane]; xsc[b] = sm_osc[b][g]; }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int j0 = by * 64 + (it * 8 + warp) * 2;
        int r0 = row_head + j0;
        int4 w0 = __ldg(kvb_q4 + (size_t)r0 * 32 + lane);
        int4 w1 = __ldg(kvb_q4 + (size_t)(r0 + 1) * 32 + lane);
        float ws0 = __half2float(__ldg(kvb_s0 + (size_t)r0 * 4 + g));
        float ws1 = __half2float(__ldg(kvb_s0 + (size_t)(r0 + 1) * 4 + g));
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            int d0 = dp4a(w0.x, xv[b].x, dp4a(w0.y, xv[b].y, dp4a(w0.z, xv[b].z, dp4a(w0.w, xv[b].w, 0))));
            int d1 = dp4a(w1.x, xv[b].x, dp4a(w1.y, xv[b].y, dp4a(w1.z, xv[b].z, dp4a(w1.w, xv[b].w, 0))));
            float acc0 = ws0 * xsc[b] * (float)d0;
            float acc1 = ws1 * xsc[b] * (float)d1;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
            }
            if (lane == 0) {
                size_t out_off = ((size_t)b * n_head + h) * HY_V_DIM + j0;
                float g0 = 1.0f / (1.0f + __expf(-__half2float(gate[out_off])));
                float g1 = 1.0f / (1.0f + __expf(-__half2float(gate[out_off + 1])));
                attn_out[out_off]     = __float2half(acc0 * g0);
                attn_out[out_off + 1] = __float2half(acc1 * g1);
            }
        }
    }
}

// ============================================================================
// Batched Router + Deduplicated Half-Warp MoE (Zero wasted lanes on K=1536!)
// ============================================================================
__global__ void hy_router_top16_batch_kernel(
    const float* __restrict__ logits_all, const float* __restrict__ corr_bias,
    int* __restrict__ topk_ids_all, float* __restrict__ topk_w_all) {
    __shared__ float sm_prob[HY_EXPERTS];
    __shared__ float sm_sel[HY_EXPERTS];
    int b = blockIdx.x, tid = threadIdx.x;
    const float* logits = logits_all + (size_t)b * HY_EXPERTS;
    int* topk_ids = topk_ids_all + (size_t)b * HY_TOPK;
    float* topk_w = topk_w_all + (size_t)b * HY_TOPK;

    for (int e = tid; e < HY_EXPERTS; e += 256) {
        float p = 1.0f / (1.0f + __expf(-logits[e]));
        sm_prob[e] = p;
        sm_sel[e] = p + (corr_bias ? corr_bias[e] : 0.0f);
    }
    __syncthreads();
    if (tid == 0) {
        float sum_p = 0.0f;
        for (int k = 0; k < HY_TOPK; ++k) {
            int best_e = 0;
            float best_v = -1e30f;
            for (int e = 0; e < HY_EXPERTS; ++e) {
                if (sm_sel[e] > best_v) { best_v = sm_sel[e]; best_e = e; }
            }
            topk_ids[k] = best_e;
            topk_w[k] = sm_prob[best_e];
            sum_p += sm_prob[best_e];
            sm_sel[best_e] = -1e30f;
        }
        float inv = HY_ROUTED_SC / fmaxf(sum_p, 1e-8f);
        for (int k = 0; k < HY_TOPK; ++k) topk_w[k] *= inv;
    }
}

// Deduplicates B*16 token-expert assignments into unique active experts (takes <1 us, 100% graph-safe)
__global__ void moe_group_unique_kernel(
    int total_slots, const int* __restrict__ topk_ids,
    int* __restrict__ uniq_exp, int* __restrict__ uniq_cnt, int* __restrict__ uniq_slots,
    int* __restrict__ d_n_uniq) {
    __shared__ int sm_pos[HY_EXPERTS];
    __shared__ int sm_cnt[HY_B_MAX * HY_TOPK];
    int tid = threadIdx.x;
    sm_pos[tid] = -1;
    sm_pos[tid + 256] = -1;
    __syncthreads();
    if (tid == 0) {
        int n_u = 0;
        for (int s = 0; s < total_slots; ++s) {
            int e = topk_ids[s];
            int u = sm_pos[e];
            if (u < 0) {
                u = n_u++;
                sm_pos[e] = u;
                uniq_exp[u] = e;
                sm_cnt[u] = 0;
            }
            int c = sm_cnt[u]++;
            uniq_slots[u * HY_B_MAX + c] = s;
        }
        for (int u = 0; u < n_u; ++u) uniq_cnt[u] = sm_cnt[u];
        *d_n_uniq = n_u;
    }
}

// Half-warp (16 lanes) per 2 rows -> 32 rows/block! Zero wasted lanes on K=1536 (n_u32=48 or 96)!
// Reads each unique expert's weights ONCE and computes all cnt (1..MAX_C) routed tokens in registers!
template <int MAX_C>
__global__ void __launch_bounds__(256) moe_mixed_grouped_dp4a_kernel(
    int M, int K, bool per_slot_x,
    const int* __restrict__ uniq_exp, const int* __restrict__ uniq_cnt,
    const int* __restrict__ uniq_slots, const int* __restrict__ d_n_uniq,
    const uint8_t* __restrict__ raw_base,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int2* __restrict__ cb8_i2, float cb8_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    half* __restrict__ out_all) {
    int u = blockIdx.y;
    if (u >= *d_n_uniq) return;

    __shared__ int sm_cb4[256];
    __shared__ int2 sm_cb8[256];
    __shared__ int sm_slots[MAX_C];
    __shared__ int sm_xids[MAX_C];
    int tid = threadIdx.x;
    int expert = uniq_exp[u];
    int cnt = uniq_cnt[u];
    ExpMeta meta = ((const ExpMeta*)raw_base)[expert];
    const uint8_t* ep = raw_base + meta.byte_off;
    int bqt = (int)(meta.qtype & ~TYPE_U8_BIT);

    if (tid < MAX_C) {
        int s = (tid < cnt) ? uniq_slots[u * HY_B_MAX + tid] : 0;
        sm_slots[tid] = s;
        sm_xids[tid] = per_slot_x ? s : (s >> 4);
    }
    if (bqt == TYPE_VQ15) {
        sm_cb8[tid] = __ldg(cb8_i2 + tid);
    } else if (bqt == TYPE_VQ2 || bqt == TYPE_VQ4 || bqt == TYPE_VQ6) {
        sm_cb4[tid] = __ldg(cb4_i1 + tid);
    }
    __syncthreads();

    int hwarp = tid >> 4, hlane = tid & 15;
    int row0 = (blockIdx.x * 16 + hwarp) * 2;
    if (row0 >= M) return;

    int n_groups = K >> 7;
    size_t x4_stride = (size_t)(K >> 4);
    size_t xsc_stride = (size_t)(K >> 8);
    size_t bmax_bytes = ((size_t)M >> 4) * sizeof(half);
    size_t su8_bytes  = (size_t)M * n_groups;

    float acc0[MAX_C], acc1[MAX_C];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) { acc0[c] = 0.0f; acc1[c] = 0.0f; }
    float out_scale = cb4_scale;

    if (bqt == TYPE_VQ15) {
        out_scale = cb8_scale;
        int n_u32 = K >> 5;  // 48 = 3 * 16!
        const half* bmax = (const half*)ep;
        const uint8_t* su8 = ep + bmax_bytes;
        const uint32_t* base_p = (const uint32_t*)(su8 + su8_bytes);
        const uint16_t* sym_p  = (const uint16_t*)((const uint8_t*)base_p + (size_t)M * n_groups * 16);
        out_scale *= __half2float(__ldg(bmax + (row0 >> 4))) * (1.0f / 255.0f);
        const uint8_t* rsu0 = su8 + (size_t)row0 * n_groups;
        const uint32_t* rb0 = base_p + (size_t)row0 * n_u32;
        const uint16_t* ry0 = sym_p  + (size_t)row0 * n_u32;

        for (int idx = hlane; idx < n_u32; idx += 16) {
            uint32_t b4_0 = __ldg(rb0 + idx), b4_1 = __ldg(rb0 + n_u32 + idx);
            uint16_t y4_0 = __ldg(ry0 + idx), y4_1 = __ldg(ry0 + n_u32 + idx);
            float ws0 = (float)__ldg(rsu0 + (idx >> 2));
            float ws1 = (float)__ldg(rsu0 + n_groups + (idx >> 2));
            int w0_p[8], w1_p[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t fl0, fh0, fl1, fh1;
                int2 c0 = sm_cb8[(b4_0 >> (k * 8)) & 255u];
                h8_flips((y4_0 >> (k * 4)) & 15u, fl0, fh0);
                w0_p[2*k]   = (int)((uint32_t)c0.x ^ fl0);
                w0_p[2*k+1] = (int)((uint32_t)c0.y ^ fh0);
                int2 c1 = sm_cb8[(b4_1 >> (k * 8)) & 255u];
                h8_flips((y4_1 >> (k * 4)) & 15u, fl1, fh1);
                w1_p[2*k]   = (int)((uint32_t)c1.x ^ fl1);
                w1_p[2*k+1] = (int)((uint32_t)c1.y ^ fh1);
            }
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < cnt) {
                    int xid = sm_xids[c];
                    const int4* x4 = x_i8_4 + (size_t)xid * x4_stride;
                    float xsc = __ldg(x_scales + (size_t)xid * xsc_stride + (idx >> 3));
                    int4 xa = __ldg(x4 + idx * 2 + 0);
                    int4 xb = __ldg(x4 + idx * 2 + 1);
                    int i0 = dp4a(w0_p[0], xa.x, dp4a(w0_p[1], xa.y, dp4a(w0_p[2], xa.z, dp4a(w0_p[3], xa.w,
                             dp4a(w0_p[4], xb.x, dp4a(w0_p[5], xb.y, dp4a(w0_p[6], xb.z, dp4a(w0_p[7], xb.w, 0))))))));
                    int i1 = dp4a(w1_p[0], xa.x, dp4a(w1_p[1], xa.y, dp4a(w1_p[2], xa.z, dp4a(w1_p[3], xa.w,
                             dp4a(w1_p[4], xb.x, dp4a(w1_p[5], xb.y, dp4a(w1_p[6], xb.z, dp4a(w1_p[7], xb.w, 0))))))));
                    acc0[c] = fmaf(ws0 * xsc, (float)i0, acc0[c]);
                    acc1[c] = fmaf(ws1 * xsc, (float)i1, acc1[c]);
                }
            }
        }
    } else if (bqt == TYPE_VQ2) {
        int n_u32 = K >> 4;  // 96 = 6 * 16!
        const half* bmax = (const half*)ep;
        const uint8_t* su8 = ep + bmax_bytes;
        const uint32_t* i0_p = (const uint32_t*)(su8 + su8_bytes);
        out_scale *= __half2float(__ldg(bmax + (row0 >> 4))) * (1.0f / 255.0f);
        const uint8_t* rsu0 = su8 + (size_t)row0 * n_groups;
        const uint32_t* ri0 = i0_p + (size_t)row0 * n_u32;
        for (int idx = hlane; idx < n_u32; idx += 16) {
            uint32_t a0 = __ldg(ri0 + idx), a1 = __ldg(ri0 + n_u32 + idx);
            int w0x = sm_cb4[a0 & 255], w0y = sm_cb4[(a0 >> 8) & 255], w0z = sm_cb4[(a0 >> 16) & 255], w0w = sm_cb4[a0 >> 24];
            int w1x = sm_cb4[a1 & 255], w1y = sm_cb4[(a1 >> 8) & 255], w1z = sm_cb4[(a1 >> 16) & 255], w1w = sm_cb4[a1 >> 24];
            float ws0 = (float)__ldg(rsu0 + (idx >> 3));
            float ws1 = (float)__ldg(rsu0 + n_groups + (idx >> 3));
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < cnt) {
                    int xid = sm_xids[c];
                    int4 xv = __ldg(x_i8_4 + (size_t)xid * x4_stride + idx);
                    float xsc = __ldg(x_scales + (size_t)xid * xsc_stride + (idx >> 4));
                    int d0 = dp4a(w0x, xv.x, dp4a(w0y, xv.y, dp4a(w0z, xv.z, dp4a(w0w, xv.w, 0))));
                    int d1 = dp4a(w1x, xv.x, dp4a(w1y, xv.y, dp4a(w1z, xv.z, dp4a(w1w, xv.w, 0))));
                    acc0[c] = fmaf(ws0 * xsc, (float)d0, acc0[c]);
                    acc1[c] = fmaf(ws1 * xsc, (float)d1, acc1[c]);
                }
            }
        }
    } else if (bqt == TYPE_VQ4) {
        int n_u32 = K >> 4;
        size_t s_tot = bmax_bytes + su8_bytes;
        const half* bmax0 = (const half*)ep;
        const uint8_t* su0 = ep + bmax_bytes;
        const half* bmax1 = (const half*)(ep + s_tot);
        const uint8_t* su1 = ep + s_tot + bmax_bytes;
        const uint32_t* i0_p = (const uint32_t*)(ep + 2 * s_tot);
        const uint32_t* i1_p = i0_p + (size_t)M * n_u32;
        float bm0 = __half2float(__ldg(bmax0 + (row0 >> 4))) * (1.0f / 255.0f);
        float bm1 = __half2float(__ldg(bmax1 + (row0 >> 4))) * (1.0f / 255.0f);
        const uint8_t* rsu0 = su0 + (size_t)row0 * n_groups;
        const uint8_t* rsu1 = su1 + (size_t)row0 * n_groups;
        const uint32_t* ri0 = i0_p + (size_t)row0 * n_u32;
        const uint32_t* ri1 = i1_p + (size_t)row0 * n_u32;
        for (int idx = hlane; idx < n_u32; idx += 16) {
            uint32_t a0 = __ldg(ri0 + idx), b0 = __ldg(ri1 + idx);
            uint32_t a1 = __ldg(ri0 + n_u32 + idx), b1 = __ldg(ri1 + n_u32 + idx);
            int u0x = sm_cb4[a0 & 255], u0y = sm_cb4[(a0 >> 8) & 255], u0z = sm_cb4[(a0 >> 16) & 255], u0w = sm_cb4[a0 >> 24];
            int v0x = sm_cb4[b0 & 255], v0y = sm_cb4[(b0 >> 8) & 255], v0z = sm_cb4[(b0 >> 16) & 255], v0w = sm_cb4[b0 >> 24];
            int u1x = sm_cb4[a1 & 255], u1y = sm_cb4[(a1 >> 8) & 255], u1z = sm_cb4[(a1 >> 16) & 255], u1w = sm_cb4[a1 >> 24];
            int v1x = sm_cb4[b1 & 255], v1y = sm_cb4[(b1 >> 8) & 255], v1z = sm_cb4[(b1 >> 16) & 255], v1w = sm_cb4[b1 >> 24];
            float s0a = (float)__ldg(rsu0 + (idx >> 3)) * bm0;
            float s0b = (float)__ldg(rsu1 + (idx >> 3)) * bm1;
            float s1a = (float)__ldg(rsu0 + n_groups + (idx >> 3)) * bm0;
            float s1b = (float)__ldg(rsu1 + n_groups + (idx >> 3)) * bm1;
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < cnt) {
                    int xid = sm_xids[c];
                    int4 xv = __ldg(x_i8_4 + (size_t)xid * x4_stride + idx);
                    float xsc = __ldg(x_scales + (size_t)xid * xsc_stride + (idx >> 4));
                    int d0a = dp4a(u0x, xv.x, dp4a(u0y, xv.y, dp4a(u0z, xv.z, dp4a(u0w, xv.w, 0))));
                    int d0b = dp4a(v0x, xv.x, dp4a(v0y, xv.y, dp4a(v0z, xv.z, dp4a(v0w, xv.w, 0))));
                    int d1a = dp4a(u1x, xv.x, dp4a(u1y, xv.y, dp4a(u1z, xv.z, dp4a(u1w, xv.w, 0))));
                    int d1b = dp4a(v1x, xv.x, dp4a(v1y, xv.y, dp4a(v1z, xv.z, dp4a(v1w, xv.w, 0))));
                    acc0[c] = fmaf(s0a * xsc, (float)d0a, fmaf(s0b * xsc, (float)d0b, acc0[c]));
                    acc1[c] = fmaf(s1a * xsc, (float)d1a, fmaf(s1b * xsc, (float)d1b, acc1[c]));
                }
            }
        }
    } else if (bqt == TYPE_VQ6) {
        int n_u32 = K >> 4;
        size_t s_tot = bmax_bytes + su8_bytes;
        const half* bmax0 = (const half*)ep;
        const uint8_t* su0 = ep + bmax_bytes;
        const half* bmax1 = (const half*)(ep + s_tot);
        const uint8_t* su1 = ep + s_tot + bmax_bytes;
        const half* bmax2 = (const half*)(ep + 2 * s_tot);
        const uint8_t* su2 = ep + 2 * s_tot + bmax_bytes;
        const uint32_t* i0_p = (const uint32_t*)(ep + 3 * s_tot);
        const uint32_t* i1_p = i0_p + (size_t)M * n_u32;
        const uint32_t* i2_p = i1_p + (size_t)M * n_u32;
        float bm0 = __half2float(__ldg(bmax0 + (row0 >> 4))) * (1.0f / 255.0f);
        float bm1 = __half2float(__ldg(bmax1 + (row0 >> 4))) * (1.0f / 255.0f);
        float bm2 = __half2float(__ldg(bmax2 + (row0 >> 4))) * (1.0f / 255.0f);
        const uint8_t* rsu0 = su0 + (size_t)row0 * n_groups;
        const uint8_t* rsu1 = su1 + (size_t)row0 * n_groups;
        const uint8_t* rsu2 = su2 + (size_t)row0 * n_groups;
        const uint32_t* ri0 = i0_p + (size_t)row0 * n_u32;
        const uint32_t* ri1 = i1_p + (size_t)row0 * n_u32;
        const uint32_t* ri2 = i2_p + (size_t)row0 * n_u32;
        for (int idx = hlane; idx < n_u32; idx += 16) {
            uint32_t a0 = __ldg(ri0 + idx), b0 = __ldg(ri1 + idx), c0 = __ldg(ri2 + idx);
            uint32_t a1 = __ldg(ri0 + n_u32 + idx), b1 = __ldg(ri1 + n_u32 + idx), c1 = __ldg(ri2 + n_u32 + idx);
            float s0a = (float)__ldg(rsu0 + (idx >> 3)) * bm0;
            float s0b = (float)__ldg(rsu1 + (idx >> 3)) * bm1;
            float s0c = (float)__ldg(rsu2 + (idx >> 3)) * bm2;
            float s1a = (float)__ldg(rsu0 + n_groups + (idx >> 3)) * bm0;
            float s1b = (float)__ldg(rsu1 + n_groups + (idx >> 3)) * bm1;
            float s1c = (float)__ldg(rsu2 + n_groups + (idx >> 3)) * bm2;
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < cnt) {
                    int xid = sm_xids[c];
                    int4 xv = __ldg(x_i8_4 + (size_t)xid * x4_stride + idx);
                    float xsc = __ldg(x_scales + (size_t)xid * xsc_stride + (idx >> 4));
                    int d0a = dp4a(sm_cb4[a0 & 255], xv.x, dp4a(sm_cb4[(a0 >> 8) & 255], xv.y, dp4a(sm_cb4[(a0 >> 16) & 255], xv.z, dp4a(sm_cb4[a0 >> 24], xv.w, 0))));
                    int d0b = dp4a(sm_cb4[b0 & 255], xv.x, dp4a(sm_cb4[(b0 >> 8) & 255], xv.y, dp4a(sm_cb4[(b0 >> 16) & 255], xv.z, dp4a(sm_cb4[b0 >> 24], xv.w, 0))));
                    int d0c = dp4a(sm_cb4[c0 & 255], xv.x, dp4a(sm_cb4[(c0 >> 8) & 255], xv.y, dp4a(sm_cb4[(c0 >> 16) & 255], xv.z, dp4a(sm_cb4[c0 >> 24], xv.w, 0))));
                    int d1a = dp4a(sm_cb4[a1 & 255], xv.x, dp4a(sm_cb4[(a1 >> 8) & 255], xv.y, dp4a(sm_cb4[(a1 >> 16) & 255], xv.z, dp4a(sm_cb4[a1 >> 24], xv.w, 0))));
                    int d1b = dp4a(sm_cb4[b1 & 255], xv.x, dp4a(sm_cb4[(b1 >> 8) & 255], xv.y, dp4a(sm_cb4[(b1 >> 16) & 255], xv.z, dp4a(sm_cb4[b1 >> 24], xv.w, 0))));
                    int d1c = dp4a(sm_cb4[c1 & 255], xv.x, dp4a(sm_cb4[(c1 >> 8) & 255], xv.y, dp4a(sm_cb4[(c1 >> 16) & 255], xv.z, dp4a(sm_cb4[c1 >> 24], xv.w, 0))));
                    acc0[c] = fmaf(s0a * xsc, (float)d0a, fmaf(s0b * xsc, (float)d0b, fmaf(s0c * xsc, (float)d0c, acc0[c])));
                    acc1[c] = fmaf(s1a * xsc, (float)d1a, fmaf(s1b * xsc, (float)d1b, fmaf(s1c * xsc, (float)d1c, acc1[c])));
                }
            }
        }
    } else if (bqt == TYPE_Q8) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        const half* s0_p = (const half*)ep;
        const int4* q_p = (const int4*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs0 = s0_p + (size_t)row0 * n_groups;
        const int4* rq0 = q_p + (size_t)row0 * n_u32;
        for (int idx = hlane; idx < n_u32; idx += 16) {
            int4 w0 = __ldg(rq0 + idx), w1 = __ldg(rq0 + n_u32 + idx);
            float ws0 = __half2float(__ldg(rs0 + (idx >> 3)));
            float ws1 = __half2float(__ldg(rs0 + n_groups + (idx >> 3)));
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < cnt) {
                    int xid = sm_xids[c];
                    int4 xv = __ldg(x_i8_4 + (size_t)xid * x4_stride + idx);
                    float xsc = __ldg(x_scales + (size_t)xid * xsc_stride + (idx >> 4));
                    int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
                    int d1 = dp4a(w1.x, xv.x, dp4a(w1.y, xv.y, dp4a(w1.z, xv.z, dp4a(w1.w, xv.w, 0))));
                    acc0[c] = fmaf(ws0 * xsc, (float)d0, acc0[c]);
                    acc1[c] = fmaf(ws1 * xsc, (float)d1, acc1[c]);
                }
            }
        }
    } else if (bqt == TYPE_BF16) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        const uint2* rw0 = (const uint2*)ep + (size_t)row0 * (K >> 2);
        const uint2* rw1 = rw0 + (K >> 2);
        for (int idx = hlane; idx < n_u32; idx += 16) {
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < cnt) {
                    int xid = sm_xids[c];
                    int4 xv = __ldg(x_i8_4 + (size_t)xid * x4_stride + idx);
                    float xsc = __ldg(x_scales + (size_t)xid * xsc_stride + (idx >> 4));
                    acc0[c] = fmaf(xsc, bf16_dot16(rw0 + idx * 4, xv), acc0[c]);
                    acc1[c] = fmaf(xsc, bf16_dot16(rw1 + idx * 4, xv), acc1[c]);
                }
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        if (c < cnt) {
            #pragma unroll
            for (int m = 8; m > 0; m >>= 1) {
                acc0[c] += __shfl_xor_sync(0xffffffffu, acc0[c], m);
                acc1[c] += __shfl_xor_sync(0xffffffffu, acc1[c], m);
            }
            if (hlane == 0) {
                half* dst = out_all + (size_t)sm_slots[c] * M;
                dst[row0] = __float2half(acc0[c] * out_scale);
                dst[row0 + 1] = __float2half(acc1[c] * out_scale);
            }
        }
    }
}

__global__ void moe_weighted_sum_batch_kernel(
    const half* __restrict__ dn_all, const float* __restrict__ topk_w_all, half* __restrict__ out_all) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= HY_MOE_LAT) return;
    const half* dn = dn_all + (size_t)b * HY_TOPK * HY_MOE_LAT;
    const float* tw = topk_w_all + (size_t)b * HY_TOPK;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < HY_TOPK; ++k) acc = fmaf(tw[k], __half2float(dn[(size_t)k * HY_MOE_LAT + d]), acc);
    out_all[(size_t)b * HY_MOE_LAT + d] = __float2half(acc);
}

__global__ void swiglu_rht256_i8_batch_kernel(
    int D, const half* __restrict__ g_all, const half* __restrict__ u_all, const float* __restrict__ signs,
    int2* __restrict__ out_i8_all, float* __restrict__ out_sc_all) {
    int blk = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int nblk = D >> 8;
    int base = b * D + blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float g = __half2float(g_all[base + r]);
        float u = __half2float(u_all[base + r]);
        v[r] = ((g / (1.0f + __expf(-g))) * u) * signs[lane * 8 + r];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8_all + (size_t)b * nblk * 32, out_sc_all + (size_t)b * nblk);
}

__global__ void add_vec_batch_kernel(
    const half* __restrict__ a, const half* __restrict__ b, int n, half* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
}

__global__ void argmax_batch_stage1_kernel(
    const float* __restrict__ x_all, int V, float* __restrict__ b_val_all, int* __restrict__ b_idx_all) {
    __shared__ float sv[8];
    __shared__ int si[8];
    int b = blockIdx.y, tid = threadIdx.x;
    const float* x = x_all + (size_t)b * V;
    float best_v = -1e38f;
    int best_i = 0;
    for (int idx = blockIdx.x * 256 + tid; idx < V; idx += gridDim.x * 256) {
        float v = x[idx];
        if (v > best_v) { best_v = v; best_i = idx; }
    }
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0]; int mi = si[0];
        for (int k = 1; k < 8; ++k) {
            if (sv[k] > mv || (sv[k] == mv && si[k] < mi)) { mv = sv[k]; mi = si[k]; }
        }
        b_val_all[b * 256 + blockIdx.x] = mv;
        b_idx_all[b * 256 + blockIdx.x] = mi;
    }
}

__global__ void argmax_batch_stage2_kernel(
    const float* __restrict__ b_val_all, const int* __restrict__ b_idx_all, int* __restrict__ out_all) {
    __shared__ float sv[8];
    __shared__ int si[8];
    int b = blockIdx.x, tid = threadIdx.x;
    float best_v = b_val_all[b * 256 + tid];
    int best_i = b_idx_all[b * 256 + tid];
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0]; int mi = si[0];
        for (int k = 1; k < 8; ++k) {
            if (sv[k] > mv || (sv[k] == mv && si[k] < mi)) { mv = sv[k]; mi = si[k]; }
        }
        out_all[b] = mi;
    }
}

// ============================================================================
// DFly2.1 Specific Kernels: Init Block, MTP Fuse012, Q8 OutProj, Fused LC+Argmax
// ============================================================================
__global__ void dfly_init_block_ids_kernel(const int* __restrict__ d_anchor_id, int* __restrict__ d_block_ids, int* __restrict__ d_verify_ids) {
    int tid = threadIdx.x;
    if (tid == 0) {
        int anc = *d_anchor_id;
        d_block_ids[0] = anc;
        d_verify_ids[0] = anc;
    } else if (tid < DFLY_QWIDTH) {
        d_block_ids[tid] = DFLY_MASK_ID;
    }
}

// Concat [rmsnorm(a, wa), rmsnorm(b, wb)] -> out[6144] (for MTPFusion [enorm, hnorm] and LogitCorrection [hnorm, enorm])
__global__ void rmsnorm_concat2_kernel(
    const half* __restrict__ a, const float* __restrict__ wa,
    const half* __restrict__ b, const float* __restrict__ wb,
    half* __restrict__ out_6144) {
    __shared__ float smem[8];
    int which = blockIdx.x, tid = threadIdx.x;  // block 0 -> a, block 1 -> b
    const half* src = (which == 0) ? a : b;
    const float* w  = (which == 0) ? wa : wb;
    half* dst = out_6144 + which * HY_H;
    float sq = 0.0f;
    for (int i = tid; i < HY_H; i += 256) { float v = __half2float(src[i]); sq += v * v; }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float)HY_H + HY_RMS_EPS);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < HY_H; i += 256) dst[i] = __float2half(__half2float(src[i]) * inv * w[i]);
}

// MTPFusion fuse012: df_h[0] += gate * fused; df_h[1] += gate1 * fused; df_h[2] += gate2 * fused
__global__ void dfly_fuse012_add_kernel(
    half* __restrict__ df_h, const half* __restrict__ fused,
    const float* __restrict__ g0, const float* __restrict__ g1, const float* __restrict__ g2) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= HY_H) return;
    float f = __half2float(fused[d]);
    df_h[0 * HY_H + d] = __float2half(__half2float(df_h[0 * HY_H + d]) + g0[d] * f);
    df_h[1 * HY_H + d] = __float2half(__half2float(df_h[1 * HY_H + d]) + g1[d] * f);
    df_h[2 * HY_H + d] = __float2half(__half2float(df_h[2 * HY_H + d]) + g2[d] * f);
}

// On-the-fly unrotated Group-128 Q8 quantization for logit_correction.out_proj [120832, 128] FP16 -> 15.7 MB
// Grid = ((M + 15) / 16), Block = (256 = 16 half-warps, 1 half-warp per row)
__global__ void fp16_to_q8_unrot128_kernel(
    int M, const half* __restrict__ w_f16, half* __restrict__ out_s0, int2* __restrict__ out_q_i2) {
    int hwarp = threadIdx.x >> 4, hlane = threadIdx.x & 15;
    int row = blockIdx.x * 16 + hwarp;
    int r_clamped = min(row, M - 1);
    union { int4 v; half h[8]; } ld;
    ld.v = __ldg((const int4*)(w_f16 + (size_t)r_clamped * 128) + hlane);
    float v[8];
    float mx = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) { v[r] = __half2float(ld.h[r]); mx = fmaxf(mx, fabsf(v[r])); }
    #pragma unroll
    for (int m = 8; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    if (row >= M) return;
    half sc_h = __float2half(fmaxf(mx / 127.0f, 1e-6f));
    float inv = 1.0f / fmaxf(__half2float(sc_h), 1e-6f);
    if (hlane == 0) out_s0[row] = sc_h;
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int q0 = max(-127, min(127, __float2int_rn(v[r] * inv)));
        int q1 = max(-127, min(127, __float2int_rn(v[r + 4] * inv)));
        w0 |= ((uint32_t)(q0 & 0xFF)) << (r * 8);
        w1 |= ((uint32_t)(q1 & 0xFF)) << (r * 8);
    }
    out_q_i2[(size_t)row * 16 + hlane] = make_int2((int)w0, (int)w1);
}

// Scale low[128] by slot_scale[step] and quantize to INT8 (8 x int4 + 1 scale)
__global__ void dfly_lc_low_quant_kernel(
    const half* __restrict__ low_128, const float* __restrict__ slot_scale, int step,
    int2* __restrict__ out_i8, float* __restrict__ out_sc) {
    int lane = threadIdx.x;  // 16 threads
    float ss = slot_scale ? slot_scale[step] : 1.0f;
    float v[8];
    float mx = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        v[r] = __half2float(low_128[lane * 8 + r]) * ss;
        mx = fmaxf(mx, fabsf(v[r]));
    }
    #pragma unroll
    for (int m = 8; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0x0000ffffu, mx, m));
    float sc = fmaxf(mx / 127.0f, 1e-8f);
    float inv = 1.0f / sc;
    if (lane == 0) *out_sc = sc;
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int q0 = max(-127, min(127, __float2int_rn(v[r] * inv)));
        int q1 = max(-127, min(127, __float2int_rn(v[r + 4] * inv)));
        w0 |= ((uint32_t)(q0 & 0xFF)) << (r * 8);
        w1 |= ((uint32_t)(q1 & 0xFF)) << (r * 8);
    }
    out_i8[lane] = make_int2((int)w0, (int)w1);
}

// Fused LogitCorrection out_proj Q8 [V, 128] @ low_i8[128] + base_logits[step][v] + Stage-1 Argmax!
// Grid = (256), Block = (256 = 8 warps x 4 rows/warp = 32 rows per iteration, 8 lanes per row!)
__global__ void __launch_bounds__(256) dfly_lc_add_argmax_stage1_kernel(
    int V, const float* __restrict__ base_logits,
    const half* __restrict__ out_s0, const int4* __restrict__ out_q4,
    const int4* __restrict__ low_i8_4, const float* __restrict__ low_sc_p,
    float* __restrict__ b_val, int* __restrict__ b_idx) {
    __shared__ int4 sm_low[8];
    __shared__ float sm_sc;
    __shared__ float sv[8];
    __shared__ int si[8];
    int tid = threadIdx.x;
    if (tid < 8) sm_low[tid] = low_i8_4[tid];
    if (tid == 0) sm_sc = *low_sc_p;
    __syncthreads();

    int warp = tid >> 5, lane = tid & 31;
    int sub = lane >> 3;     // 0..3 (which of 4 rows this lane works on)
    int lk  = lane & 7;      // 0..7 (which int4 of 8 along K=128)
    int4 xv = sm_low[lk];
    float xsc = sm_sc;

    float best_v = -1e38f;
    int best_i = 0;
    int stride = gridDim.x * 32;
    for (int v0 = blockIdx.x * 32 + warp * 4; v0 < V; v0 += stride) {
        int v = v0 + sub;
        int d = 0;
        if (v < V) {
            int4 wv = __ldg(out_q4 + (size_t)v * 8 + lk);
            d = dp4a(wv.x, xv.x, dp4a(wv.y, xv.y, dp4a(wv.z, xv.z, dp4a(wv.w, xv.w, 0))));
        }
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) d += __shfl_xor_sync(0xffffffffu, d, m);
        if (lk == 0 && v < V) {
            float logit = base_logits[v] + __half2float(__ldg(out_s0 + v)) * xsc * (float)d;
            if (logit > best_v) { best_v = logit; best_i = v; }
        }
    }

    // Reduce across warp (only lk==0 lanes have candidates, others have -1e38f)
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0]; int mi = si[0];
        for (int k = 1; k < 8; ++k) {
            if (sv[k] > mv || (sv[k] == mv && si[k] < mi)) { mv = sv[k]; mi = si[k]; }
        }
        b_val[blockIdx.x] = mv;
        b_idx[blockIdx.x] = mi;
    }
}
