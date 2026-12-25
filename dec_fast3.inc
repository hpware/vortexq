#pragma once
// Pure-win B=1 decode fusions for VortexQ Qwen4-35B-A3B:
// 1. Fused qwen4_group_rmsnorm + rht256_i8 (eliminates 81 rht256_i8_kernel launches/tok)
// 2. Fused hc_mix + rht256_i8 (eliminates 81 rht256_i8_kernel launches/tok)
// 3. Fused moe_combine + hc_inject_add (eliminates 40 hc_inject_add launches + d_y round-trip/tok)
// 4. Fused hc_inject_add + qwen4_group_rmsnorm + rht256_i8 (eliminates 40 more kernels + d_hc round-trip/tok)
// 5. Vectorized int4 hc_inject_weights2_kernel + fused fp16_gemv_ab_kernel (eliminates 30 kernels/tok)

// 1. Fused qwen4_group_rmsnorm (4 streams x 2048) + rht256_i8 (32 blocks total)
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

// 4. Fused hc_inject_add + qwen4_group_rmsnorm + rht256_i8 (attn out -> MLP HC input in ONE kernel!)
__global__ void __launch_bounds__(256) hc_inject_add_rmsnorm_rht256_i8_kernel(
    half* __restrict__ hc, const half* __restrict__ y, const float* __restrict__ inj,
    const float* __restrict__ weight, float eps, const float* __restrict__ signs,
    half* __restrict__ out_hn, int2* __restrict__ out_i8, float* __restrict__ out_sc) {
    int g = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    half* hcg = hc + g * Q4_H;
    const float* wg = weight + g * Q4_H;
    half* yg = out_hn + g * Q4_H;
    float inj_g = inj[g];

    int base = warp * 256 + lane * 8;
    float xv[8], ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        half nh = __float2half(__half2float(hcg[base + j]) + inj_g * __half2float(y[base + j]));
        hcg[base + j] = nh;
        float val = __half2float(nh);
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

// 2. Fused hc_mix + rht256_i8 (exact 0.25f scale! writes d_x AND d_x_i8/d_x_sc)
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

// 5a. Vectorized int4 (8x half) hc_inject_weights2_kernel
__global__ void __launch_bounds__(256) hc_inject_weights2_kernel(
    const half* __restrict__ hn, const half* __restrict__ inj_w, float* __restrict__ inj_out) {
    __shared__ float smem[8];
    int s = blockIdx.x, tid = threadIdx.x;
    const int4* w4 = reinterpret_cast<const int4*>(inj_w + s * Q4_HCH);
    const int4* h4 = reinterpret_cast<const int4*>(hn);
    float acc = 0.0f;
    #pragma unroll 4
    for (int idx = tid; idx < Q4_HCH / 8; idx += 256) {
        int4 wv = __ldg(w4 + idx);
        int4 hv = __ldg(h4 + idx);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        const half2* hh = reinterpret_cast<const half2*>(&hv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __half22float2(wh[k]), hf = __half22float2(hh[k]);
            acc = fmaf(wf.x, hf.x, fmaf(wf.y, hf.y, acc));
        }
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if ((tid & 31) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        inj_out[s] = 2.0f / (1.0f + __expf(-tot * 0.25f));
    }
}

// 5b. Fused la_in_a + la_in_b (32+32 rows x 2048) with int4 loads: grid=8, block=256 (eliminates 30 kernels/tok!)
__global__ void __launch_bounds__(256) fp16_gemv_ab_kernel(
    const half* __restrict__ Wa, const half* __restrict__ Wb,
    const half* __restrict__ x, float* __restrict__ out_ab) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + warp;  // 0..63 (0..31 = Wa, 32..63 = Wb)
    const half* W = (r < 32) ? (Wa + (size_t)r * Q4_H) : (Wb + (size_t)(r - 32) * Q4_H);
    const int4* w4 = reinterpret_cast<const int4*>(W);
    const int4* x4 = reinterpret_cast<const int4*>(x);
    float acc = 0.0f;
    #pragma unroll 4
    for (int idx = lane; idx < Q4_H / 8; idx += 32) {
        int4 wv = __ldg(w4 + idx), xv = __ldg(x4 + idx);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __half22float2(wh[k]), xf = __half22float2(xh[k]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) out_ab[r] = acc;
}
