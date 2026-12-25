// Top-8 router, one warp per token (grid = B, block = 32). Same selection rule as moe_topk8_router_kernel
// (largest prob, lowest index on ties); softmax sum and max reduced across the warp.
__global__ void __launch_bounds__(32) moe_topk8_router2_kernel(
    const float* __restrict__ logits_all, int* __restrict__ topk_ids_all, float* __restrict__ topk_w_all) {
    int b = blockIdx.x, lane = threadIdx.x;
    const float* lg = logits_all + (size_t)b * 256;
    float e[8];
    float4 a0 = reinterpret_cast<const float4*>(lg)[lane * 2], a1 = reinterpret_cast<const float4*>(lg)[lane * 2 + 1];
    e[0] = a0.x; e[1] = a0.y; e[2] = a0.z; e[3] = a0.w; e[4] = a1.x; e[5] = a1.y; e[6] = a1.z; e[7] = a1.w;
    float mx = e[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, e[i]);
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { e[i] = expf(e[i] - mx); s += e[i]; }
    for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    float wk[Q4_TOPK]; int ik[Q4_TOPK]; float sum_top = 0.0f;
    #pragma unroll
    for (int k = 0; k < Q4_TOPK; ++k) {
        float bv = -1.0f; int bi = 0x7fffffff;
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (e[i] > bv) { bv = e[i]; bi = lane * 8 + i; }
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, m); int oi = __shfl_xor_sync(0xffffffffu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (lane * 8 + i == bi) e[i] = -2.0f;
        ik[k] = bi; wk[k] = bv / s; sum_top += wk[k];
    }
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < Q4_TOPK; ++k) { topk_ids_all[b * Q4_TOPK + k] = ik[k]; topk_w_all[b * Q4_TOPK + k] = wk[k] / fmaxf(sum_top, 1e-8f); }
    }
}

// Group (token, slot) pairs by expert: 1 CTA of 256 threads (thread e owns expert e). Same outputs as
// moe_group_experts_kernel (experts ascending, pairs ascending within an expert).
__global__ void __launch_bounds__(256) moe_group_experts2_kernel(
    int B, const int* __restrict__ topk_ids_all,
    int* __restrict__ u_exp, int* __restrict__ u_off, int* __restrict__ u_cnt,
    int* __restrict__ g_bs, int* __restrict__ d_n_unique) {
    __shared__ int ids[PF_MAX_B * Q4_TOPK];
    __shared__ int wsum[8], wnz[8];
    int e = threadIdx.x, total = B * Q4_TOPK, lane = e & 31, warp = e >> 5;
    for (int i = e; i < total; i += 256) ids[i] = topk_ids_all[i];
    __syncthreads();
    int cnt = 0;
    for (int i = 0; i < total; ++i) cnt += (ids[i] == e);
    int nz = cnt > 0;
    // block exclusive scans of cnt and nz (ascending e)
    int c = cnt, z = nz;
    for (int m = 1; m < 32; m <<= 1) { int oc = __shfl_up_sync(0xffffffffu, c, m), oz = __shfl_up_sync(0xffffffffu, z, m); if (lane >= m) { c += oc; z += oz; } }
    if (lane == 31) { wsum[warp] = c; wnz[warp] = z; }
    __syncthreads();
    int bc = 0, bz = 0;
    for (int w = 0; w < warp; ++w) { bc += wsum[w]; bz += wnz[w]; }
    int off = bc + c - cnt, pos = bz + z - nz;
    if (nz) {
        u_exp[pos] = e; u_off[pos] = off; u_cnt[pos] = cnt;
        int o = off;
        for (int i = 0; i < total; ++i) if (ids[i] == e) g_bs[o++] = i;
    }
    if (e == 255) *d_n_unique = bz + z;
}
