// Gated Delta Rule v2: 1 CTA per V-head, 512 threads = 4 dk-quarters x 128 dv; 32 static registers per thread.
__global__ void __launch_bounds__(512) gated_delta_rule2_kernel(
    const half* __restrict__ qkv, const half* __restrict__ z,
    const float* __restrict__ a_proj, const float* __restrict__ b_proj,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, const float* __restrict__ norm_w,
    float eps, float* __restrict__ state, half* __restrict__ out) {
    int vh = blockIdx.x, kh = vh >> 1;
    int tid = threadIdx.x, dv = tid & 127, part = tid >> 7;   // part 0..3 -> dk [part*32, part*32+32)
    __shared__ float sq[128], sk[128], red[16], pkv[4][128], po[4][128];
    int warp = tid >> 5, lane = tid & 31;
    // q/k L2 norms (threads 0..127 hold one element each)
    if (part == 0) {
        float qv = __half2float(qkv[kh * 128 + dv]);
        float kv = __half2float(qkv[2048 + kh * 128 + dv]);
        float q2 = qv * qv, k2 = kv * kv;
        for (int m = 16; m > 0; m >>= 1) { q2 += __shfl_xor_sync(0xffffffffu, q2, m); k2 += __shfl_xor_sync(0xffffffffu, k2, m); }
        if (lane == 0) { red[warp] = q2; red[4 + warp] = k2; }
        sq[dv] = qv; sk[dv] = kv;
    }
    __syncthreads();
    if (part == 0) {
        float q_inv = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f) * 0.0883883476f;
        float k_inv = rsqrtf(red[4] + red[5] + red[6] + red[7] + 1e-6f);
        sq[dv] *= q_inv; sk[dv] *= k_inv;
    }
    float beta = 1.0f / (1.0f + __expf(-b_proj[vh]));
    float ax = a_proj[vh] + dt_bias[vh];
    float sp = (ax > 20.0f) ? ax : log1pf(__expf(ax));
    float decay = __expf(-__expf(A_log[vh]) * sp);
    float* S = state + (size_t)vh * 128 * 128 + (size_t)(part * 32) * 128 + dv;
    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) s_reg[i] = S[i * 128];
    __syncthreads();
    float kv_mem = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) { s_reg[i] *= decay; kv_mem = fmaf(s_reg[i], sk[part * 32 + i], kv_mem); }
    pkv[part][dv] = kv_mem;
    __syncthreads();
    float vv = __half2float(qkv[4096 + vh * 128 + dv]);
    float delta = (vv - (pkv[0][dv] + pkv[1][dv] + pkv[2][dv] + pkv[3][dv])) * beta;
    float o_val = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) { float s = fmaf(sk[part * 32 + i], delta, s_reg[i]); S[i * 128] = s; o_val = fmaf(s, sq[part * 32 + i], o_val); }
    po[part][dv] = o_val;
    __syncthreads();
    if (part == 0) {
        float o = po[0][dv] + po[1][dv] + po[2][dv] + po[3][dv];
        float o2 = o * o;
        for (int m = 16; m > 0; m >>= 1) o2 += __shfl_xor_sync(0xffffffffu, o2, m);
        if (lane == 0) red[8 + warp] = o2;
        asm volatile("bar.sync 1, 128;");
        float rms_inv = rsqrtf((red[8] + red[9] + red[10] + red[11]) / 128.0f + eps);
        float zv = __half2float(z[vh * 128 + dv]);
        float g = 1.0f / (1.0f + __expf(-zv));
        out[vh * 128 + dv] = __float2half(o * rms_inv * norm_w[dv] * g);
    }
}
