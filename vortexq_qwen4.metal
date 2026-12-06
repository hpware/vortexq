#include <metal_stdlib>
using namespace metal;

constant int Q4_H = 2048;
constant int Q4_HC = 4;
constant int Q4_HCH = 8192;
constant int Q4_HC_LR = 256;
constant int Q4_LA_QKV = 8192;
constant int Q4_LA_V = 4096;
constant int Q4_LA_VH = 32;
constant int Q4_SA_NH = 16;
constant int Q4_SA_NKV = 2;
constant int Q4_SA_D = 256;
constant int Q4_SA_ROPE_D = 64;
constant int Q4_E = 256;
constant int Q4_TOPK = 8;
constant int Q4_MOE_I = 512;
// Max tokens per batched prefill launch (keeps per-thread accumulators in regs)
#define Q4_PF_MAX_B 16

// ============================================================================
// Pure-register H8 symmetry sign-flip masks for VQ15 in native FP16 (half4)
// Flipping any FP16 lane's sign is a single XOR with 0x8000!
//
// Precomputed 16-entry LUT (sym = 3 pattern bits | 1 sign bit) -> 8 lane masks,
// so the old 8x popcount() chain (16 ALU ops per lookup) is 2 constant loads.
//   mask[j] = (neg ^ parity(row & j)) << 15,  row = sym & 7, neg = sym >> 3
// ============================================================================
constant ushort4 kH8MaskLo[16] = {
    ushort4(0x0000u, 0x0000u, 0x0000u, 0x0000u),
    ushort4(0x0000u, 0x8000u, 0x0000u, 0x8000u),
    ushort4(0x0000u, 0x0000u, 0x8000u, 0x8000u),
    ushort4(0x0000u, 0x8000u, 0x8000u, 0x0000u),
    ushort4(0x0000u, 0x0000u, 0x0000u, 0x0000u),
    ushort4(0x0000u, 0x8000u, 0x0000u, 0x8000u),
    ushort4(0x0000u, 0x0000u, 0x8000u, 0x8000u),
    ushort4(0x0000u, 0x8000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x8000u, 0x8000u),
    ushort4(0x8000u, 0x0000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x0000u, 0x0000u),
    ushort4(0x8000u, 0x0000u, 0x0000u, 0x8000u),
    ushort4(0x8000u, 0x8000u, 0x8000u, 0x8000u),
    ushort4(0x8000u, 0x0000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x0000u, 0x0000u),
    ushort4(0x8000u, 0x0000u, 0x0000u, 0x8000u)
};

constant ushort4 kH8MaskHi[16] = {
    ushort4(0x0000u, 0x0000u, 0x0000u, 0x0000u),
    ushort4(0x0000u, 0x8000u, 0x0000u, 0x8000u),
    ushort4(0x0000u, 0x0000u, 0x8000u, 0x8000u),
    ushort4(0x0000u, 0x8000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x8000u, 0x8000u),
    ushort4(0x8000u, 0x0000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x0000u, 0x0000u),
    ushort4(0x8000u, 0x0000u, 0x0000u, 0x8000u),
    ushort4(0x8000u, 0x8000u, 0x8000u, 0x8000u),
    ushort4(0x8000u, 0x0000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x0000u, 0x0000u),
    ushort4(0x8000u, 0x0000u, 0x0000u, 0x8000u),
    ushort4(0x0000u, 0x0000u, 0x0000u, 0x0000u),
    ushort4(0x0000u, 0x8000u, 0x0000u, 0x8000u),
    ushort4(0x0000u, 0x0000u, 0x8000u, 0x8000u),
    ushort4(0x0000u, 0x8000u, 0x8000u, 0x0000u)
};

inline void h8_sign_masks_f16(uint sym, thread ushort4& ml, thread ushort4& mh) {
    uint s = sym & 15u;
    ml = kH8MaskLo[s];
    mh = kH8MaskHi[s];
}

inline half4 flip_h4(half4 c, ushort4 mask) {
    return as_type<half4>(as_type<ushort4>(c) ^ mask);
}

inline float h4_sum(half4 v) {
    return float(v.x) + float(v.y) + float(v.z) + float(v.w);
}

// 256-point Walsh-Hadamard Transform across 32 threads (8 floats/thread)
inline void fwht256_8(thread float v[8], uint lane) {
    float a, b;
    a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
    a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
    a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;

    a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
    a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
    a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;

    a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
    a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
    a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
    a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;

    for (uint s = 1; s < 32; s <<= 1) {
        bool hi = (lane & s) != 0;
        for (int i = 0; i < 8; ++i) {
            float p = simd_shuffle_xor(v[i], s);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;  // 1 / sqrt(256)
}

inline void store_block_h4(thread float v[8], uint lane, device half4* out_h4, uint blk) {
    out_h4[blk * 64 + lane * 2 + 0] = half4(half(v[0]), half(v[1]), half(v[2]), half(v[3]));
    out_h4[blk * 64 + lane * 2 + 1] = half4(half(v[4]), half(v[5]), half(v[6]), half(v[7]));
}

// ============================================================================
// Embedding & Vision Injection
// ============================================================================
kernel void embed_vq2_hc4_kernel(
    device const int* d_token_id [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const uchar* idx [[buffer(2)]],
    device const half2* cb4_h2 [[buffer(3)]],
    device const float* signs [[buffer(4)]],
    device half* out_hc [[buffer(5)]],
    uint blk [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int tid = *d_token_id;
    uint g = blk * 2 + (lane >> 4);
    float sc = float(scales[uint(tid) * (Q4_H / 128) + g]);
    uint i0 = idx[uint(tid) * (Q4_H / 4) + blk * 64 + lane * 2 + 0];
    uint i1 = idx[uint(tid) * (Q4_H / 4) + blk * 64 + lane * 2 + 1];
    half2 a0 = cb4_h2[i0 * 2 + 0], a1 = cb4_h2[i0 * 2 + 1];
    half2 b0 = cb4_h2[i1 * 2 + 0], b1 = cb4_h2[i1 * 2 + 1];
    float v[8] = {
        float(a0.x) * sc, float(a0.y) * sc, float(a1.x) * sc, float(a1.y) * sc,
        float(b0.x) * sc, float(b0.y) * sc, float(b1.x) * sc, float(b1.y) * sc
    };
    fwht256_8(v, lane);
    uint base = blk * 256 + lane * 8;
    for (int j = 0; j < 8; ++j) {
        half val = half(v[j] * signs[lane * 8 + j]);
        out_hc[0 * Q4_H + base + j] = val;
        out_hc[1 * Q4_H + base + j] = val;
        out_hc[2 * Q4_H + base + j] = val;
        out_hc[3 * Q4_H + base + j] = val;
    }
}

kernel void vision_embed_hc4_kernel(
    device const half* vis_emb [[buffer(0)]],
    device half* out_hc [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= uint(Q4_H)) return;
    half v = vis_emb[i];
    out_hc[0 * Q4_H + i] = v;
    out_hc[1 * Q4_H + i] = v;
    out_hc[2 * Q4_H + i] = v;
    out_hc[3 * Q4_H + i] = v;
}

// ============================================================================
// Qwen4 RMSNorm ((1 + w)), RHT-256, and HyperConnections
// ============================================================================
struct NormParams { int D; float eps; };

kernel void qwen4_group_rmsnorm_kernel(
    device const half* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const half* xg = x + g * p.D;
    device const float* wg = w + g * p.D;
    device half* yg = out + g * p.D;
    float ss = 0.0f;
    for (int i = int(tid); i < p.D; i += 256) {
        float v = float(xg[i]); ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / float(p.D) + p.eps);
    for (int i = int(tid); i < p.D; i += 256) {
        yg[i] = half(float(xg[i]) * inv * (1.0f + wg[i]));
    }
}

kernel void qwen4_head_rmsnorm_kernel(
    device half* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    constant NormParams& p [[buffer(2)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device half* xh = x + h * p.D;
    float v = float(xh[tid]);
    float ss = simd_sum(v * v);
    if (lane == 0) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / float(p.D) + p.eps);
    xh[tid] = half(v * inv * (1.0f + w[tid]));
}

kernel void rht256_h4_kernel(
    device const half* x [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device half4* out_h4 [[buffer(2)]],
    uint blk [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint base = blk * 256 + lane * 8;
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = float(x[base + j]) * signs[lane * 8 + j];
    fwht256_8(v, lane);
    store_block_h4(v, lane, out_h4, blk);
}

kernel void hc_silu_div4_rht256_h4_kernel(
    device const half* in_down [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device half4* out_h4 [[buffer(2)]],
    uint lane [[thread_index_in_threadgroup]]) {
    float v[8];
    for (int j = 0; j < 8; ++j) {
        float x = float(in_down[lane * 8 + j]) * 0.25f;
        float s = x / (1.0f + exp(-x));
        v[j] = s * signs[lane * 8 + j];
    }
    fwht256_8(v, lane);
    store_block_h4(v, lane, out_h4, 0);
}

kernel void hc_mix_kernel(
    device const half* hn [[buffer(0)]],
    device const half* up [[buffer(1)]],
    device half* out_x [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= uint(Q4_H)) return;
    float acc = 0.0f;
    for (int s = 0; s < Q4_HC; ++s) {
        float u = float(up[s * Q4_H + i]);
        float g = 1.0f / (1.0f + exp(-u));
        acc += g * float(hn[s * Q4_H + i]);
    }
    out_x[i] = half(acc * 0.25f);
}

kernel void hc_inject_weights_kernel(
    device const half* hn [[buffer(0)]],
    device const half* inj_w [[buffer(1)]],
    device float* out_inj [[buffer(2)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const half* wr = inj_w + s * Q4_HCH;
    float acc = 0.0f;
    for (int i = int(tid); i < Q4_HCH; i += 256) acc += float(hn[i]) * float(wr[i]);
    acc = simd_sum(acc);
    if (lane == 0) red[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = (red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * 0.25f;
        out_inj[s] = 2.0f / (1.0f + exp(-sum));
    }
}

kernel void hc_inject_add_kernel(
    device half* hc [[buffer(0)]],
    device const half* y [[buffer(1)]],
    device const float* inj [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= uint(Q4_H)) return;
    float yv = float(y[i]);
    for (int s = 0; s < Q4_HC; ++s) {
        hc[s * Q4_H + i] = half(float(hc[s * Q4_H + i]) + yv * inj[s]);
    }
}

// ============================================================================
// Layer 1 PLE Kernels
// ============================================================================
kernel void ple_gate_kernel(
    device const half* kn [[buffer(0)]],
    device const half* qn [[buffer(1)]],
    device const half* val [[buffer(2)]],
    device half* out_gv [[buffer(3)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const half* ks = kn + s * Q4_H;
    device const half* qs = qn + s * Q4_H;
    device half* dst = out_gv + s * Q4_H;
    float dot = 0.0f;
    for (int i = int(tid); i < Q4_H; i += 256) dot += float(ks[i]) * float(qs[i]);
    dot = simd_sum(dot);
    if (lane == 0) red[warp] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = (red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * 0.0220970869f; // 1/sqrt(2048)
    float sg = sqrt(max(abs(g), 1e-6f)) * ((g >= 0.0f) ? 1.0f : -1.0f);
    float gate = 1.0f / (1.0f + exp(-sg));
    for (int i = int(tid); i < Q4_H; i += 256) dst[i] = half(gate * float(val[i]));
}

kernel void ple_dilated_conv_add_kernel(
    device half* hc [[buffer(0)]],
    device const half* gv [[buffer(1)]],
    device const half* gvn [[buffer(2)]],
    device const float* conv_w [[buffer(3)]],
    device float* conv_st [[buffer(4)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= uint(Q4_HCH)) return;
    float s0 = conv_st[0 * Q4_HCH + c];
    float s3 = conv_st[3 * Q4_HCH + c];
    float s6 = conv_st[6 * Q4_HCH + c];
    float x = float(gvn[c]);
    device const float* w = conv_w + c * 4;
    float y = s0 * w[0] + s3 * w[1] + s6 * w[2] + x * w[3];
    float cy = y / (1.0f + exp(-y));
    for (int t = 0; t < 8; ++t) conv_st[t * Q4_HCH + c] = conv_st[(t + 1) * Q4_HCH + c];
    conv_st[8 * Q4_HCH + c] = x;
    hc[c] = half(float(hc[c]) + float(gv[c]) + cy);
}

// ============================================================================
// Core GEMV Kernels: FP16, VQ4 (half & float), MoE VQ15 & VQ2
// ============================================================================
struct GemvParams { int M; int K; float cb_scale; int per_slot_x; };

kernel void fp16_gemv_kernel(
    device const half* W [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int row = int(gid) * 8 + int(warp);
    if (row >= p.M) return;
    device const half* wr = W + ulong(row) * ulong(p.K);
    float acc = 0.0f;
    for (int i = int(lane); i < p.K; i += 32) acc += float(wr[i]) * float(x[i]);
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}

kernel void vq4_h4_gemv_h_kernel(
    device const half* s0_all [[buffer(0)]],
    device const half* s1_all [[buffer(1)]],
    device const uint* i0_u32 [[buffer(2)]],
    device const uint* i1_u32 [[buffer(3)]],
    device const half4* cb4_h4 [[buffer(4)]],
    device const half4* x_h4 [[buffer(5)]],
    device half* out [[buffer(6)]],
    constant GemvParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row0 = (int(gid) * 8 + int(warp)) * 2;
    if (row0 >= p.M) return;
    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    device const half* rs0 = s0_all + ulong(row0) * ulong(n_groups);
    device const half* rs1 = s1_all + ulong(row0) * ulong(n_groups);
    device const uint* ri0 = i0_u32 + ulong(row0) * ulong(n_u32);
    device const uint* ri1 = i1_u32 + ulong(row0) * ulong(n_u32);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = int(lane); idx < n_u32; idx += 32) {
        half4 x0 = x_h4[idx * 4 + 0], x1 = x_h4[idx * 4 + 1];
        half4 x2 = x_h4[idx * 4 + 2], x3 = x_h4[idx * 4 + 3];
        int g = idx >> 3;

        uint q0a = ri0[idx], q1a = ri1[idx];
        half4 d0a = fma(sm_cb[q0a & 255u], x0, fma(sm_cb[(q0a >> 8) & 255u], x1,
                    fma(sm_cb[(q0a >> 16) & 255u], x2, sm_cb[q0a >> 24] * x3)));
        half4 d1a = fma(sm_cb[q1a & 255u], x0, fma(sm_cb[(q1a >> 8) & 255u], x1,
                    fma(sm_cb[(q1a >> 16) & 255u], x2, sm_cb[q1a >> 24] * x3)));
        acc0 = fma(float(rs0[g]), h4_sum(d0a), fma(float(rs1[g]), h4_sum(d1a), acc0));

        if (row0 + 1 < p.M) {
            uint q0b = ri0[n_u32 + idx], q1b = ri1[n_u32 + idx];
            half4 d0b = fma(sm_cb[q0b & 255u], x0, fma(sm_cb[(q0b >> 8) & 255u], x1,
                        fma(sm_cb[(q0b >> 16) & 255u], x2, sm_cb[q0b >> 24] * x3)));
            half4 d1b = fma(sm_cb[q1b & 255u], x0, fma(sm_cb[(q1b >> 8) & 255u], x1,
                        fma(sm_cb[(q1b >> 16) & 255u], x2, sm_cb[q1b >> 24] * x3)));
            acc1 = fma(float(rs0[n_groups + g]), h4_sum(d0b), fma(float(rs1[n_groups + g]), h4_sum(d1b), acc1));
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        out[row0] = half(acc0);
        if (row0 + 1 < p.M) out[row0 + 1] = half(acc1);
    }
}

kernel void vq4_h4_gemv_f_kernel(
    device const half* s0_all [[buffer(0)]],
    device const half* s1_all [[buffer(1)]],
    device const uint* i0_u32 [[buffer(2)]],
    device const uint* i1_u32 [[buffer(3)]],
    device const half4* cb4_h4 [[buffer(4)]],
    device const half4* x_h4 [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant GemvParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row0 = (int(gid) * 8 + int(warp)) * 2;
    if (row0 >= p.M) return;
    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    device const half* rs0 = s0_all + ulong(row0) * ulong(n_groups);
    device const half* rs1 = s1_all + ulong(row0) * ulong(n_groups);
    device const uint* ri0 = i0_u32 + ulong(row0) * ulong(n_u32);
    device const uint* ri1 = i1_u32 + ulong(row0) * ulong(n_u32);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = int(lane); idx < n_u32; idx += 32) {
        half4 x0 = x_h4[idx * 4 + 0], x1 = x_h4[idx * 4 + 1];
        half4 x2 = x_h4[idx * 4 + 2], x3 = x_h4[idx * 4 + 3];
        int g = idx >> 3;

        uint q0a = ri0[idx], q1a = ri1[idx];
        half4 d0a = fma(sm_cb[q0a & 255u], x0, fma(sm_cb[(q0a >> 8) & 255u], x1,
                    fma(sm_cb[(q0a >> 16) & 255u], x2, sm_cb[q0a >> 24] * x3)));
        half4 d1a = fma(sm_cb[q1a & 255u], x0, fma(sm_cb[(q1a >> 8) & 255u], x1,
                    fma(sm_cb[(q1a >> 16) & 255u], x2, sm_cb[q1a >> 24] * x3)));
        acc0 = fma(float(rs0[g]), h4_sum(d0a), fma(float(rs1[g]), h4_sum(d1a), acc0));

        if (row0 + 1 < p.M) {
            uint q0b = ri0[n_u32 + idx], q1b = ri1[n_u32 + idx];
            half4 d0b = fma(sm_cb[q0b & 255u], x0, fma(sm_cb[(q0b >> 8) & 255u], x1,
                        fma(sm_cb[(q0b >> 16) & 255u], x2, sm_cb[q0b >> 24] * x3)));
            half4 d1b = fma(sm_cb[q1b & 255u], x0, fma(sm_cb[(q1b >> 8) & 255u], x1,
                        fma(sm_cb[(q1b >> 16) & 255u], x2, sm_cb[q1b >> 24] * x3)));
            acc1 = fma(float(rs0[n_groups + g]), h4_sum(d0b), fma(float(rs1[n_groups + g]), h4_sum(d1b), acc1));
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        out[row0] = acc0;
        if (row0 + 1 < p.M) out[row0 + 1] = acc1;
    }
}

// Batched VQ4 GEMV for prefill: one weight read serves B (<= Q4_PF_MAX_B) tokens.
// Same layout as vq4_h4_gemv_h_kernel; out_all is [B][M], x_h4_all is [B][K/4].
kernel void vq4_half4_batch_kernel(
    device const half* s0_all [[buffer(0)]],
    device const half* s1_all [[buffer(1)]],
    device const uint* i0_u32 [[buffer(2)]],
    device const uint* i1_u32 [[buffer(3)]],
    device const half4* cb4_h4 [[buffer(4)]],
    device const half4* x_h4_all [[buffer(5)]],
    device half* out_all [[buffer(6)]],
    constant GemvParams& p [[buffer(7)]],
    constant int& B [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row0 = (int(gid) * 8 + int(warp)) * 2;
    if (row0 >= p.M) return;
    int b_n = min(B, Q4_PF_MAX_B);
    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    device const half* rs0 = s0_all + ulong(row0) * ulong(n_groups);
    device const half* rs1 = s1_all + ulong(row0) * ulong(n_groups);
    device const uint* ri0 = i0_u32 + ulong(row0) * ulong(n_u32);
    device const uint* ri1 = i1_u32 + ulong(row0) * ulong(n_u32);
    bool has_b = (row0 + 1 < p.M);

    float acc0[Q4_PF_MAX_B], acc1[Q4_PF_MAX_B];
    for (int j = 0; j < Q4_PF_MAX_B; ++j) { acc0[j] = 0.0f; acc1[j] = 0.0f; }

    for (int idx = int(lane); idx < n_u32; idx += 32) {
        int g = idx >> 3;
        uint q0a = ri0[idx], q1a = ri1[idx];
        float s0a = float(rs0[g]), s1a = float(rs1[g]);
        uint q0b = 0u, q1b = 0u;
        float s0b = 0.0f, s1b = 0.0f;
        if (has_b) {
            q0b = ri0[n_u32 + idx]; q1b = ri1[n_u32 + idx];
            s0b = float(rs0[n_groups + g]); s1b = float(rs1[n_groups + g]);
        }
        for (int j = 0; j < b_n; ++j) {
            device const half4* x4 = x_h4_all + ulong(j) * ulong(p.K >> 2);
            half4 x0 = x4[idx * 4 + 0], x1 = x4[idx * 4 + 1];
            half4 x2 = x4[idx * 4 + 2], x3 = x4[idx * 4 + 3];

            half4 d0a = fma(sm_cb[q0a & 255u], x0, fma(sm_cb[(q0a >> 8) & 255u], x1,
                        fma(sm_cb[(q0a >> 16) & 255u], x2, sm_cb[q0a >> 24] * x3)));
            half4 d1a = fma(sm_cb[q1a & 255u], x0, fma(sm_cb[(q1a >> 8) & 255u], x1,
                        fma(sm_cb[(q1a >> 16) & 255u], x2, sm_cb[q1a >> 24] * x3)));
            acc0[j] = fma(s0a, h4_sum(d0a), fma(s1a, h4_sum(d1a), acc0[j]));

            if (has_b) {
                half4 d0b = fma(sm_cb[q0b & 255u], x0, fma(sm_cb[(q0b >> 8) & 255u], x1,
                            fma(sm_cb[(q0b >> 16) & 255u], x2, sm_cb[q0b >> 24] * x3)));
                half4 d1b = fma(sm_cb[q1b & 255u], x0, fma(sm_cb[(q1b >> 8) & 255u], x1,
                            fma(sm_cb[(q1b >> 16) & 255u], x2, sm_cb[q1b >> 24] * x3)));
                acc1[j] = fma(s0b, h4_sum(d0b), fma(s1b, h4_sum(d1b), acc1[j]));
            }
        }
    }
    for (int j = 0; j < b_n; ++j) {
        float a0 = simd_sum(acc0[j]);
        float a1 = simd_sum(acc1[j]);
        if (lane == 0) {
            device half* dst = out_all + ulong(j) * ulong(p.M);
            dst[row0] = half(a0);
            if (row0 + 1 < p.M) dst[row0 + 1] = half(a1);
        }
    }
}

// ============================================================================
// Gated DeltaNet (Linear Attention) Kernels
// ============================================================================
kernel void la_conv1d_silu_kernel(
    device const half* in_qkv [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device half* out_qkv [[buffer(3)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= uint(Q4_LA_QKV)) return;
    float s0 = conv_state[0 * Q4_LA_QKV + c];
    float s1 = conv_state[1 * Q4_LA_QKV + c];
    float s2 = conv_state[2 * Q4_LA_QKV + c];
    float x = float(in_qkv[c]);
    device const float* w = conv_w + c * 4;
    float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
    conv_state[0 * Q4_LA_QKV + c] = s1;
    conv_state[1 * Q4_LA_QKV + c] = s2;
    conv_state[2 * Q4_LA_QKV + c] = x;
    out_qkv[c] = half(y / (1.0f + exp(-y)));
}

kernel void gated_delta_rule_kernel(
    device const half* qkv [[buffer(0)]],
    device const half* z [[buffer(1)]],
    device const float* ab [[buffer(2)]],
    device const float* A_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device const float* norm_w [[buffer(5)]],
    device float* state [[buffer(6)]],
    device half* out [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint vh [[threadgroup_position_in_grid]],
    uint dv [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint kh = vh >> 1;
    threadgroup float sq[128], sk[128], red[4];

    float qv = float(qkv[kh * 128 + dv]);
    float kv = float(qkv[2048 + kh * 128 + dv]);
    float vv = float(qkv[4096 + vh * 128 + dv]);

    float q2 = simd_sum(qv * qv);
    if (lane == 0) red[warp] = q2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q_inv = rsqrt(red[0] + red[1] + red[2] + red[3] + 1e-6f) * 0.0883883476f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float k2 = simd_sum(kv * kv);
    if (lane == 0) red[warp] = k2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float k_inv = rsqrt(red[0] + red[1] + red[2] + red[3] + 1e-6f);
    sq[dv] = qv * q_inv;
    sk[dv] = kv * k_inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float a_val = ab[vh];
    float b_val = ab[32 + vh];
    float beta = 1.0f / (1.0f + exp(-b_val));
    float ax = a_val + dt_bias[vh];
    float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
    float decay = exp(-exp(A_log[vh]) * sp);

    device float* S = state + ulong(vh) * 128ul * 128ul;

    // Register-resident single pass: read S[dk, dv] once, update in registers,
    // write it back once -> halves the DeltaNet state memory traffic.
    float s_reg[128];
    #pragma unroll
    for (int dk = 0; dk < 128; ++dk) s_reg[dk] = S[dk * 128 + dv];

    float kv_mem = 0.0f;
    #pragma unroll
    for (int dk = 0; dk < 128; ++dk) {
        float s_val = s_reg[dk] * decay;
        s_reg[dk] = s_val;
        kv_mem = fma(s_val, sk[dk], kv_mem);
    }
    float delta = (vv - kv_mem) * beta;
    float o_val = 0.0f;
    #pragma unroll
    for (int dk = 0; dk < 128; ++dk) {
        float s_val = fma(sk[dk], delta, s_reg[dk]);
        s_reg[dk] = s_val;
        o_val = fma(s_val, sq[dk], o_val);
    }
    #pragma unroll
    for (int dk = 0; dk < 128; ++dk) S[dk * 128 + dv] = s_reg[dk];

    float o2 = simd_sum(o_val * o_val);
    if (lane == 0) red[warp] = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms_inv = rsqrt((red[0] + red[1] + red[2] + red[3]) * 0.0078125f + eps);
    float zv = float(z[vh * 128 + dv]);
    float g = 1.0f / (1.0f + exp(-zv));
    out[vh * 128 + dv] = half(o_val * rms_inv * norm_w[dv] * g);
}

// ----------------------------------------------------------------------------
// Batched prefill variants (B <= Q4_PF_MAX_B): one launch instead of B.
// ----------------------------------------------------------------------------

// Batched Conv1D(k=4) + SiLU for Linear Attention across B tokens.
// grid=(Q4_LA_QKV / 256), block=256
kernel void la_conv1d_silu_batch_kernel(
    device const half* in_qkv_all [[buffer(0)]],   // [B][Q4_LA_QKV]
    device const float* conv_w [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device half* out_qkv_all [[buffer(3)]],        // [B][Q4_LA_QKV]
    constant int& B [[buffer(4)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= uint(Q4_LA_QKV)) return;
    device const float* w = conv_w + c * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float s0 = conv_state[0 * Q4_LA_QKV + c];
    float s1 = conv_state[1 * Q4_LA_QKV + c];
    float s2 = conv_state[2 * Q4_LA_QKV + c];
    int b_n = min(B, Q4_PF_MAX_B);
    for (int b = 0; b < b_n; ++b) {
        float x = float(in_qkv_all[ulong(b) * Q4_LA_QKV + c]);
        float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1; s1 = s2; s2 = x;
        out_qkv_all[ulong(b) * Q4_LA_QKV + c] = half(y / (1.0f + exp(-y)));
    }
    conv_state[0 * Q4_LA_QKV + c] = s0;
    conv_state[1 * Q4_LA_QKV + c] = s1;
    conv_state[2 * Q4_LA_QKV + c] = s2;
}

// Batched register-resident Gated DeltaNet: loads S[128,128] ONCE into
// registers, steps all B tokens in-register, stores S ONCE!
// grid=(Q4_LA_VH=32), block=128
kernel void gated_delta_rule_batch_kernel(
    device const half* qkv_all [[buffer(0)]],      // [B][Q4_LA_QKV]
    device const half* z_all [[buffer(1)]],        // [B][Q4_LA_V]
    device const float* a_all [[buffer(2)]],       // [B][Q4_LA_VH]
    device const float* b_all [[buffer(3)]],       // [B][Q4_LA_VH]
    device const float* A_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device float* state [[buffer(7)]],
    device half* out_all [[buffer(8)]],            // [B][Q4_LA_V]
    constant float& eps [[buffer(9)]],
    constant int& B [[buffer(10)]],
    uint vh [[threadgroup_position_in_grid]],
    uint dv [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint kh = vh >> 1;
    threadgroup float sq[128], sk[128], red[4];

    device float* S = state + ulong(vh) * 128ul * 128ul;
    float s_reg[128];
    #pragma unroll
    for (int dk = 0; dk < 128; ++dk) s_reg[dk] = S[dk * 128 + dv];

    float A_exp = exp(A_log[vh]);
    float dt_b = dt_bias[vh];
    float nw = norm_w[dv];
    int b_n = min(B, Q4_PF_MAX_B);

    for (int b = 0; b < b_n; ++b) {
        device const half* qkv = qkv_all + ulong(b) * Q4_LA_QKV;
        device const half* z = z_all + ulong(b) * Q4_LA_V;
        float qv = float(qkv[kh * 128 + dv]);
        float kv = float(qkv[2048 + kh * 128 + dv]);
        float vv = float(qkv[4096 + vh * 128 + dv]);

        float q2 = simd_sum(qv * qv);
        if (lane == 0) red[warp] = q2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float q_inv = rsqrt(red[0] + red[1] + red[2] + red[3] + 1e-6f) * 0.0883883476f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float k2 = simd_sum(kv * kv);
        if (lane == 0) red[warp] = k2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_inv = rsqrt(red[0] + red[1] + red[2] + red[3] + 1e-6f);
        sq[dv] = qv * q_inv;
        sk[dv] = kv * k_inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float beta = 1.0f / (1.0f + exp(-b_all[ulong(b) * Q4_LA_VH + vh]));
        float ax = a_all[ulong(b) * Q4_LA_VH + vh] + dt_b;
        float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
        float decay = exp(-A_exp * sp);

        float kv_mem = 0.0f;
        #pragma unroll
        for (int dk = 0; dk < 128; ++dk) {
            float s_val = s_reg[dk] * decay;
            s_reg[dk] = s_val;
            kv_mem = fma(s_val, sk[dk], kv_mem);
        }
        float delta = (vv - kv_mem) * beta;
        float o_val = 0.0f;
        #pragma unroll
        for (int dk = 0; dk < 128; ++dk) {
            float s_val = fma(sk[dk], delta, s_reg[dk]);
            s_reg[dk] = s_val;
            o_val = fma(s_val, sq[dk], o_val);
        }

        float o2 = simd_sum(o_val * o_val);
        if (lane == 0) red[warp] = o2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rms_inv = rsqrt((red[0] + red[1] + red[2] + red[3]) * 0.0078125f + eps);
        float zv = float(z[vh * 128 + dv]);
        float g = 1.0f / (1.0f + exp(-zv));
        out_all[ulong(b) * Q4_LA_V + vh * 128 + dv] = half(o_val * rms_inv * nw * g);
        // red[]/sq[]/sk[] are reused by the next token.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int dk = 0; dk < 128; ++dk) S[dk * 128 + dv] = s_reg[dk];
}

// ============================================================================
// Full Attention with INT4 KV Cache (2x64K contexts in 650 MiB!)
// ============================================================================
kernel void split_q_gate_kernel(
    device const half* qg [[buffer(0)]],
    device half* q [[buffer(1)]],
    device half* gate [[buffer(2)]],
    uint h [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
    q[h * 256 + d] = qg[h * 512 + d];
    gate[h * 256 + d] = qg[h * 512 + 256 + d];
}

kernel void qwen4_rope_kv_store_i4_kernel(
    device half* q [[buffer(0)]],
    device half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device uchar* k_q_cache [[buffer(3)]],
    device half* k_s_cache [[buffer(4)]],
    device uchar* v_q_cache [[buffer(5)]],
    device half* v_s_cache [[buffer(6)]],
    device const int* d_pos [[buffer(7)]],
    constant float& rope_theta [[buffer(8)]],
    uint h [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int pos = *d_pos;
    if (d < 32) {
        float freq = 1.0f / pow(rope_theta, float(2 * d) / float(Q4_SA_ROPE_D));
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        device half* ptr = (int(h) < Q4_SA_NH) ? (q + h * 256) : (k + (h - Q4_SA_NH) * 256);
        float x0 = float(ptr[d]), x1 = float(ptr[d + 32]);
        ptr[d] = half(x0 * cs - x1 * sn);
        ptr[d + 32] = half(x1 * cs + x0 * sn);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (int(h) >= Q4_SA_NH) {
        int kvh = int(h) - Q4_SA_NH;
        threadgroup float s_k[256], s_v[256], red_k[8], red_v[8];
        float kv = float(k[kvh * 256 + d]);
        float vv = float(v[kvh * 256 + d]);
        s_k[d] = kv; s_v[d] = vv;
        float mk = simd_max(abs(kv));
        float mv = simd_max(abs(vv));
        if (lane == 0) { red_k[warp] = mk; red_v[warp] = mv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_max = max(max(max(red_k[0], red_k[1]), max(red_k[2], red_k[3])),
                          max(max(red_k[4], red_k[5]), max(red_k[6], red_k[7])));
        float v_max = max(max(max(red_v[0], red_v[1]), max(red_v[2], red_v[3])),
                          max(max(red_v[4], red_v[5]), max(red_v[6], red_v[7])));
        float ks = max(k_max, 1e-6f) / 7.5f;
        float vs = max(v_max, 1e-6f) / 7.5f;
        ulong vec_idx = ulong(pos) * ulong(Q4_SA_NKV) + ulong(kvh);
        if (d == 0) {
            k_s_cache[vec_idx] = half(ks);
            v_s_cache[vec_idx] = half(vs);
        }
        if (d < 128) {
            float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
            int k0 = clamp(int(rint(s_k[2 * d] * inv_ks + 7.5f)), 0, 15);
            int k1 = clamp(int(rint(s_k[2 * d + 1] * inv_ks + 7.5f)), 0, 15);
            int v0 = clamp(int(rint(s_v[2 * d] * inv_vs + 7.5f)), 0, 15);
            int v1 = clamp(int(rint(s_v[2 * d + 1] * inv_vs + 7.5f)), 0, 15);
            k_q_cache[vec_idx * 128ul + d] = uchar(k0 | (k1 << 4));
            v_q_cache[vec_idx * 128ul + d] = uchar(v0 | (v1 << 4));
        }
    }
}

kernel void qwen4_full_attn_i4_kernel(
    device const half* q [[buffer(0)]],
    device const half* gate [[buffer(1)]],
    device const uchar* k_q_cache [[buffer(2)]],
    device const half* k_s_cache [[buffer(3)]],
    device const uchar* v_q_cache [[buffer(4)]],
    device const half* v_s_cache [[buffer(5)]],
    device const int* d_pos [[buffer(6)]],
    device half* out [[buffer(7)]],
    uint h [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int seq_len = (*d_pos) + 1;
    int kvh = int(h) / (Q4_SA_NH / Q4_SA_NKV);
    uint byte_i = d >> 1, shift = (d & 1u) << 2;
    threadgroup float warp_red[8];

    float qd = float(q[h * 256 + d]);
    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        ulong vec_idx = ulong(t) * ulong(Q4_SA_NKV) + ulong(kvh);
        uchar kb = k_q_cache[vec_idx * 128ul + byte_i];
        float ks = float(k_s_cache[vec_idx]);
        float kval = (float((kb >> shift) & 0xFu) - 7.5f) * ks;
        float prod = simd_sum(qd * kval);
        if (lane == 0) warp_red[warp] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = (warp_red[0]+warp_red[1]+warp_red[2]+warp_red[3]+warp_red[4]+warp_red[5]+warp_red[6]+warp_red[7]) * 0.0625f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float nm = max(m_max, sc);
        float alpha = exp(m_max - nm);
        float p = exp(sc - nm);
        uchar vb = v_q_cache[vec_idx * 128ul + byte_i];
        float vs = float(v_s_cache[vec_idx]);
        float vval = (float((vb >> shift) & 0xFu) - 7.5f) * vs;
        acc = acc * alpha + p * vval;
        l_sum = l_sum * alpha + p;
        m_max = nm;
    }
    float gv = float(gate[h * 256 + d]);
    float sig_g = 1.0f / (1.0f + exp(-gv));
    out[h * 256 + d] = half((acc / max(l_sum, 1e-6f)) * sig_g);
}

// ============================================================================
// 256-Expert MoE Kernels (Router + VQ15/VQ2 + SwiGLU + Combine + Argmax)
// ============================================================================
kernel void moe_topk8_router_kernel(
    device const float* logits [[buffer(0)]],
    device int* topk_ids [[buffer(1)]],
    device float* topk_w [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_val[256];
    s_val[tid] = logits[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = s_val[0];
        for (int i = 1; i < 256; ++i) mx = max(mx, s_val[i]);
        float sum_all = 0.0f;
        for (int i = 0; i < 256; ++i) { s_val[i] = exp(s_val[i] - mx); sum_all += s_val[i]; }
        float sum_top = 0.0f;
        for (int k = 0; k < Q4_TOPK; ++k) {
            int bi = 0; float bv = -1.0f;
            for (int i = 0; i < 256; ++i) {
                if (s_val[i] > bv) { bv = s_val[i]; bi = i; }
            }
            topk_ids[k] = bi;
            topk_w[k] = bv / sum_all;
            sum_top += topk_w[k];
            s_val[bi] = -2.0f;
        }
        for (int k = 0; k < Q4_TOPK; ++k) topk_w[k] /= max(sum_top, 1e-8f);
    }
}

kernel void moe_vq15_h4_kernel(
    device const int* topk_ids [[buffer(0)]],
    device const half* scales_all [[buffer(1)]],
    device const uint* base_all [[buffer(2)]],
    device const ushort* sym_all [[buffer(3)]],
    device const half4* cb8_h4 [[buffer(4)]],
    device const half4* x_h4_all [[buffer(5)]],
    device half* out_all [[buffer(6)]],
    constant GemvParams& p [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_cb[512];
    sm_cb[tid * 2 + 0] = cb8_h4[tid * 2 + 0];
    sm_cb[tid * 2 + 1] = cb8_h4[tid * 2 + 1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int slot = int(gid.y);
    int expert = topk_ids[slot];
    int row0 = (int(gid.x) * 8 + int(warp)) * 2;
    if (row0 >= p.M) return;

    int n_u32 = p.K >> 5, n_groups = p.K >> 7;
    ulong e_s_off = ulong(expert) * ulong(p.M) * ulong(n_groups);
    ulong e_b_off = ulong(expert) * ulong(p.M) * ulong(n_u32);
    device const half* rs0 = scales_all + e_s_off + ulong(row0) * ulong(n_groups);
    device const uint* rb0 = base_all + e_b_off + ulong(row0) * ulong(n_u32);
    device const ushort* ry0 = sym_all + e_b_off + ulong(row0) * ulong(n_u32);
    device const half4* x4 = p.per_slot_x ? (x_h4_all + ulong(slot) * ulong(p.K >> 2)) : x_h4_all;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = int(lane); idx < n_u32; idx += 32) {
        half4 xs[8] = {
            x4[idx * 8 + 0], x4[idx * 8 + 1], x4[idx * 8 + 2], x4[idx * 8 + 3],
            x4[idx * 8 + 4], x4[idx * 8 + 5], x4[idx * 8 + 6], x4[idx * 8 + 7]
        };
        uint b4_0 = rb0[idx];
        ushort y4_0 = ry0[idx];
        uint b4_1 = rb0[n_u32 + idx];
        ushort y4_1 = ry0[n_u32 + idx];

        half4 h0 = half4(0.0h), h1 = half4(0.0h);
        for (int k = 0; k < 4; ++k) {
            ushort4 ml0, mh0, ml1, mh1;
            uint c0 = ((b4_0 >> (k * 8)) & 255u) * 2u;
            h8_sign_masks_f16((y4_0 >> (k * 4)) & 15u, ml0, mh0);
            h0 = fma(flip_h4(sm_cb[c0 + 0], ml0), xs[2 * k + 0], h0);
            h0 = fma(flip_h4(sm_cb[c0 + 1], mh0), xs[2 * k + 1], h0);

            uint c1 = ((b4_1 >> (k * 8)) & 255u) * 2u;
            h8_sign_masks_f16((y4_1 >> (k * 4)) & 15u, ml1, mh1);
            h1 = fma(flip_h4(sm_cb[c1 + 0], ml1), xs[2 * k + 0], h1);
            h1 = fma(flip_h4(sm_cb[c1 + 1], mh1), xs[2 * k + 1], h1);
        }
        acc0 = fma(float(rs0[idx >> 2]), h4_sum(h0), acc0);
        acc1 = fma(float(rs0[n_groups + (idx >> 2)]), h4_sum(h1), acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        device half* dst = out_all + ulong(slot) * ulong(p.M);
        dst[row0] = half(acc0);
        if (row0 + 1 < p.M) dst[row0 + 1] = half(acc1);
    }
}

kernel void moe_vq2_h4_kernel(
    device const int* topk_ids [[buffer(0)]],
    device const half* scales_all [[buffer(1)]],
    device const uint* idx_all [[buffer(2)]],
    device const half4* cb4_h4 [[buffer(3)]],
    device const half4* x_h4_all [[buffer(4)]],
    device half* out_all [[buffer(5)]],
    constant GemvParams& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int slot = int(gid.y);
    int expert = topk_ids[slot];
    int row0 = (int(gid.x) * 8 + int(warp)) * 2;
    if (row0 >= p.M) return;

    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    device const half* rs0 = scales_all + ulong(expert) * ulong(p.M) * ulong(n_groups) + ulong(row0) * ulong(n_groups);
    device const uint* ri0 = idx_all + ulong(expert) * ulong(p.M) * ulong(n_u32) + ulong(row0) * ulong(n_u32);
    device const half4* x4 = p.per_slot_x ? (x_h4_all + ulong(slot) * ulong(p.K >> 2)) : x_h4_all;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = int(lane); idx < n_u32; idx += 32) {
        half4 x0 = x4[idx * 4 + 0], x1 = x4[idx * 4 + 1];
        half4 x2 = x4[idx * 4 + 2], x3 = x4[idx * 4 + 3];
        int g = idx >> 3;
        uint q0 = ri0[idx], q1 = ri0[n_u32 + idx];
        half4 d0 = fma(sm_cb[q0 & 255u], x0, fma(sm_cb[(q0 >> 8) & 255u], x1,
                   fma(sm_cb[(q0 >> 16) & 255u], x2, sm_cb[q0 >> 24] * x3)));
        half4 d1 = fma(sm_cb[q1 & 255u], x0, fma(sm_cb[(q1 >> 8) & 255u], x1,
                   fma(sm_cb[(q1 >> 16) & 255u], x2, sm_cb[q1 >> 24] * x3)));
        acc0 = fma(float(rs0[g]), h4_sum(d0), acc0);
        acc1 = fma(float(rs0[n_groups + g]), h4_sum(d1), acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        device half* dst = out_all + ulong(slot) * ulong(p.M);
        dst[row0] = half(acc0);
        if (row0 + 1 < p.M) dst[row0 + 1] = half(acc1);
    }
}

// Top-8 MoE VQ4 (2 sub-codebooks per 8 weights) GEMV for RCO high-precision
// routed experts: same layout as vq4_h4_gemv_h_kernel + moe_vq2_h4_kernel.
kernel void moe_vq4_h4_kernel(
    device const int* topk_ids [[buffer(0)]],
    device const half* s0_all [[buffer(1)]],
    device const half* s1_all [[buffer(2)]],
    device const uint* i0_all [[buffer(3)]],
    device const uint* i1_all [[buffer(4)]],
    device const half4* cb4_h4 [[buffer(5)]],
    device const half4* x_h4_all [[buffer(6)]],
    device half* out_all [[buffer(7)]],
    constant GemvParams& p [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int slot = int(gid.y);
    int expert = topk_ids[slot];
    int row0 = (int(gid.x) * 8 + int(warp)) * 2;
    if (row0 >= p.M) return;

    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    ulong e_s_off = ulong(expert) * ulong(p.M) * ulong(n_groups);
    ulong e_i_off = ulong(expert) * ulong(p.M) * ulong(n_u32);
    device const half* rs0 = s0_all + e_s_off + ulong(row0) * ulong(n_groups);
    device const half* rs1 = s1_all + e_s_off + ulong(row0) * ulong(n_groups);
    device const uint* ri0 = i0_all + e_i_off + ulong(row0) * ulong(n_u32);
    device const uint* ri1 = i1_all + e_i_off + ulong(row0) * ulong(n_u32);
    device const half4* x4 = p.per_slot_x ? (x_h4_all + ulong(slot) * ulong(p.K >> 2)) : x_h4_all;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = int(lane); idx < n_u32; idx += 32) {
        half4 x0 = x4[idx * 4 + 0], x1 = x4[idx * 4 + 1];
        half4 x2 = x4[idx * 4 + 2], x3 = x4[idx * 4 + 3];
        int g = idx >> 3;

        uint q0a = ri0[idx], q1a = ri1[idx];
        half4 d0a = fma(sm_cb[q0a & 255u], x0, fma(sm_cb[(q0a >> 8) & 255u], x1,
                    fma(sm_cb[(q0a >> 16) & 255u], x2, sm_cb[q0a >> 24] * x3)));
        half4 d1a = fma(sm_cb[q1a & 255u], x0, fma(sm_cb[(q1a >> 8) & 255u], x1,
                    fma(sm_cb[(q1a >> 16) & 255u], x2, sm_cb[q1a >> 24] * x3)));
        acc0 = fma(float(rs0[g]), h4_sum(d0a), fma(float(rs1[g]), h4_sum(d1a), acc0));

        if (row0 + 1 < p.M) {
            uint q0b = ri0[n_u32 + idx], q1b = ri1[n_u32 + idx];
            half4 d0b = fma(sm_cb[q0b & 255u], x0, fma(sm_cb[(q0b >> 8) & 255u], x1,
                        fma(sm_cb[(q0b >> 16) & 255u], x2, sm_cb[q0b >> 24] * x3)));
            half4 d1b = fma(sm_cb[q1b & 255u], x0, fma(sm_cb[(q1b >> 8) & 255u], x1,
                        fma(sm_cb[(q1b >> 16) & 255u], x2, sm_cb[q1b >> 24] * x3)));
            acc1 = fma(float(rs0[n_groups + g]), h4_sum(d0b), fma(float(rs1[n_groups + g]), h4_sum(d1b), acc1));
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        device half* dst = out_all + ulong(slot) * ulong(p.M);
        dst[row0] = half(acc0);
        if (row0 + 1 < p.M) dst[row0 + 1] = half(acc1);
    }
}

kernel void moe_swiglu_rht256_h4_kernel(
    device const half* exp_gu [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device half4* out_h4 [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint blk = gid.x;
    uint slot = gid.y;
    device const half* gu = exp_gu + slot * (2 * Q4_MOE_I);
    uint base = blk * 256 + lane * 8;
    float v[8];
    for (int j = 0; j < 8; ++j) {
        float g = float(gu[base + j]);
        float u = float(gu[Q4_MOE_I + base + j]);
        v[j] = (g / (1.0f + exp(-g))) * u * signs[lane * 8 + j];
    }
    fwht256_8(v, lane);
    store_block_h4(v, lane, out_h4, slot * 2 + blk);
}

kernel void shared_swiglu_rht256_h4_kernel(
    device const half* sh_g [[buffer(0)]],
    device const half* sh_u [[buffer(1)]],
    device const float* signs [[buffer(2)]],
    device half4* out_h4 [[buffer(3)]],
    uint blk [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint base = blk * 256 + lane * 8;
    float v[8];
    for (int j = 0; j < 8; ++j) {
        float g = float(sh_g[base + j]);
        float u = float(sh_u[base + j]);
        v[j] = (g / (1.0f + exp(-g))) * u * signs[lane * 8 + j];
    }
    fwht256_8(v, lane);
    store_block_h4(v, lane, out_h4, blk);
}

kernel void moe_combine_kernel(
    device const half* exp_out [[buffer(0)]],
    device const float* topk_w [[buffer(1)]],
    device const half* sh_out [[buffer(2)]],
    device const float* sh_gate_logit [[buffer(3)]],
    device half* out_y [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= uint(Q4_H)) return;
    float acc = 0.0f;
    for (int k = 0; k < Q4_TOPK; ++k) acc += topk_w[k] * float(exp_out[k * Q4_H + i]);
    float sg = 1.0f / (1.0f + exp(-(*sh_gate_logit)));
    out_y[i] = half(acc + sg * float(sh_out[i]));
}

kernel void argmax_kernel(
    device const float* logits [[buffer(0)]],
    device int* out_id [[buffer(1)]],
    constant int& V [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm_v[256];
    threadgroup int sm_i[256];
    float bv = -1e30f; int bi = 0;
    for (int i = int(tid); i < V; i += 256) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sm_v[tid] = bv; sm_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s && sm_v[tid + s] > sm_v[tid]) {
            sm_v[tid] = sm_v[tid + s]; sm_i[tid] = sm_i[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) *out_id = sm_i[0];
}

// ============================================================================
// Vision Encoder Metal Shaders (Qwen4 27-layer INT8 ViT)
// ============================================================================
struct VisLnParams { int N; int D; float eps; };
struct VisLinParams { int N; int M; int K; int act_mode; int add_res; };
struct VisPeParams { int N; int D; int K; };
struct VisAttnParams { int N; int H; int Dh; float scale; };

kernel void vis_layernorm_kernel(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VisLnParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (int(row) >= p.N) return;
    threadgroup float red[8], s_mean, s_inv;
    device const float* xr = x + ulong(row) * ulong(p.D);
    device float* yr = out + ulong(row) * ulong(p.D);

    float sum = 0.0f;
    for (int i = int(tid); i < p.D; i += 256) sum += xr[i];
    sum = simd_sum(sum);
    if (lane == 0) red[warp] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) s_mean = (red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_mean, var = 0.0f;
    for (int i = int(tid); i < p.D; i += 256) { float d = xr[i] - mean; var += d * d; }
    var = simd_sum(var);
    if (lane == 0) red[warp] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) s_inv = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = s_inv;
    for (int i = int(tid); i < p.D; i += 256) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

kernel void vis_patch_pos_embed_kernel(
    device const float* patches [[buffer(0)]],
    device const half* pe_w [[buffer(1)]],
    device const float* pe_b [[buffer(2)]],
    device const half* pos_emb [[buffer(3)]],
    device const int* pos_idx [[buffer(4)]],
    device const float* pos_w [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant VisPeParams& p [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int row = int(gid.y);
    int col = int(gid.x) * 8 + int(warp);
    if (row >= p.N || col >= p.D) return;
    device const float* xr = patches + ulong(row) * ulong(p.K);
    device const half* wr = pe_w + ulong(col) * ulong(p.K);
    float acc = 0.0f;
    for (int i = int(lane); i < p.K; i += 32) acc = fma(xr[i], float(wr[i]), acc);
    acc = simd_sum(acc);
    if (lane == 0) {
        float pos = 0.0f;
        for (int k = 0; k < 4; ++k) {
            int pidx = pos_idx[row * 4 + k];
            pos = fma(pos_w[row * 4 + k], float(pos_emb[ulong(pidx) * ulong(p.D) + ulong(col)]), pos);
        }
        out[ulong(row) * ulong(p.D) + ulong(col)] = acc + pe_b[col] + pos;
    }
}

kernel void vis_linear_i8_kernel(
    device const float* X [[buffer(0)]],
    device const char4* Wq [[buffer(1)]],
    device const half* Ws [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant VisLinParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int row = int(gid.y);
    int col = int(gid.x) * 8 + int(warp);
    if (row >= p.N || col >= p.M) return;
    int k4 = p.K >> 2;
    device const float4* x4 = (device const float4*)(X + ulong(row) * ulong(p.K));
    device const char4* w4 = Wq + ulong(col) * ulong(k4);
    float acc = 0.0f;
    for (int i = int(lane); i < k4; i += 32) {
        float4 xv = x4[i]; char4 wv = w4[i];
        acc = fma(xv.x, float(wv.x), acc);
        acc = fma(xv.y, float(wv.y), acc);
        acc = fma(xv.z, float(wv.z), acc);
        acc = fma(xv.w, float(wv.w), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        float v = acc * float(Ws[col]) + bias[col];
        if (p.act_mode == 1) {
            float c = 0.7978845608f * (v + 0.044715f * v * v * v);
            v = 0.5f * v * (1.0f + tanh(c));
        } else if (p.act_mode == 2) {
            // Fast accurate GELU (Abramowitz-Stegun erf approximation)
            float x = abs(v) * 0.7071067812f;
            float t = 1.0f / (1.0f + 0.3275911f * x);
            float e = 1.0f - (((((1.061405429f*t - 1.453152027f)*t) + 1.421413741f)*t - 0.284496736f)*t + 0.254829592f)*t * exp(-x*x);
            float erf_v = (v >= 0.0f) ? e : -e;
            v = 0.5f * v * (1.0f + erf_v);
        }
        ulong idx = ulong(row) * ulong(p.M) + ulong(col);
        if (p.add_res) Y[idx] += v; else Y[idx] = v;
    }
}

kernel void vis_rope_qkv_kernel(
    device float* qkv [[buffer(0)]],
    device const float* cos_t [[buffer(1)]],
    device const float* sin_t [[buffer(2)]],
    constant VisAttnParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    int half_d = p.Dh >> 1;
    int total = p.N * p.H * half_d;
    if (int(idx) >= total) return;
    int d = int(idx) % half_d;
    int tmp = int(idx) / half_d;
    int h = tmp % p.H;
    int n = tmp / p.H;
    float c0 = cos_t[n * p.Dh + d], s0 = sin_t[n * p.Dh + d];
    float c1 = cos_t[n * p.Dh + d + half_d], s1 = sin_t[n * p.Dh + d + half_d];
    for (int qk = 0; qk < 2; ++qk) {
        device float* ptr = qkv + (ulong(n) * 3ul + ulong(qk)) * ulong(p.H * p.Dh) + ulong(h * p.Dh);
        float x0 = ptr[d], x1 = ptr[d + half_d];
        ptr[d] = x0 * c0 - x1 * s0;
        ptr[d + half_d] = x1 * c1 + x0 * s1;
    }
}

kernel void vis_bidir_attn_kernel(
    device const float* qkv [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant VisAttnParams& p [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int n = int(gid.x), h = int(gid.y);
    if (n >= p.N || h >= p.H) return;
    threadgroup float sq[72], red[4];
    if (int(d) < p.Dh) sq[d] = qkv[(ulong(n) * 3ul + 0ul) * ulong(p.H * p.Dh) + ulong(h * p.Dh) + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;
    for (int j = 0; j < p.N; ++j) {
        device const float* kj = qkv + (ulong(j) * 3ul + 1ul) * ulong(p.H * p.Dh) + ulong(h * p.Dh);
        float prod = (int(d) < p.Dh) ? (sq[d] * kj[d]) : 0.0f;
        prod = simd_sum(prod);
        if (lane == 0) red[warp] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot = (red[0] + red[1] + red[2] + red[3]) * p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_new = max(m_max, dot);
        float alpha = exp(m_max - m_new);
        float beta = exp(dot - m_new);
        l_sum = l_sum * alpha + beta;
        if (int(d) < p.Dh) {
            float vj = qkv[(ulong(j) * 3ul + 2ul) * ulong(p.H * p.Dh) + ulong(h * p.Dh) + d];
            acc = acc * alpha + beta * vj;
        }
        m_max = m_new;
    }
    if (int(d) < p.Dh) out[ulong(n) * ulong(p.H * p.Dh) + ulong(h * p.Dh) + d] = acc / max(l_sum, 1e-6f);
}

kernel void vis_f32_to_f16_kernel(
    device const float* in [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant int& total [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (int(i) < total) out[i] = half(in[i]);
}
