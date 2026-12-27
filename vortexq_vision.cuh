#pragma once

// VortexQ Native CUDA Vision Encoder for Qwen4-35B-A3B (VXV1 INT8 format, ~430 MiB VRAM)
// Zero external dependencies (uses single-header stb_image.h for JPEG/PNG/BMP decoding).

#if defined(__CUDACC__) && (defined(__aarch64__) || defined(__arm__))
#define STBI_NO_SIMD
#endif
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

struct VxvHeader {
    char magic[4];
    uint32_t version;
    uint32_t depth;
    uint32_t hidden;
    uint32_t inter;
    uint32_t num_heads;
    uint32_t patch_size;
    uint32_t merge_size;
    uint32_t num_pos;
    uint32_t out_hidden;
    float rope_theta;
    uint32_t num_tensors;
    uint64_t dir_offset;
    uint64_t dir_bytes;
};

struct VxvTensorMeta {
    std::string name;
    uint32_t qtype, rows, cols;
    uint64_t offset, nbytes;
};

struct VxvI8Mat {
    int8_t* q = nullptr;
    half* s = nullptr;
    int rows = 0, cols = 0;
};

struct VxvBlock {
    float *n1_w, *n1_b, *n2_w, *n2_b;
    VxvI8Mat qkv_w, proj_w, fc1_w, fc2_w;
    float *qkv_b, *proj_b, *fc1_b, *fc2_b;
};

// ============================================================================
// Vision CUDA Kernels
// ============================================================================

// Standard LayerNorm(x, w, b, eps) over [N, D]: 1 CTA per row, 256 threads
__global__ void vis_layernorm_kernel(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    int N, int D, float eps, float* __restrict__ out) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * D;
    float* yr = out + (size_t)row * D;

    __shared__ float s_mean, s_inv;
    __shared__ float red[8];
    int warp = tid >> 5, lane = tid & 31;

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += xr[i];
    for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < 8; ++i) tot += red[i];
        s_mean = tot / (float)D;
    }
    __syncthreads();

    float mean = s_mean;
    float var = 0.0f;
    for (int i = tid; i < D; i += 256) { float d = xr[i] - mean; var += d * d; }
    for (int m = 16; m > 0; m >>= 1) var += __shfl_xor_sync(0xffffffffu, var, m);
    if (lane == 0) red[warp] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < 8; ++i) tot += red[i];
        s_inv = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();

    float inv = s_inv;
    for (int i = tid; i < D; i += 256) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

// Tiled Per-row INT8 linear GEMM: Y[N, M] = X[N, K] @ W_i8[M, K]^T + bias[M]
// Each warp loads W_i8 ONCE and accumulates 8 rows of X in registers (8x less weight bandwidth!)
// Grid: ((M + 7) / 8, (N + 7) / 8), Block: 256 (8 warps = 8 output cols per CTA)
__global__ void vis_linear_i8_kernel(
    const float* __restrict__ X,
    const int8_t* __restrict__ Wq, const half* __restrict__ Ws, const float* __restrict__ bias,
    int N, int M, int K,
    float* __restrict__ Y,
    bool gelu_tanh, bool gelu_exact, bool add_residual) {
    int row0 = blockIdx.y * 8;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int col = blockIdx.x * 8 + warp;
    if (row0 >= N || col >= M) return;

    int nrows = min(8, N - row0);
    const int8_t* wr = Wq + (size_t)col * K;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int k4 = K >> 2;
    const char4* w4 = (const char4*)wr;
    for (int i = lane; i < k4; i += 32) {
        char4 wv = __ldg(w4 + i);
        float wx = (float)wv.x, wy = (float)wv.y, wz = (float)wv.z, ww = (float)wv.w;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < nrows) {
                float4 xv = __ldg((const float4*)(X + (size_t)(row0 + r) * K) + i);
                acc[r] = fmaf(xv.x, wx, fmaf(xv.y, wy, fmaf(xv.z, wz, fmaf(xv.w, ww, acc[r]))));
            }
        }
    }
    float sc = __half2float(Ws[col]);
    float bv = bias ? bias[col] : 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < nrows) {
            float a = acc[r];
            for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
            if (lane == 0) {
                float v = a * sc + bv;
                if (gelu_tanh) {
                    float c = 0.7978845608f * (v + 0.044715f * v * v * v);
                    v = 0.5f * v * (1.0f + tanhf(c));
                } else if (gelu_exact) {
                    v = 0.5f * v * (1.0f + erff(v * 0.7071067812f));
                }
                if (add_residual) Y[(size_t)(row0 + r) * M + col] += v;
                else Y[(size_t)(row0 + r) * M + col] = v;
            }
        }
    }
}

// FP16 PatchEmbed + bilinear PosEmbed add:
// X_patches[N, 768] @ W_pe[1152, 768]^T + b_pe[1152] + sum_{k=0..3} w[n,k]*pos_embed[idx[n,k]]
__global__ void vis_patch_pos_embed_kernel(
    const float* __restrict__ patches,
    const half* __restrict__ pe_w, const float* __restrict__ pe_b,
    const half* __restrict__ pos_emb,
    const int* __restrict__ pos_idx, const float* __restrict__ pos_w,
    int N, int D, int K,
    float* __restrict__ out) {
    int row = blockIdx.y;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int col = blockIdx.x * 8 + warp;
    if (row >= N || col >= D) return;

    const float* xr = patches + (size_t)row * K;
    const half* wr = pe_w + (size_t)col * K;
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) acc = fmaf(xr[i], __half2float(__ldg(wr + i)), acc);
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) {
        float pos = 0.0f;
        for (int k = 0; k < 4; ++k) {
            int pidx = pos_idx[row * 4 + k];
            pos = fmaf(pos_w[row * 4 + k], __half2float(pos_emb[(size_t)pidx * D + col]), pos);
        }
        out[(size_t)row * D + col] = acc + pe_b[col] + pos;
    }
}

// Apply 2D axial RoPE to Q and K inside packed qkv[N, 3, H=16, D=72]
// cos_sin: cos[N, 72], sin[N, 72]
__global__ void vis_rope_qkv_kernel(
    float* __restrict__ qkv, const float* __restrict__ cos_t, const float* __restrict__ sin_t,
    int N, int H, int Dh) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_d = Dh >> 1;  // 36
    int total = N * H * half_d;
    if (idx >= total) return;
    int d = idx % half_d;
    int tmp = idx / half_d;
    int h = tmp % H;
    int n = tmp / H;

    float c0 = cos_t[n * Dh + d], s0 = sin_t[n * Dh + d];
    float c1 = cos_t[n * Dh + d + half_d], s1 = sin_t[n * Dh + d + half_d];
    // Rotate Q (slot 0) and K (slot 1)
    for (int qk = 0; qk < 2; ++qk) {
        float* ptr = qkv + ((size_t)n * 3 + qk) * H * Dh + h * Dh;
        float x0 = ptr[d], x1 = ptr[d + half_d];
        ptr[d] = x0 * c0 - x1 * s0;
        ptr[d + half_d] = x1 * c1 + x0 * s1;
    }
}

// Bidirectional Multi-Head Attention for ViT: grid=(N, H=16), block=128 (threads 0..71 active for Dh=72)
__global__ void vis_bidir_attn_kernel(
    const float* __restrict__ qkv, int N, int H, int Dh, float scale,
    float* __restrict__ out) {
    int n = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (n >= N || h >= H) return;

    __shared__ float sq[72];
    __shared__ float red[4];
    int warp = d >> 5, lane = d & 31;

    float qv = (d < Dh) ? qkv[((size_t)n * 3 + 0) * H * Dh + h * Dh + d] : 0.0f;
    if (d < Dh) sq[d] = qv;
    __syncthreads();

    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;
    for (int j = 0; j < N; ++j) {
        const float* kj = qkv + ((size_t)j * 3 + 1) * H * Dh + h * Dh;
        float prod = (d < Dh) ? (sq[d] * kj[d]) : 0.0f;
        for (int m = 16; m > 0; m >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, m);
        if (lane == 0) red[warp] = prod;
        __syncthreads();
        float dot = (red[0] + red[1] + red[2] + red[3]) * scale;
        __syncthreads();

        float m_new = fmaxf(m_max, dot);
        float alpha = __expf(m_max - m_new);
        float beta = __expf(dot - m_new);
        l_sum = l_sum * alpha + beta;
        if (d < Dh) {
            float vj = qkv[((size_t)j * 3 + 2) * H * Dh + h * Dh + d];
            acc = acc * alpha + beta * vj;
        }
        m_max = m_new;
    }
    if (d < Dh) out[(size_t)n * H * Dh + h * Dh + d] = acc / fmaxf(l_sum, 1e-6f);
}

// Convert float[N, D] -> half[N, D]
__global__ void vis_f32_to_f16_kernel(const float* __restrict__ in, half* __restrict__ out, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = __float2half(in[i]);
}

// ============================================================================
// VortexQVision Class
// ============================================================================

struct VortexQVision {
    VxvHeader hdr{};
    half* d_pe_w = nullptr;
    float* d_pe_b = nullptr;
    half* d_pos_emb = nullptr;
    std::vector<VxvBlock> blocks;
    float *d_m_nw = nullptr, *d_m_nb = nullptr;
    VxvI8Mat m_fc1_w, m_fc2_w;
    float *d_m_fc1_b = nullptr, *d_m_fc2_b = nullptr;
    bool loaded = false;

    template <typename T>
    static T* upload_raw(const uint8_t* base, const VxvTensorMeta& m) {
        T* p = nullptr;
        cudaMalloc(&p, m.nbytes);
        cudaMemcpy(p, base + m.offset, m.nbytes, cudaMemcpyHostToDevice);
        return p;
    }

    static VxvI8Mat upload_i8(const uint8_t* base, const VxvTensorMeta& m) {
        VxvI8Mat r;
        r.rows = (int)m.rows;
        r.cols = (int)m.cols;
        size_t q_bytes = (size_t)r.rows * r.cols;
        size_t s_bytes = (size_t)r.rows * sizeof(half);
        cudaMalloc(&r.q, q_bytes);
        cudaMalloc(&r.s, s_bytes);
        cudaMemcpy(r.q, base + m.offset, q_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(r.s, base + m.offset + q_bytes, s_bytes, cudaMemcpyHostToDevice);
        return r;
    }

    bool load(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { fprintf(stderr, "Failed to open vision file: %s\n", path.c_str()); return false; }
        struct stat st; fstat(fd, &st);
        const uint8_t* base = (const uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        memcpy(&hdr, base, sizeof(VxvHeader));
        if (memcmp(hdr.magic, "VXV1", 4) != 0) {
            fprintf(stderr, "Invalid VXV1 magic in %s\n", path.c_str());
            munmap((void*)base, st.st_size);
            return false;
        }
        std::unordered_map<std::string, VxvTensorMeta> tm;
        const char* p = (const char*)(base + hdr.dir_offset);
        const char* end = p + hdr.dir_bytes;
        while (p < end) {
            uint16_t nlen; memcpy(&nlen, p, 2); p += 2;
            VxvTensorMeta m;
            m.name.assign(p, nlen); p += nlen;
            memcpy(&m.qtype, p, 4); p += 4;
            memcpy(&m.rows, p, 4); p += 4;
            memcpy(&m.cols, p, 4); p += 4;
            memcpy(&m.offset, p, 8); p += 8;
            memcpy(&m.nbytes, p, 8); p += 8;
            tm[m.name] = m;
        }

        d_pe_w = upload_raw<half>(base, tm.at("patch_embed.weight"));
        d_pe_b = upload_raw<float>(base, tm.at("patch_embed.bias"));
        d_pos_emb = upload_raw<half>(base, tm.at("pos_embed.weight"));

        blocks.resize(hdr.depth);
        for (uint32_t b = 0; b < hdr.depth; ++b) {
            std::string pf = "B" + std::to_string(b) + ".";
            auto& bk = blocks[b];
            bk.n1_w = upload_raw<float>(base, tm.at(pf + "n1.w"));
            bk.n1_b = upload_raw<float>(base, tm.at(pf + "n1.b"));
            bk.n2_w = upload_raw<float>(base, tm.at(pf + "n2.w"));
            bk.n2_b = upload_raw<float>(base, tm.at(pf + "n2.b"));
            bk.qkv_w = upload_i8(base, tm.at(pf + "qkv.w"));
            bk.qkv_b = upload_raw<float>(base, tm.at(pf + "qkv.b"));
            bk.proj_w = upload_i8(base, tm.at(pf + "proj.w"));
            bk.proj_b = upload_raw<float>(base, tm.at(pf + "proj.b"));
            bk.fc1_w = upload_i8(base, tm.at(pf + "fc1.w"));
            bk.fc1_b = upload_raw<float>(base, tm.at(pf + "fc1.b"));
            bk.fc2_w = upload_i8(base, tm.at(pf + "fc2.w"));
            bk.fc2_b = upload_raw<float>(base, tm.at(pf + "fc2.b"));
        }

        d_m_nw = upload_raw<float>(base, tm.at("merger.n.w"));
        d_m_nb = upload_raw<float>(base, tm.at("merger.n.b"));
        m_fc1_w = upload_i8(base, tm.at("merger.fc1.w"));
        d_m_fc1_b = upload_raw<float>(base, tm.at("merger.fc1.b"));
        m_fc2_w = upload_i8(base, tm.at("merger.fc2.w"));
        d_m_fc2_b = upload_raw<float>(base, tm.at("merger.fc2.b"));

        munmap((void*)base, st.st_size);
        loaded = true;
        return true;
    }

    // Encode an image file (JPEG/PNG/BMP) into GPU half[num_tokens, out_hidden=2048].
    // Caller must cudaFree(*d_out_embeds).
    bool encode_image(const std::string& img_path, int max_edge, half** d_out_embeds, int* out_num_tokens, cudaStream_t stream) {
        int orig_w = 0, orig_h = 0, ch = 0;
        unsigned char* rgb = stbi_load(img_path.c_str(), &orig_w, &orig_h, &ch, 3);
        if (!rgb) {
            fprintf(stderr, "Failed to decode image: %s\n", img_path.c_str());
            return false;
        }
        int factor = (int)(hdr.patch_size * hdr.merge_size);  // 32
        float sc = 1.0f;
        if (std::max(orig_w, orig_h) > max_edge) sc = (float)max_edge / (float)std::max(orig_w, orig_h);
        int W = std::max(factor, ((int)std::round(orig_w * sc) / factor) * factor);
        int H = std::max(factor, ((int)std::round(orig_h * sc) / factor) * factor);

        // Bilinear resize to [H, W, 3] normalized to [-1, 1]
        std::vector<float> img(H * W * 3);
        for (int y = 0; y < H; ++y) {
            float sy = (H > 1) ? ((float)y * (orig_h - 1) / (H - 1)) : 0.0f;
            int y0 = std::min((int)sy, orig_h - 1), y1 = std::min(y0 + 1, orig_h - 1);
            float wy = sy - y0;
            for (int x = 0; x < W; ++x) {
                float sx = (W > 1) ? ((float)x * (orig_w - 1) / (W - 1)) : 0.0f;
                int x0 = std::min((int)sx, orig_w - 1), x1 = std::min(x0 + 1, orig_w - 1);
                float wx = sx - x0;
                for (int c = 0; c < 3; ++c) {
                    float v00 = rgb[(y0 * orig_w + x0) * 3 + c];
                    float v01 = rgb[(y0 * orig_w + x1) * 3 + c];
                    float v10 = rgb[(y1 * orig_w + x0) * 3 + c];
                    float v11 = rgb[(y1 * orig_w + x1) * 3 + c];
                    float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
                    img[(y * W + x) * 3 + c] = (v / 255.0f - 0.5f) / 0.5f;
                }
            }
        }
        stbi_image_free(rgb);

        int P = (int)hdr.patch_size;  // 16
        int M = (int)hdr.merge_size;  // 2
        int gh = H / P, gw = W / P;
        int N = gh * gw;
        int N_merged = N / (M * M);
        int K_patch = 3 * P * P;  // 768
        int D = (int)hdr.hidden;  // 1152
        int I = (int)hdr.inter;   // 4304
        int NH = (int)hdr.num_heads;  // 16
        int Dh = D / NH;          // 72
        int G = (int)std::round(std::sqrt((double)hdr.num_pos));  // 48

        // Build patches in 2x2 spatial-merge order + bilinear pos_embed indices/weights + 2D RoPE cos/sin
        std::vector<float> h_patches((size_t)N * K_patch);
        std::vector<int> h_pidx(N * 4);
        std::vector<float> h_pw(N * 4);
        std::vector<float> h_cos(N * Dh), h_sin(N * Dh);

        int half_sp = Dh / 4;  // 18
        std::vector<float> inv_freq(half_sp);
        for (int i = 0; i < half_sp; ++i) {
            inv_freq[i] = 1.0f / std::pow(hdr.rope_theta, (float)(2 * i) / (float)(Dh / 2));
        }

        int tok = 0;
        for (int bh = 0; bh < gh / M; ++bh) {
            for (int bw = 0; bw < gw / M; ++bw) {
                for (int mh = 0; mh < M; ++mh) {
                    for (int mw = 0; mw < M; ++mw) {
                        int py = bh * M + mh;
                        int px = bw * M + mw;
                        // Patch pixels: [C=3, P=16, P=16]
                        float* dst = h_patches.data() + (size_t)tok * K_patch;
                        for (int c = 0; c < 3; ++c) {
                            for (int dy = 0; dy < P; ++dy) {
                                for (int dx = 0; dx < P; ++dx) {
                                    int iy = py * P + dy, ix = px * P + dx;
                                    dst[(c * P + dy) * P + dx] = img[(iy * W + ix) * 3 + c];
                                }
                            }
                        }
                        // Bilinear pos_embed (align_corners=True)
                        float gy = (gh > 1) ? ((float)py * (G - 1) / (gh - 1)) : 0.0f;
                        float gx = (gw > 1) ? ((float)px * (G - 1) / (gw - 1)) : 0.0f;
                        int y0 = std::min((int)gy, G - 1), y1 = std::min(y0 + 1, G - 1);
                        int x0 = std::min((int)gx, G - 1), x1 = std::min(x0 + 1, G - 1);
                        float wy = gy - y0, wx = gx - x0;
                        h_pidx[tok * 4 + 0] = y0 * G + x0; h_pw[tok * 4 + 0] = (1 - wy) * (1 - wx);
                        h_pidx[tok * 4 + 1] = y0 * G + x1; h_pw[tok * 4 + 1] = (1 - wy) * wx;
                        h_pidx[tok * 4 + 2] = y1 * G + x0; h_pw[tok * 4 + 2] = wy * (1 - wx);
                        h_pidx[tok * 4 + 3] = y1 * G + x1; h_pw[tok * 4 + 3] = wy * wx;
                        // 2D axial RoPE: [h_18, w_18, h_18, w_18]
                        for (int i = 0; i < half_sp; ++i) {
                            float ah = (float)py * inv_freq[i];
                            float aw = (float)px * inv_freq[i];
                            float ch_v = std::cos(ah), sh_v = std::sin(ah);
                            float cw_v = std::cos(aw), sw_v = std::sin(aw);
                            h_cos[tok * Dh + i] = ch_v;
                            h_sin[tok * Dh + i] = sh_v;
                            h_cos[tok * Dh + half_sp + i] = cw_v;
                            h_sin[tok * Dh + half_sp + i] = sw_v;
                            h_cos[tok * Dh + 2 * half_sp + i] = ch_v;
                            h_sin[tok * Dh + 2 * half_sp + i] = sh_v;
                            h_cos[tok * Dh + 3 * half_sp + i] = cw_v;
                            h_sin[tok * Dh + 3 * half_sp + i] = sw_v;
                        }
                        ++tok;
                    }
                }
            }
        }

        // Allocate temporary GPU buffers for ViT forward
        float *d_patches, *d_pw, *d_cos, *d_sin, *d_h, *d_n, *d_qkv, *d_ao, *d_mlp, *d_m1, *d_m2;
        int* d_pidx;
        cudaMalloc(&d_patches, (size_t)N * K_patch * sizeof(float));
        cudaMalloc(&d_pidx, (size_t)N * 4 * sizeof(int));
        cudaMalloc(&d_pw, (size_t)N * 4 * sizeof(float));
        cudaMalloc(&d_cos, (size_t)N * Dh * sizeof(float));
        cudaMalloc(&d_sin, (size_t)N * Dh * sizeof(float));
        cudaMalloc(&d_h, (size_t)N * D * sizeof(float));
        cudaMalloc(&d_n, (size_t)N * D * sizeof(float));
        cudaMalloc(&d_qkv, (size_t)N * 3 * D * sizeof(float));
        cudaMalloc(&d_ao, (size_t)N * D * sizeof(float));
        cudaMalloc(&d_mlp, (size_t)N * I * sizeof(float));
        cudaMalloc(&d_m1, (size_t)N_merged * (D * 4) * sizeof(float));
        cudaMalloc(&d_m2, (size_t)N_merged * hdr.out_hidden * sizeof(float));

        cudaMemcpyAsync(d_patches, h_patches.data(), (size_t)N * K_patch * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_pidx, h_pidx.data(), (size_t)N * 4 * sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_pw, h_pw.data(), (size_t)N * 4 * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_cos, h_cos.data(), (size_t)N * Dh * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_sin, h_sin.data(), (size_t)N * Dh * sizeof(float), cudaMemcpyHostToDevice, stream);

        // PatchEmbed + PosEmbed
        vis_patch_pos_embed_kernel<<<dim3((D + 7) / 8, N), 256, 0, stream>>>(
            d_patches, d_pe_w, d_pe_b, d_pos_emb, d_pidx, d_pw, N, D, K_patch, d_h);

        float attn_scale = 1.0f / std::sqrt((float)Dh);
        int rope_tot = N * NH * (Dh / 2);

        // 27 ViT blocks (8-row tiled GEMM -> 8x less weight traffic!)
        int nb_N = (N + 7) / 8;
        for (uint32_t b = 0; b < hdr.depth; ++b) {
            const auto& bk = blocks[b];
            vis_layernorm_kernel<<<N, 256, 0, stream>>>(d_h, bk.n1_w, bk.n1_b, N, D, 1e-6f, d_n);
            vis_linear_i8_kernel<<<dim3((3 * D + 7) / 8, nb_N), 256, 0, stream>>>(
                d_n, bk.qkv_w.q, bk.qkv_w.s, bk.qkv_b, N, 3 * D, D, d_qkv, false, false, false);
            vis_rope_qkv_kernel<<<(rope_tot + 255) / 256, 256, 0, stream>>>(d_qkv, d_cos, d_sin, N, NH, Dh);
            vis_bidir_attn_kernel<<<dim3(N, NH), 128, 0, stream>>>(d_qkv, N, NH, Dh, attn_scale, d_ao);
            vis_linear_i8_kernel<<<dim3((D + 7) / 8, nb_N), 256, 0, stream>>>(
                d_ao, bk.proj_w.q, bk.proj_w.s, bk.proj_b, N, D, D, d_h, false, false, true);

            vis_layernorm_kernel<<<N, 256, 0, stream>>>(d_h, bk.n2_w, bk.n2_b, N, D, 1e-6f, d_n);
            vis_linear_i8_kernel<<<dim3((I + 7) / 8, nb_N), 256, 0, stream>>>(
                d_n, bk.fc1_w.q, bk.fc1_w.s, bk.fc1_b, N, I, D, d_mlp, true, false, false);
            vis_linear_i8_kernel<<<dim3((D + 7) / 8, nb_N), 256, 0, stream>>>(
                d_mlp, bk.fc2_w.q, bk.fc2_w.s, bk.fc2_b, N, D, I, d_h, false, false, true);
        }

        // Merger: LayerNorm(1152) -> reshape [N/4, 4608] -> fc1(4608->4608) + GELU -> fc2(4608->2048)
        vis_layernorm_kernel<<<N, 256, 0, stream>>>(d_h, d_m_nw, d_m_nb, N, D, 1e-6f, d_n);
        int Dm = D * 4;  // 4608
        int nb_M = (N_merged + 7) / 8;
        vis_linear_i8_kernel<<<dim3((Dm + 7) / 8, nb_M), 256, 0, stream>>>(
            d_n, m_fc1_w.q, m_fc1_w.s, d_m_fc1_b, N_merged, Dm, Dm, d_m1, false, true, false);
        vis_linear_i8_kernel<<<dim3((hdr.out_hidden + 7) / 8, nb_M), 256, 0, stream>>>(
            d_m1, m_fc2_w.q, m_fc2_w.s, d_m_fc2_b, N_merged, (int)hdr.out_hidden, Dm, d_m2, false, false, false);

        half* d_out = nullptr;
        int tot_out = N_merged * (int)hdr.out_hidden;
        cudaMalloc(&d_out, (size_t)tot_out * sizeof(half));
        vis_f32_to_f16_kernel<<<(tot_out + 255) / 256, 256, 0, stream>>>(d_m2, d_out, tot_out);
        cudaStreamSynchronize(stream);

        cudaFree(d_patches); cudaFree(d_pidx); cudaFree(d_pw); cudaFree(d_cos); cudaFree(d_sin);
        cudaFree(d_h); cudaFree(d_n); cudaFree(d_qkv); cudaFree(d_ao); cudaFree(d_mlp); cudaFree(d_m1); cudaFree(d_m2);

        *d_out_embeds = d_out;
        *out_num_tokens = N_merged;
        fprintf(stderr, "[VortexQ Vision] Encoded %s (%dx%d -> %dx%d, %d vision tokens)\n",
                img_path.c_str(), orig_w, orig_h, W, H, N_merged);
        return true;
    }
};
