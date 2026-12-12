// VortexQ v2 Turbo — 100% From-Scratch Standalone C++17 + CUDA Engine for Qwen4-35B-A3B
// Architecture: 40L Hybrid (30 Gated DeltaNet + 10 Full Attn w/ Partial RoPE & Output Gate),
//               Hyper-Connections (HC=4), Layer-1 PLE N-gram (INT4 pinned host table, 0 VRAM),
//               256-Expert MoE (top-8, 1.625 bpw VQ15 int8 dp4a @ 237 GB/s) + Shared Expert.
// Zero external dependencies (no PyTorch, no vLLM, no llama.cpp, no cuBLAS).
// Compile: /usr/local/cuda/bin/nvcc -O3 -use_fast_math -arch=sm_86 -std=c++17 vortexq_qwen4.cu -o vortexq_qwen4

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "vortexq_vision.cuh"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err = (call);                                                         \
        if (err != cudaSuccess) {                                                         \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                 \
                    cudaGetErrorString(err));                                             \
            exit(1);                                                                      \
        }                                                                                 \
    } while (0)

constexpr int GROUP_SIZE = 128;
constexpr int TYPE_VQ15 = 15;
constexpr int TYPE_VQ2 = 2;
constexpr int TYPE_VQ4 = 4;
constexpr int TYPE_U8_BIT = 64;

// Qwen4-35B-A3B fixed architectural constants
constexpr int Q4_H = 2048;
constexpr int Q4_HC = 4;
constexpr int Q4_HCH = Q4_H * Q4_HC;  // 8192
constexpr int Q4_HC_LR = 256;
constexpr int Q4_E = 256;
constexpr int Q4_TOPK = 8;
constexpr int Q4_MOE_I = 512;
constexpr int Q4_LA_KH = 16;
constexpr int Q4_LA_VH = 32;
constexpr int Q4_LA_D = 128;
constexpr int Q4_LA_K = Q4_LA_KH * Q4_LA_D;                              // 2048 (K offset in qkv)
constexpr int Q4_LA_QKV = Q4_LA_KH * Q4_LA_D * 2 + Q4_LA_VH * Q4_LA_D;  // 8192
constexpr int Q4_LA_V = Q4_LA_VH * Q4_LA_D;                              // 4096
constexpr int Q4_SA_NH = 16;
constexpr int Q4_SA_NKV = 2;
constexpr int Q4_SA_D = 256;
constexpr int Q4_SA_ROPE_D = 64;  // partial_rotary_factor = 0.25

__device__ __forceinline__ int dp4a(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ void h8_flips(uint32_t sym, uint32_t& fl, uint32_t& fh) {
    uint32_t s0 = (sym & 1u) ? 0xFF00FF00u : 0u;
    uint32_t s1 = (sym & 2u) ? 0xFFFF0000u : 0u;
    uint32_t s3 = (sym & 8u) ? 0xFFFFFFFFu : 0u;
    uint32_t s2 = (sym & 4u) ? 0xFFFFFFFFu : 0u;
    fl = s0 ^ s1 ^ s3;
    fh = fl ^ s2;
}

#pragma pack(push, 1)
struct VXQHeader {
    char magic[4];
    uint32_t version, vocab_size, hidden_size, intermediate_size, num_layers;
    uint32_t num_heads, num_kv_heads, head_dim, max_position_embeddings;
    uint32_t bos_token_id, eos_token_id;
    float rms_norm_eps, rope_theta;
    uint32_t has_qkv_bias, tie_word_embeddings, num_tensors;
    uint64_t codebook_offset, tokenizer_offset, dir_offset;
};
#pragma pack(pop)

struct TensorMeta {
    std::string name;
    int qtype, rows, cols;
    uint64_t offset, nbytes;
};

static std::vector<TensorMeta> parse_tensor_dir(const char* ptr, size_t len) {
    std::string s(ptr, len);
    std::vector<TensorMeta> out;
    size_t i = 0;
    auto skip_ws = [&]() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t' || s[i] == ',')) i++;
    };
    auto parse_str = [&]() -> std::string {
        skip_ws();
        if (s[i] != '"') return "";
        i++;
        std::string r;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) i++;
            r.push_back(s[i++]);
        }
        if (i < s.size()) i++;
        return r;
    };
    auto parse_u64 = [&]() -> uint64_t {
        skip_ws();
        uint64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
        return v;
    };
    while (i < s.size()) {
        if (s[i] == '{') {
            i++;
            TensorMeta m{};
            while (i < s.size() && s[i] != '}') {
                std::string k = parse_str();
                skip_ws();
                if (i < s.size() && s[i] == ':') i++;
                skip_ws();
                if (k == "name") m.name = parse_str();
                else if (k == "qtype") m.qtype = (int)parse_u64();
                else if (k == "rows") m.rows = (int)parse_u64();
                else if (k == "cols") m.cols = (int)parse_u64();
                else if (k == "offset") m.offset = parse_u64();
                else if (k == "nbytes") m.nbytes = parse_u64();
                skip_ws();
            }
            if (i < s.size() && s[i] == '}') i++;
            if (!m.name.empty()) out.push_back(std::move(m));
        } else i++;
    }
    return out;
}

// ============================================================================
// Pure C++17 GPT-2 Byte-Level BPE Tokenizer
// ============================================================================
class BPETokenizer {
public:
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::vector<std::pair<std::string, int>> special_tokens;
    std::unordered_map<uint64_t, std::pair<int, int>> merges;
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    static std::string cp_to_utf8(uint32_t cp) {
        std::string r;
        if (cp < 0x80) r.push_back((char)cp);
        else if (cp < 0x800) { r.push_back((char)(0xC0 | (cp >> 6))); r.push_back((char)(0x80 | (cp & 0x3F))); }
        else { r.push_back((char)(0xE0 | (cp >> 12))); r.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); r.push_back((char)(0x80 | (cp & 0x3F))); }
        return r;
    }

    void init_byte_encoder() {
        bool printable[256] = {};
        for (int b = 33; b <= 126; ++b) printable[b] = true;
        for (int b = 161; b <= 172; ++b) printable[b] = true;
        for (int b = 174; b <= 255; ++b) printable[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = printable[b] ? (uint32_t)b : (uint32_t)(256 + n++);
            std::string u = cp_to_utf8(cp);
            byte_to_utf8[b] = u;
            utf8_to_byte[u] = (uint8_t)b;
        }
    }

    void load(const uint8_t* ptr) {
        init_byte_encoder();
        uint32_t vocab_size = 0, num_merges = 0;
        memcpy(&vocab_size, ptr, 4); memcpy(&num_merges, ptr + 4, 4); ptr += 8;
        id_to_token.resize(vocab_size);
        token_to_id.reserve(vocab_size * 2);
        for (uint32_t i = 0; i < vocab_size; ++i) {
            uint16_t blen = 0; memcpy(&blen, ptr, 2); ptr += 2;
            std::string tok((const char*)ptr, blen); ptr += blen;
            id_to_token[i] = tok;
            if (!tok.empty()) token_to_id[tok] = (int)i;
        }
        merges.reserve(num_merges * 2);
        for (uint32_t r = 0; r < num_merges; ++r) {
            uint32_t a, b, ab;
            memcpy(&a, ptr, 4); memcpy(&b, ptr + 4, 4); memcpy(&ab, ptr + 8, 4); ptr += 12;
            merges[((uint64_t)a << 32) | (uint64_t)b] = {(int)r, (int)ab};
        }
        static const char* kSpecials[] = {
            "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
            "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<tool_response>", "</tool_response>"
        };
        special_tokens.clear();
        for (const char* s : kSpecials) {
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) special_tokens.emplace_back(s, it->second);
        }
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }

    int special_id(const std::string& tok) const {
        auto it = token_to_id.find(tok);
        return it == token_to_id.end() ? -1 : it->second;
    }

    std::vector<int> encode_bpe_piece(const std::string& piece) const {
        std::vector<int> ids;
        ids.reserve(piece.size());
        for (unsigned char c : piece) {
            auto it = token_to_id.find(byte_to_utf8[c]);
            if (it != token_to_id.end()) ids.push_back(it->second);
        }
        while (ids.size() >= 2) {
            int best_rank = std::numeric_limits<int>::max(), best_pos = -1, best_new = -1;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                auto it = merges.find(((uint64_t)(uint32_t)ids[i] << 32) | (uint64_t)(uint32_t)ids[i + 1]);
                if (it != merges.end() && it->second.first < best_rank) {
                    best_rank = it->second.first; best_pos = (int)i; best_new = it->second.second;
                }
            }
            if (best_pos < 0) break;
            ids[best_pos] = best_new;
            ids.erase(ids.begin() + best_pos + 1);
        }
        return ids;
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> out;
        size_t i = 0;
        while (i < text.size()) {
            if (text[i] == '<') {
                bool matched = false;
                for (const auto& sp : special_tokens) {
                    if (i + sp.first.size() <= text.size() &&
                        text.compare(i, sp.first.size(), sp.first) == 0) {
                        out.push_back(sp.second);
                        i += sp.first.size();
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }
            size_t j = i;
            if (text[j] == '\n' || text[j] == '\r') {
                while (j < text.size() && (text[j] == '\n' || text[j] == '\r')) j++;
            } else {
                if (text[j] == ' ') {
                    j++;
                    if (j < text.size() && text[j] == '<') {
                        auto sub = encode_bpe_piece(text.substr(i, j - i));
                        out.insert(out.end(), sub.begin(), sub.end());
                        i = j;
                        continue;
                    }
                }
                if (j < text.size() && std::isalpha((unsigned char)text[j])) {
                    while (j < text.size() && std::isalpha((unsigned char)text[j])) j++;
                } else if (j < text.size() && std::isdigit((unsigned char)text[j])) {
                    j++;
                } else if (j < text.size()) {
                    unsigned char c = (unsigned char)text[j];
                    int step = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;
                    j = std::min(text.size(), j + (size_t)step);
                }
            }
            if (j == i) j++;
            auto sub = encode_bpe_piece(text.substr(i, j - i));
            out.insert(out.end(), sub.begin(), sub.end());
            i = j;
        }
        return out;
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= (int)id_to_token.size()) return "";
        const std::string& tok = id_to_token[id];
        std::string raw;
        size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = (unsigned char)tok[i];
            int step = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;
            std::string ch = tok.substr(i, step);
            auto it = utf8_to_byte.find(ch);
            if (it != utf8_to_byte.end()) raw.push_back((char)it->second);
            else raw.append(ch);
            i += step;
        }
        return raw;
    }
};

// ============================================================================
// Core VortexQ v2 Turbo Kernels (RHT-256 + dp4a VQ15/VQ2/VQ4)
// ============================================================================

__device__ __forceinline__ void fwht256_warp(float v[8], int lane) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a+b; v[i+1] = a-b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0=v[i], b0=v[i+2], a1=v[i+1], b1=v[i+3];
        v[i]=a0+b0; v[i+2]=a0-b0; v[i+1]=a1+b1; v[i+3]=a1-b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a+b; v[i+4] = a-b; }
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float o = __shfl_xor_sync(0xffffffffu, v[r], m);
            v[r] = (lane & m) ? (o - v[r]) : (v[r] + o);
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] *= 0.0625f;
}

__device__ __forceinline__ void quantize_block256_i8(
    const float v[8], int lane, int blk, int2* __restrict__ out_i8, float* __restrict__ out_scale) {
    float mx = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) mx = fmaxf(mx, fabsf(v[r]));
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    float sc = fmaxf(mx / 127.0f, 1e-8f);
    float inv = 1.0f / sc;
    if (lane == 0) out_scale[blk] = sc;
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int q0 = max(-127, min(127, __float2int_rn(v[r] * inv)));
        int q1 = max(-127, min(127, __float2int_rn(v[r + 4] * inv)));
        w0 |= ((uint32_t)(q0 & 0xFF)) << (r * 8);
        w1 |= ((uint32_t)(q1 & 0xFF)) << (r * 8);
    }
    out_i8[blk * 32 + lane] = make_int2((int)w0, (int)w1);
}

// Embed VQ2 + expand to 4 HyperConnection streams [8192]
__global__ void embed_vq2_hc4_kernel(
    const int* __restrict__ d_token_id,
    const half* __restrict__ s0_all, const uint8_t* __restrict__ i0_all,
    const half2* __restrict__ cb4_h2, const float* __restrict__ signs, half* __restrict__ hc_out) {
    int token_id = *d_token_id;
    int blk = blockIdx.x, lane = threadIdx.x;
    int n_groups = Q4_H >> 7;
    int g = blk * 2 + (lane >> 4), v_in_g = (lane & 15) * 2;
    size_t s_off = (size_t)token_id * n_groups + g;
    float s0 = __half2float(s0_all[s_off]);
    size_t i_off = s_off * 32 + v_in_g;
    uint8_t ia = i0_all[i_off], ib = i0_all[i_off + 1];
    float2 a0 = __half22float2(cb4_h2[ia*2]), a1 = __half22float2(cb4_h2[ia*2+1]);
    float2 b0 = __half22float2(cb4_h2[ib*2]), b1 = __half22float2(cb4_h2[ib*2+1]);
    float v[8] = {s0*a0.x, s0*a0.y, s0*a1.x, s0*a1.y, s0*b0.x, s0*b0.y, s0*b1.x, s0*b1.y};
    fwht256_warp(v, lane);
    int base_col = blk * 256 + lane * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        half hv = __float2half(v[r] * signs[lane * 8 + r]);
        hc_out[0 * Q4_H + base_col + r] = hv;
        hc_out[1 * Q4_H + base_col + r] = hv;
        hc_out[2 * Q4_H + base_col + r] = hv;
        hc_out[3 * Q4_H + base_col + r] = hv;
    }
}

// Qwen4 Group RMSNorm: out = norm(x) * (1.0 + weight)
// grid = (num_groups), block = (256)
__global__ void qwen4_group_rmsnorm_kernel(
    const half* __restrict__ x, const float* __restrict__ weight,
    int group_dim, float eps, half* __restrict__ out) {
    __shared__ float smem[8];
    int grp = blockIdx.x, tid = threadIdx.x;
    const half* xg = x + grp * group_dim;
    const float* wg = weight + grp * group_dim;
    half* og = out + grp * group_dim;
    float sq = 0.0f;
    for (int i = tid; i < group_dim; i += 256) { float v = __half2float(xg[i]); sq += v * v; }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float)group_dim + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < group_dim; i += 256) {
        og[i] = __float2half(__half2float(xg[i]) * inv * (1.0f + wg[i]));
    }
}

// Qwen4 head-shared RMSNorm (same weight [head_dim] across all heads, used for q_norm & k_norm!)
__global__ void qwen4_head_rmsnorm_kernel(
    half* __restrict__ x, const float* __restrict__ weight, int head_dim, float eps) {
    __shared__ float smem[8];
    int h = blockIdx.x, tid = threadIdx.x;
    half* xh = x + h * head_dim;
    float v = __half2float(xh[tid]);
    float sq = v * v;
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    xh[tid] = __float2half(v * smem[0] * (1.0f + weight[tid]));
}

__global__ void rht256_i8_kernel(
    const half* __restrict__ x, const float* __restrict__ signs,
    int2* __restrict__ out_i8, float* __restrict__ out_scale) {
    int blk = blockIdx.x, lane = threadIdx.x;
    int base_col = blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = __half2float(x[base_col + r]) * signs[lane * 8 + r];
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8, out_scale);
}

// Fused silu(x / 4.0) + rht256_i8 for HyperConnection input_mix_weight_down [256]
__global__ void hc_silu_div4_rht256_i8_kernel(
    const half* __restrict__ x, const float* __restrict__ signs,
    int2* __restrict__ out_i8, float* __restrict__ out_scale) {
    int lane = threadIdx.x;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float t = __half2float(x[lane * 8 + r]) * 0.25f;
        v[r] = (t / (1.0f + __expf(-t))) * signs[lane * 8 + r];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, 0, out_i8, out_scale);
}

// HyperConnection mix: out[i] = mean_{s=0..3}(sigmoid(up[s*H+i]) * hn[s*H+i])
__global__ void hc_mix_kernel(
    const half* __restrict__ hn, const half* __restrict__ up, half* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q4_H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        float u = __half2float(up[s * Q4_H + i]);
        float w = 1.0f / (1.0f + __expf(-u));
        acc += w * __half2float(hn[s * Q4_H + i]);
    }
    out[i] = __float2half(acc * 0.25f);
}

// HyperConnection injection weights: inj[s] = 2 * sigmoid((inj_w[s] . hn) / 4.0)
// grid = (4), block = (256)
__global__ void hc_inject_weights_kernel(
    const half* __restrict__ hn, const half* __restrict__ inj_w, float* __restrict__ inj_out) {
    __shared__ float smem[8];
    int s = blockIdx.x, tid = threadIdx.x;
    const half* w = inj_w + s * Q4_HCH;
    float acc = 0.0f;
    for (int i = tid; i < Q4_HCH; i += 256) acc = fmaf(__half2float(w[i]), __half2float(hn[i]), acc);
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if ((tid & 31) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        inj_out[s] = 2.0f / (1.0f + __expf(-tot * 0.25f));
    }
}

// HyperConnection residual inject: hc[s*H + i] += inj[s] * y[i]
__global__ void hc_inject_add_kernel(
    half* __restrict__ hc, const half* __restrict__ y, const float* __restrict__ inj) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q4_H) return;
    float yv = __half2float(y[i]);
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        hc[s * Q4_H + i] = __float2half(__half2float(hc[s * Q4_H + i]) + inj[s] * yv);
    }
}

// Generic FP16 GEMV for small matrices (in_proj_a/b [32, 2048], moe.gate [256, 2048], sh_gate [1, 2048])
__global__ void fp16_gemv_kernel(
    int M, int K, const half* __restrict__ W, const half* __restrict__ x, float* __restrict__ out) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    const half2* w2 = reinterpret_cast<const half2*>(W + (size_t)row * K);
    const half2* x2 = reinterpret_cast<const half2*>(x);
    float acc = 0.0f;
    for (int i = lane; i < (K >> 1); i += 32) {
        float2 wf = __half22float2(__ldg(w2 + i));
        float2 xf = __half22float2(__ldg(x2 + i));
        acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) out[row] = acc;
}

// VQ4 dp4a GEMV (2 rows/warp) -> half or float
template <typename OutT>
__global__ void __launch_bounds__(256) vq4_dp4a_gemv_kernel(
    int M, int K,
    const half* __restrict__ s0_all, const half* __restrict__ s1_all,
    const uint32_t* __restrict__ i0_u32, const uint32_t* __restrict__ i1_u32,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales, OutT* __restrict__ out) {
    __shared__ int sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    __syncthreads();
    int warp = tid >> 5, lane = tid & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int n_u32 = K >> 4, n_groups = K >> 7;
    const half* rs0 = s0_all + (size_t)row0 * n_groups;
    const half* rs1 = s1_all + (size_t)row0 * n_groups;
    const uint32_t* ri0 = i0_u32 + (size_t)row0 * n_u32;
    const uint32_t* ri1 = i1_u32 + (size_t)row0 * n_u32;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < n_u32; idx += 32) {
        int4 xv = __ldg(x_i8_4 + idx);
        float xsc = __ldg(x_scales + (idx >> 4));
        int g = idx >> 3;
        uint32_t q0a = __ldg(ri0 + idx), q1a = __ldg(ri1 + idx);
        float sa0 = __half2float(__ldg(rs0 + g)) * xsc, sa1 = __half2float(__ldg(rs1 + g)) * xsc;
        int d0a = dp4a(sm_cb[q0a & 255], xv.x, dp4a(sm_cb[(q0a >> 8) & 255], xv.y,
                  dp4a(sm_cb[(q0a >> 16) & 255], xv.z, dp4a(sm_cb[q0a >> 24], xv.w, 0))));
        int d1a = dp4a(sm_cb[q1a & 255], xv.x, dp4a(sm_cb[(q1a >> 8) & 255], xv.y,
                  dp4a(sm_cb[(q1a >> 16) & 255], xv.z, dp4a(sm_cb[q1a >> 24], xv.w, 0))));
        acc0 = fmaf(sa0, (float)d0a, fmaf(sa1, (float)d1a, acc0));

        uint32_t q0b = __ldg(ri0 + n_u32 + idx), q1b = __ldg(ri1 + n_u32 + idx);
        float sb0 = __half2float(__ldg(rs0 + n_groups + g)) * xsc, sb1 = __half2float(__ldg(rs1 + n_groups + g)) * xsc;
        int d0b = dp4a(sm_cb[q0b & 255], xv.x, dp4a(sm_cb[(q0b >> 8) & 255], xv.y,
                  dp4a(sm_cb[(q0b >> 16) & 255], xv.z, dp4a(sm_cb[q0b >> 24], xv.w, 0))));
        int d1b = dp4a(sm_cb[q1b & 255], xv.x, dp4a(sm_cb[(q1b >> 8) & 255], xv.y,
                  dp4a(sm_cb[(q1b >> 16) & 255], xv.z, dp4a(sm_cb[q1b >> 24], xv.w, 0))));
        acc1 = fmaf(sb0, (float)d0b, fmaf(sb1, (float)d1b, acc1));
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, half>) {
            out[row0] = __float2half(acc0 * cb4_scale);
            if (row0 + 1 < M) out[row0 + 1] = __float2half(acc1 * cb4_scale);
        } else {
            out[row0] = acc0 * cb4_scale;
            if (row0 + 1 < M) out[row0 + 1] = acc1 * cb4_scale;
        }
    }
}

// ============================================================================
// Qwen4 Gated DeltaNet (Linear Attention) Kernels
// ============================================================================

// Causal depthwise Conv1d (kernel=4, state_len=3) + SiLU for linear_attn [8192]
__global__ void la_conv1d_silu_kernel(
    const half* __restrict__ in_qkv,
    const float* __restrict__ conv_w,   // [8192, 4]
    float* __restrict__ conv_state,     // [3, 8192]
    half* __restrict__ out_qkv) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= Q4_LA_QKV) return;
    float s0 = conv_state[0 * Q4_LA_QKV + c];
    float s1 = conv_state[1 * Q4_LA_QKV + c];
    float s2 = conv_state[2 * Q4_LA_QKV + c];
    float x = __half2float(in_qkv[c]);
    const float* w = conv_w + c * 4;
    float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
    conv_state[0 * Q4_LA_QKV + c] = s1;
    conv_state[1 * Q4_LA_QKV + c] = s2;
    conv_state[2 * Q4_LA_QKV + c] = x;
    out_qkv[c] = __float2half(y / (1.0f + __expf(-y)));
}

// Gated Delta Rule + RMSNormGated(sigmoid) — 1 CTA per V-head (32 CTAs, 128 threads = dv 0..127)
__global__ void gated_delta_rule_kernel(
    const half* __restrict__ qkv,       // [8192] = Q[2048], K[2048], V[4096]
    const half* __restrict__ z,         // [4096]
    const float* __restrict__ a_proj,   // [32]
    const float* __restrict__ b_proj,   // [32]
    const float* __restrict__ A_log,    // [32]
    const float* __restrict__ dt_bias,  // [32]
    const float* __restrict__ norm_w,   // [128]
    float eps,
    float* __restrict__ state,          // [32, 128, 128] (fp32: [h, dk, dv])
    half* __restrict__ out) {           // [4096]
    int vh = blockIdx.x;  // 0..31
    int kh = vh >> 1;     // 0..15 (GVA repeat 2x)
    int dv = threadIdx.x; // 0..127

    __shared__ float sq[128], sk[128], red[4];
    float qv = __half2float(qkv[kh * 128 + dv]);
    float kv = __half2float(qkv[2048 + kh * 128 + dv]);
    float vv = __half2float(qkv[4096 + vh * 128 + dv]);

    int warp = dv >> 5, lane = dv & 31;
    float q2 = qv * qv, k2 = kv * kv;
    for (int m = 16; m > 0; m >>= 1) {
        q2 += __shfl_xor_sync(0xffffffffu, q2, m);
        k2 += __shfl_xor_sync(0xffffffffu, k2, m);
    }
    if (lane == 0) red[warp] = q2;
    __syncthreads();
    float q_inv = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f) * 0.0883883476f;  // * 1/sqrt(128)
    __syncthreads();
    if (lane == 0) red[warp] = k2;
    __syncthreads();
    float k_inv = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f);
    sq[dv] = qv * q_inv;
    sk[dv] = kv * k_inv;
    __syncthreads();

    float beta = 1.0f / (1.0f + __expf(-b_proj[vh]));
    float ax = a_proj[vh] + dt_bias[vh];
    float sp = (ax > 20.0f) ? ax : log1pf(__expf(ax));
    float decay = __expf(-__expf(A_log[vh]) * sp);

    float* S = state + (size_t)vh * 128 * 128;
    // Register-resident 1-pass DeltaNet: reads S ONCE, writes S ONCE (halves HBM traffic 240 -> 120 MB/tok!)
    float s_reg[128];
    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int dk = 0; dk < 128; ++dk) {
        float s_val = S[dk * 128 + dv] * decay;
        s_reg[dk] = s_val;
        kv_mem = fmaf(s_val, sk[dk], kv_mem);
    }
    float delta = (vv - kv_mem) * beta;
    float o_val = 0.0f;
    #pragma unroll 4
    for (int dk = 0; dk < 128; ++dk) {
        float s_val = fmaf(sk[dk], delta, s_reg[dk]);
        S[dk * 128 + dv] = s_val;
        o_val = fmaf(s_val, sq[dk], o_val);
    }

    // RMSNormGated (plain weight, sigmoid gate!)
    float o2 = o_val * o_val;
    for (int m = 16; m > 0; m >>= 1) o2 += __shfl_xor_sync(0xffffffffu, o2, m);
    if (lane == 0) red[warp] = o2;
    __syncthreads();
    float rms_inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps);
    float zv = __half2float(z[vh * 128 + dv]);
    float g = 1.0f / (1.0f + __expf(-zv));
    out[vh * 128 + dv] = __float2half(o_val * rms_inv * norm_w[dv] * g);
}

// ============================================================================
// Qwen4 Full Attention Kernels (10 layers, 16Q / 2KV, head_dim=256, partial RoPE=64)
// ============================================================================

// Split q_proj [16, 512] -> q [16, 256] and gate [16, 256]
__global__ void split_q_gate_kernel(const half* __restrict__ qg, half* __restrict__ q, half* __restrict__ gate) {
    int h = blockIdx.x, d = threadIdx.x;  // h=0..15, d=0..255
    q[h * 256 + d] = qg[h * 512 + d];
    gate[h * 256 + d] = qg[h * 512 + 256 + d];
}

// Repeat a 2048-dim vision embedding 4x across HyperConnection streams -> d_hc[8192]
__global__ void vision_embed_hc4_kernel(const half* __restrict__ vis_emb, half* __restrict__ out_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q4_H) return;
    half v = vis_emb[i];
    out_hc[0 * Q4_H + i] = v;
    out_hc[1 * Q4_H + i] = v;
    out_hc[2 * Q4_H + i] = v;
    out_hc[3 * Q4_H + i] = v;
}

// Partial RoPE (rotary_dim=64) on Q[16, 256] & K[2, 256], then quantize & store K, V into INT4 KV cache
// Each 256-dim vector -> 128 packed uint8 bytes (2 nibbles/byte) + 1 fp16 scale (3.94x smaller than FP16!)
__global__ void qwen4_rope_kv_store_i4_kernel(
    half* __restrict__ q, half* __restrict__ k, const half* __restrict__ v,
    uint8_t* __restrict__ k_q_cache, half* __restrict__ k_s_cache,
    uint8_t* __restrict__ v_q_cache, half* __restrict__ v_s_cache,
    const int* __restrict__ d_pos, float rope_theta) {
    int pos = *d_pos;
    int h = blockIdx.x, d = threadIdx.x;  // blockIdx.x: 0..15 Q, 16..17 KV; d: 0..255
    if (d < 32) {
        float freq = 1.0f / powf(rope_theta, (float)(2 * d) / (float)Q4_SA_ROPE_D);
        float ang = (float)pos * freq;
        float cs = cosf(ang), sn = sinf(ang);
        half* ptr = (h < Q4_SA_NH) ? (q + h * 256) : (k + (h - Q4_SA_NH) * 256);
        float x0 = __half2float(ptr[d]), x1 = __half2float(ptr[d + 32]);
        ptr[d] = __float2half(x0 * cs - x1 * sn);
        ptr[d + 32] = __float2half(x1 * cs + x0 * sn);
    }
    __syncthreads();
    if (h >= Q4_SA_NH) {
        int kvh = h - Q4_SA_NH;
        int warp = d >> 5, lane = d & 31;
        __shared__ float s_k[256], s_v[256], red_k[8], red_v[8];
        float kv = __half2float(k[kvh * 256 + d]);
        float vv = __half2float(v[kvh * 256 + d]);
        s_k[d] = kv; s_v[d] = vv;
        float mk = fabsf(kv), mv = fabsf(vv);
        for (int m = 16; m > 0; m >>= 1) {
            mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, m));
            mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, m));
        }
        if (lane == 0) { red_k[warp] = mk; red_v[warp] = mv; }
        __syncthreads();
        float k_max = fmaxf(fmaxf(fmaxf(red_k[0], red_k[1]), fmaxf(red_k[2], red_k[3])),
                            fmaxf(fmaxf(red_k[4], red_k[5]), fmaxf(red_k[6], red_k[7])));
        float v_max = fmaxf(fmaxf(fmaxf(red_v[0], red_v[1]), fmaxf(red_v[2], red_v[3])),
                            fmaxf(fmaxf(red_v[4], red_v[5]), fmaxf(red_v[6], red_v[7])));
        float ks = fmaxf(k_max, 1e-6f) / 7.5f;
        float vs = fmaxf(v_max, 1e-6f) / 7.5f;
        size_t vec_idx = (size_t)pos * Q4_SA_NKV + kvh;
        if (d == 0) {
            k_s_cache[vec_idx] = __float2half(ks);
            v_s_cache[vec_idx] = __float2half(vs);
        }
        if (d < 128) {
            float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
            int k0 = max(0, min(15, __float2int_rn(s_k[2 * d] * inv_ks + 7.5f)));
            int k1 = max(0, min(15, __float2int_rn(s_k[2 * d + 1] * inv_ks + 7.5f)));
            int v0 = max(0, min(15, __float2int_rn(s_v[2 * d] * inv_vs + 7.5f)));
            int v1 = max(0, min(15, __float2int_rn(s_v[2 * d + 1] * inv_vs + 7.5f)));
            k_q_cache[vec_idx * 128 + d] = (uint8_t)(k0 | (k1 << 4));
            v_q_cache[vec_idx * 128 + d] = (uint8_t)(v0 | (v1 << 4));
        }
    }
}

static constexpr int FLASH_SPLITS = 32;

// FlashDecoding Pass 1: 32 splits x 16 heads = 512 CTAs saturating all SMs from 4K to 128K!
// grid=(16, 32), block=(256)
__global__ void qwen4_flash_decode_split_kernel(
    const half* __restrict__ q,
    const uint8_t* __restrict__ k_q_cache, const half* __restrict__ k_s_cache,
    const uint8_t* __restrict__ v_q_cache, const half* __restrict__ v_s_cache,
    const int* __restrict__ d_pos,
    float* __restrict__ part_acc,   // [16, 32, 256]
    float* __restrict__ part_m,     // [16, 32]
    float* __restrict__ part_l) {   // [16, 32]
    int seq_len = (*d_pos) + 1;
    int h = blockIdx.x, s = blockIdx.y, d = threadIdx.x;
    int kvh = h / (Q4_SA_NH / Q4_SA_NKV);
    int warp = d >> 5, lane = d & 31;
    int byte_i = d >> 1, shift = (d & 1) << 2;
    __shared__ float warp_red[8];

    float qd = __half2float(q[h * 256 + d]);
    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;

    for (int t = s; t < seq_len; t += FLASH_SPLITS) {
        size_t vec_idx = (size_t)t * Q4_SA_NKV + kvh;
        uint8_t kb = __ldg(k_q_cache + vec_idx * 128 + byte_i);
        float ks = __half2float(__ldg(k_s_cache + vec_idx));
        float kval = ((float)((kb >> shift) & 0xF) - 7.5f) * ks;
        float prod = qd * kval;
        for (int m = 16; m > 0; m >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, m);
        if (lane == 0) warp_red[warp] = prod;
        __syncthreads();
        float sc = (warp_red[0]+warp_red[1]+warp_red[2]+warp_red[3]+warp_red[4]+warp_red[5]+warp_red[6]+warp_red[7]) * 0.0625f;
        __syncthreads();

        float nm = fmaxf(m_max, sc);
        float alpha = __expf(m_max - nm);
        float p = __expf(sc - nm);
        uint8_t vb = __ldg(v_q_cache + vec_idx * 128 + byte_i);
        float vs = __half2float(__ldg(v_s_cache + vec_idx));
        float vval = ((float)((vb >> shift) & 0xF) - 7.5f) * vs;
        acc = fmaf(acc, alpha, p * vval);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = nm;
    }
    int hs = h * FLASH_SPLITS + s;
    part_acc[(size_t)hs * 256 + d] = acc;
    if (d == 0) {
        part_m[hs] = m_max;
        part_l[hs] = l_sum;
    }
}

// FlashDecoding Pass 2: combine 32 splits with online log-sum-exp + sigmoid output gate
// grid=(16), block=(256)
__global__ void qwen4_flash_decode_reduce_kernel(
    const half* __restrict__ gate,
    const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
    half* __restrict__ out) {
    int h = blockIdx.x, d = threadIdx.x;
    __shared__ float sm_m[FLASH_SPLITS], sm_l[FLASH_SPLITS];
    if (d < FLASH_SPLITS) {
        sm_m[d] = part_m[h * FLASH_SPLITS + d];
        sm_l[d] = part_l[h * FLASH_SPLITS + d];
    }
    __syncthreads();

    float g_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < FLASH_SPLITS; ++s) g_max = fmaxf(g_max, sm_m[s]);

    float acc = 0.0f, l_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < FLASH_SPLITS; ++s) {
        if (sm_l[s] > 0.0f) {
            float w = __expf(sm_m[s] - g_max);
            l_tot = fmaf(sm_l[s], w, l_tot);
            acc = fmaf(part_acc[(size_t)(h * FLASH_SPLITS + s) * 256 + d], w, acc);
        }
    }
    float gv = __half2float(gate[h * 256 + d]);
    float sig_g = 1.0f / (1.0f + __expf(-gv));
    out[h * 256 + d] = __float2half((acc / fmaxf(l_tot, 1e-6f)) * sig_g);
}

// ============================================================================
// Qwen4 256-Expert MoE Kernels (Top-8 Router + VQ15/VQ2 dp4a + Shared Expert)
// ============================================================================

// Top-8 softmax router over 256 experts (1 CTA of 256 threads)
__global__ void moe_topk8_router_kernel(
    const float* __restrict__ logits, int* __restrict__ topk_ids, float* __restrict__ topk_w) {
    __shared__ float s_val[256];
    int tid = threadIdx.x;
    s_val[tid] = logits[tid];
    __syncthreads();
    if (tid == 0) {
        float mx = s_val[0];
        for (int i = 1; i < 256; ++i) mx = fmaxf(mx, s_val[i]);
        float sum_all = 0.0f;
        for (int i = 0; i < 256; ++i) { s_val[i] = expf(s_val[i] - mx); sum_all += s_val[i]; }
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
        for (int k = 0; k < Q4_TOPK; ++k) topk_w[k] /= fmaxf(sum_top, 1e-8f);
    }
}

// Batched top-8 MoE VQ15 dp4a GEMV: grid = ((M + 15) / 16, 8), block = 256
// If per_slot_x == false, all 8 slots share x_i8_4[0..K/16-1] (gate_up); else slot k uses x_i8_4 + k*(K/16) (down)!
template <bool U8S = false>
__global__ void __launch_bounds__(256) moe_vq15_dp4a_kernel(
    int M, int K, bool per_slot_x,
    const int* __restrict__ topk_ids,
    const half* __restrict__ scales_all,
    const uint32_t* __restrict__ base_all,
    const uint16_t* __restrict__ sym_all,
    const int2* __restrict__ cb8_i2, float cb8_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    half* __restrict__ out_all,
    const uint8_t* __restrict__ s0_u8_all = nullptr) {
    __shared__ int2 sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb8_i2[tid];
    __syncthreads();

    int slot = blockIdx.y;
    int expert = topk_ids[slot];
    int warp = tid >> 5, lane = tid & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;

    int n_u32 = K >> 5, n_groups = K >> 7;
    size_t g_row0 = (size_t)expert * M + row0;
    size_t e_s_off = g_row0 * n_groups;
    size_t e_b_off = g_row0 * n_u32;
    const half* rs0 = U8S ? nullptr : (scales_all + e_s_off);
    const uint8_t* rsu0 = U8S ? (s0_u8_all + e_s_off) : nullptr;
    // row0 is even -> (row0+1)>>4 == row0>>4 ALWAYS!
    float out_scale = U8S ? (cb8_scale * __half2float(__ldg(scales_all + (g_row0 >> 4))) * (1.0f / 255.0f)) : cb8_scale;
    const uint32_t* rb0 = base_all + e_b_off;
    const uint16_t* ry0 = sym_all + e_b_off;

    const int4* x4 = per_slot_x ? (x_i8_4 + (size_t)slot * (K >> 4)) : x_i8_4;
    const float* xsc_p = per_slot_x ? (x_scales + (size_t)slot * (K >> 8)) : x_scales;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < n_u32; idx += 32) {
        int4 xa = __ldg(x4 + idx * 2 + 0);
        int4 xb = __ldg(x4 + idx * 2 + 1);
        int xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float xsc = __ldg(xsc_p + (idx >> 3));

        uint32_t b4_0 = __ldg(rb0 + idx);
        uint16_t y4_0 = __ldg(ry0 + idx);
        float s0 = (U8S ? (float)__ldg(rsu0 + (idx >> 2)) : __half2float(__ldg(rs0 + (idx >> 2)))) * xsc;
        uint32_t b4_1 = __ldg(rb0 + n_u32 + idx);
        uint16_t y4_1 = __ldg(ry0 + n_u32 + idx);
        float s1 = (U8S ? (float)__ldg(rsu0 + n_groups + (idx >> 2)) : __half2float(__ldg(rs0 + n_groups + (idx >> 2)))) * xsc;

        int i0 = 0, i1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t fl0, fh0, fl1, fh1;
            int2 c0 = sm_cb[(b4_0 >> (k * 8)) & 255u];
            h8_flips((y4_0 >> (k * 4)) & 15u, fl0, fh0);
            i0 = dp4a((int)((uint32_t)c0.x ^ fl0), xs[2*k], i0);
            i0 = dp4a((int)((uint32_t)c0.y ^ fh0), xs[2*k+1], i0);

            int2 c1 = sm_cb[(b4_1 >> (k * 8)) & 255u];
            h8_flips((y4_1 >> (k * 4)) & 15u, fl1, fh1);
            i1 = dp4a((int)((uint32_t)c1.x ^ fl1), xs[2*k], i1);
            i1 = dp4a((int)((uint32_t)c1.y ^ fh1), xs[2*k+1], i1);
        }
        acc0 = fmaf(s0, (float)i0, acc0);
        acc1 = fmaf(s1, (float)i1, acc1);
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        half* dst = out_all + (size_t)slot * M;
        dst[row0] = __float2half(acc0 * out_scale);
        if (row0 + 1 < M) dst[row0 + 1] = __float2half(acc1 * out_scale);
    }
}

// Batched top-8 MoE VQ2 dp4a GEMV (for edge layers 0 and 39)
template <bool U8S = false>
__global__ void __launch_bounds__(256) moe_vq2_dp4a_kernel(
    int M, int K, bool per_slot_x,
    const int* __restrict__ topk_ids,
    const half* __restrict__ scales_all, const uint32_t* __restrict__ idx_all,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    half* __restrict__ out_all,
    const uint8_t* __restrict__ s0_u8_all = nullptr) {
    __shared__ int sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    __syncthreads();

    int slot = blockIdx.y;
    int expert = topk_ids[slot];
    int warp = tid >> 5, lane = tid & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;

    int n_u32 = K >> 4, n_groups = K >> 7;
    size_t g_row0 = (size_t)expert * M + row0;
    const half* rs0 = U8S ? nullptr : (scales_all + g_row0 * n_groups);
    const uint8_t* rsu0 = U8S ? (s0_u8_all + g_row0 * n_groups) : nullptr;
    float out_scale = U8S ? (cb4_scale * __half2float(__ldg(scales_all + (g_row0 >> 4))) * (1.0f / 255.0f)) : cb4_scale;
    const uint32_t* ri0 = idx_all + g_row0 * n_u32;
    const int4* x4 = per_slot_x ? (x_i8_4 + (size_t)slot * (K >> 4)) : x_i8_4;
    const float* xsc_p = per_slot_x ? (x_scales + (size_t)slot * (K >> 8)) : x_scales;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < n_u32; idx += 32) {
        int4 xv = __ldg(x4 + idx);
        float xsc = __ldg(xsc_p + (idx >> 4));
        uint32_t q0 = __ldg(ri0 + idx), q1 = __ldg(ri0 + n_u32 + idx);
        float s0 = (U8S ? (float)__ldg(rsu0 + (idx >> 3)) : __half2float(__ldg(rs0 + (idx >> 3)))) * xsc;
        float s1 = (U8S ? (float)__ldg(rsu0 + n_groups + (idx >> 3)) : __half2float(__ldg(rs0 + n_groups + (idx >> 3)))) * xsc;
        int i0 = dp4a(sm_cb[q0 & 255], xv.x, dp4a(sm_cb[(q0 >> 8) & 255], xv.y,
                 dp4a(sm_cb[(q0 >> 16) & 255], xv.z, dp4a(sm_cb[q0 >> 24], xv.w, 0))));
        int i1 = dp4a(sm_cb[q1 & 255], xv.x, dp4a(sm_cb[(q1 >> 8) & 255], xv.y,
                 dp4a(sm_cb[(q1 >> 16) & 255], xv.z, dp4a(sm_cb[q1 >> 24], xv.w, 0))));
        acc0 = fmaf(s0, (float)i0, acc0);
        acc1 = fmaf(s1, (float)i1, acc1);
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        half* dst = out_all + (size_t)slot * M;
        dst[row0] = __float2half(acc0 * out_scale);
        if (row0 + 1 < M) dst[row0 + 1] = __float2half(acc1 * out_scale);
    }
}

// Batched top-8 MoE VQ4 dp4a GEMV (for RCO high-precision down_proj / sensitive layers)
template <bool U8S = false>
__global__ void __launch_bounds__(256) moe_vq4_dp4a_kernel(
    int M, int K, bool per_slot_x,
    const int* __restrict__ topk_ids,
    const half* __restrict__ s0_all, const half* __restrict__ s1_all,
    const uint32_t* __restrict__ i0_all, const uint32_t* __restrict__ i1_all,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    half* __restrict__ out_all,
    const uint8_t* __restrict__ s0_u8_all = nullptr, const uint8_t* __restrict__ s1_u8_all = nullptr) {
    __shared__ int sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    __syncthreads();

    int slot = blockIdx.y;
    int expert = topk_ids[slot];
    int warp = tid >> 5, lane = tid & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;

    int n_u32 = K >> 4, n_groups = K >> 7;
    size_t g_row0 = (size_t)expert * M + row0;
    size_t e_s_off = g_row0 * n_groups;
    size_t e_i_off = g_row0 * n_u32;
    const half* rs0 = U8S ? nullptr : (s0_all + e_s_off);
    const half* rs1 = U8S ? nullptr : (s1_all + e_s_off);
    const uint8_t* rsu0 = U8S ? (s0_u8_all + e_s_off) : nullptr;
    const uint8_t* rsu1 = U8S ? (s1_u8_all + e_s_off) : nullptr;
    float bm0 = U8S ? (__half2float(__ldg(s0_all + (g_row0 >> 4))) * (1.0f / 255.0f)) : 1.0f;
    float bm1 = U8S ? (__half2float(__ldg(s1_all + (g_row0 >> 4))) * (1.0f / 255.0f)) : 1.0f;
    const uint32_t* ri0 = i0_all + e_i_off;
    const uint32_t* ri1 = i1_all + e_i_off;
    const int4* x4 = per_slot_x ? (x_i8_4 + (size_t)slot * (K >> 4)) : x_i8_4;
    const float* xsc_p = per_slot_x ? (x_scales + (size_t)slot * (K >> 8)) : x_scales;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < n_u32; idx += 32) {
        int4 xv = __ldg(x4 + idx);
        float xsc = __ldg(xsc_p + (idx >> 4));
        int g = idx >> 3;
        uint32_t q00 = __ldg(ri0 + idx), q01 = __ldg(ri1 + idx);
        uint32_t q10 = __ldg(ri0 + n_u32 + idx), q11 = __ldg(ri1 + n_u32 + idx);
        float s00 = (U8S ? ((float)__ldg(rsu0 + g) * bm0) : __half2float(__ldg(rs0 + g))) * xsc;
        float s01 = (U8S ? ((float)__ldg(rsu1 + g) * bm1) : __half2float(__ldg(rs1 + g))) * xsc;
        float s10 = (U8S ? ((float)__ldg(rsu0 + n_groups + g) * bm0) : __half2float(__ldg(rs0 + n_groups + g))) * xsc;
        float s11 = (U8S ? ((float)__ldg(rsu1 + n_groups + g) * bm1) : __half2float(__ldg(rs1 + n_groups + g))) * xsc;
        int d00 = dp4a(sm_cb[q00 & 255], xv.x, dp4a(sm_cb[(q00 >> 8) & 255], xv.y,
                  dp4a(sm_cb[(q00 >> 16) & 255], xv.z, dp4a(sm_cb[q00 >> 24], xv.w, 0))));
        int d01 = dp4a(sm_cb[q01 & 255], xv.x, dp4a(sm_cb[(q01 >> 8) & 255], xv.y,
                  dp4a(sm_cb[(q01 >> 16) & 255], xv.z, dp4a(sm_cb[q01 >> 24], xv.w, 0))));
        int d10 = dp4a(sm_cb[q10 & 255], xv.x, dp4a(sm_cb[(q10 >> 8) & 255], xv.y,
                  dp4a(sm_cb[(q10 >> 16) & 255], xv.z, dp4a(sm_cb[q10 >> 24], xv.w, 0))));
        int d11 = dp4a(sm_cb[q11 & 255], xv.x, dp4a(sm_cb[(q11 >> 8) & 255], xv.y,
                  dp4a(sm_cb[(q11 >> 16) & 255], xv.z, dp4a(sm_cb[q11 >> 24], xv.w, 0))));
        acc0 = fmaf(s00, (float)d00, fmaf(s01, (float)d01, acc0));
        acc1 = fmaf(s10, (float)d10, fmaf(s11, (float)d11, acc1));
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        half* dst = out_all + (size_t)slot * M;
        dst[row0] = __float2half(acc0 * cb4_scale);
        if (row0 + 1 < M) dst[row0 + 1] = __float2half(acc1 * cb4_scale);
    }
}

// Batched SwiGLU + RHT-256 -> int8 for 8 experts (gate_up[slot, 0..511] = gate, [512..1023] = up)
// grid = (2, 8), block = (32)
__global__ void moe_swiglu_rht256_i8_kernel(
    const half* __restrict__ gate_up, const float* __restrict__ signs,
    int2* __restrict__ out_i8, float* __restrict__ out_scale) {
    int blk = blockIdx.x, slot = blockIdx.y, lane = threadIdx.x;
    const half* gu = gate_up + slot * (2 * Q4_MOE_I);
    int base_col = blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float g = __half2float(gu[base_col + r]);
        float u = __half2float(gu[Q4_MOE_I + base_col + r]);
        v[r] = (g / (1.0f + __expf(-g))) * u * signs[lane * 8 + r];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, slot * 2 + blk, out_i8, out_scale);
}

// Shared expert SwiGLU + RHT-256 -> int8: grid=(2), block=(32)
__global__ void shared_swiglu_rht256_i8_kernel(
    const half* __restrict__ gate, const half* __restrict__ up, const float* __restrict__ signs,
    int2* __restrict__ out_i8, float* __restrict__ out_scale) {
    int blk = blockIdx.x, lane = threadIdx.x;
    int base_col = blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float g = __half2float(gate[base_col + r]);
        float u = __half2float(up[base_col + r]);
        v[r] = (g / (1.0f + __expf(-g))) * u * signs[lane * 8 + r];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8, out_scale);
}

// Combine top-8 expert outputs + sigmoid(sh_gate) * shared_out -> out[2048]
__global__ void moe_combine_kernel(
    const half* __restrict__ exp_out, const float* __restrict__ topk_w,
    const half* __restrict__ sh_out, const float* __restrict__ sh_gate_logit,
    half* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q4_H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < Q4_TOPK; ++k) acc = fmaf(topk_w[k], __half2float(exp_out[k * Q4_H + i]), acc);
    float sg = 1.0f / (1.0f + __expf(-sh_gate_logit[0]));
    acc = fmaf(sg, __half2float(sh_out[i]), acc);
    out[i] = __float2half(acc);
}

// PLE Layer 1 gate + dilated conv1d (kernel=4, dilation=3, state_len=9) + add to hc[8192]
__global__ void ple_gate_kernel(
    const half* __restrict__ key_n, const half* __restrict__ q_n, const half* __restrict__ val,
    half* __restrict__ gv_out) {
    __shared__ float smem[8];
    int s = blockIdx.x, tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < Q4_H; i += 256) {
        acc = fmaf(__half2float(key_n[s * Q4_H + i]), __half2float(q_n[s * Q4_H + i]), acc);
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if ((tid & 31) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float g = (smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]) * 0.0220970869f;  // / sqrt(2048)
        float sg = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
        smem[0] = 1.0f / (1.0f + __expf(-sg));
    }
    __syncthreads();
    float gate = smem[0];
    for (int i = tid; i < Q4_H; i += 256) {
        gv_out[s * Q4_H + i] = __float2half(gate * __half2float(val[i]));
    }
}

__global__ void ple_dilated_conv_add_kernel(
    half* __restrict__ hc, const half* __restrict__ gv, const half* __restrict__ gv_n,
    const float* __restrict__ conv_w, float* __restrict__ conv_state) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= Q4_HCH) return;
    // state holds last 9 tokens [0..8] where 8 is most recent; dilation=3 -> taps at 0, 3, 6, and current!
    float x = __half2float(gv_n[c]);
    const float* w = conv_w + c * 4;
    float y = conv_state[0 * Q4_HCH + c] * w[0]
            + conv_state[3 * Q4_HCH + c] * w[1]
            + conv_state[6 * Q4_HCH + c] * w[2]
            + x * w[3];
    for (int t = 0; t < 8; ++t) conv_state[t * Q4_HCH + c] = conv_state[(t + 1) * Q4_HCH + c];
    conv_state[8 * Q4_HCH + c] = x;
    float cy = y / (1.0f + __expf(-y));
    hc[c] = __float2half(__half2float(hc[c]) + __half2float(gv[c]) + cy);
}

// 2-stage parallel argmax across 32 CTAs (8192 threads -> ~10x faster than 1-CTA scan on V=248320!)
static constexpr int ARGMAX_CTAS = 32;

__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits, int V,
    float* __restrict__ block_val, int* __restrict__ block_idx) {
    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    int tid = threadIdx.x;
    int stride = ARGMAX_CTAS * 256;
    float best_v = -1e30f; int best_i = 0;
    for (int i = blockIdx.x * 256 + tid; i < V; i += stride) {
        float v = __ldg(logits + i);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31) == 0) { sm_val[tid >> 5] = best_v; sm_idx[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_val[0]; int fi = sm_idx[0];
        for (int w = 1; w < 8; ++w) if (sm_val[w] > fv) { fv = sm_val[w]; fi = sm_idx[w]; }
        block_val[blockIdx.x] = fv;
        block_idx[blockIdx.x] = fi;
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ block_val, const int* __restrict__ block_idx, int* __restrict__ d_out_tok) {
    int lane = threadIdx.x;
    float best_v = block_val[lane];
    int best_i = block_idx[lane];
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) *d_out_tok = best_i;
}

#include "vortexq_prefill.cuh"

// ============================================================================
// GPU Weight Structures
// ============================================================================
struct QuantMatrix {
    int qtype = 0, rows = 0, cols = 0;
    half *s0 = nullptr, *s1 = nullptr;
    uint8_t *s0_u8 = nullptr, *s1_u8 = nullptr;
    uint8_t *i0 = nullptr, *i1 = nullptr;
};

struct HCWeights {
    float* norm = nullptr;
    QuantMatrix down, up;
    half* inj = nullptr;
};

struct Qwen4Layer {
    bool is_full_attn = false;
    HCWeights ahc, mhc;
    // Linear attention
    float *la_A_log = nullptr, *la_dt_bias = nullptr, *la_conv1d = nullptr, *la_norm = nullptr;
    half *la_in_a = nullptr, *la_in_b = nullptr;
    QuantMatrix la_qkv, la_z, la_out;
    // Full attention
    float *sa_q_norm = nullptr, *sa_k_norm = nullptr;
    QuantMatrix sa_wq, sa_wk, sa_wv, sa_wo;
    // MoE
    half *moe_gate = nullptr, *moe_sh_gate = nullptr;
    QuantMatrix moe_sh_g, moe_sh_u, moe_sh_d;
    QuantMatrix moe_gu, moe_dn;
};

static QuantMatrix upload_qmat(const uint8_t* base, const TensorMeta& m) {
    QuantMatrix q;
    q.qtype = m.qtype; q.rows = m.rows; q.cols = m.cols;
    size_t n_groups = (size_t)m.cols / GROUP_SIZE;
    bool is_u8 = (m.qtype & TYPE_U8_BIT) != 0;
    int base_qt = m.qtype & ~TYPE_U8_BIT;
    size_t s_bytes = (size_t)m.rows * n_groups * sizeof(half);
    size_t bmax_bytes = ((size_t)m.rows / 16) * sizeof(half);
    size_t su8_bytes = (size_t)m.rows * n_groups;
    const uint8_t* p = base + m.offset;
    if (base_qt == TYPE_VQ15) {
        size_t b_bytes = (size_t)m.rows * n_groups * 16;
        size_t sym_bytes = (size_t)m.rows * n_groups * 8;
        if (is_u8) {
            CUDA_CHECK(cudaMalloc(&q.s0, bmax_bytes));
            CUDA_CHECK(cudaMalloc(&q.s0_u8, su8_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, bmax_bytes, cudaMemcpyHostToDevice)); p += bmax_bytes;
            CUDA_CHECK(cudaMemcpy(q.s0_u8, p, su8_bytes, cudaMemcpyHostToDevice)); p += su8_bytes;
        } else {
            CUDA_CHECK(cudaMalloc(&q.s0, s_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, s_bytes, cudaMemcpyHostToDevice)); p += s_bytes;
        }
        CUDA_CHECK(cudaMalloc(&q.i0, b_bytes));
        CUDA_CHECK(cudaMalloc(&q.i1, sym_bytes));
        CUDA_CHECK(cudaMemcpy(q.i0, p, b_bytes, cudaMemcpyHostToDevice)); p += b_bytes;
        CUDA_CHECK(cudaMemcpy(q.i1, p, sym_bytes, cudaMemcpyHostToDevice));
    } else if (base_qt == TYPE_VQ2) {
        size_t i_bytes = (size_t)m.rows * n_groups * 32;
        if (is_u8) {
            CUDA_CHECK(cudaMalloc(&q.s0, bmax_bytes));
            CUDA_CHECK(cudaMalloc(&q.s0_u8, su8_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, bmax_bytes, cudaMemcpyHostToDevice)); p += bmax_bytes;
            CUDA_CHECK(cudaMemcpy(q.s0_u8, p, su8_bytes, cudaMemcpyHostToDevice)); p += su8_bytes;
        } else {
            CUDA_CHECK(cudaMalloc(&q.s0, s_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, s_bytes, cudaMemcpyHostToDevice)); p += s_bytes;
        }
        CUDA_CHECK(cudaMalloc(&q.i0, i_bytes));
        CUDA_CHECK(cudaMemcpy(q.i0, p, i_bytes, cudaMemcpyHostToDevice));
    } else if (base_qt == TYPE_VQ4) {
        size_t i_bytes = (size_t)m.rows * n_groups * 32;
        if (is_u8) {
            CUDA_CHECK(cudaMalloc(&q.s0, bmax_bytes)); CUDA_CHECK(cudaMalloc(&q.s0_u8, su8_bytes));
            CUDA_CHECK(cudaMalloc(&q.s1, bmax_bytes)); CUDA_CHECK(cudaMalloc(&q.s1_u8, su8_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, bmax_bytes, cudaMemcpyHostToDevice)); p += bmax_bytes;
            CUDA_CHECK(cudaMemcpy(q.s0_u8, p, su8_bytes, cudaMemcpyHostToDevice)); p += su8_bytes;
            CUDA_CHECK(cudaMemcpy(q.s1, p, bmax_bytes, cudaMemcpyHostToDevice)); p += bmax_bytes;
            CUDA_CHECK(cudaMemcpy(q.s1_u8, p, su8_bytes, cudaMemcpyHostToDevice)); p += su8_bytes;
        } else {
            CUDA_CHECK(cudaMalloc(&q.s0, s_bytes)); CUDA_CHECK(cudaMalloc(&q.s1, s_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, s_bytes, cudaMemcpyHostToDevice)); p += s_bytes;
            CUDA_CHECK(cudaMemcpy(q.s1, p, s_bytes, cudaMemcpyHostToDevice)); p += s_bytes;
        }
        CUDA_CHECK(cudaMalloc(&q.i0, i_bytes)); CUDA_CHECK(cudaMalloc(&q.i1, i_bytes));
        CUDA_CHECK(cudaMemcpy(q.i0, p, i_bytes, cudaMemcpyHostToDevice)); p += i_bytes;
        CUDA_CHECK(cudaMemcpy(q.i1, p, i_bytes, cudaMemcpyHostToDevice));
    }
    return q;
}

template <typename T>
static T* upload_raw(const uint8_t* base, const TensorMeta& m) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, m.nbytes));
    CUDA_CHECK(cudaMemcpy(d, base + m.offset, m.nbytes, cudaMemcpyHostToDevice));
    return d;
}

static void launch_vq4(
    const QuantMatrix& w, const int* cb4_i1, float cb4_sc,
    const int4* x4, const float* xsc, half* out, cudaStream_t s) {
    vq4_dp4a_gemv_kernel<half><<<(w.rows + 15) / 16, 256, 0, s>>>(
        w.rows, w.cols, w.s0, w.s1, (const uint32_t*)w.i0, (const uint32_t*)w.i1,
        cb4_i1, cb4_sc, x4, xsc, out);
}

static void launch_vq4_batch(
    int B, const QuantMatrix& w, const int* cb4_i1, float cb4_sc,
    const int4* x4, const float* xsc, half* out, cudaStream_t s) {
    vq4_dp4a_batch_kernel<<<(w.rows + 7) / 8, 256, 0, s>>>(
        B, w.rows, w.cols, w.s0, w.s1, (const uint32_t*)w.i0, (const uint32_t*)w.i1,
        cb4_i1, cb4_sc, x4, xsc, out);
}

#include "vortexq_dflash2.cuh"
#include "vortexq_expcache.cuh"

// ============================================================================
// Main Runner
// ============================================================================
int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.vxq> <ngram.int4> [-p prompt] [-n max_tokens] [-c max_ctx] [--slots N] [--vision model.vxv] [--image img.jpg] [--max-edge 512]\n", argv[0]);
        return 1;
    }
    std::string model_path = argv[1];
    std::string ngram_path = argv[2];
    std::string prompt = "Explain in 3 concise sentences how a 35-billion-parameter MoE model runs on a 12GB GPU.";
    std::string vision_path, image_path, mtp_path, dflash_path;
    int max_tokens = 128, max_ctx = 4096, num_slots = 1, max_edge = 512, mtp_draft = 2, dflash_tap = 0;
    int exp_cache_slots = 0, vram_budget_mb = 0;
    bool raw_prompt = false, daemon_mode = false;

    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-p" && i + 1 < argc) prompt = argv[++i];
        else if (a == "-n" && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (a == "-c" && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (a == "--slots" && i + 1 < argc) num_slots = std::max(1, atoi(argv[++i]));
        else if (a == "--vision" && i + 1 < argc) vision_path = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
        else if (a == "--mtp-draft" && i + 1 < argc) mtp_draft = std::max(1, std::min(2, atoi(argv[++i])));
        else if (a == "--dflash" && i + 1 < argc) dflash_path = argv[++i];
        else if (a == "--dflash-tap" && i + 1 < argc) dflash_tap = std::max(0, std::min(2, atoi(argv[++i])));
        else if (a == "--expert-cache" && i + 1 < argc) exp_cache_slots = std::max(0, std::min(Q4_E, atoi(argv[++i])));
        else if (a == "--vram-mb" && i + 1 < argc) vram_budget_mb = std::max(2048, atoi(argv[++i]));
        else if (a == "--image" && i + 1 < argc) image_path = argv[++i];
        else if (a == "--max-edge" && i + 1 < argc) max_edge = std::max(64, atoi(argv[++i]));
        else if (a == "--raw") raw_prompt = true;
        else if (a == "--daemon") daemon_mode = true;
    }

    int fd = open(model_path.c_str(), O_RDONLY);
    if (fd < 0) { perror("open vxq"); return 1; }
    struct stat st{}; fstat(fd, &st);
    size_t file_size = (size_t)st.st_size;
    const uint8_t* mapped = (const uint8_t*)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);

    int ng_fd = open(ngram_path.c_str(), O_RDONLY);
    if (ng_fd < 0) { perror("open ngram"); return 1; }
    struct stat ng_st{}; fstat(ng_fd, &ng_st);
    const uint8_t* ng_map = (const uint8_t*)mmap(nullptr, (size_t)ng_st.st_size, PROT_READ, MAP_PRIVATE, ng_fd, 0);
    const uint8_t* ng_rows = ng_map + 20;  // 4B magic + 8B total_rows + 8B dim

    VXQHeader hdr{}; memcpy(&hdr, mapped, sizeof(hdr));
    fprintf(stderr, "[VortexQ Qwen4-35B-A3B] File: %.2f GiB + %.0f MB host N-gram | L=%u H=%u V=%u\n",
            (double)file_size / (1024.0*1024.0*1024.0), (double)ng_st.st_size / (1024.0*1024.0),
            hdr.num_layers, hdr.hidden_size, hdr.vocab_size);

    auto t_load0 = std::chrono::steady_clock::now();
    BPETokenizer tok;
    tok.load(mapped + hdr.tokenizer_offset);

    // Upload codebooks (fp16 cb4 for embed, int8 cb4 & cb8 for dp4a) + signs
    half2* d_cb4_h2 = nullptr; float* d_signs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cb4_h2, 2048)); CUDA_CHECK(cudaMalloc(&d_signs, 1024));
    CUDA_CHECK(cudaMemcpy(d_cb4_h2, mapped + hdr.codebook_offset, 2048, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_signs, mapped + hdr.codebook_offset + 2048, 1024, cudaMemcpyHostToDevice));

    const uint16_t* cb4_raw = (const uint16_t*)(mapped + hdr.codebook_offset);
    float cb4_f[1024], cb4_max = 0.0f;
    for (int i = 0; i < 1024; ++i) { half h; memcpy(&h, &cb4_raw[i], 2); cb4_f[i] = __half2float(h); cb4_max = std::max(cb4_max, std::fabs(cb4_f[i])); }
    float cb4_scale = cb4_max / 127.0f;
    int cb4_i1_h[256];
    for (int i = 0; i < 256; ++i) {
        uint32_t w = 0;
        for (int j = 0; j < 4; ++j) w |= ((uint32_t)(std::max(-127, std::min(127, (int)std::lrintf(cb4_f[i*4+j]/cb4_scale))) & 0xFF)) << (j*8);
        cb4_i1_h[i] = (int)w;
    }
    int* d_cb4_i1 = nullptr; CUDA_CHECK(cudaMalloc(&d_cb4_i1, 256 * 4));
    CUDA_CHECK(cudaMemcpy(d_cb4_i1, cb4_i1_h, 256 * 4, cudaMemcpyHostToDevice));

    const uint16_t* cb8_raw = (const uint16_t*)(mapped + hdr.codebook_offset + 3072);
    float cb8_f[2048], cb8_max = 0.0f;
    for (int i = 0; i < 2048; ++i) { half h; memcpy(&h, &cb8_raw[i], 2); cb8_f[i] = __half2float(h); cb8_max = std::max(cb8_max, std::fabs(cb8_f[i])); }
    float cb8_scale = cb8_max / 127.0f;
    int2 cb8_i2_h[256];
    for (int i = 0; i < 256; ++i) {
        uint32_t w0 = 0, w1 = 0;
        for (int j = 0; j < 4; ++j) {
            w0 |= ((uint32_t)(std::max(-127, std::min(127, (int)std::lrintf(cb8_f[i*8+j]/cb8_scale))) & 0xFF)) << (j*8);
            w1 |= ((uint32_t)(std::max(-127, std::min(127, (int)std::lrintf(cb8_f[i*8+j+4]/cb8_scale))) & 0xFF)) << (j*8);
        }
        cb8_i2_h[i] = make_int2((int)w0, (int)w1);
    }
    int2* d_cb8_i2 = nullptr; CUDA_CHECK(cudaMalloc(&d_cb8_i2, 256 * sizeof(int2)));
    CUDA_CHECK(cudaMemcpy(d_cb8_i2, cb8_i2_h, 256 * sizeof(int2), cudaMemcpyHostToDevice));

    uint64_t dir_len = 0; memcpy(&dir_len, mapped + hdr.dir_offset, 8);
    auto metas = parse_tensor_dir((const char*)(mapped + hdr.dir_offset + 8), (size_t)dir_len);
    std::unordered_map<std::string, TensorMeta> tmap;
    for (auto& m : metas) tmap[m.name] = m;

    QuantMatrix d_embed = upload_qmat(mapped, tmap.at("embed_tokens"));
    QuantMatrix d_lm_head = upload_qmat(mapped, tmap.at("lm_head"));
    HCWeights final_hc;
    final_hc.norm = upload_raw<float>(mapped, tmap.at("final_hc.norm"));
    final_hc.down = upload_qmat(mapped, tmap.at("final_hc.down"));
    final_hc.up = upload_qmat(mapped, tmap.at("final_hc.up"));

    // PLE Layer 1 weights + host metadata
    float *ple_nk = upload_raw<float>(mapped, tmap.at("ple.norm_key"));
    float *ple_nq = upload_raw<float>(mapped, tmap.at("ple.norm_query"));
    float *ple_nc = upload_raw<float>(mapped, tmap.at("ple.norm_conv"));
    float *ple_cw = upload_raw<float>(mapped, tmap.at("ple.conv1d"));
    QuantMatrix ple_kp = upload_qmat(mapped, tmap.at("ple.key_proj"));
    QuantMatrix ple_vp = upload_qmat(mapped, tmap.at("ple.value_proj"));
    int64_t ple_mult[3], ple_vs[16], ple_vo[16];
    memcpy(ple_mult, mapped + tmap.at("ple.multipliers").offset, 24);
    memcpy(ple_vs, mapped + tmap.at("ple.vocab_sizes").offset, 128);
    memcpy(ple_vo, mapped + tmap.at("ple.vocab_offsets").offset, 128);

    // Auto-enable per-expert VRAM LRU cache when VRAM budget is specified or GPU < file_size + 512 MiB (e.g. RTX 2060 6GB!)
    {
        size_t fb0 = 0, tb0 = 0; cudaMemGetInfo(&fb0, &tb0);
        if (exp_cache_slots == 0 && vram_budget_mb == 0 && tb0 < file_size + (512ULL << 20)) {
            vram_budget_mb = std::max(4096, (int)(tb0 / (1024ULL * 1024ULL)) - 220);
            fprintf(stderr, "[VortexQ] Auto-enabling 6GB/low-VRAM Expert LRU Cache (budget=%d MiB on %.2f GiB GPU)\n",
                    vram_budget_mb, (double)tb0 / (1024.0*1024.0*1024.0));
        }
    }
    bool defer_moe_upload = (exp_cache_slots > 0 && exp_cache_slots < Q4_E) || (vram_budget_mb > 0);

    // Upload 40 layers (dense weights always in VRAM; MoE experts full or LRU-cached)
    std::vector<Qwen4Layer> layers(hdr.num_layers);
    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
        std::string p = "L" + std::to_string(l) + ".";
        auto& lw = layers[l];
        lw.is_full_attn = ((l + 1) % 4 == 0);
        lw.ahc.norm = upload_raw<float>(mapped, tmap.at(p + "ahc.norm"));
        lw.ahc.down = upload_qmat(mapped, tmap.at(p + "ahc.down"));
        lw.ahc.up = upload_qmat(mapped, tmap.at(p + "ahc.up"));
        lw.ahc.inj = upload_raw<half>(mapped, tmap.at(p + "ahc.inj"));
        lw.mhc.norm = upload_raw<float>(mapped, tmap.at(p + "mhc.norm"));
        lw.mhc.down = upload_qmat(mapped, tmap.at(p + "mhc.down"));
        lw.mhc.up = upload_qmat(mapped, tmap.at(p + "mhc.up"));
        lw.mhc.inj = upload_raw<half>(mapped, tmap.at(p + "mhc.inj"));
        if (!lw.is_full_attn) {
            lw.la_A_log = upload_raw<float>(mapped, tmap.at(p + "la.A_log"));
            lw.la_dt_bias = upload_raw<float>(mapped, tmap.at(p + "la.dt_bias"));
            lw.la_conv1d = upload_raw<float>(mapped, tmap.at(p + "la.conv1d"));
            lw.la_norm = upload_raw<float>(mapped, tmap.at(p + "la.norm"));
            lw.la_in_a = upload_raw<half>(mapped, tmap.at(p + "la.in_a"));
            lw.la_in_b = upload_raw<half>(mapped, tmap.at(p + "la.in_b"));
            lw.la_qkv = upload_qmat(mapped, tmap.at(p + "la.qkv"));
            lw.la_z = upload_qmat(mapped, tmap.at(p + "la.z"));
            lw.la_out = upload_qmat(mapped, tmap.at(p + "la.out"));
        } else {
            lw.sa_q_norm = upload_raw<float>(mapped, tmap.at(p + "sa.q_norm"));
            lw.sa_k_norm = upload_raw<float>(mapped, tmap.at(p + "sa.k_norm"));
            lw.sa_wq = upload_qmat(mapped, tmap.at(p + "sa.wq"));
            lw.sa_wk = upload_qmat(mapped, tmap.at(p + "sa.wk"));
            lw.sa_wv = upload_qmat(mapped, tmap.at(p + "sa.wv"));
            lw.sa_wo = upload_qmat(mapped, tmap.at(p + "sa.wo"));
        }
        lw.moe_gate = upload_raw<half>(mapped, tmap.at(p + "moe.gate"));
        lw.moe_sh_gate = upload_raw<half>(mapped, tmap.at(p + "moe.sh_gate"));
        lw.moe_sh_g = upload_qmat(mapped, tmap.at(p + "moe.sh_g"));
        lw.moe_sh_u = upload_qmat(mapped, tmap.at(p + "moe.sh_u"));
        lw.moe_sh_d = upload_qmat(mapped, tmap.at(p + "moe.sh_d"));
        if (!defer_moe_upload) {
            lw.moe_gu = upload_qmat(mapped, tmap.at(p + "moe.gu"));
            lw.moe_dn = upload_qmat(mapped, tmap.at(p + "moe.dn"));
        }
    }

    // Load optional INT8 Vision Encoder (.vxv, ~430 MiB VRAM)
    VortexQVision vision;
    if (!vision_path.empty()) {
        if (!vision.load(vision_path)) return 1;
    }

    // Allocate recurrent DeltaNet states (30 layers x num_slots) + INT4 KV caches (10 layers x num_slots x max_ctx) + PLE conv state
    std::vector<float*> la_state(hdr.num_layers, nullptr), la_conv_st(hdr.num_layers, nullptr);
    std::vector<uint8_t*> sa_k_q(hdr.num_layers, nullptr), sa_v_q(hdr.num_layers, nullptr);
    std::vector<half*> sa_k_s(hdr.num_layers, nullptr), sa_v_s(hdr.num_layers, nullptr);
    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
        if (!layers[l].is_full_attn) {
            size_t st_sz = (size_t)num_slots * Q4_LA_VH * 128 * 128 * sizeof(float);
            size_t cv_sz = (size_t)num_slots * 3 * Q4_LA_QKV * sizeof(float);
            CUDA_CHECK(cudaMalloc(&la_state[l], st_sz));
            CUDA_CHECK(cudaMemset(la_state[l], 0, st_sz));
            CUDA_CHECK(cudaMalloc(&la_conv_st[l], cv_sz));
            CUDA_CHECK(cudaMemset(la_conv_st[l], 0, cv_sz));
        } else {
            size_t kv_q_sz = (size_t)num_slots * max_ctx * Q4_SA_NKV * (Q4_SA_D / 2);
            size_t kv_s_sz = (size_t)num_slots * max_ctx * Q4_SA_NKV * sizeof(half);
            CUDA_CHECK(cudaMalloc(&sa_k_q[l], kv_q_sz));
            CUDA_CHECK(cudaMalloc(&sa_v_q[l], kv_q_sz));
            CUDA_CHECK(cudaMalloc(&sa_k_s[l], kv_s_sz));
            CUDA_CHECK(cudaMalloc(&sa_v_s[l], kv_s_sz));
        }
    }
    float* ple_conv_st = nullptr;
    CUDA_CHECK(cudaMalloc(&ple_conv_st, (size_t)num_slots * 9 * Q4_HCH * sizeof(float)));
    CUDA_CHECK(cudaMemset(ple_conv_st, 0, (size_t)num_slots * 9 * Q4_HCH * sizeof(float)));
    half* d_cur_vis_emb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cur_vis_emb, Q4_H * sizeof(half)));

    // Scratch buffers
    int V = (int)hdr.vocab_size;
    half *d_hc, *d_hn, *d_hc_down, *d_hc_up, *d_x, *d_y;
    half *d_qkv_raw, *d_qkv, *d_z, *d_la_o, *d_sa_qg, *d_sa_q, *d_sa_g, *d_sa_k, *d_sa_v, *d_sa_o;
    half *d_exp_gu, *d_exp_out, *d_sh_g, *d_sh_u, *d_sh_o;
    half *d_ple_emb, *d_ple_k, *d_ple_kn, *d_ple_qn, *d_ple_v, *d_ple_gv, *d_ple_gvn;
    int2 *d_x_i8, *d_exp_mid_i8;
    float *d_x_sc, *d_exp_mid_sc, *d_inj, *d_ab, *d_router, *d_topk_w, *d_sh_gl, *d_logits;
    int *d_topk_ids, *d_token_id, *d_pos;

    CUDA_CHECK(cudaMalloc(&d_hc, Q4_HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_hn, Q4_HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_hc_down, Q4_HC_LR * 2));
    CUDA_CHECK(cudaMalloc(&d_hc_up, Q4_HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_x, Q4_H * 2));
    CUDA_CHECK(cudaMalloc(&d_y, Q4_H * 2));
    CUDA_CHECK(cudaMalloc(&d_qkv_raw, Q4_LA_QKV * 2));
    CUDA_CHECK(cudaMalloc(&d_qkv, Q4_LA_QKV * 2));
    CUDA_CHECK(cudaMalloc(&d_z, Q4_LA_V * 2));
    CUDA_CHECK(cudaMalloc(&d_la_o, Q4_LA_V * 2));
    CUDA_CHECK(cudaMalloc(&d_sa_qg, Q4_SA_NH * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_sa_q, Q4_SA_NH * 256 * 2));
    CUDA_CHECK(cudaMalloc(&d_sa_g, Q4_SA_NH * 256 * 2));
    CUDA_CHECK(cudaMalloc(&d_sa_k, Q4_SA_NKV * 256 * 2));
    CUDA_CHECK(cudaMalloc(&d_sa_v, Q4_SA_NKV * 256 * 2));
    CUDA_CHECK(cudaMalloc(&d_sa_o, Q4_SA_NH * 256 * 2));
    CUDA_CHECK(cudaMalloc(&d_exp_gu, Q4_TOPK * 2 * Q4_MOE_I * 2));
    CUDA_CHECK(cudaMalloc(&d_exp_out, Q4_TOPK * Q4_H * 2));
    CUDA_CHECK(cudaMalloc(&d_sh_g, Q4_MOE_I * 2));
    CUDA_CHECK(cudaMalloc(&d_sh_u, Q4_MOE_I * 2));
    CUDA_CHECK(cudaMalloc(&d_sh_o, Q4_H * 2));
    CUDA_CHECK(cudaMalloc(&d_ple_emb, Q4_H * 2));
    CUDA_CHECK(cudaMalloc(&d_ple_k, Q4_HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_ple_kn, Q4_HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_ple_qn, Q4_HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_ple_v, Q4_H * 2));
    CUDA_CHECK(cudaMalloc(&d_ple_gv, Q4_HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_ple_gvn, Q4_HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_x_i8, Q4_HCH));
    CUDA_CHECK(cudaMalloc(&d_x_sc, (Q4_HCH / 256) * 4));
    CUDA_CHECK(cudaMalloc(&d_exp_mid_i8, Q4_TOPK * Q4_MOE_I));
    CUDA_CHECK(cudaMalloc(&d_exp_mid_sc, Q4_TOPK * (Q4_MOE_I / 256) * 4));
    CUDA_CHECK(cudaMalloc(&d_inj, Q4_HC * 4));
    CUDA_CHECK(cudaMalloc(&d_ab, 64 * 4));
    CUDA_CHECK(cudaMalloc(&d_router, Q4_E * 4));
    CUDA_CHECK(cudaMalloc(&d_topk_w, Q4_TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, Q4_TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_gl, 4));
    CUDA_CHECK(cudaMalloc(&d_logits, V * 4));
    CUDA_CHECK(cudaMalloc(&d_token_id, 4));
    CUDA_CHECK(cudaMalloc(&d_pos, 4));
    float* d_am_val = nullptr; int* d_am_idx = nullptr;
    CUDA_CHECK(cudaMalloc(&d_am_val, ARGMAX_CTAS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_am_idx, ARGMAX_CTAS * sizeof(int)));

    // FlashDecoding 32-split scratch buffers (516 KB total!)
    float *d_fd_acc = nullptr, *d_fd_m = nullptr, *d_fd_l = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fd_acc, (size_t)Q4_SA_NH * FLASH_SPLITS * 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fd_m, (size_t)Q4_SA_NH * FLASH_SPLITS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fd_l, (size_t)Q4_SA_NH * FLASH_SPLITS * sizeof(float)));

    // Batched prefill scratch buffers (PF_MAX_B = 16, ~6 MB total VRAM!)
    half *pf_hc, *pf_hn, *pf_hc_down, *pf_hc_up, *pf_x, *pf_y;
    half *pf_qkv_raw, *pf_qkv, *pf_z, *pf_la_o, *pf_sa_qg, *pf_sa_k, *pf_sa_v, *pf_sa_o;
    half *pf_exp_gu, *pf_exp_out, *pf_sh_g, *pf_sh_u, *pf_sh_o, *pf_ple_emb;
    int2 *pf_x_i8, *pf_exp_mid_i8;
    float *pf_x_sc, *pf_exp_mid_sc, *pf_inj, *pf_ab_a, *pf_ab_b, *pf_router, *pf_topk_w, *pf_sh_gl;
    int *pf_topk_ids, *pf_u_exp, *pf_u_off, *pf_u_cnt, *pf_g_bs, *pf_n_unique, *pf_pos_arr;
    CUDA_CHECK(cudaMalloc(&pf_hc, (size_t)PF_MAX_B * Q4_HCH * 2));
    CUDA_CHECK(cudaMalloc(&pf_hn, (size_t)PF_MAX_B * Q4_HCH * 2));
    CUDA_CHECK(cudaMalloc(&pf_hc_down, (size_t)PF_MAX_B * Q4_HC_LR * 2));
    CUDA_CHECK(cudaMalloc(&pf_hc_up, (size_t)PF_MAX_B * Q4_HCH * 2));
    CUDA_CHECK(cudaMalloc(&pf_x, (size_t)PF_MAX_B * Q4_H * 2));
    CUDA_CHECK(cudaMalloc(&pf_y, (size_t)PF_MAX_B * Q4_H * 2));
    CUDA_CHECK(cudaMalloc(&pf_qkv_raw, (size_t)PF_MAX_B * Q4_LA_QKV * 2));
    CUDA_CHECK(cudaMalloc(&pf_qkv, (size_t)PF_MAX_B * Q4_LA_QKV * 2));
    CUDA_CHECK(cudaMalloc(&pf_z, (size_t)PF_MAX_B * Q4_LA_V * 2));
    CUDA_CHECK(cudaMalloc(&pf_la_o, (size_t)PF_MAX_B * Q4_LA_V * 2));
    CUDA_CHECK(cudaMalloc(&pf_sa_qg, (size_t)PF_MAX_B * Q4_SA_NH * 512 * 2));
    CUDA_CHECK(cudaMalloc(&pf_sa_k, (size_t)PF_MAX_B * Q4_SA_NKV * 256 * 2));
    CUDA_CHECK(cudaMalloc(&pf_sa_v, (size_t)PF_MAX_B * Q4_SA_NKV * 256 * 2));
    CUDA_CHECK(cudaMalloc(&pf_sa_o, (size_t)PF_MAX_B * Q4_SA_NH * 256 * 2));
    CUDA_CHECK(cudaMalloc(&pf_exp_gu, (size_t)PF_MAX_B * Q4_TOPK * 2 * Q4_MOE_I * 2));
    CUDA_CHECK(cudaMalloc(&pf_exp_out, (size_t)PF_MAX_B * Q4_TOPK * Q4_H * 2));
    CUDA_CHECK(cudaMalloc(&pf_sh_g, (size_t)PF_MAX_B * Q4_MOE_I * 2));
    CUDA_CHECK(cudaMalloc(&pf_sh_u, (size_t)PF_MAX_B * Q4_MOE_I * 2));
    CUDA_CHECK(cudaMalloc(&pf_sh_o, (size_t)PF_MAX_B * Q4_H * 2));
    CUDA_CHECK(cudaMalloc(&pf_ple_emb, (size_t)PF_MAX_B * Q4_H * 2));
    CUDA_CHECK(cudaMalloc(&pf_x_i8, (size_t)PF_MAX_B * Q4_HCH));
    CUDA_CHECK(cudaMalloc(&pf_x_sc, (size_t)PF_MAX_B * (Q4_HCH / 256) * 4));
    CUDA_CHECK(cudaMalloc(&pf_exp_mid_i8, (size_t)PF_MAX_B * Q4_TOPK * Q4_MOE_I));
    CUDA_CHECK(cudaMalloc(&pf_exp_mid_sc, (size_t)PF_MAX_B * Q4_TOPK * (Q4_MOE_I / 256) * 4));
    CUDA_CHECK(cudaMalloc(&pf_inj, (size_t)PF_MAX_B * Q4_HC * 4));
    CUDA_CHECK(cudaMalloc(&pf_ab_a, (size_t)PF_MAX_B * 32 * 4));
    CUDA_CHECK(cudaMalloc(&pf_ab_b, (size_t)PF_MAX_B * 32 * 4));
    CUDA_CHECK(cudaMalloc(&pf_router, (size_t)PF_MAX_B * Q4_E * 4));
    CUDA_CHECK(cudaMalloc(&pf_topk_w, (size_t)PF_MAX_B * Q4_TOPK * 4));
    CUDA_CHECK(cudaMalloc(&pf_sh_gl, (size_t)PF_MAX_B * 4));
    CUDA_CHECK(cudaMalloc(&pf_topk_ids, (size_t)PF_MAX_B * Q4_TOPK * 4));
    CUDA_CHECK(cudaMalloc(&pf_u_exp, (size_t)PF_MAX_B * Q4_TOPK * 4));
    CUDA_CHECK(cudaMalloc(&pf_u_off, (size_t)PF_MAX_B * Q4_TOPK * 4));
    CUDA_CHECK(cudaMalloc(&pf_u_cnt, (size_t)PF_MAX_B * Q4_TOPK * 4));
    CUDA_CHECK(cudaMalloc(&pf_g_bs, (size_t)PF_MAX_B * Q4_TOPK * 4));
    CUDA_CHECK(cudaMalloc(&pf_n_unique, 4));
    CUDA_CHECK(cudaMalloc(&pf_pos_arr, (size_t)PF_MAX_B * 4));
    half* h_ple_batch = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_ple_batch, (size_t)PF_MAX_B * Q4_H * sizeof(half)));

    cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));

    // Optional Qwen4 1-Layer MTP Speculative Head (--mtp Qwen4-35B-A3B-mtp.vxm)
    struct MTPHead {
        bool loaded = false;
        int* d_cb4_i1 = nullptr;
        float cb4_scale = 0.0f;
        float *pre_fc_norm_h = nullptr, *pre_fc_norm_e = nullptr;
        QuantMatrix fc_h, fc_e;
        HCWeights head_hc;
        Qwen4Layer layer;
        uint8_t *k_q = nullptr, *v_q = nullptr;
        half *k_s = nullptr, *v_s = nullptr;
        half *d_hc = nullptr, *d_ep = nullptr, *d_hp = nullptr, *d_spec_h = nullptr;
        int *d_pos = nullptr, *d_tok = nullptr;
        // 2-step zero-recompute DeltaNet/Conv rollback buffers for K=2 verify
        std::vector<float*> spec_la_state, spec_la_conv;
        float* spec_ple_conv = nullptr;
    } mtp;

    if (!mtp_path.empty()) {
        int mfd = open(mtp_path.c_str(), O_RDONLY);
        if (mfd < 0) { perror("open mtp"); return 1; }
        struct stat mst{}; fstat(mfd, &mst);
        const uint8_t* mb = (const uint8_t*)mmap(nullptr, (size_t)mst.st_size, PROT_READ, MAP_PRIVATE, mfd, 0);
        VXQHeader mhdr{}; memcpy(&mhdr, mb, sizeof(VXQHeader));
        const uint16_t* mcb_raw = (const uint16_t*)(mb + mhdr.codebook_offset);
        float mcb_f[1024], mcb_max = 0.0f;
        for (int i = 0; i < 1024; ++i) { half h; memcpy(&h, &mcb_raw[i], 2); mcb_f[i] = __half2float(h); mcb_max = std::max(mcb_max, std::fabs(mcb_f[i])); }
        mtp.cb4_scale = mcb_max / 127.0f;
        int mcb_i1_h[256];
        for (int i = 0; i < 256; ++i) {
            uint32_t w = 0;
            for (int j = 0; j < 4; ++j) w |= ((uint32_t)(std::max(-127, std::min(127, (int)std::lrintf(mcb_f[i*4+j]/mtp.cb4_scale))) & 0xFF)) << (j*8);
            mcb_i1_h[i] = (int)w;
        }
        CUDA_CHECK(cudaMalloc(&mtp.d_cb4_i1, 256 * 4));
        CUDA_CHECK(cudaMemcpy(mtp.d_cb4_i1, mcb_i1_h, 256 * 4, cudaMemcpyHostToDevice));

        uint64_t mdir_len = 0; memcpy(&mdir_len, mb + mhdr.dir_offset, 8);
        auto mmetas = parse_tensor_dir((const char*)(mb + mhdr.dir_offset + 8), (size_t)mdir_len);
        std::unordered_map<std::string, TensorMeta> mtmap;
        for (auto& m : mmetas) mtmap[m.name] = m;

        mtp.pre_fc_norm_h = upload_raw<float>(mb, mtmap.at("mtp.pre_fc_norm_hidden"));
        mtp.pre_fc_norm_e = upload_raw<float>(mb, mtmap.at("mtp.pre_fc_norm_embedding"));
        mtp.fc_h = upload_qmat(mb, mtmap.at("mtp.fc_hidden"));
        mtp.fc_e = upload_qmat(mb, mtmap.at("mtp.fc_embedding"));
        mtp.head_hc.norm = upload_raw<float>(mb, mtmap.at("mtp.hc.norm"));
        mtp.head_hc.down = upload_qmat(mb, mtmap.at("mtp.hc.down"));
        mtp.head_hc.up = upload_qmat(mb, mtmap.at("mtp.hc.up"));

        mtp.layer.is_full_attn = true;
        mtp.layer.ahc.norm = upload_raw<float>(mb, mtmap.at("mtp.ahc.norm"));
        mtp.layer.ahc.down = upload_qmat(mb, mtmap.at("mtp.ahc.down"));
        mtp.layer.ahc.up = upload_qmat(mb, mtmap.at("mtp.ahc.up"));
        mtp.layer.ahc.inj = upload_raw<half>(mb, mtmap.at("mtp.ahc.inj"));
        mtp.layer.mhc.norm = upload_raw<float>(mb, mtmap.at("mtp.mhc.norm"));
        mtp.layer.mhc.down = upload_qmat(mb, mtmap.at("mtp.mhc.down"));
        mtp.layer.mhc.up = upload_qmat(mb, mtmap.at("mtp.mhc.up"));
        mtp.layer.mhc.inj = upload_raw<half>(mb, mtmap.at("mtp.mhc.inj"));
        mtp.layer.sa_q_norm = upload_raw<float>(mb, mtmap.at("mtp.sa.q_norm"));
        mtp.layer.sa_k_norm = upload_raw<float>(mb, mtmap.at("mtp.sa.k_norm"));
        mtp.layer.sa_wq = upload_qmat(mb, mtmap.at("mtp.sa.wq"));
        mtp.layer.sa_wk = upload_qmat(mb, mtmap.at("mtp.sa.wk"));
        mtp.layer.sa_wv = upload_qmat(mb, mtmap.at("mtp.sa.wv"));
        mtp.layer.sa_wo = upload_qmat(mb, mtmap.at("mtp.sa.wo"));
        mtp.layer.moe_gate = upload_raw<half>(mb, mtmap.at("mtp.moe.gate"));
        mtp.layer.moe_sh_gate = upload_raw<half>(mb, mtmap.at("mtp.moe.sh_gate"));
        mtp.layer.moe_sh_g = upload_qmat(mb, mtmap.at("mtp.moe.sh_g"));
        mtp.layer.moe_sh_u = upload_qmat(mb, mtmap.at("mtp.moe.sh_u"));
        mtp.layer.moe_sh_d = upload_qmat(mb, mtmap.at("mtp.moe.sh_d"));
        mtp.layer.moe_gu = upload_qmat(mb, mtmap.at("mtp.moe.gu"));
        mtp.layer.moe_dn = upload_qmat(mb, mtmap.at("mtp.moe.dn"));

        size_t kv_q_b = (size_t)max_ctx * Q4_SA_NKV * 128;
        size_t kv_s_b = (size_t)max_ctx * Q4_SA_NKV * sizeof(half);
        CUDA_CHECK(cudaMalloc(&mtp.k_q, kv_q_b)); CUDA_CHECK(cudaMalloc(&mtp.v_q, kv_q_b));
        CUDA_CHECK(cudaMalloc(&mtp.k_s, kv_s_b)); CUDA_CHECK(cudaMalloc(&mtp.v_s, kv_s_b));
        CUDA_CHECK(cudaMalloc(&mtp.d_hc, Q4_HCH * 2));
        CUDA_CHECK(cudaMalloc(&mtp.d_ep, Q4_H * 2));
        CUDA_CHECK(cudaMalloc(&mtp.d_hp, Q4_HCH * 2));
        CUDA_CHECK(cudaMalloc(&mtp.d_spec_h, Q4_HCH * 2));
        CUDA_CHECK(cudaMalloc(&mtp.d_pos, 4));
        CUDA_CHECK(cudaMalloc(&mtp.d_tok, 4));

        mtp.spec_la_state.assign(hdr.num_layers, nullptr);
        mtp.spec_la_conv.assign(hdr.num_layers, nullptr);
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            if (!layers[l].is_full_attn) {
                CUDA_CHECK(cudaMalloc(&mtp.spec_la_state[l], (size_t)2 * Q4_LA_VH * 128 * 128 * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&mtp.spec_la_conv[l], (size_t)2 * 3 * Q4_LA_QKV * sizeof(float)));
            }
        }
        CUDA_CHECK(cudaMalloc(&mtp.spec_ple_conv, (size_t)2 * 9 * Q4_HCH * sizeof(float)));
        munmap((void*)mb, (size_t)mst.st_size);
        close(mfd);
        mtp.loaded = true;
    }

    DFlash2Head dflash;
    if (!dflash_path.empty()) {
        dflash.tap_mode = dflash_tap;
        if (!dflash.load(dflash_path, layers)) return 1;
    }

    ExpertCache exp_cache;
    if (defer_moe_upload) {
        CUDA_CHECK(cudaDeviceSynchronize());
        size_t fb = 0, tb = 0; cudaMemGetInfo(&fb, &tb);
        size_t used_b = tb - fb;
        size_t bps = ExpertCache::bytes_per_slot_all_layers(mapped, tmap, hdr.num_layers);
        int S = exp_cache_slots;
        if (S <= 0 && vram_budget_mb > 0) {
            size_t budget_b = (size_t)vram_budget_mb * 1024ULL * 1024ULL;
            size_t margin_b = 140ULL << 20;
            size_t avail_b = (budget_b > used_b + margin_b) ? (budget_b - used_b - margin_b) : (bps * 16);
            S = std::max(16, std::min(Q4_E, (int)(avail_b / std::max<size_t>(bps, 1))));
        }
        if (S >= Q4_E) {
            for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                std::string p = "L" + std::to_string(l) + ".";
                layers[l].moe_gu = upload_qmat(mapped, tmap.at(p + "moe.gu"));
                layers[l].moe_dn = upload_qmat(mapped, tmap.at(p + "moe.dn"));
            }
        } else {
            madvise((void*)mapped, file_size, MADV_RANDOM);
            exp_cache.init(S, hdr.num_layers, mapped, tmap, layers, stream);
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    size_t free_b = 0, total_b = 0; cudaMemGetInfo(&free_b, &total_b);
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    fprintf(stderr, "[VortexQ Qwen4-35B-A3B] Loaded in %.2fs | VRAM: %.2f / %.2f GiB (slots=%d x ctx=%d INT4 KV%s%s%s%s)\n",
            load_s, (double)(total_b - free_b) / (1024.0*1024.0*1024.0),
            (double)total_b / (1024.0*1024.0*1024.0), num_slots, max_ctx,
            vision.loaded ? " + Vision" : "", mtp.loaded ? " + MTP" : "",
            dflash.loaded ? " + DFlash2" : "",
            exp_cache.enabled ? (" + ExpCache " + std::to_string(exp_cache.num_slots) + "/256").c_str() : "");

    // Optional image encoding
    half* d_vis_embeds = nullptr;
    int num_vis_tokens = 0;
    if (!image_path.empty()) {
        if (!vision.loaded) {
            fprintf(stderr, "Error: --image requires --vision <file.vxv>\n");
            return 1;
        }
        auto t_v0 = std::chrono::steady_clock::now();
        if (!vision.encode_image(image_path, max_edge, &d_vis_embeds, &num_vis_tokens, stream)) return 1;
        double v_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_v0).count() * 1000.0;
        fprintf(stderr, "[VortexQ Vision] Forward pass: %.1f ms\n", v_ms);
    }

    // Format prompt (Qwen4 ChatML + optional vision tokens)
    std::vector<int> prompt_ids;
    std::vector<int> vis_map;  // -1 for text token, >=0 for index into d_vis_embeds
    int im_start = tok.special_id("<|im_start|>");
    int im_end = tok.special_id("<|im_end|>");
    int vis_start = 248053, vis_end = 248054, img_pad = 248056;
    auto push_tok = [&](int id, int vidx = -1) { prompt_ids.push_back(id); vis_map.push_back(vidx); };
    auto push_str = [&](const std::string& s) {
        auto v = tok.encode(s);
        for (int id : v) push_tok(id, -1);
    };
    if (!raw_prompt && im_start >= 0 && im_end >= 0) {
        push_tok(im_start); push_str("system\nYou are a helpful, concise assistant."); push_tok(im_end); push_str("\n");
        push_tok(im_start); push_str("user\n");
        if (num_vis_tokens > 0) {
            push_tok(vis_start);
            for (int v = 0; v < num_vis_tokens; ++v) push_tok(img_pad, v);
            push_tok(vis_end);
        }
        push_str(prompt); push_tok(im_end); push_str("\n");
        push_tok(im_start); push_str("assistant\n");
    } else {
        if (num_vis_tokens > 0) {
            push_tok(vis_start);
            for (int v = 0; v < num_vis_tokens; ++v) push_tok(img_pad, v);
            push_tok(vis_end);
        }
        push_str(prompt);
    }

    // Host helper: decode 16 INT4 n-gram rows for current token into pinned buffer -> GPU d_ple_emb[2048]
    half* h_ple_emb = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_ple_emb, Q4_H * sizeof(half)));
    int64_t eos = (int64_t)hdr.eos_token_id;
    int64_t hist[3] = {eos, eos, eos};  // hist[0]=cur, hist[1]=prev1, hist[2]=prev2

    auto upload_ple_for_token = [&](int tid) {
        hist[2] = (hist[1] == eos) ? eos : hist[1];
        hist[1] = (hist[0] == eos) ? eos : hist[0];
        hist[0] = (int64_t)tid;
        for (int ng = 2; ng <= 3; ++ng) {
            int64_t mixed = hist[0] * ple_mult[0];
            for (int p = 1; p < ng; ++p) mixed ^= (hist[p] * ple_mult[p]);
            int base_h = (ng - 2) * 8;
            for (int h = 0; h < 8; ++h) {
                int64_t vs = ple_vs[base_h + h];
                int64_t rem = mixed % vs;
                if (rem < 0) rem += vs;
                int64_t row_id = rem + ple_vo[base_h + h];
                const uint8_t* rp = ng_rows + (size_t)row_id * 68;
                half sc_h; memcpy(&sc_h, rp + 64, 2);
                float sc = __half2float(sc_h);
                half* dst = h_ple_emb + (base_h + h) * 128;
                for (int j = 0; j < 64; ++j) {
                    uint8_t byte = rp[j];
                    dst[2 * j] = __float2half(((float)(byte & 0xF) - 7.5f) * sc);
                    dst[2 * j + 1] = __float2half(((float)(byte >> 4) - 7.5f) * sc);
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, Q4_H * sizeof(half), cudaMemcpyHostToDevice, stream));
    };

    auto run_hc_mix = [&](const HCWeights& hc, bool compute_inj) {
        qwen4_group_rmsnorm_kernel<<<Q4_HC, 256, 0, stream>>>(d_hc, hc.norm, Q4_H, hdr.rms_norm_eps, d_hn);
        rht256_i8_kernel<<<Q4_HCH / 256, 32, 0, stream>>>(d_hn, d_signs, d_x_i8, d_x_sc);
        launch_vq4(hc.down, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_hc_down, stream);
        hc_silu_div4_rht256_i8_kernel<<<1, 32, 0, stream>>>(d_hc_down, d_signs, d_x_i8, d_x_sc);
        launch_vq4(hc.up, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_hc_up, stream);
        hc_mix_kernel<<<Q4_H / 256, 256, 0, stream>>>(d_hn, d_hc_up, d_x);
        if (compute_inj) hc_inject_weights_kernel<<<Q4_HC, 256, 0, stream>>>(d_hn, hc.inj, d_inj);
    };

    auto emit_layer_pre = [&](uint32_t l, bool include_emb, bool use_vis_emb) {
        if (l == 0 && include_emb) {
            if (use_vis_emb) {
                vision_embed_hc4_kernel<<<Q4_H / 256, 256, 0, stream>>>(d_cur_vis_emb, d_hc);
            } else {
                embed_vq2_hc4_kernel<<<Q4_H / 256, 32, 0, stream>>>(
                    d_token_id, d_embed.s0, d_embed.i0, d_cb4_h2, d_signs, d_hc);
            }
        }
        const auto& lw = layers[l];

        // Layer 1 PLE injection
        if (l == 1) {
            rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_ple_emb, d_signs, d_x_i8, d_x_sc);
            launch_vq4(ple_kp, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_ple_k, stream);
            launch_vq4(ple_vp, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_ple_v, stream);
            qwen4_group_rmsnorm_kernel<<<Q4_HC, 256, 0, stream>>>(d_ple_k, ple_nk, Q4_H, hdr.rms_norm_eps, d_ple_kn);
            qwen4_group_rmsnorm_kernel<<<Q4_HC, 256, 0, stream>>>(d_hc, ple_nq, Q4_H, hdr.rms_norm_eps, d_ple_qn);
            ple_gate_kernel<<<Q4_HC, 256, 0, stream>>>(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv);
            qwen4_group_rmsnorm_kernel<<<Q4_HC, 256, 0, stream>>>(d_ple_gv, ple_nc, Q4_H, hdr.rms_norm_eps, d_ple_gvn);
            ple_dilated_conv_add_kernel<<<Q4_HCH / 256, 256, 0, stream>>>(d_hc, d_ple_gv, d_ple_gvn, ple_cw, ple_conv_st);
        }

        // Attention HyperConnection + Attention
        run_hc_mix(lw.ahc, true);
        rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_x, d_signs, d_x_i8, d_x_sc);
        if (!lw.is_full_attn) {
            launch_vq4(lw.la_qkv, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_qkv_raw, stream);
            launch_vq4(lw.la_z, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_z, stream);
            fp16_gemv_kernel<<<4, 256, 0, stream>>>(Q4_LA_VH, Q4_H, lw.la_in_a, d_x, d_ab);
            fp16_gemv_kernel<<<4, 256, 0, stream>>>(Q4_LA_VH, Q4_H, lw.la_in_b, d_x, d_ab + 32);
            la_conv1d_silu_kernel<<<Q4_LA_QKV / 256, 256, 0, stream>>>(d_qkv_raw, lw.la_conv1d, la_conv_st[l], d_qkv);
            gated_delta_rule_kernel<<<Q4_LA_VH, 128, 0, stream>>>(
                d_qkv, d_z, d_ab, d_ab + 32, lw.la_A_log, lw.la_dt_bias, lw.la_norm,
                hdr.rms_norm_eps, la_state[l], d_la_o);
            rht256_i8_kernel<<<Q4_LA_V / 256, 32, 0, stream>>>(d_la_o, d_signs, d_x_i8, d_x_sc);
            launch_vq4(lw.la_out, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_y, stream);
        } else {
            launch_vq4(lw.sa_wq, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sa_qg, stream);
            launch_vq4(lw.sa_wk, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sa_k, stream);
            launch_vq4(lw.sa_wv, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sa_v, stream);
            split_q_gate_kernel<<<Q4_SA_NH, 256, 0, stream>>>(d_sa_qg, d_sa_q, d_sa_g);
            qwen4_head_rmsnorm_kernel<<<Q4_SA_NH, 256, 0, stream>>>(d_sa_q, lw.sa_q_norm, 256, hdr.rms_norm_eps);
            qwen4_head_rmsnorm_kernel<<<Q4_SA_NKV, 256, 0, stream>>>(d_sa_k, lw.sa_k_norm, 256, hdr.rms_norm_eps);
            qwen4_rope_kv_store_i4_kernel<<<Q4_SA_NH + Q4_SA_NKV, 256, 0, stream>>>(
                d_sa_q, d_sa_k, d_sa_v, sa_k_q[l], sa_k_s[l], sa_v_q[l], sa_v_s[l], d_pos, hdr.rope_theta);
            qwen4_flash_decode_split_kernel<<<dim3(Q4_SA_NH, FLASH_SPLITS), 256, 0, stream>>>(
                d_sa_q, sa_k_q[l], sa_k_s[l], sa_v_q[l], sa_v_s[l], d_pos, d_fd_acc, d_fd_m, d_fd_l);
            qwen4_flash_decode_reduce_kernel<<<Q4_SA_NH, 256, 0, stream>>>(
                d_sa_g, d_fd_acc, d_fd_m, d_fd_l, d_sa_o);
            rht256_i8_kernel<<<(Q4_SA_NH * 256) / 256, 32, 0, stream>>>(d_sa_o, d_signs, d_x_i8, d_x_sc);
            launch_vq4(lw.sa_wo, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_y, stream);
        }
        hc_inject_add_kernel<<<Q4_H / 256, 256, 0, stream>>>(d_hc, d_y, d_inj);

        // MLP HyperConnection + Router + Shared Expert Gate/Up (overlapped with router D2H!)
        run_hc_mix(lw.mhc, true);
        fp16_gemv_kernel<<<Q4_E / 8, 256, 0, stream>>>(Q4_E, Q4_H, lw.moe_gate, d_x, d_router);
        moe_topk8_router_kernel<<<1, 256, 0, stream>>>(d_router, d_topk_ids, d_topk_w);
        fp16_gemv_kernel<<<1, 256, 0, stream>>>(1, Q4_H, lw.moe_sh_gate, d_x, d_sh_gl);
        rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_x, d_signs, d_x_i8, d_x_sc);
        launch_vq4(lw.moe_sh_g, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sh_g, stream);
        launch_vq4(lw.moe_sh_u, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sh_u, stream);
        if (exp_cache.enabled) {
            CUDA_CHECK(cudaMemcpyAsync(exp_cache.h_ids, d_topk_ids, Q4_TOPK * sizeof(int), cudaMemcpyDeviceToHost, stream));
        }
    };

    auto emit_layer_post = [&](uint32_t l) {
        const auto& lw = layers[l];
        dim3 g_gu((2 * Q4_MOE_I + 15) / 16, Q4_TOPK);
        dim3 g_dn((Q4_H + 15) / 16, Q4_TOPK);
        auto launch_moe_dec = [&](const QuantMatrix& wm, dim3 grd, int M, int K, bool psx, const int4* x4, const float* xsc, half* out) {
            bool u8 = (wm.qtype & TYPE_U8_BIT) != 0;
            int bqt = wm.qtype & ~TYPE_U8_BIT;
            if (bqt == TYPE_VQ15) {
                if (u8) moe_vq15_dp4a_kernel<true><<<grd, 256, 0, stream>>>(M, K, psx, d_topk_ids, wm.s0, (const uint32_t*)wm.i0, (const uint16_t*)wm.i1, d_cb8_i2, cb8_scale, x4, xsc, out, wm.s0_u8);
                else    moe_vq15_dp4a_kernel<false><<<grd, 256, 0, stream>>>(M, K, psx, d_topk_ids, wm.s0, (const uint32_t*)wm.i0, (const uint16_t*)wm.i1, d_cb8_i2, cb8_scale, x4, xsc, out);
            } else if (bqt == TYPE_VQ4) {
                if (u8) moe_vq4_dp4a_kernel<true><<<grd, 256, 0, stream>>>(M, K, psx, d_topk_ids, wm.s0, wm.s1, (const uint32_t*)wm.i0, (const uint32_t*)wm.i1, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8, wm.s1_u8);
                else    moe_vq4_dp4a_kernel<false><<<grd, 256, 0, stream>>>(M, K, psx, d_topk_ids, wm.s0, wm.s1, (const uint32_t*)wm.i0, (const uint32_t*)wm.i1, d_cb4_i1, cb4_scale, x4, xsc, out);
            } else {
                if (u8) moe_vq2_dp4a_kernel<true><<<grd, 256, 0, stream>>>(M, K, psx, d_topk_ids, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8);
                else    moe_vq2_dp4a_kernel<false><<<grd, 256, 0, stream>>>(M, K, psx, d_topk_ids, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out);
            }
        };
        launch_moe_dec(lw.moe_gu, g_gu, 2 * Q4_MOE_I, Q4_H, false, (const int4*)d_x_i8, d_x_sc, d_exp_gu);
        moe_swiglu_rht256_i8_kernel<<<dim3(2, Q4_TOPK), 32, 0, stream>>>(
            d_exp_gu, d_signs, d_exp_mid_i8, d_exp_mid_sc);
        launch_moe_dec(lw.moe_dn, g_dn, Q4_H, Q4_MOE_I, true, (const int4*)d_exp_mid_i8, d_exp_mid_sc, d_exp_out);
        shared_swiglu_rht256_i8_kernel<<<2, 32, 0, stream>>>(d_sh_g, d_sh_u, d_signs, d_x_i8, d_x_sc);
        launch_vq4(lw.moe_sh_d, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sh_o, stream);

        moe_combine_kernel<<<Q4_H / 256, 256, 0, stream>>>(d_exp_out, d_topk_w, d_sh_o, d_sh_gl, d_y);
        hc_inject_add_kernel<<<Q4_H / 256, 256, 0, stream>>>(d_hc, d_y, d_inj);
    };

    auto emit_tail = [&]() {
        run_hc_mix(final_hc, false);
        rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_x, d_signs, d_x_i8, d_x_sc);
        vq4_dp4a_gemv_kernel<float><<<(V + 15) / 16, 256, 0, stream>>>(
            V, Q4_H, d_lm_head.s0, d_lm_head.s1, (const uint32_t*)d_lm_head.i0, (const uint32_t*)d_lm_head.i1,
            d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_logits);
        argmax_stage1_kernel<<<ARGMAX_CTAS, 256, 0, stream>>>(d_logits, V, d_am_val, d_am_idx);
        argmax_stage2_kernel<<<1, 32, 0, stream>>>(d_am_val, d_am_idx, d_token_id);
    };

    auto emit_forward = [&](bool need_logits, bool use_vis_emb) {
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            emit_layer_pre(l, true, use_vis_emb);
            emit_layer_post(l);
        }
        if (need_logits) emit_tail();
    };

    // Capture CUDA Graphs (monolithic when full-VRAM; 81 per-layer mini-graphs when ExpCache is enabled!)
    int zero = 0;
    CUDA_CHECK(cudaMemcpyAsync(d_token_id, &zero, 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, &zero, 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t g_pf = nullptr, g_pf_vis = nullptr, g_dec = nullptr;
    cudaGraphExec_t exec_pf = nullptr, exec_pf_vis = nullptr, exec_dec = nullptr;
    std::vector<cudaGraphExec_t> exec_pre, exec_post;
    cudaGraphExec_t exec_tail = nullptr;
    if (!exp_cache.enabled) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        emit_forward(false, false);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g_pf));
        CUDA_CHECK(cudaGraphInstantiate(&exec_pf, g_pf, 0));

        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        emit_forward(false, true);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g_pf_vis));
        CUDA_CHECK(cudaGraphInstantiate(&exec_pf_vis, g_pf_vis, 0));

        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        emit_forward(true, false);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g_dec));
        CUDA_CHECK(cudaGraphInstantiate(&exec_dec, g_dec, 0));
    } else {
        exec_pre.resize(hdr.num_layers, nullptr);
        exec_post.resize(hdr.num_layers, nullptr);
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            cudaGraph_t gp = nullptr, gq = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            emit_layer_pre(l, true, false);
            CUDA_CHECK(cudaStreamEndCapture(stream, &gp));
            CUDA_CHECK(cudaGraphInstantiate(&exec_pre[l], gp, 0));
            cudaGraphDestroy(gp);

            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            emit_layer_post(l);
            CUDA_CHECK(cudaStreamEndCapture(stream, &gq));
            CUDA_CHECK(cudaGraphInstantiate(&exec_post[l], gq, 0));
            cudaGraphDestroy(gq);
        }
        cudaGraph_t gt = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        emit_tail();
        CUDA_CHECK(cudaStreamEndCapture(stream, &gt));
        CUDA_CHECK(cudaGraphInstantiate(&exec_tail, gt, 0));
        cudaGraphDestroy(gt);
    }

    auto run_dec_step = [&]() {
        if (!exp_cache.enabled) {
            CUDA_CHECK(cudaGraphLaunch(exec_dec, stream));
        } else {
            for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                CUDA_CHECK(cudaGraphLaunch(exec_pre[l], stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                exp_cache.resolve_and_load_from_host((int)l, Q4_TOPK, d_topk_ids, layers[l], stream);
                CUDA_CHECK(cudaGraphLaunch(exec_post[l], stream));
            }
            CUDA_CHECK(cudaGraphLaunch(exec_tail, stream));
        }
    };

    auto reset_states = [&]() {
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            if (!layers[l].is_full_attn) {
                CUDA_CHECK(cudaMemsetAsync(la_state[l], 0, Q4_LA_VH * 128 * 128 * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(la_conv_st[l], 0, 3 * Q4_LA_QKV * sizeof(float), stream));
            }
        }
        CUDA_CHECK(cudaMemsetAsync(ple_conv_st, 0, 9 * Q4_HCH * sizeof(float), stream));
        hist[0] = eos; hist[1] = eos; hist[2] = eos;
        dflash.ctx_len = 0;
    };

    int64_t spec_hist[7][3] = {};
    auto run_prefill_chunk = [&](const std::vector<int>& r_ids, const std::vector<int>& r_vmap,
                                 const half* req_vis, int start_pos, int B, bool save_spec_snaps = false) {
        int spec_max_b = dflash.loaded ? (DF_B - 1) : 2;
        int h_pos[PF_MAX_B];
        for (int b = 0; b < B; ++b) {
            int tid = r_ids[start_pos + b], vidx = r_vmap[start_pos + b];
            h_pos[b] = start_pos + b;
            // Fill host PLE n-gram row into h_ple_batch + b * Q4_H
            if (hist[0] == eos) { hist[2] = eos; hist[1] = eos; }
            else { hist[2] = hist[1]; hist[1] = hist[0]; }
            hist[0] = (int64_t)tid;
            if (save_spec_snaps && b < spec_max_b) {
                spec_hist[b][0] = hist[0]; spec_hist[b][1] = hist[1]; spec_hist[b][2] = hist[2];
            }
            half* dst_all = h_ple_batch + (size_t)b * Q4_H;
            for (int ng = 2; ng <= 3; ++ng) {
                int64_t mixed = hist[0] * ple_mult[0];
                for (int p = 1; p < ng; ++p) mixed ^= (hist[p] * ple_mult[p]);
                int base_h = (ng - 2) * 8;
                for (int h = 0; h < 8; ++h) {
                    int64_t vs = ple_vs[base_h + h];
                    int64_t rem = mixed % vs;
                    if (rem < 0) rem += vs;
                    const uint8_t* rp = ng_rows + (size_t)(rem + ple_vo[base_h + h]) * 68;
                    half sc_h; memcpy(&sc_h, rp + 64, 2);
                    float sc = __half2float(sc_h);
                    half* dst = dst_all + (base_h + h) * 128;
                    for (int j = 0; j < 64; ++j) {
                        uint8_t byte = rp[j];
                        dst[2 * j] = __float2half(((float)(byte & 0xF) - 7.5f) * sc);
                        dst[2 * j + 1] = __float2half(((float)(byte >> 4) - 7.5f) * sc);
                    }
                }
            }
            // Embed or vision inject into pf_hc + b * Q4_HCH
            if (vidx >= 0) {
                vision_embed_hc4_kernel<<<Q4_H / 256, 256, 0, stream>>>(
                    req_vis + (size_t)vidx * Q4_H, pf_hc + (size_t)b * Q4_HCH);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_token_id, &tid, 4, cudaMemcpyHostToDevice, stream));
                embed_vq2_hc4_kernel<<<Q4_H / 256, 32, 0, stream>>>(
                    d_token_id, d_embed.s0, d_embed.i0, d_cb4_h2, d_signs, pf_hc + (size_t)b * Q4_HCH);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(pf_pos_arr, h_pos, (size_t)B * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pf_ple_emb, h_ple_batch, (size_t)B * Q4_H * 2, cudaMemcpyHostToDevice, stream));

        auto run_hc_mix_b = [&](const HCWeights& hc) {
            qwen4_group_rmsnorm_batch_kernel<<<dim3(Q4_HC, B), 256, 0, stream>>>(pf_hc, hc.norm, Q4_H, hdr.rms_norm_eps, pf_hn);
            rht256_i8_batch_kernel<<<dim3(Q4_HCH / 256, B), 32, 0, stream>>>(pf_hn, Q4_HCH, d_signs, pf_x_i8, pf_x_sc);
            launch_vq4_batch(B, hc.down, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_hc_down, stream);
            hc_silu_div4_rht256_i8_batch_kernel<<<dim3(1, B), 32, 0, stream>>>(pf_hc_down, d_signs, pf_x_i8, pf_x_sc);
            launch_vq4_batch(B, hc.up, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_hc_up, stream);
            hc_mix_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(pf_hn, pf_hc_up, pf_x);
            hc_inject_weights_batch_kernel<<<dim3(Q4_HC, B), 256, 0, stream>>>(pf_hn, hc.inj, pf_inj);
        };

        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            const auto& lw = layers[l];
            if (l == 1) {
                for (int b = 0; b < B; ++b) {
                    rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(pf_ple_emb + (size_t)b * Q4_H, d_signs, d_x_i8, d_x_sc);
                    launch_vq4(ple_kp, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_ple_k, stream);
                    launch_vq4(ple_vp, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_ple_v, stream);
                    qwen4_group_rmsnorm_kernel<<<Q4_HC, 256, 0, stream>>>(d_ple_k, ple_nk, Q4_H, hdr.rms_norm_eps, d_ple_kn);
                    qwen4_group_rmsnorm_kernel<<<Q4_HC, 256, 0, stream>>>(pf_hc + (size_t)b * Q4_HCH, ple_nq, Q4_H, hdr.rms_norm_eps, d_ple_qn);
                    ple_gate_kernel<<<Q4_HC, 256, 0, stream>>>(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv);
                    qwen4_group_rmsnorm_kernel<<<Q4_HC, 256, 0, stream>>>(d_ple_gv, ple_nc, Q4_H, hdr.rms_norm_eps, d_ple_gvn);
                    ple_dilated_conv_add_kernel<<<Q4_HCH / 256, 256, 0, stream>>>(
                        pf_hc + (size_t)b * Q4_HCH, d_ple_gv, d_ple_gvn, ple_cw, ple_conv_st);
                    if (save_spec_snaps && b < spec_max_b) {
                        float* rb_ple = dflash.loaded ? dflash.spec_ple_conv : mtp.spec_ple_conv;
                        CUDA_CHECK(cudaMemcpyAsync(
                            rb_ple + (size_t)b * 9 * Q4_HCH, ple_conv_st,
                            9 * Q4_HCH * sizeof(float), cudaMemcpyDefault, stream));
                    }
                }
            }

            // Batched Attention HC + Attention projections
            run_hc_mix_b(lw.ahc);
            if (dflash.loaded && dflash.tap_mode == 0) {
                for (int ti = 0; ti < DF_LAYERS; ++ti) {
                    if ((int)l == DF_TAP_LAYERS[ti] + 1) {
                        df_tap_capture_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(B, ti, 0, pf_hc, pf_x, dflash.d_h_cat);
                    }
                }
            }
            rht256_i8_batch_kernel<<<dim3(Q4_H / 256, B), 32, 0, stream>>>(pf_x, Q4_H, d_signs, pf_x_i8, pf_x_sc);
            if (!lw.is_full_attn) {
                launch_vq4_batch(B, lw.la_qkv, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_qkv_raw, stream);
                launch_vq4_batch(B, lw.la_z, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_z, stream);
                fp16_gemm_batch_kernel<<<4, 256, 0, stream>>>(B, Q4_LA_VH, Q4_H, lw.la_in_a, pf_x, pf_ab_a);
                fp16_gemm_batch_kernel<<<4, 256, 0, stream>>>(B, Q4_LA_VH, Q4_H, lw.la_in_b, pf_x, pf_ab_b);
                la_conv1d_silu_batch_kernel<<<Q4_LA_QKV / 256, 256, 0, stream>>>(
                    B, pf_qkv_raw, lw.la_conv1d, la_conv_st[l], pf_qkv,
                    save_spec_snaps ? (dflash.loaded ? dflash.spec_la_conv[l] : mtp.spec_la_conv[l]) : nullptr);
                gated_delta_rule_batch_kernel<<<Q4_LA_VH, 128, 0, stream>>>(
                    B, pf_qkv, pf_z, pf_ab_a, pf_ab_b,
                    lw.la_A_log, lw.la_dt_bias, lw.la_norm, hdr.rms_norm_eps, la_state[l], pf_la_o,
                    save_spec_snaps ? (dflash.loaded ? dflash.spec_la_state[l] : mtp.spec_la_state[l]) : nullptr);
                rht256_i8_batch_kernel<<<dim3(Q4_LA_V / 256, B), 32, 0, stream>>>(pf_la_o, Q4_LA_V, d_signs, pf_x_i8, pf_x_sc);
                launch_vq4_batch(B, lw.la_out, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_y, stream);
            } else {
                launch_vq4_batch(B, lw.sa_wq, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_sa_qg, stream);
                launch_vq4_batch(B, lw.sa_wk, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_sa_k, stream);
                launch_vq4_batch(B, lw.sa_wv, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_sa_v, stream);
                for (int b = 0; b < B; ++b) {
                    half* kb = pf_sa_k + (size_t)b * Q4_SA_NKV * 256;
                    half* vb = pf_sa_v + (size_t)b * Q4_SA_NKV * 256;
                    split_q_gate_kernel<<<Q4_SA_NH, 256, 0, stream>>>(pf_sa_qg + (size_t)b * Q4_SA_NH * 512, d_sa_q, d_sa_g);
                    qwen4_head_rmsnorm_kernel<<<Q4_SA_NH, 256, 0, stream>>>(d_sa_q, lw.sa_q_norm, 256, hdr.rms_norm_eps);
                    qwen4_head_rmsnorm_kernel<<<Q4_SA_NKV, 256, 0, stream>>>(kb, lw.sa_k_norm, 256, hdr.rms_norm_eps);
                    qwen4_rope_kv_store_i4_kernel<<<Q4_SA_NH + Q4_SA_NKV, 256, 0, stream>>>(
                        d_sa_q, kb, vb, sa_k_q[l], sa_k_s[l], sa_v_q[l], sa_v_s[l], pf_pos_arr + b, hdr.rope_theta);
                    qwen4_flash_decode_split_kernel<<<dim3(Q4_SA_NH, FLASH_SPLITS), 256, 0, stream>>>(
                        d_sa_q, sa_k_q[l], sa_k_s[l], sa_v_q[l], sa_v_s[l], pf_pos_arr + b, d_fd_acc, d_fd_m, d_fd_l);
                    qwen4_flash_decode_reduce_kernel<<<Q4_SA_NH, 256, 0, stream>>>(
                        d_sa_g, d_fd_acc, d_fd_m, d_fd_l, pf_sa_o + (size_t)b * Q4_SA_NH * 256);
                }
                rht256_i8_batch_kernel<<<dim3((Q4_SA_NH * 256) / 256, B), 32, 0, stream>>>(pf_sa_o, Q4_SA_NH * 256, d_signs, pf_x_i8, pf_x_sc);
                launch_vq4_batch(B, lw.sa_wo, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_y, stream);
            }
            hc_inject_add_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(pf_hc, pf_y, pf_inj);

            // Batched MLP HC + Grouped-Expert MoE + Batched Shared Expert
            run_hc_mix_b(lw.mhc);
            fp16_gemm_batch_kernel<<<Q4_E / 8, 256, 0, stream>>>(B, Q4_E, Q4_H, lw.moe_gate, pf_x, pf_router);
            moe_topk8_router_batch_kernel<<<B, 256, 0, stream>>>(pf_router, pf_topk_ids, pf_topk_w);
            moe_group_experts_kernel<<<1, 1, 0, stream>>>(B, pf_topk_ids, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, pf_n_unique);
            if (exp_cache.enabled) {
                exp_cache.resolve_and_load_batch((int)l, pf_n_unique, pf_u_exp, layers[l], stream);
            }
            fp16_gemm_batch_kernel<<<1, 256, 0, stream>>>(B, 1, Q4_H, lw.moe_sh_gate, pf_x, pf_sh_gl);

            rht256_i8_batch_kernel<<<dim3(Q4_H / 256, B), 32, 0, stream>>>(pf_x, Q4_H, d_signs, pf_x_i8, pf_x_sc);
            launch_vq4_batch(B, lw.moe_sh_g, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_sh_g, stream);
            launch_vq4_batch(B, lw.moe_sh_u, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_sh_u, stream);

            dim3 gg_gu((2 * Q4_MOE_I + 7) / 8, B * Q4_TOPK);
            dim3 gg_dn((Q4_H + 7) / 8, B * Q4_TOPK);
            auto launch_moe_grp = [&](const QuantMatrix& wm, dim3 grd, int M, int K, bool pbsx, const int4* x4, const float* xsc, half* out) {
                bool u8 = (wm.qtype & TYPE_U8_BIT) != 0;
                int bqt = wm.qtype & ~TYPE_U8_BIT;
                if (bqt == TYPE_VQ15) {
                    if (u8) moe_vq15_dp4a_grouped_kernel<true><<<grd, 256, 0, stream>>>(M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, (const uint16_t*)wm.i1, d_cb8_i2, cb8_scale, x4, xsc, out, wm.s0_u8);
                    else    moe_vq15_dp4a_grouped_kernel<false><<<grd, 256, 0, stream>>>(M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, (const uint16_t*)wm.i1, d_cb8_i2, cb8_scale, x4, xsc, out);
                } else if (bqt == TYPE_VQ4) {
                    if (u8) moe_vq4_dp4a_grouped_kernel<true><<<grd, 256, 0, stream>>>(M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, wm.s1, (const uint32_t*)wm.i0, (const uint32_t*)wm.i1, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8, wm.s1_u8);
                    else    moe_vq4_dp4a_grouped_kernel<false><<<grd, 256, 0, stream>>>(M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, wm.s1, (const uint32_t*)wm.i0, (const uint32_t*)wm.i1, d_cb4_i1, cb4_scale, x4, xsc, out);
                } else {
                    if (u8) moe_vq2_dp4a_grouped_kernel<true><<<grd, 256, 0, stream>>>(M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8);
                    else    moe_vq2_dp4a_grouped_kernel<false><<<grd, 256, 0, stream>>>(M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out);
                }
            };
            launch_moe_grp(lw.moe_gu, gg_gu, 2 * Q4_MOE_I, Q4_H, false, (const int4*)pf_x_i8, pf_x_sc, pf_exp_gu);
            moe_swiglu_rht256_i8_kernel<<<dim3(2, B * Q4_TOPK), 32, 0, stream>>>(
                pf_exp_gu, d_signs, pf_exp_mid_i8, pf_exp_mid_sc);
            launch_moe_grp(lw.moe_dn, gg_dn, Q4_H, Q4_MOE_I, true, (const int4*)pf_exp_mid_i8, pf_exp_mid_sc, pf_exp_out);

            shared_swiglu_rht256_i8_batch_kernel<<<dim3(2, B), 32, 0, stream>>>(pf_sh_g, pf_sh_u, d_signs, pf_x_i8, pf_x_sc);
            launch_vq4_batch(B, lw.moe_sh_d, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_sh_o, stream);
            moe_combine_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(pf_exp_out, pf_topk_w, pf_sh_o, pf_sh_gl, pf_y);
            hc_inject_add_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(pf_hc, pf_y, pf_inj);
            if (dflash.loaded && dflash.tap_mode != 0) {
                for (int ti = 0; ti < DF_LAYERS; ++ti) {
                    if ((int)l == DF_TAP_LAYERS[ti]) {
                        df_tap_capture_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(
                            B, ti, dflash.tap_mode, pf_hc, pf_x, dflash.d_h_cat);
                    }
                }
            }
        }
    };

    // 1-Layer Qwen4 MTP Draft Step (predicts tok_{t+2} from (tok_{t+1}, h_t) at position t)
    auto run_mtp_step = [&](int tok_id, int mtp_pos, const half* h_in_hc, bool need_tok) -> int {
        auto run_mtp_hc_mix = [&](const HCWeights& hc, bool need_inj) {
            qwen4_group_rmsnorm_kernel<<<Q4_HC, 256, 0, stream>>>(mtp.d_hc, hc.norm, Q4_H, hdr.rms_norm_eps, d_hn);
            rht256_i8_kernel<<<Q4_HCH / 256, 32, 0, stream>>>(d_hn, d_signs, d_x_i8, d_x_sc);
            launch_vq4(hc.down, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_hc_down, stream);
            hc_silu_div4_rht256_i8_kernel<<<1, 32, 0, stream>>>(d_hc_down, d_signs, d_x_i8, d_x_sc);
            launch_vq4(hc.up, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_hc_up, stream);
            hc_mix_kernel<<<Q4_H / 256, 256, 0, stream>>>(d_hn, d_hc_up, d_x);
            if (need_inj) hc_inject_weights_kernel<<<Q4_HC, 256, 0, stream>>>(d_hn, hc.inj, d_inj);
        };
        CUDA_CHECK(cudaMemcpyAsync(mtp.d_tok, &tok_id, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(mtp.d_pos, &mtp_pos, 4, cudaMemcpyHostToDevice, stream));
        embed_vq2_hc4_kernel<<<Q4_H / 256, 32, 0, stream>>>(mtp.d_tok, d_embed.s0, d_embed.i0, d_cb4_h2, d_signs, mtp.d_hc);
        mtp_rmsnorm_1p_kernel<<<1, 256, 0, stream>>>(mtp.d_hc, mtp.pre_fc_norm_e, Q4_H, hdr.rms_norm_eps, d_x);
        rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_x, d_signs, d_x_i8, d_x_sc);
        launch_vq4(mtp.fc_e, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, mtp.d_ep, stream);

        qwen4_group_rmsnorm_kernel<<<Q4_HC, 256, 0, stream>>>(h_in_hc, mtp.pre_fc_norm_h, Q4_H, hdr.rms_norm_eps, d_hn);
        rht256_i8_batch_kernel<<<dim3(Q4_H / 256, Q4_HC), 32, 0, stream>>>(d_hn, Q4_H, d_signs, pf_x_i8, pf_x_sc);
        launch_vq4_batch(Q4_HC, mtp.fc_h, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)pf_x_i8, pf_x_sc, mtp.d_hp, stream);
        mtp_fuse_add_kernel<<<Q4_H / 256, 256, 0, stream>>>(mtp.d_ep, mtp.d_hp, mtp.d_hc);

        // MTP Layer 0 Full Attention (writes KV at mtp_pos)
        run_mtp_hc_mix(mtp.layer.ahc, need_tok);
        rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_x, d_signs, d_x_i8, d_x_sc);
        launch_vq4(mtp.layer.sa_wq, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sa_qg, stream);
        launch_vq4(mtp.layer.sa_wk, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sa_k, stream);
        launch_vq4(mtp.layer.sa_wv, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sa_v, stream);
        split_q_gate_kernel<<<Q4_SA_NH, 256, 0, stream>>>(d_sa_qg, d_sa_q, d_sa_g);
        qwen4_head_rmsnorm_kernel<<<Q4_SA_NH, 256, 0, stream>>>(d_sa_q, mtp.layer.sa_q_norm, 256, hdr.rms_norm_eps);
        qwen4_head_rmsnorm_kernel<<<Q4_SA_NKV, 256, 0, stream>>>(d_sa_k, mtp.layer.sa_k_norm, 256, hdr.rms_norm_eps);
        qwen4_rope_kv_store_i4_kernel<<<Q4_SA_NH + Q4_SA_NKV, 256, 0, stream>>>(
            d_sa_q, d_sa_k, d_sa_v, mtp.k_q, mtp.k_s, mtp.v_q, mtp.v_s, mtp.d_pos, hdr.rope_theta);
        if (!need_tok) return -1;

        qwen4_flash_decode_split_kernel<<<dim3(Q4_SA_NH, FLASH_SPLITS), 256, 0, stream>>>(
            d_sa_q, mtp.k_q, mtp.k_s, mtp.v_q, mtp.v_s, mtp.d_pos, d_fd_acc, d_fd_m, d_fd_l);
        qwen4_flash_decode_reduce_kernel<<<Q4_SA_NH, 256, 0, stream>>>(d_sa_g, d_fd_acc, d_fd_m, d_fd_l, d_sa_o);
        rht256_i8_kernel<<<(Q4_SA_NH * 256) / 256, 32, 0, stream>>>(d_sa_o, d_signs, d_x_i8, d_x_sc);
        launch_vq4(mtp.layer.sa_wo, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_y, stream);
        hc_inject_add_kernel<<<Q4_H / 256, 256, 0, stream>>>(mtp.d_hc, d_y, d_inj);

        // MTP Layer 0 MoE + Shared Expert
        run_mtp_hc_mix(mtp.layer.mhc, true);
        fp16_gemv_kernel<<<Q4_E / 8, 256, 0, stream>>>(Q4_E, Q4_H, mtp.layer.moe_gate, d_x, d_router);
        moe_topk8_router_kernel<<<1, 256, 0, stream>>>(d_router, d_topk_ids, d_topk_w);
        fp16_gemv_kernel<<<1, 256, 0, stream>>>(1, Q4_H, mtp.layer.moe_sh_gate, d_x, d_sh_gl);
        rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_x, d_signs, d_x_i8, d_x_sc);
        launch_vq4(mtp.layer.moe_sh_g, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sh_g, stream);
        launch_vq4(mtp.layer.moe_sh_u, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sh_u, stream);
        dim3 g_gu((2 * Q4_MOE_I + 15) / 16, Q4_TOPK), g_dn((Q4_H + 15) / 16, Q4_TOPK);
        moe_vq2_dp4a_kernel<<<g_gu, 256, 0, stream>>>(
            2 * Q4_MOE_I, Q4_H, false, d_topk_ids, mtp.layer.moe_gu.s0,
            (const uint32_t*)mtp.layer.moe_gu.i0, mtp.d_cb4_i1, mtp.cb4_scale,
            (const int4*)d_x_i8, d_x_sc, d_exp_gu);
        moe_swiglu_rht256_i8_kernel<<<dim3(2, Q4_TOPK), 32, 0, stream>>>(d_exp_gu, d_signs, d_exp_mid_i8, d_exp_mid_sc);
        moe_vq2_dp4a_kernel<<<g_dn, 256, 0, stream>>>(
            Q4_H, Q4_MOE_I, true, d_topk_ids, mtp.layer.moe_dn.s0,
            (const uint32_t*)mtp.layer.moe_dn.i0, mtp.d_cb4_i1, mtp.cb4_scale,
            (const int4*)d_exp_mid_i8, d_exp_mid_sc, d_exp_out);
        shared_swiglu_rht256_i8_kernel<<<2, 32, 0, stream>>>(d_sh_g, d_sh_u, d_signs, d_x_i8, d_x_sc);
        launch_vq4(mtp.layer.moe_sh_d, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sh_o, stream);
        moe_combine_kernel<<<Q4_H / 256, 256, 0, stream>>>(d_exp_out, d_topk_w, d_sh_o, d_sh_gl, d_y);
        hc_inject_add_kernel<<<Q4_H / 256, 256, 0, stream>>>(mtp.d_hc, d_y, d_inj);

        // MTP head HC mixer + shared main lm_head -> argmax
        run_mtp_hc_mix(mtp.head_hc, false);
        rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_x, d_signs, d_x_i8, d_x_sc);
        vq4_dp4a_gemv_kernel<float><<<(V + 15) / 16, 256, 0, stream>>>(
            V, Q4_H, d_lm_head.s0, d_lm_head.s1, (const uint32_t*)d_lm_head.i0, (const uint32_t*)d_lm_head.i1,
            d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_logits);
        argmax_stage1_kernel<<<ARGMAX_CTAS, 256, 0, stream>>>(d_logits, V, d_am_val, d_am_idx);
        argmax_stage2_kernel<<<1, 32, 0, stream>>>(d_am_val, d_am_idx, mtp.d_tok);
        int out_id = 0;
        CUDA_CHECK(cudaMemcpyAsync(&out_id, mtp.d_tok, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return out_id;
    };

    // 2-slot exact-boundary Prefix KV + DeltaNet State Cache (~63 MB/slot: sys_snap + turn_snap)
    struct PrefixSnap {
        std::vector<int> tokens;
        int64_t hist[3] = {0, 0, 0};
        std::vector<float*> la_state;
        std::vector<float*> la_conv;
        float* ple_conv = nullptr;
        bool on_gpu = false;
        bool allocated = false;

        void alloc(const std::vector<Qwen4Layer>& layers_ref) {
            if (allocated) return;
            size_t free_m = 0, total_m = 0;
            cudaMemGetInfo(&free_m, &total_m);
            on_gpu = (free_m > (size_t)280 * 1024 * 1024);
            la_state.assign(layers_ref.size(), nullptr);
            la_conv.assign(layers_ref.size(), nullptr);
            for (size_t l = 0; l < layers_ref.size(); ++l) {
                if (!layers_ref[l].is_full_attn) {
                    if (on_gpu) {
                        CUDA_CHECK(cudaMalloc(&la_state[l], Q4_LA_VH * 128 * 128 * sizeof(float)));
                        CUDA_CHECK(cudaMalloc(&la_conv[l], 3 * Q4_LA_QKV * sizeof(float)));
                    } else {
                        CUDA_CHECK(cudaMallocHost(&la_state[l], Q4_LA_VH * 128 * 128 * sizeof(float)));
                        CUDA_CHECK(cudaMallocHost(&la_conv[l], 3 * Q4_LA_QKV * sizeof(float)));
                    }
                }
            }
            if (on_gpu) CUDA_CHECK(cudaMalloc(&ple_conv, 9 * Q4_HCH * sizeof(float)));
            else CUDA_CHECK(cudaMallocHost(&ple_conv, 9 * Q4_HCH * sizeof(float)));
            allocated = true;
        }
    };
    PrefixSnap sys_snap, turn_snap;
    std::vector<int> kv_tokens;

    auto save_snap = [&](PrefixSnap& snap, const std::vector<int>& toks, int len) {
        if (!snap.allocated) snap.alloc(layers);
        cudaMemcpyKind kind = snap.on_gpu ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            if (!layers[l].is_full_attn) {
                CUDA_CHECK(cudaMemcpyAsync(snap.la_state[l], la_state[l], Q4_LA_VH * 128 * 128 * sizeof(float), kind, stream));
                CUDA_CHECK(cudaMemcpyAsync(snap.la_conv[l], la_conv_st[l], 3 * Q4_LA_QKV * sizeof(float), kind, stream));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(snap.ple_conv, ple_conv_st, 9 * Q4_HCH * sizeof(float), kind, stream));
        snap.tokens.assign(toks.begin(), toks.begin() + len);
        snap.hist[0] = hist[0]; snap.hist[1] = hist[1]; snap.hist[2] = hist[2];
    };

    auto restore_snap = [&](const PrefixSnap& snap) {
        cudaMemcpyKind kind = snap.on_gpu ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            if (!layers[l].is_full_attn) {
                CUDA_CHECK(cudaMemcpyAsync(la_state[l], snap.la_state[l], Q4_LA_VH * 128 * 128 * sizeof(float), kind, stream));
                CUDA_CHECK(cudaMemcpyAsync(la_conv_st[l], snap.la_conv[l], 3 * Q4_LA_QKV * sizeof(float), kind, stream));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(ple_conv_st, snap.ple_conv, 9 * Q4_HCH * sizeof(float), kind, stream));
        hist[0] = snap.hist[0]; hist[1] = snap.hist[1]; hist[2] = snap.hist[2];
    };

    auto snap_matches = [&](const PrefixSnap& snap, const std::vector<int>& r_ids, int n_pf) -> bool {
        size_t sl = snap.tokens.size();
        if (sl == 0 || (int)sl >= n_pf || kv_tokens.size() < sl) return false;
        return std::equal(snap.tokens.begin(), snap.tokens.end(), r_ids.begin()) &&
               std::equal(snap.tokens.begin(), snap.tokens.end(), kv_tokens.begin());
    };

    auto run_request = [&](const std::string& req_prompt, const std::string& req_img, int req_max_tok, bool stream_hex) {
        half* req_vis = nullptr;
        int req_nvis = 0;
        double vis_ms = 0.0;
        if (!req_img.empty() && req_img != "-" && vision.loaded) {
            auto t_v0 = std::chrono::steady_clock::now();
            if (vision.encode_image(req_img, max_edge, &req_vis, &req_nvis, stream)) {
                vis_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_v0).count() * 1000.0;
            }
        }
        std::vector<int> r_ids, r_vmap;
        auto ptok = [&](int id, int vi = -1) { r_ids.push_back(id); r_vmap.push_back(vi); };
        auto pstr = [&](const std::string& s) { for (int id : tok.encode(s)) ptok(id, -1); };
        if (!raw_prompt && im_start >= 0 && im_end >= 0) {
            ptok(im_start); pstr("system\nYou are a helpful, concise assistant."); ptok(im_end); pstr("\n");
            ptok(im_start); pstr("user\n");
            if (req_nvis > 0) { ptok(vis_start); for (int v = 0; v < req_nvis; ++v) ptok(img_pad, v); ptok(vis_end); }
            pstr(req_prompt); ptok(im_end); pstr("\n");
            ptok(im_start); pstr("assistant\n");
        } else {
            const std::string pad_tag = "<|image_pad|>";
            size_t pad_pos = (req_nvis > 0) ? req_prompt.find(pad_tag) : std::string::npos;
            if (req_nvis > 0 && pad_pos != std::string::npos) {
                pstr(req_prompt.substr(0, pad_pos));
                ptok(vis_start); for (int v = 0; v < req_nvis; ++v) ptok(img_pad, v); ptok(vis_end);
                pstr(req_prompt.substr(pad_pos + pad_tag.size()));
            } else {
                if (req_nvis > 0) { ptok(vis_start); for (int v = 0; v < req_nvis; ++v) ptok(img_pad, v); ptok(vis_end); }
                pstr(req_prompt);
            }
        }

        auto t_pf0 = std::chrono::steady_clock::now();
        int n_pf = std::min((int)r_ids.size(), max_ctx);
        int pos = 0;
        // Exact-boundary Prefix KV + DeltaNet State Cache lookup (text-only requests)
        if (!dflash.loaded && req_nvis == 0 && snap_matches(turn_snap, r_ids, n_pf)) {
            restore_snap(turn_snap);
            pos = (int)turn_snap.tokens.size();
        } else if (!dflash.loaded && req_nvis == 0 && snap_matches(sys_snap, r_ids, n_pf)) {
            restore_snap(sys_snap);
            pos = (int)sys_snap.tokens.size();
        } else {
            reset_states();
            kv_tokens.clear();
        }

        // Find end of first <|im_end|> (system + tools block) as system snapshot boundary
        int sys_boundary = -1;
        if (req_nvis == 0 && im_end >= 0) {
            for (int k = 0; k + 1 < n_pf; ++k) {
                if (r_ids[k] == im_end) {
                    sys_boundary = k + 1;
                    break;
                }
            }
            if (sys_boundary < 32 || sys_boundary >= n_pf - 1) sys_boundary = -1;
        }

        // Batched prefill (chunks of up to PF_MAX_B=32, or S/8 when expert cache is active)
        int max_pf_b = exp_cache.enabled ? std::max(1, std::min(PF_MAX_B, exp_cache.num_slots / Q4_TOPK)) : PF_MAX_B;
        while (pos + 1 < n_pf) {
            int limit = (n_pf - 1) - pos;
            if (sys_boundary > pos && sys_boundary < n_pf) limit = std::min(limit, sys_boundary - pos);
            int chunk = std::min(max_pf_b, limit);
            run_prefill_chunk(r_ids, r_vmap, req_vis, pos, chunk, false);
            if (dflash.loaded) {
                dflash.commit_ctx(pos, chunk, d_signs, stream);
            }
            if (mtp.loaded) {
                for (int b = 0; b < chunk; ++b) {
                    run_mtp_step(r_ids[pos + b + 1], pos + b, pf_hc + (size_t)b * Q4_HCH, false);
                }
            }
            pos += chunk;
            if (!dflash.loaded && sys_boundary > 0 && pos == sys_boundary) {
                save_snap(sys_snap, r_ids, sys_boundary);
            }
        }
        // Final prompt token -> produce first generated token
        int next_tok = 0;
        if (pos < n_pf) {
            if (dflash.loaded) {
                run_prefill_chunk(r_ids, r_vmap, req_vis, pos, 1, false);
                dflash.commit_ctx(pos, 1, d_signs, stream);
                qwen4_group_rmsnorm_kernel<<<Q4_HC, 256, 0, stream>>>(pf_hc, final_hc.norm, Q4_H, hdr.rms_norm_eps, d_hn);
                rht256_i8_kernel<<<Q4_HCH / 256, 32, 0, stream>>>(d_hn, d_signs, d_x_i8, d_x_sc);
                launch_vq4(final_hc.down, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_hc_down, stream);
                hc_silu_div4_rht256_i8_kernel<<<1, 32, 0, stream>>>(d_hc_down, d_signs, d_x_i8, d_x_sc);
                launch_vq4(final_hc.up, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_hc_up, stream);
                hc_mix_kernel<<<Q4_H / 256, 256, 0, stream>>>(d_hn, d_hc_up, d_x);
                rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_x, d_signs, d_x_i8, d_x_sc);
                vq4_dp4a_gemv_kernel<float><<<(V + 15) / 16, 256, 0, stream>>>(
                    V, Q4_H, d_lm_head.s0, d_lm_head.s1, (const uint32_t*)d_lm_head.i0, (const uint32_t*)d_lm_head.i1,
                    d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_logits);
                argmax_stage1_kernel<<<ARGMAX_CTAS, 256, 0, stream>>>(d_logits, V, d_am_val, d_am_idx);
                argmax_stage2_kernel<<<1, 32, 0, stream>>>(d_am_val, d_am_idx, d_token_id);
            } else {
                int tid = r_ids[pos];
                upload_ple_for_token(tid);
                CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_token_id, &tid, 4, cudaMemcpyHostToDevice, stream));
                run_dec_step();
                if (mtp.loaded) {
                    CUDA_CHECK(cudaMemcpyAsync(mtp.d_spec_h, d_hc, Q4_HCH * sizeof(half), cudaMemcpyDeviceToDevice, stream));
                }
            }
            pos++;
        }
        CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_token_id, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        if (req_vis) cudaFree(req_vis);

        // Track exact token sequence currently stored in Full-Attention KV cache
        if (req_nvis == 0) kv_tokens.assign(r_ids.begin(), r_ids.begin() + n_pf);
        else kv_tokens.clear();

        auto emit_piece = [&](int tid) {
            std::string piece = tok.decode_token(tid);
            if (stream_hex) {
                fputs("T ", stdout);
                for (unsigned char c : piece) fprintf(stdout, "%02x", c);
                fputc('\n', stdout);
                fflush(stdout);
            } else {
                fwrite(piece.data(), 1, piece.size(), stdout);
                fflush(stdout);
            }
        };

        auto t_dec0 = std::chrono::steady_clock::now();
        if (exp_cache.enabled) exp_cache.reset_stats();
        int generated = 0;
        int mtp_total_drafts = 0, mtp_total_accepted = 0;
        if (!mtp.loaded && !dflash.loaded) {
            for (int step = 0; step < req_max_tok && pos < max_ctx; ++step) {
                if (next_tok == (int)hdr.eos_token_id || next_tok == im_end) break;
                emit_piece(next_tok);
                generated++;
                if (step + 1 < req_max_tok && pos < max_ctx) {
                    upload_ple_for_token(next_tok);
                    CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, stream));
                    run_dec_step();
                    if (req_nvis == 0) kv_tokens.push_back(next_tok);
                    CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_token_id, 4, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    pos++;
                }
            }
            if (exp_cache.enabled && !stream_hex && (exp_cache.hits + exp_cache.misses) > 0) {
                fprintf(stderr, "\n[VortexQ ExpCache] %d/256 slots/layer | decode hits=%llu misses=%llu (%.1f%% hit rate)\n",
                        exp_cache.num_slots, (unsigned long long)exp_cache.hits, (unsigned long long)exp_cache.misses,
                        100.0 * (double)exp_cache.hits / (double)(exp_cache.hits + exp_cache.misses));
            }
        } else if (dflash.loaded) {
            // Lossless greedy DFlash2 parallel block-diffusion speculative decode (block_size=8, K=7)!
            std::vector<int> v_ids, v_vmap;
            int df_steps = 0, df_total_drafts = 0, df_total_accepted = 0;
            while (generated < req_max_tok && pos < max_ctx) {
                if (next_tok == (int)hdr.eos_token_id || next_tok == im_end) break;
                emit_piece(next_tok);
                generated++;
                if (generated >= req_max_tok || pos + 1 >= max_ctx) break;

                int K = std::min(DF_B - 1, std::min(req_max_tok - generated, max_ctx - pos - 1));
                int drafts[DF_B - 1] = {};
                dflash.draft_block(
                    next_tok, pos, d_embed, d_cb4_h2, d_signs,
                    d_lm_head, d_cb4_i1, cb4_scale,
                    d_logits, d_am_val, d_am_idx, d_token_id,
                    stream, drafts);
                df_total_drafts += K;
                df_steps++;

                int B = K + 1;
                v_ids.resize(pos + B);
                v_vmap.assign(pos + B, -1);
                v_ids[pos] = next_tok;
                for (int k = 0; k < K; ++k) v_ids[pos + 1 + k] = drafts[k];

                run_prefill_chunk(v_ids, v_vmap, nullptr, pos, B, true);

                // Batched final_hc + fused 1-read batched lm_head + argmax for all B tokens!
                qwen4_group_rmsnorm_batch_kernel<<<dim3(Q4_HC, B), 256, 0, stream>>>(pf_hc, final_hc.norm, Q4_H, hdr.rms_norm_eps, pf_hn);
                rht256_i8_batch_kernel<<<dim3(Q4_HCH / 256, B), 32, 0, stream>>>(pf_hn, Q4_HCH, d_signs, pf_x_i8, pf_x_sc);
                launch_vq4_batch(B, final_hc.down, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_hc_down, stream);
                hc_silu_div4_rht256_i8_batch_kernel<<<dim3(1, B), 32, 0, stream>>>(pf_hc_down, d_signs, pf_x_i8, pf_x_sc);
                launch_vq4_batch(B, final_hc.up, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_hc_up, stream);
                hc_mix_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(pf_hn, pf_hc_up, pf_x);
                rht256_i8_batch_kernel<<<dim3(Q4_H / 256, B), 32, 0, stream>>>(pf_x, Q4_H, d_signs, pf_x_i8, pf_x_sc);
                vq4_dp4a_batch_argmax_stage1_kernel<<<DF_LM_CTAS, 256, 0, stream>>>(
                    B, V, d_lm_head.s0, d_lm_head.s1, (const uint32_t*)d_lm_head.i0, (const uint32_t*)d_lm_head.i1,
                    d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, dflash.d_lm_am_v, dflash.d_lm_am_i);
                df_batch_argmax_stage2_kernel<<<B, 128, 0, stream>>>(dflash.d_lm_am_v, dflash.d_lm_am_i, DF_LM_CTAS, dflash.d_lm_toks);

                int vtok[DF_B] = {};
                CUDA_CHECK(cudaMemcpyAsync(vtok, dflash.d_lm_toks, (size_t)B * 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                if (req_nvis == 0) kv_tokens.push_back(next_tok);
                int acc = 0;
                for (int k = 0; k < K; ++k) {
                    if (vtok[k] == drafts[k] && drafts[k] != (int)hdr.eos_token_id && drafts[k] != im_end) {
                        emit_piece(drafts[k]);
                        generated++;
                        acc++;
                        if (req_nvis == 0) kv_tokens.push_back(drafts[k]);
                        if (generated >= req_max_tok) break;
                    } else {
                        break;
                    }
                }
                df_total_accepted += acc;

                // Materialize the (acc + 1) accepted tokens' target hidden states into DFlash2 KV ring
                dflash.commit_ctx(pos, acc + 1, d_signs, stream);

                // Zero-recompute rollback of DeltaNet/Conv/PLE states if partial accept
                if (acc < K) {
                    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                        if (!layers[l].is_full_attn) {
                            CUDA_CHECK(cudaMemcpyAsync(
                                la_state[l], dflash.spec_la_state[l] + (size_t)acc * Q4_LA_VH * 128 * 128,
                                Q4_LA_VH * 128 * 128 * sizeof(float), cudaMemcpyDefault, stream));
                            CUDA_CHECK(cudaMemcpyAsync(
                                la_conv_st[l], dflash.spec_la_conv[l] + (size_t)acc * 3 * Q4_LA_QKV,
                                3 * Q4_LA_QKV * sizeof(float), cudaMemcpyDefault, stream));
                        }
                    }
                    CUDA_CHECK(cudaMemcpyAsync(
                        ple_conv_st, dflash.spec_ple_conv + (size_t)acc * 9 * Q4_HCH,
                        9 * Q4_HCH * sizeof(float), cudaMemcpyDefault, stream));
                    hist[0] = spec_hist[acc][0]; hist[1] = spec_hist[acc][1]; hist[2] = spec_hist[acc][2];
                }
                next_tok = vtok[acc];
                pos += (acc + 1);
            }
            if (df_steps > 0 && !stream_hex) {
                fprintf(stderr, "\n[VortexQ DFlash2] accepted %d/%d drafts (%.1f%% | AL = %.2f tok/step over %d steps, tap=%d)\n",
                        df_total_accepted, df_total_drafts,
                        100.0 * df_total_accepted / std::max(df_total_drafts, 1),
                        (double)(df_total_accepted + df_steps) / (double)df_steps,
                        df_steps, dflash.tap_mode);
            }
        } else {
            // Lossless greedy 1-layer MTP speculative decode (K = mtp_draft <= 2, zero-recompute rollback!)
            std::vector<int> v_ids(3), v_vmap(3, -1);
            while (generated < req_max_tok && pos < max_ctx) {
                if (next_tok == (int)hdr.eos_token_id || next_tok == im_end) break;
                emit_piece(next_tok);
                generated++;
                if (generated >= req_max_tok || pos + 1 >= max_ctx) break;

                int K = std::min(mtp_draft, std::min(req_max_tok - generated, max_ctx - pos - 1));
                int drafts[2] = {-1, -1};
                drafts[0] = run_mtp_step(next_tok, pos - 1, mtp.d_spec_h, true);
                if (K >= 2) drafts[1] = run_mtp_step(drafts[0], pos, mtp.d_hc, true);
                mtp_total_drafts += K;

                int B = K + 1;
                v_ids.resize(pos + B);
                v_vmap.assign(pos + B, -1);
                v_ids[pos] = next_tok;
                for (int k = 0; k < K; ++k) v_ids[pos + 1 + k] = drafts[k];

                run_prefill_chunk(v_ids, v_vmap, nullptr, pos, B, true);

                // Compute verified argmax tokens for b = 0..B-1 from pf_hc[b]
                int vtok[3] = {0, 0, 0};
                for (int b = 0; b < B; ++b) {
                    qwen4_group_rmsnorm_kernel<<<Q4_HC, 256, 0, stream>>>(
                        pf_hc + (size_t)b * Q4_HCH, final_hc.norm, Q4_H, hdr.rms_norm_eps, d_hn);
                    rht256_i8_kernel<<<Q4_HCH / 256, 32, 0, stream>>>(d_hn, d_signs, d_x_i8, d_x_sc);
                    launch_vq4(final_hc.down, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_hc_down, stream);
                    hc_silu_div4_rht256_i8_kernel<<<1, 32, 0, stream>>>(d_hc_down, d_signs, d_x_i8, d_x_sc);
                    launch_vq4(final_hc.up, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_hc_up, stream);
                    hc_mix_kernel<<<Q4_H / 256, 256, 0, stream>>>(d_hn, d_hc_up, d_x);
                    rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_x, d_signs, d_x_i8, d_x_sc);
                    vq4_dp4a_gemv_kernel<float><<<(V + 15) / 16, 256, 0, stream>>>(
                        V, Q4_H, d_lm_head.s0, d_lm_head.s1, (const uint32_t*)d_lm_head.i0, (const uint32_t*)d_lm_head.i1,
                        d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_logits);
                    argmax_stage1_kernel<<<ARGMAX_CTAS, 256, 0, stream>>>(d_logits, V, d_am_val, d_am_idx);
                    argmax_stage2_kernel<<<1, 32, 0, stream>>>(d_am_val, d_am_idx, d_token_id);
                    CUDA_CHECK(cudaMemcpyAsync(&vtok[b], d_token_id, 4, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }

                if (req_nvis == 0) kv_tokens.push_back(next_tok);
                int acc = 0;
                for (int k = 0; k < K; ++k) {
                    if (vtok[k] == drafts[k] && drafts[k] != (int)hdr.eos_token_id && drafts[k] != im_end) {
                        emit_piece(drafts[k]);
                        generated++;
                        acc++;
                        if (req_nvis == 0) kv_tokens.push_back(drafts[k]);
                        if (generated >= req_max_tok) break;
                    } else {
                        break;
                    }
                }
                mtp_total_accepted += acc;

                // Roll back DeltaNet/Conv/PLE states in 0.18ms D2D if partial accept
                if (acc < K) {
                    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                        if (!layers[l].is_full_attn) {
                            CUDA_CHECK(cudaMemcpyAsync(
                                la_state[l], mtp.spec_la_state[l] + (size_t)acc * Q4_LA_VH * 128 * 128,
                                Q4_LA_VH * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(
                                la_conv_st[l], mtp.spec_la_conv[l] + (size_t)acc * 3 * Q4_LA_QKV,
                                3 * Q4_LA_QKV * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                    CUDA_CHECK(cudaMemcpyAsync(
                        ple_conv_st, mtp.spec_ple_conv + (size_t)acc * 9 * Q4_HCH,
                        9 * Q4_HCH * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    hist[0] = spec_hist[acc][0]; hist[1] = spec_hist[acc][1]; hist[2] = spec_hist[acc][2];
                } else if (K == 2 && acc == 2) {
                    // Fill MTP KV slot at pos + 1 for (drafts[1], pf_hc[1]) so MTP KV stays contiguous
                    run_mtp_step(drafts[1], pos + 1, pf_hc + (size_t)1 * Q4_HCH, false);
                }

                CUDA_CHECK(cudaMemcpyAsync(
                    mtp.d_spec_h, pf_hc + (size_t)acc * Q4_HCH, Q4_HCH * sizeof(half), cudaMemcpyDeviceToDevice, stream));
                next_tok = vtok[acc];
                pos += (acc + 1);
            }
            if (mtp_total_drafts > 0 && !stream_hex) {
                fprintf(stderr, "\n[VortexQ MTP] accepted %d/%d drafts (%.1f%%)\n",
                        mtp_total_accepted, mtp_total_drafts,
                        100.0 * mtp_total_accepted / std::max(mtp_total_drafts, 1));
            }
        }
        // Snapshot full multi-turn state for instant follow-up turns
        if (req_nvis == 0 && (int)kv_tokens.size() == pos && pos >= 32) {
            save_snap(turn_snap, kv_tokens, pos);
        }
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        if (stream_hex) {
            fprintf(stdout, "DONE %zu %.2f %d %.2f %.2f\n", r_ids.size(), pf_s * 1000.0, generated, dec_s * 1000.0, vis_ms);
            fflush(stdout);
        } else {
            fprintf(stderr,
                    "\n\n[VortexQ Qwen4-35B-A3B] prompt=%zu tok (%.3fs, %.1f tok/s) | decode=%d tok (%.3fs, %.2f tok/s)\n",
                    r_ids.size(), pf_s, (double)r_ids.size() / std::max(pf_s, 1e-6),
                    generated, dec_s, (double)generated / std::max(dec_s, 1e-6));
        }
    };

    if (daemon_mode) {
        fprintf(stdout, "READY %.2f %.2f\n",
                (double)(total_b - free_b) / (1024.0*1024.0*1024.0),
                (double)total_b / (1024.0*1024.0*1024.0));
        fflush(stdout);
        char line[4096];
        while (fgets(line, sizeof(line), stdin)) {
            int req_n = 256;
            char img_buf[1024] = "-";
            size_t plen = 0;
            if (sscanf(line, "%d\t%1023[^\t]\t%zu", &req_n, img_buf, &plen) != 3) continue;
            std::string req_p(plen, '\0');
            if (plen > 0 && fread(&req_p[0], 1, plen, stdin) != plen) break;
            run_request(req_p, std::string(img_buf), req_n, true);
        }
        return 0;
    }

    // Single-shot mode delegates directly to run_request (gets MTP + Prefix Cache + Vision!)
    run_request(prompt, image_path.empty() ? std::string("-") : image_path, max_tokens, false);
    return 0;
}
