// VortexQ v2 Turbo — 100% From-Scratch Standalone C++17 + CUDA Engine for Qwen4-35B-A3B
// Architecture: 40L Hybrid (30 Gated DeltaNet + 10 Full Attn w/ Partial RoPE & Output Gate),
//               Hyper-Connections (HC=4), Layer-1 PLE N-gram (INT4 pinned host table, 0 VRAM),
//               256-Expert MoE (top-8, 1.625 bpw VQ15 int8 dp4a @ 237 GB/s) + Shared Expert.
// Zero external dependencies (no PyTorch, no vLLM, no llama.cpp, no cuBLAS).
// Compile: /usr/local/cuda/bin/nvcc -O3 -use_fast_math -arch=sm_86 -std=c++17 vortexq_qwen4.cu -o vortexq_qwen4

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include "vortexq_vision.cuh"
#include "vortexq_progressive.cuh"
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
#include <type_traits>
#include <sys/select.h>
#include <sys/uio.h>
#include <dirent.h>
#include <cerrno>
#include <sys/statvfs.h>
#include <deque>
#include <array>
#include <memory>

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
constexpr int TYPE_VQ6 = 6;
constexpr int TYPE_Q8 = 7;
constexpr int TYPE_BF16 = 8;
constexpr int TYPE_MOE_MIXED = 20;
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

// VQ6 expert offload: alternate (host, zero-copy) bases + per-layer remap. remap==nullptr -> classic path.
constexpr int VQ6_DCOFF = 1 << 20;            // remap = -VQ6_DCOFF - slot : SSD-tier cache slot
constexpr int VQ6_DISK = -0x7fffffff;         // remap of an SSD-tier expert that is not cached
struct ExpAlt {
    const int* remap = nullptr;
    const half* s0 = nullptr; const half* s1 = nullptr;
    const uint8_t* s0u8 = nullptr; const uint8_t* s1u8 = nullptr;
    const uint8_t* i0 = nullptr; const uint8_t* i1 = nullptr;
    // SSD tier: experts served from a shared host cache (remap <= -VQ6_DCOFF), loaded on demand.
    const half* ds0 = nullptr; const half* ds1 = nullptr;
    const uint8_t* ds0u8 = nullptr; const uint8_t* ds1u8 = nullptr;
    const uint8_t* di0 = nullptr; const uint8_t* di1 = nullptr;
    int n_pin = 0;
    unsigned long long* stats = nullptr;
};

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
#include "qwen_pretok.h"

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
        // All 33 added tokens of the Qwen4 tokenizer (tokenizer.json added_tokens), matched leftmost-longest.
        static const char* kSpecials[] = {
            "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
            "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>",
            "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>",
            "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>",
            "</tool_response>", "<think>", "</think>", "<|audio_start|>", "<|audio_end|>", "<tts_pad>",
            "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>"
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

    // One pre-token -> ids. The Qwen4 tokenizer sets ignore_merges: a piece that is itself a vocab entry is emitted
    // as that single token before any merges are tried.
    std::vector<int> encode_piece(const std::string& piece) const {
        std::string sym;
        sym.reserve(piece.size() * 2);
        for (unsigned char c : piece) sym += byte_to_utf8[c];
        auto it = token_to_id.find(sym);
        if (it != token_to_id.end()) return {it->second};
        return encode_bpe_piece(piece);
    }

    // Exact Qwen4 tokenization: added tokens split out leftmost-longest, the text between them pre-tokenized with the
    // official regex (qwen_pretok.h), then byte-level BPE per piece.
    std::vector<int> encode(const std::string& text) const {
        std::vector<int> out;
        size_t seg = 0, i = 0;
        auto flush = [&](size_t end) {
            if (end <= seg) return;
            for (const std::string& p : qwen_pretokenize(text.substr(seg, end - seg))) {
                auto ids = encode_piece(p);
                out.insert(out.end(), ids.begin(), ids.end());
            }
        };
        while (i < text.size()) {
            if (text[i] == '<') {
                const std::pair<std::string, int>* hit = nullptr;
                for (const auto& sp : special_tokens)  // sorted longest first
                    if (text.compare(i, sp.first.size(), sp.first) == 0) { hit = &sp; break; }
                if (hit) {
                    flush(i);
                    out.push_back(hit->second);
                    i += hit->first.size();
                    seg = i;
                    continue;
                }
            }
            ++i;
        }
        flush(text.size());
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

#include "vq_ld_attn.cuh"   // long-context decode attention (bit-identical, ~11x faster at 116K)
static bool g_fd_old = false;   // VQ_LD_OLD_ATTN=1: use the old split kernel (A/B tests)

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
    ExpAlt alt,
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
    if (alt.remap) { int c_ = __ldg(alt.remap + expert); if (c_ < 0) { if (c_ <= -VQ6_DCOFF) { expert = -VQ6_DCOFF - c_; scales_all = alt.ds0; base_all = (const uint32_t*)alt.di0; sym_all = (const uint16_t*)alt.di1; s0_u8_all = alt.ds0u8; } else { expert = -1 - c_; scales_all = alt.s0; base_all = (const uint32_t*)alt.i0; sym_all = (const uint16_t*)alt.i1; s0_u8_all = alt.s0u8; } } else expert = c_; }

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
    ExpAlt alt,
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
    if (alt.remap) { int c_ = __ldg(alt.remap + expert); if (c_ < 0) { if (c_ <= -VQ6_DCOFF) { expert = -VQ6_DCOFF - c_; scales_all = alt.ds0; idx_all = (const uint32_t*)alt.di0; s0_u8_all = alt.ds0u8; } else { expert = -1 - c_; scales_all = alt.s0; idx_all = (const uint32_t*)alt.i0; s0_u8_all = alt.s0u8; } } else expert = c_; }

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
    ExpAlt alt,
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
    if (alt.remap) { int c_ = __ldg(alt.remap + expert); if (c_ < 0) { if (c_ <= -VQ6_DCOFF) { expert = -VQ6_DCOFF - c_; s0_all = alt.ds0; s1_all = alt.ds1; i0_all = (const uint32_t*)alt.di0; i1_all = (const uint32_t*)alt.di1; s0_u8_all = alt.ds0u8; s1_u8_all = alt.ds1u8; } else { expert = -1 - c_; s0_all = alt.s0; s1_all = alt.s1; i0_all = (const uint32_t*)alt.i0; i1_all = (const uint32_t*)alt.i1; s0_u8_all = alt.s0u8; s1_u8_all = alt.s1u8; } } else expert = c_; }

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

// Multi-slot decode: replicate token b's int8 activations (K=2048) + scales to its 8 (token, expert) pairs.
__global__ void vq6_rep_x_kernel(const int4* __restrict__ x, const float* __restrict__ sc, int4* __restrict__ rx, float* __restrict__ rsc) {
    int s = blockIdx.x, b = s / Q4_TOPK, t = threadIdx.x;   // block = 128 threads = 2048 bytes
    rx[(size_t)s * 128 + t] = x[(size_t)b * 128 + t];
    if (t < Q4_H / 256) rsc[s * (Q4_H / 256) + t] = sc[b * (Q4_H / 256) + t];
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
    half *s0 = nullptr, *s1 = nullptr, *s2 = nullptr;
    uint8_t *s0_u8 = nullptr, *s1_u8 = nullptr, *s2_u8 = nullptr;
    uint8_t *i0 = nullptr, *i1 = nullptr, *i2 = nullptr;
    uint8_t *raw = nullptr;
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

// g_qmat_host: allocate in pinned+mapped host memory (GPU reads it zero-copy) instead of VRAM.
static bool g_qmat_host = false;
static bool g_qmat_host_snaps = false;  // VQ6: keep prefix snapshots in host RAM
static cudaError_t qalloc(void** p, size_t n) {
    if (!g_qmat_host) return cudaMalloc(p, n);
    cudaError_t e = cudaHostAlloc(p, n, cudaHostAllocMapped);
    if (e != cudaSuccess) return e;
    void* d = nullptr; e = cudaHostGetDevicePointer(&d, *p, 0); *p = d; return e;
}
// Progressive Bit-Sliced loader state (active when loading *.p0_q3.vxq)
struct Qwen4ProgCtx {
    vxq_prog::ProgressivePlaneSet pset;
    vxq_prog::ProgressiveConfig cfg{};
    std::unordered_map<std::string, int> tensor_bits;
    std::unordered_map<std::string, std::vector<int>> moe_plans;
    uint8_t* d_stage[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t d_stage_cap[4] = {0, 0, 0, 0};

    uint8_t* ensure_stage(int pid, size_t need) {
        if (need > d_stage_cap[pid]) {
            if (d_stage[pid]) cudaFree(d_stage[pid]);
            CUDA_CHECK(cudaMalloc(&d_stage[pid], need));
            d_stage_cap[pid] = need;
        }
        return d_stage[pid];
    }
    void release_scratch() {
        for (int i = 0; i < 4; ++i) {
            if (d_stage[i]) { cudaFree(d_stage[i]); d_stage[i] = nullptr; d_stage_cap[i] = 0; }
        }
        pset.close_all();
    }
};
static Qwen4ProgCtx g_q4_prog;

static void q4_stage_prog_planes(
    const uint8_t* mapped, const std::string& name, int rows, int cols,
    uint64_t p0_off, size_t p0_sz, int target_bits, uint8_t* stg[4],
    size_t exp_off1 = 0, size_t exp_off2 = 0, size_t exp_off3 = 0) {
    stg[0] = g_q4_prog.ensure_stage(0, p0_sz);
    CUDA_CHECK(cudaMemcpy(stg[0], mapped + p0_off, p0_sz, cudaMemcpyHostToDevice));
    stg[1] = stg[2] = stg[3] = nullptr;
    int np = g_q4_prog.pset.planes_needed(target_bits);
    size_t eoffs[4] = {0, exp_off1, exp_off2, exp_off3};
    std::vector<uint8_t> hbuf;
    for (int pid = 1; pid < np; ++pid) {
        const auto& pe = g_q4_prog.pset.dirs[pid].at(name);
        size_t psz = vxq_prog::plane_payload_nbytes(rows, cols, pid);
        hbuf.resize(psz);
        vxq_prog::pread_exact(g_q4_prog.pset.fds[pid], hbuf.data(), psz, (off_t)(pe.offset + eoffs[pid]));
        stg[pid] = g_q4_prog.ensure_stage(pid, psz);
        CUDA_CHECK(cudaMemcpy(stg[pid], hbuf.data(), psz, cudaMemcpyHostToDevice));
    }
}

static QuantMatrix upload_qmat(const uint8_t* base, const TensorMeta& m) {
    QuantMatrix q;
    q.qtype = m.qtype; q.rows = m.rows; q.cols = m.cols;
    size_t n_groups = (size_t)m.cols / GROUP_SIZE;
    bool is_u8 = (m.qtype & TYPE_U8_BIT) != 0;
    int base_qt = m.qtype & ~(TYPE_U8_BIT | vxq_prog::TYPE_PROG_SYMM_BIT);
    size_t s_bytes = (size_t)m.rows * n_groups * sizeof(half);
    size_t bmax_bytes = ((size_t)m.rows / 16) * sizeof(half);
    size_t su8_bytes = (size_t)m.rows * n_groups;
    const uint8_t* p = base + m.offset;
    if (vxq_prog::is_prog_qtype(m.qtype)) {
        int tb = g_q4_prog.tensor_bits.count(m.name) ? g_q4_prog.tensor_bits[m.name] : g_q4_prog.pset.max_avail_bits;
        bool symm = vxq_prog::is_prog_symm(m.qtype);
        uint8_t* stg[4] = {};
        q4_stage_prog_planes(base, m.name, m.rows, m.cols, m.offset, m.nbytes, tb, stg);
        size_t gsz = vxq_prog::gpu_mat_nbytes(m.rows, m.cols, tb);
        uint8_t* gp = nullptr;
        CUDA_CHECK(qalloc((void**)&gp, gsz));
        vxq_prog::launch_gpu_assemble_matrix(m.rows, m.cols, tb, stg[0], stg[1], stg[2], stg[3], gp, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        q.qtype = vxq_prog::bits_to_prog_qtype(tb, symm);
        q.s0 = (half*)gp;
        q.i0 = gp + s_bytes;
        q.i1 = (tb == 6) ? (gp + s_bytes + (size_t)m.rows * (m.cols / 2)) : nullptr;
        return q;
    } else if (vxq_prog::is_moe_prog_qtype(m.qtype)) {
        const auto& pl = g_q4_prog.moe_plans.at(m.name);
        bool symm = vxq_prog::is_prog_symm(m.qtype);
        int m_e = m.rows / Q4_E;
        size_t exp_p0_sz = vxq_prog::plane_payload_nbytes(m_e, m.cols, 0);
        size_t exp_p1_sz = vxq_prog::plane_payload_nbytes(m_e, m.cols, 1);
        size_t exp_p2_sz = vxq_prog::plane_payload_nbytes(m_e, m.cols, 2);
        size_t exp_p3_sz = vxq_prog::plane_payload_nbytes(m_e, m.cols, 3);
        struct ProgExpMeta { uint64_t byte_off; uint32_t qtype; uint32_t pad; };
        std::vector<ProgExpMeta> h_meta(Q4_E);
        size_t cur_off = ((size_t)Q4_E * sizeof(ProgExpMeta) + 63ULL) & ~63ULL;
        for (int e = 0; e < Q4_E; ++e) {
            h_meta[e].byte_off = cur_off;
            h_meta[e].qtype = (uint32_t)vxq_prog::bits_to_prog_qtype(pl[e], symm);
            h_meta[e].pad = 0;
            cur_off += (vxq_prog::gpu_mat_nbytes(m_e, m.cols, pl[e]) + 63ULL) & ~63ULL;
        }
        uint8_t* gp = nullptr;
        CUDA_CHECK(qalloc((void**)&gp, cur_off));
        CUDA_CHECK(cudaMemcpy(gp, h_meta.data(), h_meta.size() * sizeof(ProgExpMeta), cudaMemcpyHostToDevice));
        for (int e = 0; e < Q4_E; ++e) {
            uint8_t* stg[4] = {};
            q4_stage_prog_planes(
                base, m.name, m_e, m.cols,
                m.offset + (uint64_t)e * exp_p0_sz, exp_p0_sz, pl[e], stg,
                (size_t)e * exp_p1_sz, (size_t)e * exp_p2_sz, (size_t)e * exp_p3_sz);
            vxq_prog::launch_gpu_assemble_matrix(
                m_e, m.cols, pl[e], stg[0], stg[1], stg[2], stg[3], gp + h_meta[e].byte_off, 0);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        q.qtype = TYPE_MOE_MIXED;
        q.raw = gp;
        return q;
    }
    if (base_qt == TYPE_VQ15) {
        size_t b_bytes = (size_t)m.rows * n_groups * 16;
        size_t sym_bytes = (size_t)m.rows * n_groups * 8;
        if (is_u8) {
            CUDA_CHECK(qalloc((void**)&q.s0, bmax_bytes));
            CUDA_CHECK(qalloc((void**)&q.s0_u8, su8_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, bmax_bytes, cudaMemcpyDefault)); p += bmax_bytes;
            CUDA_CHECK(cudaMemcpy(q.s0_u8, p, su8_bytes, cudaMemcpyDefault)); p += su8_bytes;
        } else {
            CUDA_CHECK(qalloc((void**)&q.s0, s_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, s_bytes, cudaMemcpyDefault)); p += s_bytes;
        }
        CUDA_CHECK(qalloc((void**)&q.i0, b_bytes));
        CUDA_CHECK(qalloc((void**)&q.i1, sym_bytes));
        CUDA_CHECK(cudaMemcpy(q.i0, p, b_bytes, cudaMemcpyDefault)); p += b_bytes;
        CUDA_CHECK(cudaMemcpy(q.i1, p, sym_bytes, cudaMemcpyDefault));
    } else if (base_qt == TYPE_VQ2) {
        size_t i_bytes = (size_t)m.rows * n_groups * 32;
        if (is_u8) {
            CUDA_CHECK(qalloc((void**)&q.s0, bmax_bytes));
            CUDA_CHECK(qalloc((void**)&q.s0_u8, su8_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, bmax_bytes, cudaMemcpyDefault)); p += bmax_bytes;
            CUDA_CHECK(cudaMemcpy(q.s0_u8, p, su8_bytes, cudaMemcpyDefault)); p += su8_bytes;
        } else {
            CUDA_CHECK(qalloc((void**)&q.s0, s_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, s_bytes, cudaMemcpyDefault)); p += s_bytes;
        }
        CUDA_CHECK(qalloc((void**)&q.i0, i_bytes));
        CUDA_CHECK(cudaMemcpy(q.i0, p, i_bytes, cudaMemcpyDefault));
    } else if (base_qt == TYPE_VQ4) {
        size_t i_bytes = (size_t)m.rows * n_groups * 32;
        if (is_u8) {
            CUDA_CHECK(qalloc((void**)&q.s0, bmax_bytes)); CUDA_CHECK(qalloc((void**)&q.s0_u8, su8_bytes));
            CUDA_CHECK(qalloc((void**)&q.s1, bmax_bytes)); CUDA_CHECK(qalloc((void**)&q.s1_u8, su8_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, bmax_bytes, cudaMemcpyDefault)); p += bmax_bytes;
            CUDA_CHECK(cudaMemcpy(q.s0_u8, p, su8_bytes, cudaMemcpyDefault)); p += su8_bytes;
            CUDA_CHECK(cudaMemcpy(q.s1, p, bmax_bytes, cudaMemcpyDefault)); p += bmax_bytes;
            CUDA_CHECK(cudaMemcpy(q.s1_u8, p, su8_bytes, cudaMemcpyDefault)); p += su8_bytes;
        } else {
            CUDA_CHECK(qalloc((void**)&q.s0, s_bytes)); CUDA_CHECK(qalloc((void**)&q.s1, s_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, s_bytes, cudaMemcpyDefault)); p += s_bytes;
            CUDA_CHECK(cudaMemcpy(q.s1, p, s_bytes, cudaMemcpyDefault)); p += s_bytes;
        }
        CUDA_CHECK(qalloc((void**)&q.i0, i_bytes)); CUDA_CHECK(qalloc((void**)&q.i1, i_bytes));
        CUDA_CHECK(cudaMemcpy(q.i0, p, i_bytes, cudaMemcpyDefault)); p += i_bytes;
        CUDA_CHECK(cudaMemcpy(q.i1, p, i_bytes, cudaMemcpyDefault));
    } else if (base_qt == TYPE_VQ6) {
        size_t i_bytes = (size_t)m.rows * n_groups * 32;
        if (is_u8) {
            CUDA_CHECK(qalloc((void**)&q.s0, bmax_bytes)); CUDA_CHECK(qalloc((void**)&q.s0_u8, su8_bytes));
            CUDA_CHECK(qalloc((void**)&q.s1, bmax_bytes)); CUDA_CHECK(qalloc((void**)&q.s1_u8, su8_bytes));
            CUDA_CHECK(qalloc((void**)&q.s2, bmax_bytes)); CUDA_CHECK(qalloc((void**)&q.s2_u8, su8_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, bmax_bytes, cudaMemcpyDefault)); p += bmax_bytes;
            CUDA_CHECK(cudaMemcpy(q.s0_u8, p, su8_bytes, cudaMemcpyDefault)); p += su8_bytes;
            CUDA_CHECK(cudaMemcpy(q.s1, p, bmax_bytes, cudaMemcpyDefault)); p += bmax_bytes;
            CUDA_CHECK(cudaMemcpy(q.s1_u8, p, su8_bytes, cudaMemcpyDefault)); p += su8_bytes;
            CUDA_CHECK(cudaMemcpy(q.s2, p, bmax_bytes, cudaMemcpyDefault)); p += bmax_bytes;
            CUDA_CHECK(cudaMemcpy(q.s2_u8, p, su8_bytes, cudaMemcpyDefault)); p += su8_bytes;
        } else {
            CUDA_CHECK(qalloc((void**)&q.s0, s_bytes)); CUDA_CHECK(qalloc((void**)&q.s1, s_bytes)); CUDA_CHECK(qalloc((void**)&q.s2, s_bytes));
            CUDA_CHECK(cudaMemcpy(q.s0, p, s_bytes, cudaMemcpyDefault)); p += s_bytes;
            CUDA_CHECK(cudaMemcpy(q.s1, p, s_bytes, cudaMemcpyDefault)); p += s_bytes;
            CUDA_CHECK(cudaMemcpy(q.s2, p, s_bytes, cudaMemcpyDefault)); p += s_bytes;
        }
        CUDA_CHECK(qalloc((void**)&q.i0, i_bytes)); CUDA_CHECK(qalloc((void**)&q.i1, i_bytes)); CUDA_CHECK(qalloc((void**)&q.i2, i_bytes));
        CUDA_CHECK(cudaMemcpy(q.i0, p, i_bytes, cudaMemcpyDefault)); p += i_bytes;
        CUDA_CHECK(cudaMemcpy(q.i1, p, i_bytes, cudaMemcpyDefault)); p += i_bytes;
        CUDA_CHECK(cudaMemcpy(q.i2, p, i_bytes, cudaMemcpyDefault)); p += i_bytes;
    } else if (base_qt == TYPE_Q8) {
        size_t q_bytes = (size_t)m.rows * m.cols;
        CUDA_CHECK(qalloc((void**)&q.s0, s_bytes));
        CUDA_CHECK(qalloc((void**)&q.i0, q_bytes));
        CUDA_CHECK(cudaMemcpy(q.s0, p, s_bytes, cudaMemcpyDefault)); p += s_bytes;
        CUDA_CHECK(cudaMemcpy(q.i0, p, q_bytes, cudaMemcpyDefault)); p += q_bytes;
    } else if (base_qt == TYPE_BF16) {
        CUDA_CHECK(qalloc((void**)&q.raw, m.nbytes));
        CUDA_CHECK(cudaMemcpy(q.raw, p, m.nbytes, cudaMemcpyDefault));
    } else if (m.qtype == TYPE_MOE_MIXED) {
        CUDA_CHECK(qalloc((void**)&q.raw, m.nbytes));
        CUDA_CHECK(cudaMemcpy(q.raw, p, m.nbytes, cudaMemcpyDefault));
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

#include "sfx_mma.cuh"
#include "kern_new.inc"
#include "fp16v.inc"
static bool g_fast_small = true;   // VQ_FAST_SMALL=0: old grouped-MoE / fp16 small-batch kernels
#include "gemv2.inc"
#include "dec_fast3.inc"
#include "v7_mixed.inc"
#include "gdr2.inc"
#include "router2.inc"
static bool g_sfx_mma = true;   // VQ_SFX_MMA=0: old dp4a small-batch kernels
static void launch_embed_hc4(
    const QuantMatrix& emb, const int* d_tok, const half2* cb4_h2, const float* signs, half* hc_out, cudaStream_t s) {
    int bqt = emb.qtype & ~TYPE_U8_BIT;
    if (bqt == TYPE_BF16) {
        embed_bf16_hc4_kernel<<<(Q4_H + 255) / 256, 256, 0, s>>>(d_tok, (const uint16_t*)emb.raw, hc_out);
    } else if (bqt == TYPE_VQ4) {
        embed_vq4_hc4_kernel<<<Q4_H / 256, 32, 0, s>>>(d_tok, emb.s0, emb.s1, emb.i0, emb.i1, cb4_h2, signs, hc_out);
    } else {
        embed_vq2_hc4_kernel<<<Q4_H / 256, 32, 0, s>>>(d_tok, emb.s0, emb.i0, cb4_h2, signs, hc_out);
    }
}

static void launch_lmhead(
    const QuantMatrix& w, int V, const int* cb4_i1, float cb4_sc,
    const int4* x4, const float* xsc, float* logits, cudaStream_t s) {
    bool symm = vxq_prog::is_prog_symm(w.qtype);
    int bqt = w.qtype & ~(TYPE_U8_BIT | vxq_prog::TYPE_PROG_SYMM_BIT);
    if (bqt == vxq_prog::TYPE_PROG_Q3) {
        vxq_prog::prog_q3_dp4a_gemm_kernel<float, 1><<<(V + 15) / 16, 256, 0, s>>>(V, Q4_H, symm, w.s0, (const uint32_t*)w.i0, x4, xsc, logits);
    } else if (bqt == vxq_prog::TYPE_PROG_Q4) {
        vxq_prog::prog_q4_dp4a_gemm_kernel<float, 1><<<(V + 15) / 16, 256, 0, s>>>(V, Q4_H, symm, w.s0, (const int2*)w.i0, x4, xsc, logits);
    } else if (bqt == vxq_prog::TYPE_PROG_Q6) {
        vxq_prog::prog_q6_dp4a_gemm_kernel<float, 1><<<(V + 15) / 16, 256, 0, s>>>(V, Q4_H, symm, w.s0, (const int2*)w.i0, (const uint32_t*)w.i1, x4, xsc, logits);
    } else if (bqt == vxq_prog::TYPE_PROG_Q8) {
        vxq_prog::prog_q8_dp4a_gemm_kernel<float, 1><<<(V + 15) / 16, 256, 0, s>>>(V, Q4_H, symm, w.s0, (const int4*)w.i0, x4, xsc, logits);
    } else if (bqt == TYPE_BF16) {
        bf16_i8_gemv_kernel<float><<<(V + 15) / 16, 256, 0, s>>>(V, Q4_H, (const uint2*)w.raw, x4, xsc, logits);
    } else if (bqt == TYPE_Q8) {
        q8_dp4a_gemv_kernel<float><<<(V + 15) / 16, 256, 0, s>>>(V, Q4_H, w.s0, (const int4*)w.i0, x4, xsc, logits);
    } else if (bqt == TYPE_VQ6) {
        vq6_dp4a_gemv_kernel<float><<<(V + 15) / 16, 256, 0, s>>>(
            V, Q4_H, w.s0, w.s1, w.s2, (const uint32_t*)w.i0, (const uint32_t*)w.i1, (const uint32_t*)w.i2,
            cb4_i1, cb4_sc, x4, xsc, logits);
    } else {
        vq4_dp4a_gemv_kernel<float><<<(V + 15) / 16, 256, 0, s>>>(
            V, Q4_H, w.s0, w.s1, (const uint32_t*)w.i0, (const uint32_t*)w.i1, cb4_i1, cb4_sc, x4, xsc, logits);
    }
}

static void launch_lmhead_batch(
    int B, const QuantMatrix& w, int V, const int* cb4_i1, float cb4_sc,
    const int4* x4, const float* xsc, float* logits, cudaStream_t s) {
    bool symm = vxq_prog::is_prog_symm(w.qtype);
    int bqt = w.qtype & ~(TYPE_U8_BIT | vxq_prog::TYPE_PROG_SYMM_BIT);
    if (bqt == vxq_prog::TYPE_PROG_Q3) {
        vxq_prog::prog_q3_dp4a_batch_kernel<float, 4><<<(V + 7) / 8, 256, 0, s>>>(B, V, Q4_H, symm, w.s0, (const uint32_t*)w.i0, x4, xsc, logits);
    } else if (bqt == vxq_prog::TYPE_PROG_Q4) {
        vxq_prog::prog_q4_dp4a_batch_kernel<float, 4><<<(V + 7) / 8, 256, 0, s>>>(B, V, Q4_H, symm, w.s0, (const int2*)w.i0, x4, xsc, logits);
    } else if (bqt == vxq_prog::TYPE_PROG_Q6) {
        vxq_prog::prog_q6_dp4a_batch_kernel<float, 4><<<(V + 7) / 8, 256, 0, s>>>(B, V, Q4_H, symm, w.s0, (const int2*)w.i0, (const uint32_t*)w.i1, x4, xsc, logits);
    } else if (bqt == vxq_prog::TYPE_PROG_Q8) {
        vxq_prog::prog_q8_dp4a_batch_kernel<float, 4><<<(V + 7) / 8, 256, 0, s>>>(B, V, Q4_H, symm, w.s0, (const int4*)w.i0, x4, xsc, logits);
    } else if (bqt == TYPE_BF16) {
        bf16_i8_batch_kernel<float, 4><<<(V + 7) / 8, 256, 0, s>>>(B, V, Q4_H, (const uint2*)w.raw, x4, xsc, logits);
    } else if (bqt == TYPE_Q8) {
        q8_dp4a_batch_kernel<float, 4><<<(V + 7) / 8, 256, 0, s>>>(B, V, Q4_H, w.s0, (const int4*)w.i0, x4, xsc, logits);
    } else if (bqt == TYPE_VQ6) {
        vq6_dp4a_batch_kernel<float, 4><<<(V + 7) / 8, 256, 0, s>>>(
            B, V, Q4_H, w.s0, w.s1, w.s2, (const uint32_t*)w.i0, (const uint32_t*)w.i1, (const uint32_t*)w.i2,
            cb4_i1, cb4_sc, x4, xsc, logits);
    } else {
        vq4_dp4a_batch_kernel<float, 4><<<(V + 7) / 8, 256, 0, s>>>(
            B, V, Q4_H, w.s0, w.s1, (const uint32_t*)w.i0, (const uint32_t*)w.i1, cb4_i1, cb4_sc, x4, xsc, logits);
    }
}

static void launch_lmhead_argmax(
    const QuantMatrix& w, int V, const int* cb4_i1, float cb4_sc,
    const int4* x4, const float* xsc, float* logits, float* am_v, int* am_i, int* out_tok, cudaStream_t s) {
    int bqt = w.qtype & ~TYPE_U8_BIT;
    if (bqt == TYPE_Q8) {
        q8_dp4a_lmhead_argmax_stage1_kernel<<<256, 256, 0, s>>>(V, w.s0, (const int4*)w.i0, x4, xsc, am_v, am_i);
        q8_lmhead_argmax_stage2_kernel<<<1, 256, 0, s>>>(am_v, am_i, 256, out_tok);
        return;
    }
    launch_lmhead(w, V, cb4_i1, cb4_sc, x4, xsc, logits, s);
    argmax_stage1_kernel<<<ARGMAX_CTAS, 256, 0, s>>>(logits, V, am_v, am_i);
    argmax_stage2_kernel<<<1, 32, 0, s>>>(am_v, am_i, out_tok);
}

static void launch_vq4(
    const QuantMatrix& w, const int* cb4_i1, float cb4_sc,
    const int4* x4, const float* xsc, half* out, cudaStream_t s) {
    bool symm = vxq_prog::is_prog_symm(w.qtype);
    int bqt = w.qtype & ~(TYPE_U8_BIT | vxq_prog::TYPE_PROG_SYMM_BIT);
    if (bqt == vxq_prog::TYPE_PROG_Q3) {
        vxq_prog::prog_q3_dp4a_gemm_kernel<half, 1><<<(w.rows + 15) / 16, 256, 0, s>>>(w.rows, w.cols, symm, w.s0, (const uint32_t*)w.i0, x4, xsc, out);
        return;
    }
    if (bqt == vxq_prog::TYPE_PROG_Q4) {
        vxq_prog::prog_q4_dp4a_gemm_kernel<half, 1><<<(w.rows + 15) / 16, 256, 0, s>>>(w.rows, w.cols, symm, w.s0, (const int2*)w.i0, x4, xsc, out);
        return;
    }
    if (bqt == vxq_prog::TYPE_PROG_Q6) {
        vxq_prog::prog_q6_dp4a_gemm_kernel<half, 1><<<(w.rows + 15) / 16, 256, 0, s>>>(w.rows, w.cols, symm, w.s0, (const int2*)w.i0, (const uint32_t*)w.i1, x4, xsc, out);
        return;
    }
    if (bqt == vxq_prog::TYPE_PROG_Q8) {
        vxq_prog::prog_q8_dp4a_gemm_kernel<half, 1><<<(w.rows + 15) / 16, 256, 0, s>>>(w.rows, w.cols, symm, w.s0, (const int4*)w.i0, x4, xsc, out);
        return;
    }
    if (bqt == TYPE_BF16) {
        bf16_i8_gemv_kernel<half><<<(w.rows + 15) / 16, 256, 0, s>>>(w.rows, w.cols, (const uint2*)w.raw, x4, xsc, out);
        return;
    }
    if (bqt == TYPE_Q8) {
        if (w.cols == 256) {
            q8_dp4a_gemv_k256_kernel<half><<<(w.rows + 31) / 32, 256, 0, s>>>(w.rows, w.s0, (const int4*)w.i0, x4, xsc, out);
        } else if (w.rows <= 256 && w.cols >= 4096) {
            q8_dp4a_gemv_wide_kernel<half, 4><<<(w.rows + 1) / 2, 256, 0, s>>>(w.rows, w.cols, w.s0, (const int4*)w.i0, x4, xsc, out);
        } else if (w.rows <= 512 && w.cols >= 2048) {
            q8_dp4a_gemv_wide_kernel<half, 2><<<(w.rows + 3) / 4, 256, 0, s>>>(w.rows, w.cols, w.s0, (const int4*)w.i0, x4, xsc, out);
        } else {
            q8_dp4a_gemv_kernel<half><<<(w.rows + 15) / 16, 256, 0, s>>>(w.rows, w.cols, w.s0, (const int4*)w.i0, x4, xsc, out);
        }
        return;
    }
    if (bqt == TYPE_VQ6) {
        vq6_dp4a_gemv_kernel<half><<<(w.rows + 15) / 16, 256, 0, s>>>(
            w.rows, w.cols, w.s0, w.s1, w.s2, (const uint32_t*)w.i0, (const uint32_t*)w.i1, (const uint32_t*)w.i2,
            cb4_i1, cb4_sc, x4, xsc, out);
        return;
    }
    if (g_fast_small) {
        const uint32_t *i0 = (const uint32_t*)w.i0, *i1 = (const uint32_t*)w.i1;
        if (w.rows == 8192 && w.cols == 256) { launch_gemv2<half, 16, 2, 1>(w.rows, w.cols, w.s0, w.s1, i0, i1, cb4_i1, cb4_sc, x4, xsc, out, s); return; }
        if (w.rows == 256 && w.cols == 8192) { launch_gemv2<half, 32, 1, 4>(w.rows, w.cols, w.s0, w.s1, i0, i1, cb4_i1, cb4_sc, x4, xsc, out, s); return; }
        if (w.rows == 512 && (w.cols == 2048 || w.cols == 4096)) { launch_gemv2<half, 32, 1, 2>(w.rows, w.cols, w.s0, w.s1, i0, i1, cb4_i1, cb4_sc, x4, xsc, out, s); return; }
    }
    vq4_dp4a_gemv_kernel<half><<<(w.rows + 15) / 16, 256, 0, s>>>(
        w.rows, w.cols, w.s0, w.s1, (const uint32_t*)w.i0, (const uint32_t*)w.i1,
        cb4_i1, cb4_sc, x4, xsc, out);
}

static void launch_vq4_batch(
    int B, const QuantMatrix& w, const int* cb4_i1, float cb4_sc,
    const int4* x4, const float* xsc, half* out, cudaStream_t s) {
    bool symm = vxq_prog::is_prog_symm(w.qtype);
    int bqt = w.qtype & ~(TYPE_U8_BIT | vxq_prog::TYPE_PROG_SYMM_BIT);
    if (bqt == vxq_prog::TYPE_PROG_Q3) {
        vxq_prog::prog_q3_dp4a_batch_kernel<half, 16><<<(w.rows + 7) / 8, 256, 0, s>>>(B, w.rows, w.cols, symm, w.s0, (const uint32_t*)w.i0, x4, xsc, out);
        return;
    }
    if (bqt == vxq_prog::TYPE_PROG_Q4) {
        vxq_prog::prog_q4_dp4a_batch_kernel<half, 16><<<(w.rows + 7) / 8, 256, 0, s>>>(B, w.rows, w.cols, symm, w.s0, (const int2*)w.i0, x4, xsc, out);
        return;
    }
    if (bqt == vxq_prog::TYPE_PROG_Q6) {
        vxq_prog::prog_q6_dp4a_batch_kernel<half, 16><<<(w.rows + 7) / 8, 256, 0, s>>>(B, w.rows, w.cols, symm, w.s0, (const int2*)w.i0, (const uint32_t*)w.i1, x4, xsc, out);
        return;
    }
    if (bqt == vxq_prog::TYPE_PROG_Q8) {
        vxq_prog::prog_q8_dp4a_batch_kernel<half, 16><<<(w.rows + 7) / 8, 256, 0, s>>>(B, w.rows, w.cols, symm, w.s0, (const int4*)w.i0, x4, xsc, out);
        return;
    }
    if (bqt == TYPE_BF16) {
        bf16_i8_batch_kernel<half, 16><<<(w.rows + 7) / 8, 256, 0, s>>>(B, w.rows, w.cols, (const uint2*)w.raw, x4, xsc, out);
        return;
    }
    if (bqt == TYPE_Q8) {
        int n_cta = (w.cols == 256) ? ((w.rows + 15) / 16) : ((w.rows + 7) / 8);
        q8_dp4a_batch_kernel<half, 16><<<n_cta, 256, 0, s>>>(B, w.rows, w.cols, w.s0, (const int4*)w.i0, x4, xsc, out);
        return;
    }
    if (bqt == TYPE_VQ6) {
        vq6_dp4a_batch_kernel<half, 16><<<(w.rows + 7) / 8, 256, 0, s>>>(
            B, w.rows, w.cols, w.s0, w.s1, w.s2, (const uint32_t*)w.i0, (const uint32_t*)w.i1, (const uint32_t*)w.i2,
            cb4_i1, cb4_sc, x4, xsc, out);
        return;
    }
    if (g_sfx_mma && B >= 2 && B <= 16 && (w.cols % 128) == 0) {
        launch_vq4_mma<half>(B, w.rows, w.cols, w.s0, w.s1, (const uint32_t*)w.i0, (const uint32_t*)w.i1, cb4_i1, cb4_sc, x4, xsc, out, s);
        return;
    }
    if (B <= 4)
        vq4_dp4a_batch_kernel<half, 4><<<(w.rows + 7) / 8, 256, 0, s>>>(
            B, w.rows, w.cols, w.s0, w.s1, (const uint32_t*)w.i0, (const uint32_t*)w.i1,
            cb4_i1, cb4_sc, x4, xsc, out);
    else
        vq4_dp4a_batch_kernel<half><<<(w.rows + 7) / 8, 256, 0, s>>>(
            B, w.rows, w.cols, w.s0, w.s1, (const uint32_t*)w.i0, (const uint32_t*)w.i1,
            cb4_i1, cb4_sc, x4, xsc, out);
}

#include "vortexq_dflash2.cuh"
static void launch_lmhead_batch_argmax(
    int B, const QuantMatrix& w, int V, const int* cb4_i1, float cb4_sc,
    const int4* x4, const float* xsc, float* logits_1tok,
    float* df_am_v, int* df_am_i, float* s1_am_v, int* s1_am_i, int* out_toks, cudaStream_t s) {
    int bqt = w.qtype & ~TYPE_U8_BIT;
    if (bqt == TYPE_Q8) {
        for (int b0 = 0; b0 < B; b0 += 8) {
            int nb = std::min(8, B - b0);
            q8_dp4a_batch_argmax_stage1_kernel<<<DF_LM_CTAS, 256, 0, s>>>(
                nb, V, w.s0, (const int4*)w.i0, x4 + (size_t)b0 * 128, xsc + (size_t)b0 * 8,
                df_am_v + (size_t)b0 * DF_LM_CTAS, df_am_i + (size_t)b0 * DF_LM_CTAS);
        }
        df_batch_argmax_stage2_kernel<<<B, 128, 0, s>>>(df_am_v, df_am_i, DF_LM_CTAS, out_toks);
        return;
    }
    if (bqt == TYPE_VQ4) {
        for (int b0 = 0; b0 < B; b0 += 8) {
            int nb = std::min(8, B - b0);
            vq4_dp4a_batch_argmax_stage1_kernel<<<DF_LM_CTAS, 256, 0, s>>>(
                nb, V, w.s0, w.s1, (const uint32_t*)w.i0, (const uint32_t*)w.i1,
                cb4_i1, cb4_sc, x4 + (size_t)b0 * 128, xsc + (size_t)b0 * 8,
                df_am_v + (size_t)b0 * DF_LM_CTAS, df_am_i + (size_t)b0 * DF_LM_CTAS);
        }
        df_batch_argmax_stage2_kernel<<<B, 128, 0, s>>>(df_am_v, df_am_i, DF_LM_CTAS, out_toks);
        return;
    }
    for (int b = 0; b < B; ++b) {
        launch_lmhead(w, V, cb4_i1, cb4_sc, x4 + (size_t)b * 128, xsc + (size_t)b * 8, logits_1tok, s);
        argmax_stage1_kernel<<<ARGMAX_CTAS, 256, 0, s>>>(logits_1tok, V, s1_am_v, s1_am_i);
        argmax_stage2_kernel<<<1, 32, 0, s>>>(s1_am_v, s1_am_i, out_toks + b);
    }
}
#include "vq6_offload.cuh"
#include "vq6_bigpf.cuh"

// ---------------- Large-chunk prefill launch helpers ----------------
// Dense VQ4: 16 rows x 128 tokens per CTA (4 warps, 2 n-groups each). MoE: 64 rows x all tokens of one expert.
static constexpr int BPF_DENSE_TPB = 128;
#define BPF_XG_VARIANTS(X) \
    X(TYPE_VQ4, false, false, 1, 4, 1) X(TYPE_VQ4, false, false, 1, 4, 4) X(TYPE_VQ4, false, false, 1, 4, 8) X(TYPE_VQ4, false, false, 1, 4, 16) \
    X(TYPE_VQ4, false, true, 4, 1, 1) X(TYPE_VQ4, false, true, 4, 1, 4) X(TYPE_VQ4, true, true, 4, 1, 1) X(TYPE_VQ4, true, true, 4, 1, 4) \
    X(TYPE_VQ2, false, true, 4, 1, 1) X(TYPE_VQ2, false, true, 4, 1, 4) X(TYPE_VQ2, true, true, 4, 1, 1) X(TYPE_VQ2, true, true, 4, 1, 4) \
    X(TYPE_VQ15, false, true, 4, 1, 1) X(TYPE_VQ15, false, true, 4, 1, 2) X(TYPE_VQ15, true, true, 4, 1, 1) X(TYPE_VQ15, true, true, 4, 1, 2)
static void bpf_set_smem_attrs(int optin) {
#define X(QT, U8, MOE, RS, TG, NJ) CUDA_CHECK(cudaFuncSetAttribute(bpf::xg_kernel<QT, U8, MOE, RS, TG, NJ>, cudaFuncAttributeMaxDynamicSharedMemorySize, optin));
    BPF_XG_VARIANTS(X)
#undef X
}
// Launch the variant matching (qt, u8, moe, NJ); returns false if there is none.
static bool bpf_launch(int qt, bool u8, bool moe, int nj, dim3 grid, int threads, size_t sm, const bpf::XG& a, cudaStream_t s) {
#define X(QT, U8, MOE, RS, TG, NJ) \
    if (qt == QT && u8 == U8 && moe == MOE && nj == NJ) { bpf::xg_kernel<QT, U8, MOE, RS, TG, NJ><<<grid, threads, sm, s>>>(a); return true; }
    BPF_XG_VARIANTS(X)
#undef X
    return false;
}
static void bpf_dense(int B, const QuantMatrix& w, const int* cb4_i1, float cb4_sc, const void* x, const float* xsc, half* out, cudaStream_t s) {
    int bqt = w.qtype & ~(TYPE_U8_BIT | vxq_prog::TYPE_PROG_SYMM_BIT);
    if (bqt == TYPE_BF16 || bqt == TYPE_Q8 || bqt == TYPE_VQ6 || vxq_prog::is_prog_qtype(w.qtype)) {
        launch_vq4_batch(B, w, cb4_i1, cb4_sc, (const int4*)x, xsc, out, s);
        return;
    }
    bpf::XG a;
    // Tokens per CTA: as many as possible (the CTA stages its 16 weight rows once), while keeping >= ~4 CTAs per SM.
    int gx = w.rows / 16, ny = std::max(1, std::min((B + BPF_DENSE_TPB - 1) / BPF_DENSE_TPB, (224 + gx - 1) / gx));
    int tpb = (((B + ny - 1) / ny) + 15) & ~15;
    a.M = w.rows; a.K = w.cols; a.B = B; a.tpb = tpb;
    a.s0 = w.s0; a.s1 = w.s1; a.i0 = w.i0; a.i1 = w.i1; a.cb = cb4_i1; a.cbs = cb4_sc;
    a.x = (const int8_t*)x; a.xsc = xsc; a.out = out;
    dim3 grid(gx, (B + tpb - 1) / tpb);
    if (!bpf_launch(TYPE_VQ4, false, false, bpf::xg_nj(TYPE_VQ4, w.cols), grid, 128, bpf::xg_smem(TYPE_VQ4, w.cols, 1, 4, false), a, s)) {
        fprintf(stderr, "[PF] no dense kernel for K=%d\n", w.cols); exit(1);
    }
}
static void bpf_moe(const ExpAlt& alt, const QuantMatrix& wm, int M, int K, bool per_bs_x,
                    const int* n_unique, const int* u_exp, const int* u_off, const int* u_cnt, const int* g_bs,
                    const int* cb4_i1, float cb4_sc, const int2* cb8_i2, float cb8_sc,
                    const void* x, const float* xsc, half* out, cudaStream_t s) {
    bpf::XG a;
    a.M = M; a.K = K;
    a.s0 = wm.s0; a.s1 = wm.s1; a.s0u8 = wm.s0_u8; a.s1u8 = wm.s1_u8; a.i0 = wm.i0; a.i1 = wm.i1;
    a.x = (const int8_t*)x; a.xsc = xsc; a.out = out;
    a.alt = alt; a.n_unique = n_unique; a.u_exp = u_exp; a.u_off = u_off; a.u_cnt = u_cnt; a.g_bs = g_bs; a.per_bs_x = per_bs_x;
    if (wm.qtype == TYPE_MOE_MIXED) {
        dim3 grd((M + 7) / 8, Q4_E);
        moe_mixed_dp4a_grouped_kernel<16><<<grd, 256, 0, s>>>(M, K, per_bs_x, n_unique, u_exp, u_off, u_cnt, g_bs, wm.raw, cb4_i1, cb4_sc, cb8_i2, cb8_sc, (const int4*)x, xsc, out);
        return;
    }
    bool u8 = (wm.qtype & TYPE_U8_BIT) != 0;
    int bqt = wm.qtype & ~TYPE_U8_BIT;
    if (bqt == TYPE_VQ15) { a.cb = (const int*)cb8_i2; a.cbs = cb8_sc; } else { a.cb = cb4_i1; a.cbs = cb4_sc; }
    if (!bpf_launch(bqt, u8, true, bpf::xg_nj(bqt, K), dim3(M / 64, Q4_E), 128, bpf::xg_smem(bqt, K, 4, 1, true), a, s)) {
        fprintf(stderr, "[PF] no MoE kernel for qtype %d K=%d\n", wm.qtype, K); exit(1);
    }
}

#include <nvml.h>

// ============================================================================
// Main Runner
// ============================================================================
// Bytes of GPU memory this process holds (what nvidia-smi shows, incl. CUDA context). 0 if unknown.
static size_t vq6_proc_vram_bytes() {
    static bool inited = false; static nvmlDevice_t dev{};
    if (!inited) {
        if (nvmlInit_v2() != NVML_SUCCESS) return 0;
        char bus[32]; int cd = 0; cudaGetDevice(&cd);
        if (cudaDeviceGetPCIBusId(bus, sizeof(bus), cd) != cudaSuccess) return 0;
        if (nvmlDeviceGetHandleByPciBusId_v2(bus, &dev) != NVML_SUCCESS) return 0;
        inited = true;
    }
    unsigned n = 64; nvmlProcessInfo_t info[64];
    if (nvmlDeviceGetComputeRunningProcesses(dev, &n, info) != NVML_SUCCESS) return 0;
    for (unsigned i = 0; i < n; ++i) if (info[i].pid == (unsigned)getpid()) return (size_t)info[i].usedGpuMemory;
    return 0;
}
static long vq6_rss_kb_file(const char* path, const char* key) {
    FILE* f = fopen(path, "r"); if (!f) return -1;
    char line[256]; long v = -1; size_t kl = strlen(key);
    while (fgets(line, sizeof(line), f)) if (!strncmp(line, key, kl)) { v = atol(line + kl + 1); break; }
    fclose(f); return v;
}
static long vq6_rss_kb(const char* key) { return vq6_rss_kb_file("/proc/self/status", key); }

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.vxq> <ngram.int4> [-p prompt] [-n max_tokens] [-c max_ctx] [--slots N] [--vision model.vxv] [--image img.jpg] [--max-edge 512]\n", argv[0]);
        return 1;
    }
    if (getenv("VQ_FAST_SMALL")) g_fast_small = atoi(getenv("VQ_FAST_SMALL")) != 0;
    std::string model_path = argv[1];
    std::string ngram_path = argv[2];
    std::string prompt = "Explain in 3 concise sentences how a 35-billion-parameter MoE model runs on a 12GB GPU.";
    std::string vision_path, image_path, mtp_path, dflash_path;
    int max_tokens = 128, max_ctx = 4096, num_slots = 1, max_edge = 512, mtp_draft = 2, dflash_tap = 0;
    bool raw_prompt = false, daemon_mode = false;
    // VQ6 6GB mode
    bool serve_mode = false; int batch_max = 64; bool vq6_route_copy = false; bool ms_graphs = false; bool ms_dec_moe = true;
    int vq6_disk_mb = 0, vq6_disk_max = 64, vq6_disk_cache = 0, vq6_ram_cap_mb = -1;
    bool kv_grow = false, plan_only = false;   // --kv-grow: KV VRAM committed as contexts grow, elastic experts meanwhile
    // --pf-batch N: tokens per prefill chunk on the tensor-core path (-1 = auto: largest that fits, up to 1024;
    // 0 = old 32-token path). --pf-check: prefill each prompt with both paths and compare all state bit for bit.
    int pf_batch_req = -1, pf_reserve_mb = 640; bool pf_check = false;
    bool vq6_on = false; int vq6_cap_mb = 0, vq6_ring = 8, vq6_pred = 10, vq6_cb = 2, vq6_reserve_mb = 96;
    std::string vq6_freq_path, vq6_trace_path;
    // Multi-slot server (--serve): shared KV budget, LRU spill of idle conversations to disk, prefix checkpoints.
    long kv_budget_tokens = 0;          // --kv-budget-tokens N: physical KV pages shared by all slots (0 = slots x ctx)
    std::string spill_dir;              // --spill-dir DIR: spill idle slots there (off when empty)
    long spill_cap_mb = 8192;           // --spill-cap-mb: total size of spill files; oldest deleted beyond it
    int spill_min = 256, ckpt_min = 1024, pf_chunk_busy = 256;   // --spill-min, --ckpt-min (0 = no checkpoints), --pf-chunk-busy
    long spill_keep_free_mb = 4096;     // --spill-keep-free-mb: never fill the disk past this much free space
    int rb_keep = 4, rb_min = 1024;     // --rb-keep: rollback snapshots kept per conversation (0 = off), --rb-min: min tokens
    double pf_busy_ms = 120.0;
    std::string bench_decode; int bench_streams = 4, bench_steps = 48;   // --bench-decode N1,N2,..: decode speed at those positions          // --pf-busy-ms: prefill time per loop turn while other slots decode (0 = fixed chunk)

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
        else if (a == "--image" && i + 1 < argc) image_path = argv[++i];
        else if (a == "--max-edge" && i + 1 < argc) max_edge = std::max(64, atoi(argv[++i]));
        else if (a == "--raw") raw_prompt = true;
        else if (a == "--daemon") daemon_mode = true;
        else if (a == "--offload") vq6_on = true;
        else if (a == "--serve") { serve_mode = true; raw_prompt = true; }
        else if (a == "--route-copy") vq6_route_copy = true;
        else if (a == "--no-route-copy") vq6_route_copy = false;
        else if (a == "--ms-graphs") ms_graphs = true;
        else if (a == "--ms-grouped") ms_dec_moe = false;   // multi-slot MoE via grouped kernels   // ~15 MiB VRAM per active-slot set
        else if (a == "--batch-max" && i + 1 < argc) batch_max = std::max(1, atoi(argv[++i]));
        else if (a == "--vram-cap-mb" && i + 1 < argc) { vq6_cap_mb = atoi(argv[++i]); vq6_on = true; }
        else if (a == "--ring" && i + 1 < argc) vq6_ring = std::max(0, std::min(VQ6_MAX_RING, atoi(argv[++i])));
        else if (a == "--pred" && i + 1 < argc) vq6_pred = std::max(0, std::min(VQ6_MAX_PRED, atoi(argv[++i])));
        else if (a == "--copy-blocks" && i + 1 < argc) vq6_cb = std::max(1, atoi(argv[++i]));
        else if (a == "--reserve-mb" && i + 1 < argc) vq6_reserve_mb = atoi(argv[++i]);
        else if (a == "--hot" && i + 1 < argc) vq6_freq_path = argv[++i];
        else if (a == "--ram-cap-mb" && i + 1 < argc) vq6_ram_cap_mb = atoi(argv[++i]);   // pinned host RAM for experts; 0 = no cap
        else if (a == "--disk-mb" && i + 1 < argc) vq6_disk_mb = atoi(argv[++i]);          // experts left on SSD
        else if (a == "--disk-max" && i + 1 < argc) vq6_disk_max = std::max(1, std::min(256, atoi(argv[++i])));
        else if (a == "--disk-cache" && i + 1 < argc) vq6_disk_cache = std::max(0, std::min(VQ6_MAX_FAULT, atoi(argv[++i])));
        else if (a == "--trace" && i + 1 < argc) vq6_trace_path = argv[++i];
        else if (a == "--kv-grow") kv_grow = true;
        else if (a == "--pf-batch" && i + 1 < argc) pf_batch_req = atoi(argv[++i]);
        else if (a == "--pf-reserve-mb" && i + 1 < argc) pf_reserve_mb = atoi(argv[++i]);
        else if (a == "--pf-check") pf_check = true;
        else if (a == "--plan-only") plan_only = true;   // print the VQ6 placement + host pool size, then exit
        else if (a == "--kv-budget-tokens" && i + 1 < argc) kv_budget_tokens = atol(argv[++i]);
        else if (a == "--spill-dir" && i + 1 < argc) spill_dir = argv[++i];
        else if (a == "--spill-cap-mb" && i + 1 < argc) spill_cap_mb = atol(argv[++i]);
        else if (a == "--spill-min" && i + 1 < argc) spill_min = std::max(1, atoi(argv[++i]));
        else if (a == "--ckpt-min" && i + 1 < argc) ckpt_min = std::max(0, atoi(argv[++i]));
        else if (a == "--pf-chunk-busy" && i + 1 < argc) pf_chunk_busy = std::max(16, atoi(argv[++i]));
        else if (a == "--spill-keep-free-mb" && i + 1 < argc) spill_keep_free_mb = atol(argv[++i]);
        else if (a == "--rb-keep" && i + 1 < argc) rb_keep = std::max(0, atoi(argv[++i]));
        else if (a == "--rb-min" && i + 1 < argc) rb_min = std::max(1, atoi(argv[++i]));
        else if (a == "--pf-busy-ms" && i + 1 < argc) pf_busy_ms = std::max(0.0, atof(argv[++i]));
        else if (a == "--bench-decode" && i + 1 < argc) bench_decode = argv[++i];
        else if (a == "--bench-streams" && i + 1 < argc) bench_streams = atoi(argv[++i]);
        else if (a == "--bench-steps" && i + 1 < argc) bench_steps = std::max(4, atoi(argv[++i]));
        else if (a == "--bits" && i + 1 < argc) g_q4_prog.cfg.default_bits = atoi(argv[++i]);
        else if (a == "--dense-bits" && i + 1 < argc) g_q4_prog.cfg.dense_bits = atoi(argv[++i]);
        else if (a == "--lm-head-bits" && i + 1 < argc) g_q4_prog.cfg.lm_head_bits = atoi(argv[++i]);
        else if (a == "--moe-hot-bits" && i + 1 < argc) g_q4_prog.cfg.moe_hot_bits = atoi(argv[++i]);
        else if (a == "--moe-cold-bits" && i + 1 < argc) g_q4_prog.cfg.moe_cold_bits = atoi(argv[++i]);
        else if (a == "--moe-hot-frac" && i + 1 < argc) g_q4_prog.cfg.moe_hot_frac = (float)atof(argv[++i]);
        else if (a == "--vram-budget-gb" && i + 1 < argc) g_q4_prog.cfg.vram_budget_gb = atof(argv[++i]);
    }
    if (kv_grow && (!vq6_on || vq6_ram_cap_mb > 0 || vq6_disk_mb > 0)) {
        fprintf(stderr, "[VQ6] --kv-grow needs --vram-cap-mb and does not combine with the SSD tier (--ram-cap-mb/--disk-mb)\n");
        return 1;
    }

    int fd = open(model_path.c_str(), O_RDONLY);
    if (fd < 0) { perror("open vxq"); return 1; }
    struct stat st{}; fstat(fd, &st);
    size_t file_size = (size_t)st.st_size;
    const uint8_t* mapped = (const uint8_t*)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);

    int ng_fd = open(ngram_path.c_str(), O_RDONLY);
    if (ng_fd < 0) { perror("open ngram"); return 1; }
    struct stat ng_st{}; fstat(ng_fd, &ng_st);
    // N-gram rows: pread by default (0 RSS on 12-24 GB machines), or RAM-pinned mmap with VQ_PIN_NGRAM=1 (DGX Spark 128 GB).
    bool pin_ngram = getenv("VQ_PIN_NGRAM") && atoi(getenv("VQ_PIN_NGRAM")) != 0;
    const uint8_t* ng_mem = nullptr;
    if (pin_ngram) {
        void* p = mmap(nullptr, (size_t)ng_st.st_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, ng_fd, 0);
        if (p != MAP_FAILED) {
            ng_mem = (const uint8_t*)p;
            fprintf(stderr, "[VortexQ] Pinned ngram table in RAM (%.2f GiB, zero SSD faults)\n", (double)ng_st.st_size / (1024.0 * 1024.0 * 1024.0));
        }
    }
    if (!ng_mem) posix_fadvise(ng_fd, 0, 0, POSIX_FADV_RANDOM);
    auto ng_row = [ng_fd, ng_mem, ng_sz = (size_t)ng_st.st_size](size_t row_id, uint8_t* buf) {
        size_t off = 20 + row_id * 68;
        if (ng_mem) {
            if (off + 68 <= ng_sz) memcpy(buf, ng_mem + off, 68);
            else memset(buf, 0, 68);
            return;
        }
        if (pread(ng_fd, buf, 68, (off_t)off) != 68) memset(buf, 0, 68);
    };

    VXQHeader hdr{}; memcpy(&hdr, mapped, sizeof(hdr));
    fprintf(stderr, "[VortexQ Qwen4-35B-A3B] File: %.2f GiB + %.0f MB host N-gram | L=%u H=%u V=%u\n",
            (double)file_size / (1024.0*1024.0*1024.0), (double)ng_st.st_size / (1024.0*1024.0),
            hdr.num_layers, hdr.hidden_size, hdr.vocab_size);

    auto t_load0 = std::chrono::steady_clock::now();
    BPETokenizer tok;
    // The tokenizer table embedded in the .vxq has the right vocab but a different merges list than the official
    // Qwen4 tokenizer.json. VORTEXQ_TOKENIZER_BIN may point to a table in the same layout exported from
    // tokenizer.json (vocab u32, merges u32, {u16 len, bytes} * vocab, {u32 a, b, ab} * merges).
    static std::string tok_override;
    if (const char* tp = getenv("VORTEXQ_TOKENIZER_BIN")) {
        FILE* tf = fopen(tp, "rb");
        if (tf) {
            fseek(tf, 0, SEEK_END); long tn = ftell(tf); fseek(tf, 0, SEEK_SET);
            tok_override.resize((size_t)tn);
            if (fread(&tok_override[0], 1, (size_t)tn, tf) != (size_t)tn) tok_override.clear();
            fclose(tf);
        }
        if (tok_override.size() < 8) { fprintf(stderr, "[VortexQ] cannot read VORTEXQ_TOKENIZER_BIN=%s\n", tp); exit(1); }
        fprintf(stderr, "[VortexQ] tokenizer table from %s\n", tp);
    }
    tok.load(tok_override.empty() ? mapped + hdr.tokenizer_offset : (const uint8_t*)tok_override.data());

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

    bool mixed_offload = false;
    if (vq6_on && tmap.count("L0.moe.gu") &&
        (tmap.at("L0.moe.gu").qtype == TYPE_MOE_MIXED || vxq_prog::is_moe_prog_qtype(tmap.at("L0.moe.gu").qtype))) {
        mixed_offload = true;
        vq6_on = false;
    }

    // Auto-discover companion progressive bit-planes (.p1_q4, .p2_q6, .p3_q8) next to .p0_q3.vxq
    if (vxq_prog::ProgressivePlaneSet::has_p0_suffix(model_path)) {
        uint64_t ck = vxq_prog::fnv1a64_update(vxq_prog::FNV1A64_INIT, mapped + hdr.codebook_offset + 2048, 1024);
        for (const auto& m : metas) {
            if (vxq_prog::is_prog_qtype(m.qtype) || vxq_prog::is_moe_prog_qtype(m.qtype)) {
                ck = vxq_prog::fnv1a64_tensor_meta(ck, m.name, (uint32_t)m.rows, (uint32_t)m.cols);
            }
        }
        g_q4_prog.pset.open_companions(model_path, ck);
        fprintf(stderr, "[VortexQ-Prog] Opened progressive planes (max available = Q%d)\n", g_q4_prog.pset.max_avail_bits);

        // Compute per-layer MoE expert salience from router weights L{l}.moe.gate
        std::unordered_map<int, std::vector<float>> layer_sal;
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            std::string gk = "L" + std::to_string(l) + ".moe.gate";
            auto it = tmap.find(gk);
            if (it == tmap.end()) continue;
            const half* gw = (const half*)(mapped + it->second.offset);
            std::vector<float> sal(Q4_E, 1.0f);
            for (int e = 0; e < Q4_E; ++e) {
                double sq = 0.0;
                for (int k = 0; k < it->second.cols; ++k) {
                    float fv = __half2float(gw[(size_t)e * it->second.cols + k]);
                    sq += (double)fv * fv;
                }
                sal[e] = (float)std::sqrt(sq);
            }
            layer_sal[(int)l] = std::move(sal);
        }

        if (g_q4_prog.cfg.vram_budget_gb > 0.0) {
            size_t budget = (size_t)(g_q4_prog.cfg.vram_budget_gb * 1024.0 * 1024.0 * 1024.0);
            size_t fixed_b = 0;
            std::vector<vxq_prog::BudgetTarget> tgts;
            struct Ref { std::string name; int e; size_t idx; };
            std::vector<Ref> refs;
            for (const auto& m : metas) {
                if (vxq_prog::is_prog_qtype(m.qtype)) {
                    int prio = (m.name == "lm_head" || m.name == "embed_tokens") ? 0 : 1;
                    refs.push_back({m.name, -1, tgts.size()});
                    tgts.push_back({m.rows, m.cols, prio, 1.0f, 3});
                } else if (vxq_prog::is_moe_prog_qtype(m.qtype)) {
                    int li = (m.name[0] == 'L') ? atoi(m.name.c_str() + 1) : -1;
                    const float* sal = layer_sal.count(li) ? layer_sal[li].data() : nullptr;
                    int m_e = m.rows / Q4_E;
                    for (int e = 0; e < Q4_E; ++e) {
                        refs.push_back({m.name, e, tgts.size()});
                        tgts.push_back({m_e, m.cols, 2, sal ? sal[e] : 1.0f, 3});
                    }
                } else {
                    fixed_b += m.nbytes;
                }
            }
            vxq_prog::solve_vram_budget(tgts, fixed_b, budget, g_q4_prog.pset.max_avail_bits);
            for (const auto& r : refs) {
                if (r.e < 0) g_q4_prog.tensor_bits[r.name] = tgts[r.idx].assigned_bits;
                else {
                    auto& vec = g_q4_prog.moe_plans[r.name];
                    if ((int)vec.size() != Q4_E) vec.assign(Q4_E, 3);
                    vec[r.e] = tgts[r.idx].assigned_bits;
                }
            }
        } else {
            int max_b = g_q4_prog.pset.max_avail_bits;
            int def_b = vxq_prog::clamp_prog_bits(g_q4_prog.cfg.default_bits, max_b);
            int den_b = vxq_prog::clamp_prog_bits(g_q4_prog.cfg.dense_bits > 0 ? g_q4_prog.cfg.dense_bits : def_b, max_b);
            int lm_b  = vxq_prog::clamp_prog_bits(g_q4_prog.cfg.lm_head_bits > 0 ? g_q4_prog.cfg.lm_head_bits : den_b, max_b);
            int emb_b = vxq_prog::clamp_prog_bits(g_q4_prog.cfg.embed_bits > 0 ? g_q4_prog.cfg.embed_bits : den_b, max_b);
            for (const auto& m : metas) {
                if (vxq_prog::is_prog_qtype(m.qtype)) {
                    if (m.name == "lm_head") g_q4_prog.tensor_bits[m.name] = lm_b;
                    else if (m.name == "embed_tokens") g_q4_prog.tensor_bits[m.name] = emb_b;
                    else g_q4_prog.tensor_bits[m.name] = den_b;
                } else if (vxq_prog::is_moe_prog_qtype(m.qtype)) {
                    int li = (m.name[0] == 'L') ? atoi(m.name.c_str() + 1) : -1;
                    const float* sal = layer_sal.count(li) ? layer_sal[li].data() : nullptr;
                    g_q4_prog.moe_plans[m.name] = vxq_prog::plan_moe_expert_bits(Q4_E, sal, g_q4_prog.cfg, max_b);
                }
            }
        }
    }
    if (vq6_on && (!mtp_path.empty() || !dflash_path.empty())) {
        fprintf(stderr, "[VQ6] --offload does not combine with --mtp/--dflash\n");
        return 1;
    }
    g_qmat_host = (vq6_on || mixed_offload);  // embedding: 1 row per token -> zero-copy from host
    QuantMatrix d_embed = upload_qmat(mapped, tmap.at("embed_tokens"));
    g_qmat_host = false;
    g_qmat_host_snaps = (vq6_on || mixed_offload);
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

    // Upload 40 layers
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
        if (!vq6_on && !mixed_offload) {
            lw.moe_gu = upload_qmat(mapped, tmap.at(p + "moe.gu"));
            lw.moe_dn = upload_qmat(mapped, tmap.at(p + "moe.dn"));
        }
    }
    if (g_q4_prog.pset.is_progressive) g_q4_prog.release_scratch();
    VQ6Offload vq6;
    vq6.L = (int)hdr.num_layers; vq6.R = vq6_ring; vq6.P = vq6_pred; vq6.CB = vq6_cb;
    vq6.disk_budget = (size_t)vq6_disk_mb << 20; vq6.dmax = vq6_disk_max; vq6.dc_slots = vq6_disk_cache;
    vq6.layers.resize(hdr.num_layers);
    if (kv_grow) {
        int hp = 0; CUDA_CHECK(cudaDeviceGetAttribute(&hp, cudaDevAttrCanUseHostPointerForRegisteredMem, 0));
        if (!hp) { fprintf(stderr, "[VQ6] --kv-grow needs registered host memory at its host address (unsupported here)\n"); return 1; }
        vq6.kvg = true; vq6.vmm_init();
    }
    VQ6KV kvm; kvm.o = &vq6;
    std::vector<ExpAlt> alt_gu(hdr.num_layers), alt_dn(hdr.num_layers);
    if (vq6_on) {
        vq6.enabled = true;
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            vq6_describe(vq6.layers[l].gu, tmap.at(p + "moe.gu"));
            vq6_describe(vq6.layers[l].dn, tmap.at(p + "moe.dn"));
        }
    }
    bool vq6_predict = (vq6_on && vq6_pred > 0) || !vq6_trace_path.empty();
    if (!vq6_on && vq6_predict) vq6.R = 0;
    if (vq6_predict) {
        for (auto& ly : vq6.layers) CUDA_CHECK(cudaMalloc(&ly.d_pred, VQ6_MAX_PRED * sizeof(int)));
        if (vq6.P <= 0) vq6.P = 10;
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
    // Per-slot stride of the INT4 K/V byte buffers; --kv-grow rounds it to whole VMM pages.
    const size_t SL_KQ_RAW = (size_t)max_ctx * Q4_SA_NKV * (Q4_SA_D / 2);
    const size_t SL_KQ = kv_grow ? (SL_KQ_RAW + vq6.gran - 1) / vq6.gran * vq6.gran : SL_KQ_RAW;
    if (kv_grow) {
        kvm.stride = SL_KQ; kvm.bpt = (size_t)Q4_SA_NKV * (Q4_SA_D / 2);
        kvm.pages_per_slot = (int)(SL_KQ / vq6.gran);
        kvm.mapped.assign(num_slots, 0); kvm.h.resize(num_slots);
    }
    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
        if (!layers[l].is_full_attn) {
            size_t st_sz = (size_t)num_slots * Q4_LA_VH * 128 * 128 * sizeof(float);
            size_t cv_sz = (size_t)num_slots * 3 * Q4_LA_QKV * sizeof(float);
            CUDA_CHECK(cudaMalloc(&la_state[l], st_sz));
            CUDA_CHECK(cudaMemset(la_state[l], 0, st_sz));
            CUDA_CHECK(cudaMalloc(&la_conv_st[l], cv_sz));
            CUDA_CHECK(cudaMemset(la_conv_st[l], 0, cv_sz));
        } else {
            size_t kv_q_sz = (size_t)num_slots * SL_KQ;
            size_t kv_s_sz = (size_t)num_slots * max_ctx * Q4_SA_NKV * sizeof(half);
            if (kv_grow) {   // virtual range only; pages are mapped as slots grow (VQ6KV::ensure)
                sa_k_q[l] = kvm.reserve(kv_q_sz);
                sa_v_q[l] = kvm.reserve(kv_q_sz);
            } else {
                CUDA_CHECK(cudaMalloc(&sa_k_q[l], kv_q_sz));
                CUDA_CHECK(cudaMalloc(&sa_v_q[l], kv_q_sz));
            }
            CUDA_CHECK(cudaMalloc(&sa_k_s[l], kv_s_sz));
            CUDA_CHECK(cudaMalloc(&sa_v_s[l], kv_s_sz));
        }
    }
    // --kv-grow: the physical KV budget in page rows (one 2 MiB page in every K/V buffer = 8192 tokens). The elastic
    // expert tier backs exactly this budget; --serve never maps more (requests wait or slots spill instead).
    int kv_budget_rows = 0;
    if (kv_grow) {
        long all = (long)num_slots * kvm.pages_per_slot;
        long want = (serve_mode && kv_budget_tokens > 0) ? (long)(((size_t)kv_budget_tokens * kvm.bpt + vq6.gran - 1) / vq6.gran) : all;
        kv_budget_rows = (int)std::max<long>(kvm.pages_per_slot, std::min(all, want));
    }
    float* ple_conv_st = nullptr;
    CUDA_CHECK(cudaMalloc(&ple_conv_st, (size_t)num_slots * 9 * Q4_HCH * sizeof(float)));
    CUDA_CHECK(cudaMemset(ple_conv_st, 0, (size_t)num_slots * 9 * Q4_HCH * sizeof(float)));
    // Per-slot state: slot s owns [s] slices of every DeltaNet state, conv state, KV cache and PLE conv.
    const std::vector<float*> la_state_base = la_state, la_conv_base = la_conv_st;
    const std::vector<uint8_t*> sa_k_q_base = sa_k_q, sa_v_q_base = sa_v_q;
    const std::vector<half*> sa_k_s_base = sa_k_s, sa_v_s_base = sa_v_s;
    float* const ple_conv_base = ple_conv_st;
    const size_t SL_ST = (size_t)Q4_LA_VH * 128 * 128, SL_CV = (size_t)3 * Q4_LA_QKV, SL_PLE = (size_t)9 * Q4_HCH;
    const size_t SL_KS = (size_t)max_ctx * Q4_SA_NKV;
    int* d_ms_tok = nullptr; float* d_ms_logits = nullptr; int* d_ms_tok_in = nullptr; int* h_ms_tok = nullptr;
    int8_t* d_ms_rep_x = nullptr; float* d_ms_rep_sc = nullptr;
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
    CUDA_CHECK(cudaMalloc(&d_am_val, std::max(ARGMAX_CTAS, 256) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_am_idx, std::max(ARGMAX_CTAS, 256) * sizeof(int)));

    // FlashDecoding 32-split scratch buffers (516 KB total!)
    float *d_fd_acc = nullptr, *d_fd_m = nullptr, *d_fd_l = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fd_acc, (size_t)Q4_SA_NH * FLASH_SPLITS * 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fd_m, (size_t)Q4_SA_NH * FLASH_SPLITS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fd_l, (size_t)Q4_SA_NH * FLASH_SPLITS * sizeof(float)));
    // Decode attention scores [16 heads][max_ctx] for vq_ld_attn.cuh (8 MiB at 128K)
    float* d_fd_sc = nullptr;
    const int fd_sc_stride = std::max(max_ctx, 1);
    CUDA_CHECK(cudaMalloc(&d_fd_sc, (size_t)Q4_SA_NH * fd_sc_stride * sizeof(float)));
    g_fd_old = getenv("VQ_LD_OLD_ATTN") && atoi(getenv("VQ_LD_OLD_ATTN")) != 0;
    if (g_fd_old) fprintf(stderr, "[LD] VQ_LD_OLD_ATTN=1: old flash-decode split kernel\n");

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

    // ---------------- Large-chunk prefill (--pf-batch): tensor-core path, bit-identical results ----------------
    // Per-token scratch ~190 KiB (LA/SA/PLE temporaries share buffers) + 33 MiB of attention split partials.
    constexpr int BP_ATT_QS = 64;                       // queries per attention pass
    constexpr size_t BP_ROWB = 16 * 68;                 // raw n-gram rows per token
    const size_t bp_tok_bytes =
        (size_t)3 * Q4_HCH * 2 + Q4_HC_LR * 2 + 2 * Q4_H * 2 + 2 * Q4_LA_QKV * 2 + 2 * Q4_LA_V * 2 +
        (size_t)Q4_TOPK * 2 * Q4_MOE_I * 2 + (size_t)Q4_TOPK * Q4_H * 2 + 2 * Q4_MOE_I * 2 + 2 * Q4_H * 2 +
        Q4_HCH + (Q4_HCH / 256) * 4 + Q4_TOPK * Q4_MOE_I + Q4_TOPK * 2 * 4 + Q4_HC * 4 + 2 * 32 * 4 + Q4_E * 4 +
        3 * Q4_TOPK * 4 + 4 + BP_ROWB + 8 + 40 * 256;      // + alignment slack
    const size_t bp_fixed = (size_t)BP_ATT_QS * Q4_SA_NH * FLASH_SPLITS * (256 + 2) * 4 + 3 * 256 * 4 + (2 << 20);
    int pf_nb = 0;
    {
        int dev_major = 0; CUDA_CHECK(cudaDeviceGetAttribute(&dev_major, cudaDevAttrComputeCapabilityMajor, 0));
        if (dev_major < 8) {
            if (pf_batch_req > 0) fprintf(stderr, "[PF] --pf-batch needs sm_80+ tensor cores; using the 32-token path\n");
        } else if (pf_batch_req >= 0) {
            pf_nb = pf_batch_req;
        } else if (vq6_on) {
            pf_nb = 128;   // capped VRAM: keep the expert pools large
        } else {
            size_t fr = 0, tot = 0; CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
            size_t keep = (size_t)pf_reserve_mb << 20;
            long avail = (long)fr - (long)keep - (long)bp_fixed;
            pf_nb = avail > 0 ? (int)std::min<long>(1024, avail / (long)bp_tok_bytes) / 64 * 64 : 0;
        }
        if (pf_nb > 0 && pf_nb <= PF_MAX_B) pf_nb = 0;   // not worth a second path
    }
    half *bp_hc = nullptr, *bp_hn = nullptr, *bp_hc_down = nullptr, *bp_hc_up = nullptr, *bp_x = nullptr, *bp_y = nullptr;
    half *bp_qkv_raw = nullptr, *bp_qkv = nullptr, *bp_z = nullptr, *bp_la_o = nullptr;
    half *bp_exp_gu = nullptr, *bp_exp_out = nullptr, *bp_sh_g = nullptr, *bp_sh_u = nullptr, *bp_sh_o = nullptr, *bp_ple_emb = nullptr;
    int8_t *bp_x_i8 = nullptr, *bp_exp_mid_i8 = nullptr;
    float *bp_x_sc = nullptr, *bp_exp_mid_sc = nullptr, *bp_inj = nullptr, *bp_ab_a = nullptr, *bp_ab_b = nullptr, *bp_router = nullptr;
    float *bp_topk_w = nullptr, *bp_sh_gl = nullptr, *bp_pacc = nullptr, *bp_pm = nullptr, *bp_pl = nullptr;
    int *bp_topk_ids = nullptr, *bp_g_bs = nullptr, *bp_u_exp = nullptr, *bp_u_off = nullptr, *bp_u_cnt = nullptr, *bp_n_unique = nullptr;
    uint8_t* bp_up = nullptr;        // device upload block: [rows B*1088][ids B*4][pos B*4]
    uint8_t* h_bp_up[2] = {nullptr, nullptr};
    cudaEvent_t bp_ev[2] = {nullptr, nullptr};
    size_t bp_bytes = 0;
    if (pf_nb > 0) {
        const size_t NB = (size_t)pf_nb;
        size_t off = 0;
        std::vector<std::pair<void**, size_t>> plan;
        auto add = [&](void** p, size_t n) { plan.push_back({p, n}); off += (n + 255) & ~(size_t)255; };
        add((void**)&bp_hc, NB * Q4_HCH * 2); add((void**)&bp_hn, NB * Q4_HCH * 2); add((void**)&bp_hc_up, NB * Q4_HCH * 2);
        add((void**)&bp_hc_down, NB * Q4_HC_LR * 2); add((void**)&bp_x, NB * Q4_H * 2); add((void**)&bp_y, NB * Q4_H * 2);
        add((void**)&bp_qkv_raw, NB * Q4_LA_QKV * 2); add((void**)&bp_qkv, NB * Q4_LA_QKV * 2);
        add((void**)&bp_z, NB * Q4_LA_V * 2); add((void**)&bp_la_o, NB * Q4_LA_V * 2);
        add((void**)&bp_exp_gu, NB * Q4_TOPK * 2 * Q4_MOE_I * 2); add((void**)&bp_exp_out, NB * Q4_TOPK * Q4_H * 2);
        add((void**)&bp_sh_g, NB * Q4_MOE_I * 2); add((void**)&bp_sh_u, NB * Q4_MOE_I * 2);
        add((void**)&bp_sh_o, NB * Q4_H * 2); add((void**)&bp_ple_emb, NB * Q4_H * 2);
        add((void**)&bp_x_i8, NB * Q4_HCH); add((void**)&bp_x_sc, NB * (Q4_HCH / 256) * 4);
        add((void**)&bp_exp_mid_i8, NB * Q4_TOPK * Q4_MOE_I); add((void**)&bp_exp_mid_sc, NB * Q4_TOPK * 2 * 4);
        add((void**)&bp_inj, NB * Q4_HC * 4); add((void**)&bp_ab_a, NB * 32 * 4); add((void**)&bp_ab_b, NB * 32 * 4);
        add((void**)&bp_router, NB * Q4_E * 4); add((void**)&bp_topk_w, NB * Q4_TOPK * 4); add((void**)&bp_sh_gl, NB * 4);
        add((void**)&bp_topk_ids, NB * Q4_TOPK * 4); add((void**)&bp_g_bs, NB * Q4_TOPK * 4);
        add((void**)&bp_u_exp, 256 * 4); add((void**)&bp_u_off, 256 * 4); add((void**)&bp_u_cnt, 256 * 4); add((void**)&bp_n_unique, 4);
        add((void**)&bp_up, NB * (BP_ROWB + 8));
        add((void**)&bp_pacc, (size_t)BP_ATT_QS * Q4_SA_NH * FLASH_SPLITS * 256 * 4);
        add((void**)&bp_pm, (size_t)BP_ATT_QS * Q4_SA_NH * FLASH_SPLITS * 4);
        add((void**)&bp_pl, (size_t)BP_ATT_QS * Q4_SA_NH * FLASH_SPLITS * 4);
        uint8_t* arena = nullptr;
        if (cudaMalloc(&arena, off) != cudaSuccess) {
            cudaGetLastError();
            fprintf(stderr, "[PF] cannot allocate %.0f MiB for --pf-batch %d; using the 32-token path\n", off / 1048576.0, pf_nb);
            pf_nb = 0;
        } else {
            size_t o = 0;
            for (auto& e : plan) { *e.first = arena + o; o += (e.second + 255) & ~(size_t)255; }
            bp_bytes = off;
            for (int i = 0; i < 2; ++i) {
                CUDA_CHECK(cudaMallocHost(&h_bp_up[i], NB * (BP_ROWB + 8)));
                CUDA_CHECK(cudaEventCreateWithFlags(&bp_ev[i], cudaEventDisableTiming));
            }
            int optin = 0; CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
            bpf_set_smem_attrs(optin);
            fprintf(stderr, "[PF] large-chunk prefill: %d tokens/chunk, %.0f MiB VRAM scratch\n", pf_nb, off / 1048576.0);
        }
    }
    bpf::RowReader bp_reader;
    if (pf_nb > 0) bp_reader.start(ng_fd, 32);

    cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));
    // ---------------- VQ6: build expert pools under the VRAM cap ----------------
    cudaStream_t vq6_side = nullptr;
    std::vector<cudaEvent_t> vq6_ev_fork(hdr.num_layers), vq6_ev_join(hdr.num_layers);
    half* d_vq6_x = nullptr; float* d_vq6_logits = nullptr; int* d_vq6_trace = nullptr;
    FILE* vq6_trace_fp = nullptr;
    if (vq6_predict) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&vq6_side, cudaStreamNonBlocking));
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            CUDA_CHECK(cudaEventCreateWithFlags(&vq6_ev_fork[l], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&vq6_ev_join[l], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaMalloc(&d_vq6_x, 2 * Q4_H * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vq6_logits, Q4_E * sizeof(float)));
    }
    if (!vq6_trace_path.empty()) {
        CUDA_CHECK(cudaMalloc(&d_vq6_trace, hdr.num_layers * Q4_TOPK * sizeof(int)));
        vq6_trace_fp = fopen(vq6_trace_path.c_str(), "wb");
        int hdr_tr[2] = {(int)hdr.num_layers, vq6.P};
        fwrite(hdr_tr, sizeof(int), 2, vq6_trace_fp);
    }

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

    CUDA_CHECK(cudaDeviceSynchronize());
    size_t free_b = 0, total_b = 0; cudaMemGetInfo(&free_b, &total_b);
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    fprintf(stderr, "[VortexQ Qwen4-35B-A3B] Loaded in %.2fs | VRAM: %.2f / %.2f GiB (slots=%d x ctx=%d INT4 KV%s%s%s)\n",
            load_s, (double)(total_b - free_b) / (1024.0*1024.0*1024.0),
            (double)total_b / (1024.0*1024.0*1024.0), num_slots, max_ctx,
            vision.loaded ? " + Vision" : "", mtp.loaded ? " + MTP" : "",
            dflash.loaded ? " + DFlash2" : "");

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
    std::vector<std::array<int64_t, 3>> slot_hist(num_slots, std::array<int64_t, 3>{eos, eos, eos});
    int cur_slot = 0;
    // Point the "current sequence" state at slot s (used by graph capture, prefill chunks and PLE upload).
    auto bind_slot = [&](int sidx) {
        slot_hist[cur_slot] = {hist[0], hist[1], hist[2]};
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            if (la_state_base[l]) { la_state[l] = la_state_base[l] + sidx * SL_ST; la_conv_st[l] = la_conv_base[l] + sidx * SL_CV; }
            if (sa_k_q_base[l]) {
                sa_k_q[l] = sa_k_q_base[l] + sidx * SL_KQ; sa_v_q[l] = sa_v_q_base[l] + sidx * SL_KQ;
                sa_k_s[l] = sa_k_s_base[l] + sidx * SL_KS; sa_v_s[l] = sa_v_s_base[l] + sidx * SL_KS;
            }
        }
        ple_conv_st = ple_conv_base + sidx * SL_PLE;
        hist[0] = slot_hist[sidx][0]; hist[1] = slot_hist[sidx][1]; hist[2] = slot_hist[sidx][2];
        cur_slot = sidx;
    };

    // N-gram rows (16 x 68 B per token, random offsets in an 11 GB file). Rows in the page cache are read inline with
    // preadv2(RWF_NOWAIT); the misses go to a thread pool in parallel. A cold row costs ~0.13 ms of disk latency, so
    // 16 sequential preads added ~2 ms to every decode step whenever the rows were not cached.
    bpf::RowReader ng_reader; ng_reader.start(ng_fd, 16);
    std::vector<int64_t> ngf_rows, ngf_miss; std::vector<uint8_t*> ngf_dst; std::vector<uint8_t> ngf_tmp, ngf_buf;
    unsigned long long ng_rows_total = 0, ng_rows_miss = 0;
    auto ng_fetch = [&](const int64_t* rows, size_t n, uint8_t* dst) {
        ngf_miss.clear(); ngf_dst.clear();
        for (size_t i = 0; i < n; ++i) {
            struct iovec iv{dst + i * 68, 68};
            if (preadv2(ng_fd, &iv, 1, (off_t)(20 + (size_t)rows[i] * 68), RWF_NOWAIT) == 68) continue;
            ngf_miss.push_back(rows[i]); ngf_dst.push_back(dst + i * 68);
        }
        ng_rows_total += n; ng_rows_miss += ngf_miss.size();
        if (ngf_miss.empty()) return;
        if (ngf_miss.size() == 1) { ng_row((size_t)ngf_miss[0], ngf_dst[0]); return; }
        ngf_tmp.resize(ngf_miss.size() * 68);
        ng_reader.submit(ngf_miss.data(), ngf_tmp.data(), ngf_miss.size());
        ng_reader.wait();
        for (size_t j = 0; j < ngf_miss.size(); ++j) memcpy(ngf_dst[j], ngf_tmp.data() + j * 68, 68);
    };
    // Row ids of one token given its (already shifted) history h[0..2]; appends 16 ids.
    auto ng_row_ids = [&](const int64_t* h, std::vector<int64_t>& out) {
        for (int ng = 2; ng <= 3; ++ng) {
            int64_t mixed = h[0] * ple_mult[0];
            for (int p = 1; p < ng; ++p) mixed ^= (h[p] * ple_mult[p]);
            int base_h = (ng - 2) * 8;
            for (int hh = 0; hh < 8; ++hh) {
                int64_t vs = ple_vs[base_h + hh];
                int64_t rem = mixed % vs;
                if (rem < 0) rem += vs;
                out.push_back(rem + ple_vo[base_h + hh]);
            }
        }
    };
    // Decode 16 raw rows (row r -> 128 halves at dst + r*128).
    auto ng_decode_rows = [&](const uint8_t* raw, half* dst_all) {
        for (int r = 0; r < 16; ++r) {
            const uint8_t* rp = raw + r * 68;
            half sc_h; memcpy(&sc_h, rp + 64, 2);
            float sc = __half2float(sc_h);
            half* dst = dst_all + r * 128;
            for (int j = 0; j < 64; ++j) {
                uint8_t byte = rp[j];
                dst[2 * j] = __float2half(((float)(byte & 0xF) - 7.5f) * sc);
                dst[2 * j + 1] = __float2half(((float)(byte >> 4) - 7.5f) * sc);
            }
        }
    };

    auto upload_ple_for_token = [&](int tid) {
        hist[2] = (hist[1] == eos) ? eos : hist[1];
        hist[1] = (hist[0] == eos) ? eos : hist[0];
        hist[0] = (int64_t)tid;
        ngf_rows.clear(); ng_row_ids(hist, ngf_rows);
        ngf_buf.resize(16 * 68);
        ng_fetch(ngf_rows.data(), 16, ngf_buf.data());
        ng_decode_rows(ngf_buf.data(), h_ple_emb);
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, Q4_H * sizeof(half), cudaMemcpyHostToDevice, stream));
    };

    auto run_hc_mix_post_norm = [&](const HCWeights& hc, bool compute_inj) {
        launch_vq4(hc.down, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_hc_down, stream);
        hc_silu_div4_rht256_i8_kernel<<<1, 32, 0, stream>>>(d_hc_down, d_signs, d_x_i8, d_x_sc);
        launch_vq4(hc.up, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_hc_up, stream);
        hc_mix_rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_hn, d_hc_up, d_signs, d_x, d_x_i8, d_x_sc);
        if (compute_inj) hc_inject_weights2_kernel<<<Q4_HC, 256, 0, stream>>>(d_hn, hc.inj, d_inj);
    };
    auto run_hc_mix = [&](const HCWeights& hc, bool compute_inj) {
        qwen4_group_rmsnorm_rht256_i8_kernel<<<Q4_HC, 256, 0, stream>>>(d_hc, hc.norm, hdr.rms_norm_eps, d_signs, d_hn, d_x_i8, d_x_sc);
        run_hc_mix_post_norm(hc, compute_inj);
    };

    auto emit_forward = [&](bool need_logits, bool use_vis_emb) {
        if (use_vis_emb) {
            vision_embed_hc4_kernel<<<Q4_H / 256, 256, 0, stream>>>(d_cur_vis_emb, d_hc);
        } else {
            launch_embed_hc4(d_embed, d_token_id, d_cb4_h2, d_signs, d_hc, stream);
        }

        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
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
            if (!lw.is_full_attn) {
                launch_vq4(lw.la_qkv, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_qkv_raw, stream);
                launch_vq4(lw.la_z, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_z, stream);
                fp16_gemv_ab_kernel<<<8, 256, 0, stream>>>(lw.la_in_a, lw.la_in_b, d_x, d_ab);
                la_conv1d_silu_kernel<<<Q4_LA_QKV / 256, 256, 0, stream>>>(d_qkv_raw, lw.la_conv1d, la_conv_st[l], d_qkv);
                (g_fast_small ? gated_delta_rule2_kernel : gated_delta_rule_kernel)<<<Q4_LA_VH, g_fast_small ? 512 : 128, 0, stream>>>(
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
                if (g_fd_old) {
                    qwen4_flash_decode_split_kernel<<<dim3(Q4_SA_NH, FLASH_SPLITS), 256, 0, stream>>>(
                        d_sa_q, sa_k_q[l], sa_k_s[l], sa_v_q[l], sa_v_s[l], d_pos, d_fd_acc, d_fd_m, d_fd_l);
                    qwen4_flash_decode_reduce_kernel<<<Q4_SA_NH, 256, 0, stream>>>(d_sa_g, d_fd_acc, d_fd_m, d_fd_l, d_sa_o);
                } else {
                    launch_fd_attention(d_sa_q, d_sa_g, sa_k_q[l], sa_k_s[l], sa_v_q[l], sa_v_s[l], d_pos, d_fd_sc, fd_sc_stride, d_fd_acc, d_fd_m, d_fd_l, d_sa_o, stream);
                }
                rht256_i8_kernel<<<(Q4_SA_NH * 256) / 256, 32, 0, stream>>>(d_sa_o, d_signs, d_x_i8, d_x_sc);
                launch_vq4(lw.sa_wo, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_y, stream);
            }
            // Fused Attn hc_inject_add + MLP group_rmsnorm + rht256_i8!
            hc_inject_add_rmsnorm_rht256_i8_kernel<<<Q4_HC, 256, 0, stream>>>(d_hc, d_y, d_inj, lw.mhc.norm, hdr.rms_norm_eps, d_signs, d_hn, d_x_i8, d_x_sc);
            run_hc_mix_post_norm(lw.mhc, true);
            fp16_gemv_kernel<<<Q4_E / 8, 256, 0, stream>>>(Q4_E, Q4_H, lw.moe_gate, d_x, d_router);
            { if (g_fast_small) moe_topk8_router2_kernel<<<1, 32, 0, stream>>>(d_router, d_topk_ids, d_topk_w); else moe_topk8_router_kernel<<<1, 256, 0, stream>>>(d_router, d_topk_ids, d_topk_w); }
            { if (g_fast_small) launch_fp16_gemm_small(1, 1, Q4_H, lw.moe_sh_gate, d_x, d_sh_gl, stream); else fp16_gemv_kernel<<<1, 256, 0, stream>>>(1, Q4_H, lw.moe_sh_gate, d_x, d_sh_gl); }
            if (vq6_predict) {
                // Join this layer's prefetch branch (forked one layer earlier) before its experts run.
                if (l > 0) CUDA_CHECK(cudaStreamWaitEvent(stream, vq6_ev_join[l], 0));
                if (vq6_on) vq6_touch_kernel<<<1, 32, 0, stream>>>(vq6.layers[l].d_remap, d_topk_ids, Q4_TOPK,
                                                                   vq6.layers[l].n_pin, vq6.layers[l].d_ring_tick, vq6.d_tick, vq6.d_stats,
                                                                   vq6.kvg ? 1 : 0);
                if (d_vq6_trace) vq6_trace_kernel<<<1, 32, 0, stream>>>(d_topk_ids, Q4_TOPK, d_vq6_trace + l * Q4_TOPK);
                // Fork: predict layer l+1's experts from this router input and stage the cold ones.
                if (l + 1 < hdr.num_layers) {
                    CUDA_CHECK(cudaMemcpyAsync(d_vq6_x + (size_t)(l & 1) * Q4_H, d_x, Q4_H * sizeof(half), cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaEventRecord(vq6_ev_fork[l], stream));
                    CUDA_CHECK(cudaStreamWaitEvent(vq6_side, vq6_ev_fork[l], 0));
                    vq6.emit_prefetch(l + 1, layers[l + 1].moe_gate, d_vq6_x + (size_t)(l & 1) * Q4_H, d_vq6_logits, vq6_side);
                    CUDA_CHECK(cudaEventRecord(vq6_ev_join[l + 1], vq6_side));
                }
            }
            if (vq6_on) vq6.emit_fault((int)l, d_topk_ids, Q4_TOPK, nullptr, stream);
            // Shared expert
            launch_vq4(lw.moe_sh_g, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sh_g, stream);
            launch_vq4(lw.moe_sh_u, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sh_u, stream);
            // 8 active routed experts
            dim3 g_gu((2 * Q4_MOE_I + 15) / 16, Q4_TOPK);
            dim3 g_dn((Q4_H + 15) / 16, Q4_TOPK);
            auto launch_moe_dec = [&](const ExpAlt& moe_alt, const QuantMatrix& wm, dim3 grd, int M, int K, bool psx, const int4* x4, const float* xsc, half* out) {
                if (wm.qtype == TYPE_MOE_MIXED) {
                    moe_mixed_dp4a_kernel<<<grd, 256, 0, stream>>>(M, K, psx, d_topk_ids, wm.raw, d_cb4_i1, cb4_scale, d_cb8_i2, cb8_scale, x4, xsc, out);
                    return;
                }
                bool u8 = (wm.qtype & TYPE_U8_BIT) != 0;
                int bqt = wm.qtype & ~TYPE_U8_BIT;
                if (bqt == TYPE_VQ15) {
                    if (u8) moe_vq15_dp4a_kernel<true><<<grd, 256, 0, stream>>>(moe_alt, M, K, psx, d_topk_ids, wm.s0, (const uint32_t*)wm.i0, (const uint16_t*)wm.i1, d_cb8_i2, cb8_scale, x4, xsc, out, wm.s0_u8);
                    else    moe_vq15_dp4a_kernel<false><<<grd, 256, 0, stream>>>(moe_alt, M, K, psx, d_topk_ids, wm.s0, (const uint32_t*)wm.i0, (const uint16_t*)wm.i1, d_cb8_i2, cb8_scale, x4, xsc, out);
                } else if (bqt == TYPE_VQ4) {
                    if (u8) moe_vq4_dp4a_kernel<true><<<grd, 256, 0, stream>>>(moe_alt, M, K, psx, d_topk_ids, wm.s0, wm.s1, (const uint32_t*)wm.i0, (const uint32_t*)wm.i1, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8, wm.s1_u8);
                    else    moe_vq4_dp4a_kernel<false><<<grd, 256, 0, stream>>>(moe_alt, M, K, psx, d_topk_ids, wm.s0, wm.s1, (const uint32_t*)wm.i0, (const uint32_t*)wm.i1, d_cb4_i1, cb4_scale, x4, xsc, out);
                } else {
                    if (u8) moe_vq2_dp4a_kernel<true><<<grd, 256, 0, stream>>>(moe_alt, M, K, psx, d_topk_ids, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8);
                    else    moe_vq2_dp4a_kernel<false><<<grd, 256, 0, stream>>>(moe_alt, M, K, psx, d_topk_ids, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out);
                }
            };
            launch_moe_dec(alt_gu[l], lw.moe_gu, g_gu, 2 * Q4_MOE_I, Q4_H, false, (const int4*)d_x_i8, d_x_sc, d_exp_gu);
            moe_swiglu_rht256_i8_kernel<<<dim3(2, Q4_TOPK), 32, 0, stream>>>(
                d_exp_gu, d_signs, d_exp_mid_i8, d_exp_mid_sc);
            launch_moe_dec(alt_dn[l], lw.moe_dn, g_dn, Q4_H, Q4_MOE_I, true, (const int4*)d_exp_mid_i8, d_exp_mid_sc, d_exp_out);
            shared_swiglu_rht256_i8_kernel<<<2, 32, 0, stream>>>(d_sh_g, d_sh_u, d_signs, d_x_i8, d_x_sc);
            launch_vq4(lw.moe_sh_d, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sh_o, stream);

            moe_combine_hc_inject_add_kernel<<<Q4_H / 256, 256, 0, stream>>>(d_exp_out, d_topk_w, d_sh_o, d_sh_gl, d_inj, d_hc);
        }

        if (need_logits) {
            run_hc_mix(final_hc, false);
            launch_lmhead_argmax(d_lm_head, V, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_logits, d_am_val, d_am_idx, d_token_id, stream);
        }
    };

    // ---- Suffix (copy-from-context) speculative decode. VQ_SFX_K = max drafted tokens per verify (0 = off). ----
    // Drafts are copied from the slot's own token history after the longest earlier match of its tail; one batched
    // prefill-chunk pass verifies them greedily. Partial accept: restore the DeltaNet/conv/PLE snapshot and replay.
    int sfx_k = 0, sfx_min = 3;
    if (const char* e = getenv("VQ_SFX_K")) sfx_k = std::max(0, std::min(PF_MAX_B - 1, atoi(e)));
    if (const char* e = getenv("VQ_SFX_MIN")) sfx_min = std::max(1, atoi(e));
    int sfx_kmin = 4;
    if (const char* e = getenv("VQ_SFX_KMIN")) sfx_kmin = std::max(1, atoi(e));
    bool sfx_prof = getenv("VQ_SFX_PROF") && atoi(getenv("VQ_SFX_PROF")); bool sfx_prof_on = false;
    double sfx_t[4] = {0, 0, 0, 0}; long sfx_tn[33] = {}; double sfx_tb[33] = {};
    bool sfx_big = getenv("VQ_SFX_BIG") && atoi(getenv("VQ_SFX_BIG"));   // verify via the big-prefill path (default: chunk path)
    if (getenv("VQ_SFX_MMA")) g_sfx_mma = atoi(getenv("VQ_SFX_MMA")) != 0;
    if (getenv("VQ_FAST_SMALL")) g_fast_small = atoi(getenv("VQ_FAST_SMALL")) != 0;
    fprintf(stderr, "[SFX2] fast small-batch kernels %s\n", g_fast_small ? "on" : "off");
    { int dev = 0, maj = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev); if (maj < 8) g_sfx_mma = false; }
    float* sfx_logits = nullptr;
    std::vector<float*> sfx_st(hdr.num_layers, nullptr), sfx_cv(hdr.num_layers, nullptr);
    float* sfx_ple = nullptr; float* sfx_am_v = nullptr; int* sfx_am_i = nullptr; int* sfx_toks = nullptr;
    if (sfx_k > 0) {
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            if (!layers[l].is_full_attn) {
                CUDA_CHECK(cudaMalloc(&sfx_st[l], (size_t)Q4_LA_VH * 128 * 128 * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&sfx_cv[l], (size_t)3 * Q4_LA_QKV * sizeof(float)));
            }
        }
        CUDA_CHECK(cudaMalloc(&sfx_ple, (size_t)9 * Q4_HCH * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&sfx_am_v, (size_t)PF_MAX_B * DF_LM_CTAS * 4));
        CUDA_CHECK(cudaMalloc(&sfx_am_i, (size_t)PF_MAX_B * DF_LM_CTAS * 4));
        CUDA_CHECK(cudaMalloc(&sfx_toks, (size_t)PF_MAX_B * 4));
        CUDA_CHECK(cudaMalloc(&sfx_logits, (size_t)16 * V * sizeof(float)));
        fprintf(stderr, "[SFX] suffix drafts on: K <= %d, min match %d\n", sfx_k, sfx_min);
    }

    if (vq6_on) {
        CUDA_CHECK(cudaDeviceSynchronize());
        size_t used_now = vq6_proc_vram_bytes();
        size_t cap = (size_t)(vq6_cap_mb > 0 ? vq6_cap_mb : 5632) << 20;
        size_t reserve = (size_t)vq6_reserve_mb << 20;
        size_t ring = 0; vq6.ring_cost(ring);
        // --kv-grow: the K/V byte buffers are only reserved so far; count them as if fully allocated.
        size_t kv_full = kv_grow ? kvm.bufs.size() * (size_t)kv_budget_rows * vq6.gran : 0;
        if (used_now == 0) { fprintf(stderr, "[VQ6] NVML process query failed\n"); return 1; }
        if (used_now + kv_full + reserve + ring > cap) { fprintf(stderr, "[VQ6] cap %zu MiB too small (fixed %zu MiB + ring %zu MiB)\n", cap >> 20, (used_now + kv_full) >> 20, ring >> 20); return 1; }
        size_t budget = cap - used_now - reserve - ring;   // with --kv-grow this includes the uncommitted KV
        auto freq = vq6_load_freq(vq6_freq_path, vq6.L);
        vq6.ram_cap = vq6_ram_cap_mb > 0 ? (size_t)vq6_ram_cap_mb << 20 : 0;   // SSD tier is opt-in only
        vq6.plan(freq, budget);
        if (kv_grow && !vq6.plan_elastic(kv_full / vq6.gran)) {
            fprintf(stderr, "[VQ6] --kv-grow: not enough VRAM experts to back %zu MiB of KV; raise --vram-cap-mb\n", kv_full >> 20);
            return 1;
        }
        {   // Refuse to pin more host RAM than is available minus 2.5 GiB: pinned pages cannot be swapped.
            // With --kv-grow this is the worst case (every elastic group evicted); those pages are committed on eviction.
            size_t need = 0;
            for (auto& ly : vq6.layers) need += (size_t)(256 - ly.n_pin - ly.n_disk) * (ly.gu.expert_bytes() + ly.dn.expert_bytes());
            long avail_kb = vq6_rss_kb_file("/proc/meminfo", "MemAvailable:");
            size_t keep_mb = 2560;
            if (const char* e = getenv("VQ_RAM_KEEP_MB")) keep_mb = (size_t)std::max(0, atoi(e));
            if (plan_only) {
                fprintf(stdout, "PLAN cap_mib=%zu fixed_mib=%zu pinned=%d elastic=%d host_pool_mib=%zu elastic_host_mib=%zu mem_available_mib=%ld ok=%d\n",
                        cap >> 20, (used_now + kv_full) >> 20, vq6.total_pinned, vq6.total_el, need >> 20, vq6.el_host_bytes >> 20,
                        avail_kb / 1024, (int)(avail_kb <= 0 || (need >> 20) + keep_mb <= (size_t)(avail_kb / 1024)));
                return 0;
            }
            if (avail_kb > 0 && (need >> 20) + keep_mb > (size_t)(avail_kb / 1024)) {
                fprintf(stderr, "[VQ6] host expert pool needs %zu MiB but only %ld MiB RAM is available (2.5 GiB kept free: %zu + %zu > %ld MiB). "
                                "Raise --vram-cap-mb, free RAM, or opt in to the SSD tier with --ram-cap-mb N.\n",
                        need >> 20, avail_kb / 1024, need >> 20, keep_mb, avail_kb / 1024);
                return 1;
            }
        }
        vq6.ring_bytes = ring;
        vq6.build(mapped);
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            if (vq6.layers[l].n_el) {   // elastic experts use the remap <= -VQ6_DCOFF bases (VRAM, no SSD tier with --kv-grow)
                VQ6Mat egu = vq6.el_mat(l, false), edn = vq6.el_mat(l, true);
                vq6_bind(vq6.layers[l].gu, layers[l].moe_gu, alt_gu[l], vq6.layers[l], nullptr, &egu);
                vq6_bind(vq6.layers[l].dn, layers[l].moe_dn, alt_dn[l], vq6.layers[l], nullptr, &edn);
                continue;
            }
            vq6_bind(vq6.layers[l].gu, layers[l].moe_gu, alt_gu[l], vq6.layers[l], nullptr, vq6.dc_mat(l, false));
            vq6_bind(vq6.layers[l].dn, layers[l].moe_dn, alt_dn[l], vq6.layers[l], nullptr, vq6.dc_mat(l, true));
        }
        vq6.start_disk(model_path.c_str());
        CUDA_CHECK(cudaDeviceSynchronize());
        // The weights now live in VRAM pools or the pinned host pool: drop the file's page cache.
        madvise((void*)mapped, file_size, MADV_DONTNEED);
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        fprintf(stderr, "[VQ6] fixed (non-expert + KV + state + scratch) %.0f MiB | experts: %d/%d pinned in VRAM (%.0f MiB), "
                        "ring %dx%d (%.0f MiB), host pool %.0f MiB | pred top-%d | process VRAM %.0f MiB (cap %zu MiB)\n",
                (double)(used_now + kv_full) / 1048576.0, vq6.total_pinned, vq6.L * 256, (double)(vq6.pinned_bytes + vq6.el_host_bytes) / 1048576.0,
                vq6.R, vq6.L, (double)ring / 1048576.0, (double)vq6.host_bytes / 1048576.0, vq6.P,
                (double)vq6_proc_vram_bytes() / 1048576.0, cap >> 20);
        if (kv_grow)
            fprintf(stderr, "[VQ6 kv-grow] elastic: %d experts in %zu groups (%.0f MiB in %zu VMM pages of %zu KiB + %.0f MiB scales), "
                            "KV up to %.0f MiB mapped on demand | host pool committed %.0f MiB, +%.0f MiB only if every group is evicted\n",
                    vq6.total_el, vq6.egroups.size(), (double)vq6.el_big_bytes / 1048576.0, vq6.n_handles, vq6.gran >> 10,
                    (double)vq6.el_small_bytes / 1048576.0, (double)kv_full / 1048576.0,
                    (double)(vq6.host_bytes - vq6.el_host_bytes) / 1048576.0, (double)vq6.el_host_bytes / 1048576.0);
        if (vq6.total_disk)
            fprintf(stderr, "[VQ6] SSD tier: %d experts (%.0f MiB) read on demand from the model file, max %d/layer, host cache %.0f MiB\n",
                    vq6.total_disk, (double)vq6.disk_bytes / 1048576.0, vq6.dmax, (double)vq6.dc_bytes / 1048576.0);
    }

    if (mixed_offload) {
        CUDA_CHECK(cudaDeviceSynchronize());
        size_t used_now = vq6_proc_vram_bytes();
        size_t fb_m = 0, tb_m = 0;
        CUDA_CHECK(cudaMemGetInfo(&fb_m, &tb_m));
        if (used_now == 0) used_now = tb_m - fb_m;
        size_t cap = (vq6_cap_mb > 0) ? ((size_t)vq6_cap_mb << 20)
                                      : (tb_m > (1024ULL << 20) ? tb_m - (1024ULL << 20) : tb_m);
        size_t reserve = (size_t)std::max(vq6_reserve_mb, 256) << 20;
        size_t budget = (cap > used_now + reserve) ? (cap - used_now - reserve) : 0;
        size_t vram_moe = 0, host_moe = 0;
        int n_vram_l = 0, n_host_l = 0;
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            const auto& m_gu = tmap.at(p + "moe.gu");
            const auto& m_dn = tmap.at(p + "moe.dn");
            size_t need = m_gu.nbytes + m_dn.nbytes;
            if (vram_moe + need <= budget) {
                g_qmat_host = false;
                layers[l].moe_gu = upload_qmat(mapped, m_gu);
                layers[l].moe_dn = upload_qmat(mapped, m_dn);
                vram_moe += need;
                n_vram_l++;
            } else {
                g_qmat_host = true;
                layers[l].moe_gu = upload_qmat(mapped, m_gu);
                layers[l].moe_dn = upload_qmat(mapped, m_dn);
                host_moe += need;
                n_host_l++;
            }
        }
        g_qmat_host = false;
        CUDA_CHECK(cudaDeviceSynchronize());
        madvise((void*)mapped, file_size, MADV_DONTNEED);
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        size_t used_after = vq6_proc_vram_bytes();
        if (used_after == 0) { CUDA_CHECK(cudaMemGetInfo(&fb_m, &tb_m)); used_after = tb_m - fb_m; }
        fprintf(stderr, "[MixedOffload] fixed %.0f MiB | MoE layers: %d/%u in VRAM (%.0f MiB) + %d/%u zero-copy host RAM (%.0f MiB) | VRAM %.0f MiB (cap %zu MiB)\n",
                (double)used_now / 1048576.0, n_vram_l, hdr.num_layers, (double)vram_moe / 1048576.0,
                n_host_l, hdr.num_layers, (double)host_moe / 1048576.0,
                (double)used_after / 1048576.0, cap >> 20);
    }

    if (serve_mode) {
        CUDA_CHECK(cudaMalloc(&d_ms_tok, (size_t)num_slots * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ms_tok_in, (size_t)num_slots * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ms_rep_x, (size_t)num_slots * Q4_TOPK * Q4_H));
        CUDA_CHECK(cudaMalloc(&d_ms_rep_sc, (size_t)num_slots * Q4_TOPK * (Q4_H / 256) * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_ms_tok, (size_t)num_slots * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ms_logits, (size_t)num_slots * V * sizeof(float)));
    }

    // Capture CUDA Graphs for prefill & decode!
    int zero = 0;
    CUDA_CHECK(cudaMemcpyAsync(d_token_id, &zero, 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, &zero, 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t g_pf = nullptr, g_pf_vis = nullptr, g_dec = nullptr;
    cudaGraphExec_t exec_pf = nullptr, exec_pf_vis = nullptr, exec_dec = nullptr;
    if (!serve_mode) {   // serve mode captures one decode graph per slot instead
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
}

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
    // ms_slot != nullptr: multi-slot decode step. Row b is token r_ids[b] of slot ms_slot[b] at position ms_pos[b];
    // every row uses its own slot's DeltaNet/conv/KV/PLE state, weights are read once for all rows,
    // and the greedy next token of row b lands in d_ms_tok[b].
    auto run_prefill_chunk = [&](const std::vector<int>& r_ids, const std::vector<int>& r_vmap,
                                 const half* req_vis, int start_pos, int B, bool save_spec_snaps = false,
                                 const int* ms_slot = nullptr, const int* ms_pos = nullptr, int ms_phase = 0) {
        // ms_phase (multi-slot only): 0 = all, 1 = host prep + uploads only, 2 = GPU kernels only (graph-capturable)
        int spec_max_b = dflash.loaded ? (DF_B - 1) : 2;
        int h_pos[PF_MAX_B];
        int64_t* const hist_cur = hist;
        if (ms_phase != 2) {
        ngf_rows.clear();
        for (int b = 0; b < B; ++b) {
            int tid = ms_slot ? r_ids[b] : r_ids[start_pos + b], vidx = ms_slot ? -1 : r_vmap[start_pos + b];
            h_pos[b] = ms_slot ? ms_pos[b] : start_pos + b;
            int64_t* hist = (ms_slot && ms_slot[b] != cur_slot) ? slot_hist[ms_slot[b]].data() : hist_cur;
            if (hist[0] == eos) { hist[2] = eos; hist[1] = eos; }
            else { hist[2] = hist[1]; hist[1] = hist[0]; }
            hist[0] = (int64_t)tid;
            if (save_spec_snaps && b < spec_max_b) {
                spec_hist[b][0] = hist[0]; spec_hist[b][1] = hist[1]; spec_hist[b][2] = hist[2];
            }
            ng_row_ids(hist, ngf_rows);
            // Embed or vision inject into pf_hc + b * Q4_HCH
            if (vidx >= 0) {
                vision_embed_hc4_kernel<<<Q4_H / 256, 256, 0, stream>>>(
                    req_vis + (size_t)vidx * Q4_H, pf_hc + (size_t)b * Q4_HCH);
            } else if (ms_slot) {
                h_ms_tok[b] = tid;   // embedded below from d_ms_tok_in (graph-capturable)
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_token_id, &tid, 4, cudaMemcpyHostToDevice, stream));
                launch_embed_hc4(d_embed, d_token_id, d_cb4_h2, d_signs, pf_hc + (size_t)b * Q4_HCH, stream);
            }
        }
        // Host PLE n-gram rows of all B tokens in one parallel fetch -> h_ple_batch + b * Q4_H
        ngf_buf.resize((size_t)B * 16 * 68);
        ng_fetch(ngf_rows.data(), (size_t)B * 16, ngf_buf.data());
        for (int b = 0; b < B; ++b) ng_decode_rows(ngf_buf.data() + (size_t)b * 16 * 68, h_ple_batch + (size_t)b * Q4_H);
        CUDA_CHECK(cudaMemcpyAsync(pf_pos_arr, h_pos, (size_t)B * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pf_ple_emb, h_ple_batch, (size_t)B * Q4_H * 2, cudaMemcpyHostToDevice, stream));
        if (ms_slot) CUDA_CHECK(cudaMemcpyAsync(d_ms_tok_in, h_ms_tok, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, stream));
        }
        if (ms_phase == 1) return;
        if (ms_slot)
            for (int b = 0; b < B; ++b)
                launch_embed_hc4(d_embed, d_ms_tok_in + b, d_cb4_h2, d_signs, pf_hc + (size_t)b * Q4_HCH, stream);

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
                        pf_hc + (size_t)b * Q4_HCH, d_ple_gv, d_ple_gvn, ple_cw,
                        ms_slot ? ple_conv_base + ms_slot[b] * SL_PLE : ple_conv_st);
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
                if (g_fast_small && B <= 16) launch_fp16_gemm_small(B, Q4_LA_VH, Q4_H, lw.la_in_a, pf_x, pf_ab_a, stream); else (B <= 4 ? fp16_gemm_batch_kernel<4> : B <= 16 ? fp16_gemm_batch_kernel<16> : fp16_gemm_batch_kernel<PF_MAX_B>)<<<4, 256, 0, stream>>>(B, Q4_LA_VH, Q4_H, lw.la_in_a, pf_x, pf_ab_a);
                if (g_fast_small && B <= 16) launch_fp16_gemm_small(B, Q4_LA_VH, Q4_H, lw.la_in_b, pf_x, pf_ab_b, stream); else (B <= 4 ? fp16_gemm_batch_kernel<4> : B <= 16 ? fp16_gemm_batch_kernel<16> : fp16_gemm_batch_kernel<PF_MAX_B>)<<<4, 256, 0, stream>>>(B, Q4_LA_VH, Q4_H, lw.la_in_b, pf_x, pf_ab_b);
                if (!ms_slot) {
                la_conv1d_silu_batch_kernel<<<Q4_LA_QKV / 256, 256, 0, stream>>>(
                    B, pf_qkv_raw, lw.la_conv1d, la_conv_st[l], pf_qkv,
                    save_spec_snaps ? (dflash.loaded ? dflash.spec_la_conv[l] : mtp.spec_la_conv[l]) : nullptr);
                gated_delta_rule_batch_kernel<<<Q4_LA_VH, 128, 0, stream>>>(
                    B, pf_qkv, pf_z, pf_ab_a, pf_ab_b,
                    lw.la_A_log, lw.la_dt_bias, lw.la_norm, hdr.rms_norm_eps, la_state[l], pf_la_o,
                    save_spec_snaps ? (dflash.loaded ? dflash.spec_la_state[l] : mtp.spec_la_state[l]) : nullptr);
                } else {
                    for (int b = 0; b < B; ++b) {
                        la_conv1d_silu_kernel<<<Q4_LA_QKV / 256, 256, 0, stream>>>(
                            pf_qkv_raw + (size_t)b * Q4_LA_QKV, lw.la_conv1d, la_conv_base[l] + ms_slot[b] * SL_CV, pf_qkv + (size_t)b * Q4_LA_QKV);
                        (g_fast_small ? gated_delta_rule2_kernel : gated_delta_rule_kernel)<<<Q4_LA_VH, g_fast_small ? 512 : 128, 0, stream>>>(
                            pf_qkv + (size_t)b * Q4_LA_QKV, pf_z + (size_t)b * Q4_LA_V, pf_ab_a + (size_t)b * Q4_LA_VH, pf_ab_b + (size_t)b * Q4_LA_VH,
                            lw.la_A_log, lw.la_dt_bias, lw.la_norm, hdr.rms_norm_eps, la_state_base[l] + ms_slot[b] * SL_ST, pf_la_o + (size_t)b * Q4_LA_V);
                    }
                }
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
                    uint8_t* kq = ms_slot ? sa_k_q_base[l] + ms_slot[b] * SL_KQ : sa_k_q[l];
                    uint8_t* vq = ms_slot ? sa_v_q_base[l] + ms_slot[b] * SL_KQ : sa_v_q[l];
                    half* ks = ms_slot ? sa_k_s_base[l] + ms_slot[b] * SL_KS : sa_k_s[l];
                    half* vs = ms_slot ? sa_v_s_base[l] + ms_slot[b] * SL_KS : sa_v_s[l];
                    qwen4_rope_kv_store_i4_kernel<<<Q4_SA_NH + Q4_SA_NKV, 256, 0, stream>>>(
                        d_sa_q, kb, vb, kq, ks, vq, vs, pf_pos_arr + b, hdr.rope_theta);
                    if (g_fd_old) {
                        qwen4_flash_decode_split_kernel<<<dim3(Q4_SA_NH, FLASH_SPLITS), 256, 0, stream>>>(
                            d_sa_q, kq, ks, vq, vs, pf_pos_arr + b, d_fd_acc, d_fd_m, d_fd_l);
                        qwen4_flash_decode_reduce_kernel<<<Q4_SA_NH, 256, 0, stream>>>(d_sa_g, d_fd_acc, d_fd_m, d_fd_l, pf_sa_o + (size_t)b * Q4_SA_NH * 256);
                    } else {
                        launch_fd_attention(d_sa_q, d_sa_g, kq, ks, vq, vs, pf_pos_arr + b, d_fd_sc, fd_sc_stride, d_fd_acc, d_fd_m, d_fd_l, pf_sa_o + (size_t)b * Q4_SA_NH * 256, stream);
                    }
                }
                rht256_i8_batch_kernel<<<dim3((Q4_SA_NH * 256) / 256, B), 32, 0, stream>>>(pf_sa_o, Q4_SA_NH * 256, d_signs, pf_x_i8, pf_x_sc);
                launch_vq4_batch(B, lw.sa_wo, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_y, stream);
            }
            hc_inject_add_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(pf_hc, pf_y, pf_inj);

            // Batched MLP HC + Grouped-Expert MoE + Batched Shared Expert
            run_hc_mix_b(lw.mhc);
            if (g_fast_small && B <= 16) launch_fp16_gemm_small(B, Q4_E, Q4_H, lw.moe_gate, pf_x, pf_router, stream); else (B <= 4 ? fp16_gemm_batch_kernel<4> : B <= 16 ? fp16_gemm_batch_kernel<16> : fp16_gemm_batch_kernel<PF_MAX_B>)<<<Q4_E / 8, 256, 0, stream>>>(B, Q4_E, Q4_H, lw.moe_gate, pf_x, pf_router);
            { if (g_fast_small) moe_topk8_router2_kernel<<<B, 32, 0, stream>>>(pf_router, pf_topk_ids, pf_topk_w); else moe_topk8_router_batch_kernel<<<B, 256, 0, stream>>>(pf_router, pf_topk_ids, pf_topk_w); }
            { if (g_fast_small) moe_group_experts2_kernel<<<1, 256, 0, stream>>>(B, pf_topk_ids, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, pf_n_unique); else moe_group_experts_kernel<<<1, 1, 0, stream>>>(B, pf_topk_ids, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, pf_n_unique); }
            if (vq6_on) vq6.emit_fault((int)l, pf_u_exp, 0, pf_n_unique, stream);
            if (vq6_route_copy) vq6.emit_route_copy((int)l, pf_u_exp, pf_n_unique, stream);
            if (g_fast_small && B <= 16) launch_fp16_gemm_small(B, 1, Q4_H, lw.moe_sh_gate, pf_x, pf_sh_gl, stream); else (B <= 4 ? fp16_gemm_batch_kernel<4> : B <= 16 ? fp16_gemm_batch_kernel<16> : fp16_gemm_batch_kernel<PF_MAX_B>)<<<1, 256, 0, stream>>>(B, 1, Q4_H, lw.moe_sh_gate, pf_x, pf_sh_gl);

            rht256_i8_batch_kernel<<<dim3(Q4_H / 256, B), 32, 0, stream>>>(pf_x, Q4_H, d_signs, pf_x_i8, pf_x_sc);
            launch_vq4_batch(B, lw.moe_sh_g, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_sh_g, stream);
            launch_vq4_batch(B, lw.moe_sh_u, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_sh_u, stream);

            dim3 gg_gu((2 * Q4_MOE_I + 7) / 8, B * Q4_TOPK);
            dim3 gg_dn((Q4_H + 7) / 8, B * Q4_TOPK);
            auto launch_moe_grp = [&](const ExpAlt& moe_alt, const QuantMatrix& wm, dim3 grd, int M, int K, bool pbsx, const int4* x4, const float* xsc, half* out) {
                auto go = [&](auto mbc) {
                constexpr int MB = decltype(mbc)::value;
                if (wm.qtype == TYPE_MOE_MIXED) {
                    moe_mixed_dp4a_grouped_kernel<MB><<<grd, 256, 0, stream>>>(M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.raw, d_cb4_i1, cb4_scale, d_cb8_i2, cb8_scale, x4, xsc, out);
                    return;
                }
                bool u8 = (wm.qtype & TYPE_U8_BIT) != 0;
                int bqt = wm.qtype & ~TYPE_U8_BIT;
                if (bqt == TYPE_VQ15) {
                    if (u8) moe_vq15_dp4a_grouped_kernel<true, MB><<<grd, 256, 0, stream>>>(moe_alt, M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, (const uint16_t*)wm.i1, d_cb8_i2, cb8_scale, x4, xsc, out, wm.s0_u8);
                    else    moe_vq15_dp4a_grouped_kernel<false, MB><<<grd, 256, 0, stream>>>(moe_alt, M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, (const uint16_t*)wm.i1, d_cb8_i2, cb8_scale, x4, xsc, out);
                } else if (bqt == TYPE_VQ4) {
                    if (u8) moe_vq4_dp4a_grouped_kernel<true, MB><<<grd, 256, 0, stream>>>(moe_alt, M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, wm.s1, (const uint32_t*)wm.i0, (const uint32_t*)wm.i1, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8, wm.s1_u8);
                    else    moe_vq4_dp4a_grouped_kernel<false, MB><<<grd, 256, 0, stream>>>(moe_alt, M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, wm.s1, (const uint32_t*)wm.i0, (const uint32_t*)wm.i1, d_cb4_i1, cb4_scale, x4, xsc, out);
                } else if (g_fast_small && M == 2 * Q4_MOE_I && K == Q4_H) {
                    dim3 g2((M + 15) / 16, grd.y);
                    if (u8) moe_vq2_grp2_kernel<true, MB, Q4_H, 32, 2><<<g2, 256, 0, stream>>>(moe_alt, M, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8);
                    else    moe_vq2_grp2_kernel<false, MB, Q4_H, 32, 2><<<g2, 256, 0, stream>>>(moe_alt, M, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out, nullptr);
                } else if (g_fast_small && M == Q4_H && K == Q4_MOE_I) {
                    dim3 g2((M + 63) / 64, grd.y);
                    if (u8) moe_vq2_grp2_kernel<true, MB, Q4_MOE_I, 8, 2><<<g2, 256, 0, stream>>>(moe_alt, M, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8);
                    else    moe_vq2_grp2_kernel<false, MB, Q4_MOE_I, 8, 2><<<g2, 256, 0, stream>>>(moe_alt, M, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out, nullptr);
                } else {
                    if (u8) moe_vq2_dp4a_grouped_kernel<true, MB><<<grd, 256, 0, stream>>>(moe_alt, M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8);
                    else    moe_vq2_dp4a_grouped_kernel<false, MB><<<grd, 256, 0, stream>>>(moe_alt, M, K, pbsx, pf_n_unique, pf_u_exp, pf_u_off, pf_u_cnt, pf_g_bs, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out);
                }
                            };
                if (B <= 4) go(std::integral_constant<int, 4>{}); else if (B <= 16) go(std::integral_constant<int, 16>{}); else go(std::integral_constant<int, PF_MAX_B>{});
            };
            if (ms_slot && ms_dec_moe) {
                // Multi-slot decode: run the single-token MoE kernels (2 rows/warp) over all B*8 (token, expert)
                // pairs with each token's activations replicated per pair -> per-token math == single-stream path.
                auto dec_moe = [&](const ExpAlt& alt, const QuantMatrix& wm, int M, int K, const int4* x4, const float* xsc, half* out) {
                    dim3 grd((M + 15) / 16, B * Q4_TOPK);
                    if (wm.qtype == TYPE_MOE_MIXED) {
                        moe_mixed_dp4a_kernel<<<grd, 256, 0, stream>>>(M, K, true, pf_topk_ids, wm.raw, d_cb4_i1, cb4_scale, d_cb8_i2, cb8_scale, x4, xsc, out);
                        return;
                    }
                    bool u8 = (wm.qtype & TYPE_U8_BIT) != 0;
                    int bqt = wm.qtype & ~TYPE_U8_BIT;
                    if (bqt == TYPE_VQ15) {
                        if (u8) moe_vq15_dp4a_kernel<true><<<grd, 256, 0, stream>>>(alt, M, K, true, pf_topk_ids, wm.s0, (const uint32_t*)wm.i0, (const uint16_t*)wm.i1, d_cb8_i2, cb8_scale, x4, xsc, out, wm.s0_u8);
                        else    moe_vq15_dp4a_kernel<false><<<grd, 256, 0, stream>>>(alt, M, K, true, pf_topk_ids, wm.s0, (const uint32_t*)wm.i0, (const uint16_t*)wm.i1, d_cb8_i2, cb8_scale, x4, xsc, out);
                    } else if (bqt == TYPE_VQ4) {
                        if (u8) moe_vq4_dp4a_kernel<true><<<grd, 256, 0, stream>>>(alt, M, K, true, pf_topk_ids, wm.s0, wm.s1, (const uint32_t*)wm.i0, (const uint32_t*)wm.i1, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8, wm.s1_u8);
                        else    moe_vq4_dp4a_kernel<false><<<grd, 256, 0, stream>>>(alt, M, K, true, pf_topk_ids, wm.s0, wm.s1, (const uint32_t*)wm.i0, (const uint32_t*)wm.i1, d_cb4_i1, cb4_scale, x4, xsc, out);
                    } else {
                        if (u8) moe_vq2_dp4a_kernel<true><<<grd, 256, 0, stream>>>(alt, M, K, true, pf_topk_ids, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out, wm.s0_u8);
                        else    moe_vq2_dp4a_kernel<false><<<grd, 256, 0, stream>>>(alt, M, K, true, pf_topk_ids, wm.s0, (const uint32_t*)wm.i0, d_cb4_i1, cb4_scale, x4, xsc, out);
                    }
                };
                vq6_rep_x_kernel<<<B * Q4_TOPK, 128, 0, stream>>>((const int4*)pf_x_i8, pf_x_sc, (int4*)d_ms_rep_x, d_ms_rep_sc);
                dec_moe(alt_gu[l], lw.moe_gu, 2 * Q4_MOE_I, Q4_H, (const int4*)d_ms_rep_x, d_ms_rep_sc, pf_exp_gu);
                moe_swiglu_rht256_i8_kernel<<<dim3(2, B * Q4_TOPK), 32, 0, stream>>>(
                    pf_exp_gu, d_signs, pf_exp_mid_i8, pf_exp_mid_sc);
                dec_moe(alt_dn[l], lw.moe_dn, Q4_H, Q4_MOE_I, (const int4*)pf_exp_mid_i8, pf_exp_mid_sc, pf_exp_out);
            } else {
            launch_moe_grp(alt_gu[l], lw.moe_gu, gg_gu, 2 * Q4_MOE_I, Q4_H, false, (const int4*)pf_x_i8, pf_x_sc, pf_exp_gu);
            moe_swiglu_rht256_i8_kernel<<<dim3(2, B * Q4_TOPK), 32, 0, stream>>>(
                pf_exp_gu, d_signs, pf_exp_mid_i8, pf_exp_mid_sc);
            launch_moe_grp(alt_dn[l], lw.moe_dn, gg_dn, Q4_H, Q4_MOE_I, true, (const int4*)pf_exp_mid_i8, pf_exp_mid_sc, pf_exp_out);
            }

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
        if (ms_slot) {
            // Final HC + lm_head for all rows (weights read once, fp32 logits), greedy token per row.
            qwen4_group_rmsnorm_batch_kernel<<<dim3(Q4_HC, B), 256, 0, stream>>>(pf_hc, final_hc.norm, Q4_H, hdr.rms_norm_eps, pf_hn);
            rht256_i8_batch_kernel<<<dim3(Q4_HCH / 256, B), 32, 0, stream>>>(pf_hn, Q4_HCH, d_signs, pf_x_i8, pf_x_sc);
            launch_vq4_batch(B, final_hc.down, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_hc_down, stream);
            hc_silu_div4_rht256_i8_batch_kernel<<<dim3(1, B), 32, 0, stream>>>(pf_hc_down, d_signs, pf_x_i8, pf_x_sc);
            launch_vq4_batch(B, final_hc.up, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_hc_up, stream);
            hc_mix_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(pf_hn, pf_hc_up, pf_x);
            rht256_i8_batch_kernel<<<dim3(Q4_H / 256, B), 32, 0, stream>>>(pf_x, Q4_H, d_signs, pf_x_i8, pf_x_sc);
            launch_lmhead_batch(B, d_lm_head, V, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, d_ms_logits, stream);
            for (int b = 0; b < B; ++b) {
                argmax_stage1_kernel<<<ARGMAX_CTAS, 256, 0, stream>>>(d_ms_logits + (size_t)b * V, V, d_am_val, d_am_idx);
                argmax_stage2_kernel<<<1, 32, 0, stream>>>(d_am_val, d_am_idx, d_ms_tok + b);
            }
        }
    };

    // ---------------- Large-chunk prefill (single slot, no MTP/DFlash) ----------------
    // Same per-token math as run_prefill_chunk, B up to pf_nb tokens. The host n-gram rows of the next chunk are read
    // by a thread pool while the GPU runs this one (next_start/next_B: the caller's next chunk, B = 0 if none).
    struct BpPre { std::vector<int64_t> rows; int buf = 0; bool valid = false; } bp_pre;
    std::vector<int64_t> bp_rows_cur;
    int bp_buf = 0;
    auto bp_row_ids = [&](const std::vector<int>& ids, int start, int B, int64_t* h, std::vector<int64_t>& out) {
        out.resize((size_t)B * 16);
        for (int b = 0; b < B; ++b) {
            int tid = ids[start + b];
            if (h[0] == eos) { h[2] = eos; h[1] = eos; }
            else { h[2] = h[1]; h[1] = h[0]; }
            h[0] = (int64_t)tid;
            for (int ng = 2; ng <= 3; ++ng) {
                int64_t mixed = h[0] * ple_mult[0];
                for (int p = 1; p < ng; ++p) mixed ^= (h[p] * ple_mult[p]);
                int base_h = (ng - 2) * 8;
                for (int hh = 0; hh < 8; ++hh) {
                    int64_t vs = ple_vs[base_h + hh];
                    int64_t rem = mixed % vs;
                    if (rem < 0) rem += vs;
                    out[(size_t)b * 16 + base_h + hh] = rem + ple_vo[base_h + hh];
                }
            }
        }
    };
    auto run_prefill_big = [&](const std::vector<int>& r_ids, const std::vector<int>& r_vmap, const half* req_vis,
                               int start_pos, int B, int next_start, int next_B) {
        const size_t NB = (size_t)pf_nb;
        // ---- host: n-gram rows (prefetched if the previous call guessed this chunk), token ids, positions ----
        bp_row_ids(r_ids, start_pos, B, hist, bp_rows_cur);
        bool have_rows = false;
        if (bp_pre.valid) {
            bp_reader.wait();
            bp_pre.valid = false;
            if (bp_pre.rows == bp_rows_cur) { bp_buf = bp_pre.buf; have_rows = true; }
        }
        if (!have_rows) {
            bp_buf ^= 1;
            CUDA_CHECK(cudaEventSynchronize(bp_ev[bp_buf]));   // its previous upload has finished
            bp_reader.submit(bp_rows_cur.data(), h_bp_up[bp_buf], bp_rows_cur.size());
            bp_reader.wait();
        }
        uint8_t* hup = h_bp_up[bp_buf];
        int* h_ids = (int*)(hup + NB * BP_ROWB);
        int* h_pos = h_ids + NB;
        for (int b = 0; b < B; ++b) {
            int vidx = r_vmap[start_pos + b];
            h_ids[b] = vidx >= 0 ? -1 : r_ids[start_pos + b];
            h_pos[b] = start_pos + b;
        }
        CUDA_CHECK(cudaMemcpyAsync(bp_up, hup, (size_t)B * BP_ROWB, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bp_up + NB * BP_ROWB, hup + NB * BP_ROWB, NB * 8, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(bp_ev[bp_buf], stream));
        const int* d_ids = (const int*)(bp_up + NB * BP_ROWB);
        const int* d_posv = d_ids + NB;

        // ---- embedding + PLE n-gram rows ----
        {
            int emb_bqt = d_embed.qtype & ~TYPE_U8_BIT;
            if (emb_bqt == TYPE_BF16)
                embed_bf16_hc4_batch_kernel<<<dim3((Q4_H + 255) / 256, B), 256, 0, stream>>>(d_ids, (const uint16_t*)d_embed.raw, bp_hc);
            else if (emb_bqt == TYPE_VQ4)
                embed_vq4_hc4_batch_kernel<<<dim3(Q4_H / 256, B), 32, 0, stream>>>(d_ids, d_embed.s0, d_embed.s1, d_embed.i0, d_embed.i1, d_cb4_h2, d_signs, bp_hc);
            else
                bpf::embed_vq2_hc4_tok_kernel<<<dim3(Q4_H / 256, B), 32, 0, stream>>>(d_ids, d_embed.s0, d_embed.i0, d_cb4_h2, d_signs, bp_hc);
        }
        for (int b = 0; b < B; ++b) {
            int vidx = r_vmap[start_pos + b];
            if (vidx >= 0)
                vision_embed_hc4_kernel<<<Q4_H / 256, 256, 0, stream>>>(req_vis + (size_t)vidx * Q4_H, bp_hc + (size_t)b * Q4_HCH);
        }
        bpf::ple_rows_decode_kernel<<<dim3(16, B), 64, 0, stream>>>(bp_up, bp_ple_emb);

        const float eps = hdr.rms_norm_eps;
        const dim3 g_tb8((B + 7) / 8);
        auto xgd = [&](const QuantMatrix& w, const void* x, const float* xsc, half* out) {
            bpf_dense(B, w, d_cb4_i1, cb4_scale, x, xsc, out, stream);
        };
        auto hc_mix = [&](const HCWeights& hc) {
            qwen4_group_rmsnorm_batch_kernel<<<dim3(Q4_HC, B), 256, 0, stream>>>(bp_hc, hc.norm, Q4_H, eps, bp_hn);
            rht256_i8_batch_kernel<<<dim3(Q4_HCH / 256, B), 32, 0, stream>>>(bp_hn, Q4_HCH, d_signs, (int2*)bp_x_i8, bp_x_sc);
            xgd(hc.down, bp_x_i8, bp_x_sc, bp_hc_down);
            hc_silu_div4_rht256_i8_batch_kernel<<<dim3(1, B), 32, 0, stream>>>(bp_hc_down, d_signs, (int2*)bp_x_i8, bp_x_sc);
            xgd(hc.up, bp_x_i8, bp_x_sc, bp_hc_up);
            hc_mix_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(bp_hn, bp_hc_up, bp_x);
            hc_inject_weights_batch_kernel<<<dim3(Q4_HC, B), 256, 0, stream>>>(bp_hn, hc.inj, bp_inj);
        };
        // Attention-layer views of the DeltaNet buffers (never live at the same time)
        half* sa_qg = bp_qkv_raw; half* sa_q = bp_qkv; half* sa_g = bp_qkv + NB * Q4_SA_NH * 256;
        half* sa_k = bp_z; half* sa_v = bp_z + NB * Q4_SA_NKV * 256; half* sa_o = bp_la_o;

        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            const auto& lw = layers[l];
            if (l == 1) {
                // PLE (layer 1): batched projections/norms, then the dilated conv stepped over the chunk
                half* ple_k = bp_qkv_raw; half* ple_kn = bp_qkv; half* ple_qn = bp_hn; half* ple_v = bp_y;
                half* ple_gv = bp_hc_up; half* ple_gvn = bp_exp_out;
                rht256_i8_batch_kernel<<<dim3(Q4_H / 256, B), 32, 0, stream>>>(bp_ple_emb, Q4_H, d_signs, (int2*)bp_x_i8, bp_x_sc);
                xgd(ple_kp, bp_x_i8, bp_x_sc, ple_k);
                xgd(ple_vp, bp_x_i8, bp_x_sc, ple_v);
                bpf::group_rmsnorm_tok_kernel<<<dim3(Q4_HC, B), 256, 0, stream>>>(ple_k, ple_nk, Q4_H, eps, ple_kn, Q4_HCH);
                bpf::group_rmsnorm_tok_kernel<<<dim3(Q4_HC, B), 256, 0, stream>>>(bp_hc, ple_nq, Q4_H, eps, ple_qn, Q4_HCH);
                bpf::ple_gate_tok_kernel<<<dim3(Q4_HC, B), 256, 0, stream>>>(ple_kn, ple_qn, ple_v, ple_gv);
                bpf::group_rmsnorm_tok_kernel<<<dim3(Q4_HC, B), 256, 0, stream>>>(ple_gv, ple_nc, Q4_H, eps, ple_gvn, Q4_HCH);
                bpf::ple_conv_seq_kernel<<<Q4_HCH / 256, 256, 0, stream>>>(B, bp_hc, ple_gv, ple_gvn, ple_cw, ple_conv_st);
            }

            hc_mix(lw.ahc);
            rht256_i8_batch_kernel<<<dim3(Q4_H / 256, B), 32, 0, stream>>>(bp_x, Q4_H, d_signs, (int2*)bp_x_i8, bp_x_sc);
            if (!lw.is_full_attn) {
                xgd(lw.la_qkv, bp_x_i8, bp_x_sc, bp_qkv_raw);
                xgd(lw.la_z, bp_x_i8, bp_x_sc, bp_z);
                bpf::fp16_gemm_rt_kernel<4, 8><<<dim3(1, g_tb8.x), 256, 0, stream>>>(B, Q4_LA_VH, Q4_H, lw.la_in_a, bp_x, bp_ab_a);
                bpf::fp16_gemm_rt_kernel<4, 8><<<dim3(1, g_tb8.x), 256, 0, stream>>>(B, Q4_LA_VH, Q4_H, lw.la_in_b, bp_x, bp_ab_b);
                la_conv1d_silu_batch_kernel<<<Q4_LA_QKV / 256, 256, 0, stream>>>(B, bp_qkv_raw, lw.la_conv1d, la_conv_st[l], bp_qkv, nullptr);
                gated_delta_rule_batch_kernel<<<Q4_LA_VH, 128, 0, stream>>>(
                    B, bp_qkv, bp_z, bp_ab_a, bp_ab_b, lw.la_A_log, lw.la_dt_bias, lw.la_norm, eps, la_state[l], bp_la_o, nullptr);
                rht256_i8_batch_kernel<<<dim3(Q4_LA_V / 256, B), 32, 0, stream>>>(bp_la_o, Q4_LA_V, d_signs, (int2*)bp_x_i8, bp_x_sc);
                xgd(lw.la_out, bp_x_i8, bp_x_sc, bp_y);
            } else {
                xgd(lw.sa_wq, bp_x_i8, bp_x_sc, sa_qg);
                xgd(lw.sa_wk, bp_x_i8, bp_x_sc, sa_k);
                xgd(lw.sa_wv, bp_x_i8, bp_x_sc, sa_v);
                bpf::split_q_gate_tok_kernel<<<dim3(Q4_SA_NH, B), 256, 0, stream>>>(sa_qg, sa_q, sa_g);
                bpf::head_rmsnorm_tok_kernel<<<dim3(Q4_SA_NH, B), 256, 0, stream>>>(sa_q, lw.sa_q_norm, 256, eps, Q4_SA_NH * 256);
                bpf::head_rmsnorm_tok_kernel<<<dim3(Q4_SA_NKV, B), 256, 0, stream>>>(sa_k, lw.sa_k_norm, 256, eps, Q4_SA_NKV * 256);
                bpf::rope_kv_store_tok_kernel<<<dim3(Q4_SA_NH + Q4_SA_NKV, B), 256, 0, stream>>>(
                    sa_q, sa_k, sa_v, sa_k_q[l], sa_k_s[l], sa_v_q[l], sa_v_s[l], d_posv, hdr.rope_theta);
                for (int q0 = 0; q0 < B; q0 += BP_ATT_QS) {
                    int nq = std::min(BP_ATT_QS, B - q0);
                    bpf::attn_split_exact_kernel<<<dim3(Q4_SA_NKV, FLASH_SPLITS, (nq + bpf::ATT_QB - 1) / bpf::ATT_QB), 128, 0, stream>>>(
                        nq, sa_q + (size_t)q0 * Q4_SA_NH * 256, d_posv + q0, sa_k_q[l], sa_k_s[l], sa_v_q[l], sa_v_s[l], bp_pacc, bp_pm, bp_pl);
                    bpf::attn_reduce_tok_kernel<<<dim3(Q4_SA_NH, nq), 256, 0, stream>>>(
                        sa_g + (size_t)q0 * Q4_SA_NH * 256, bp_pacc, bp_pm, bp_pl, sa_o + (size_t)q0 * Q4_SA_NH * 256);
                }
                rht256_i8_batch_kernel<<<dim3((Q4_SA_NH * 256) / 256, B), 32, 0, stream>>>(sa_o, Q4_SA_NH * 256, d_signs, (int2*)bp_x_i8, bp_x_sc);
                xgd(lw.sa_wo, bp_x_i8, bp_x_sc, bp_y);
            }
            hc_inject_add_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(bp_hc, bp_y, bp_inj);

            // MLP HC + routed experts (grouped by expert) + shared expert
            hc_mix(lw.mhc);
            bpf::fp16_gemm_rt_kernel<4, 8><<<dim3(Q4_E / 32, g_tb8.x), 256, 0, stream>>>(B, Q4_E, Q4_H, lw.moe_gate, bp_x, bp_router);
            { if (g_fast_small) moe_topk8_router2_kernel<<<B, 32, 0, stream>>>(bp_router, bp_topk_ids, bp_topk_w); else moe_topk8_router_batch_kernel<<<B, 256, 0, stream>>>(bp_router, bp_topk_ids, bp_topk_w); }
            bpf::group_experts_kernel<<<1, 1024, 0, stream>>>(B, bp_topk_ids, bp_u_exp, bp_u_off, bp_u_cnt, bp_g_bs, bp_n_unique);
            if (vq6_on) vq6.emit_fault((int)l, bp_u_exp, 0, bp_n_unique, stream);
            if (vq6_route_copy) vq6.emit_route_copy((int)l, bp_u_exp, bp_n_unique, stream);
            bpf::fp16_gemm_rt_kernel<1, 8><<<dim3(1, g_tb8.x), 256, 0, stream>>>(B, 1, Q4_H, lw.moe_sh_gate, bp_x, bp_sh_gl);
            rht256_i8_batch_kernel<<<dim3(Q4_H / 256, B), 32, 0, stream>>>(bp_x, Q4_H, d_signs, (int2*)bp_x_i8, bp_x_sc);
            xgd(lw.moe_sh_g, bp_x_i8, bp_x_sc, bp_sh_g);
            xgd(lw.moe_sh_u, bp_x_i8, bp_x_sc, bp_sh_u);
            bpf_moe(alt_gu[l], lw.moe_gu, 2 * Q4_MOE_I, Q4_H, false, bp_n_unique, bp_u_exp, bp_u_off, bp_u_cnt, bp_g_bs,
                    d_cb4_i1, cb4_scale, d_cb8_i2, cb8_scale, bp_x_i8, bp_x_sc, bp_exp_gu, stream);
            moe_swiglu_rht256_i8_kernel<<<dim3(2, B * Q4_TOPK), 32, 0, stream>>>(bp_exp_gu, d_signs, (int2*)bp_exp_mid_i8, bp_exp_mid_sc);
            bpf_moe(alt_dn[l], lw.moe_dn, Q4_H, Q4_MOE_I, true, bp_n_unique, bp_u_exp, bp_u_off, bp_u_cnt, bp_g_bs,
                    d_cb4_i1, cb4_scale, d_cb8_i2, cb8_scale, bp_exp_mid_i8, bp_exp_mid_sc, bp_exp_out, stream);
            shared_swiglu_rht256_i8_batch_kernel<<<dim3(2, B), 32, 0, stream>>>(bp_sh_g, bp_sh_u, d_signs, (int2*)bp_x_i8, bp_x_sc);
            xgd(lw.moe_sh_d, bp_x_i8, bp_x_sc, bp_sh_o);
            moe_combine_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(bp_exp_out, bp_topk_w, bp_sh_o, bp_sh_gl, bp_y);
            hc_inject_add_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(bp_hc, bp_y, bp_inj);
        }
        CUDA_CHECK(cudaGetLastError());

        // ---- prefetch the next chunk's n-gram rows while the GPU works ----
        if (next_B > 0) {
            int64_t hc3[3] = {hist[0], hist[1], hist[2]};
            bp_row_ids(r_ids, next_start, next_B, hc3, bp_pre.rows);
            bp_pre.buf = bp_buf ^ 1;
            CUDA_CHECK(cudaEventSynchronize(bp_ev[bp_pre.buf]));
            bp_reader.submit(bp_pre.rows.data(), h_bp_up[bp_pre.buf], bp_pre.rows.size());
            bp_pre.valid = true;
        }
    };
    // Next chunk of a prefill loop that splits at sys_boundary (0 if none).
    auto bp_next_len = [&](int npos, int n_pf, int sys_boundary) -> int {
        if (npos + 1 >= n_pf) return 0;
        int limit = (n_pf - 1) - npos;
        if (sys_boundary > npos && sys_boundary < n_pf) limit = std::min(limit, sys_boundary - npos);
        return std::min(pf_nb, limit);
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
        launch_embed_hc4(d_embed, mtp.d_tok, d_cb4_h2, d_signs, mtp.d_hc, stream);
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

        if (g_fd_old) {
            qwen4_flash_decode_split_kernel<<<dim3(Q4_SA_NH, FLASH_SPLITS), 256, 0, stream>>>(
                d_sa_q, mtp.k_q, mtp.k_s, mtp.v_q, mtp.v_s, mtp.d_pos, d_fd_acc, d_fd_m, d_fd_l);
            qwen4_flash_decode_reduce_kernel<<<Q4_SA_NH, 256, 0, stream>>>(d_sa_g, d_fd_acc, d_fd_m, d_fd_l, d_sa_o);
        } else {
            launch_fd_attention(d_sa_q, d_sa_g, mtp.k_q, mtp.k_s, mtp.v_q, mtp.v_s, mtp.d_pos, d_fd_sc, fd_sc_stride, d_fd_acc, d_fd_m, d_fd_l, d_sa_o, stream);
        }
        rht256_i8_kernel<<<(Q4_SA_NH * 256) / 256, 32, 0, stream>>>(d_sa_o, d_signs, d_x_i8, d_x_sc);
        launch_vq4(mtp.layer.sa_wo, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_y, stream);
        hc_inject_add_kernel<<<Q4_H / 256, 256, 0, stream>>>(mtp.d_hc, d_y, d_inj);

        // MTP Layer 0 MoE + Shared Expert
        run_mtp_hc_mix(mtp.layer.mhc, true);
        fp16_gemv_kernel<<<Q4_E / 8, 256, 0, stream>>>(Q4_E, Q4_H, mtp.layer.moe_gate, d_x, d_router);
        { if (g_fast_small) moe_topk8_router2_kernel<<<1, 32, 0, stream>>>(d_router, d_topk_ids, d_topk_w); else moe_topk8_router_kernel<<<1, 256, 0, stream>>>(d_router, d_topk_ids, d_topk_w); }
        fp16_gemv_kernel<<<1, 256, 0, stream>>>(1, Q4_H, mtp.layer.moe_sh_gate, d_x, d_sh_gl);
        rht256_i8_kernel<<<Q4_H / 256, 32, 0, stream>>>(d_x, d_signs, d_x_i8, d_x_sc);
        launch_vq4(mtp.layer.moe_sh_g, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sh_g, stream);
        launch_vq4(mtp.layer.moe_sh_u, mtp.d_cb4_i1, mtp.cb4_scale, (const int4*)d_x_i8, d_x_sc, d_sh_u, stream);
        dim3 g_gu((2 * Q4_MOE_I + 15) / 16, Q4_TOPK), g_dn((Q4_H + 15) / 16, Q4_TOPK);
        moe_vq2_dp4a_kernel<<<g_gu, 256, 0, stream>>>(ExpAlt{},
            2 * Q4_MOE_I, Q4_H, false, d_topk_ids, mtp.layer.moe_gu.s0,
            (const uint32_t*)mtp.layer.moe_gu.i0, mtp.d_cb4_i1, mtp.cb4_scale,
            (const int4*)d_x_i8, d_x_sc, d_exp_gu);
        moe_swiglu_rht256_i8_kernel<<<dim3(2, Q4_TOPK), 32, 0, stream>>>(d_exp_gu, d_signs, d_exp_mid_i8, d_exp_mid_sc);
        moe_vq2_dp4a_kernel<<<g_dn, 256, 0, stream>>>(ExpAlt{},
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
        launch_lmhead_argmax(d_lm_head, V, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_logits, d_am_val, d_am_idx, mtp.d_tok, stream);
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
            on_gpu = !g_qmat_host_snaps && (free_m > (size_t)280 * 1024 * 1024);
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

    // --pf-check: prefill the prompt (all but the last token) with the 32-token path and with the large-chunk path from
    // a reset state, and compare every DeltaNet/conv state, KV entry, PLE conv state and the last hidden state bitwise.
    auto pf_check_run = [&](const std::vector<int>& r_ids, const std::vector<int>& r_vmap, const half* req_vis, int n_pf) {
        struct Buf { std::string name; const void* d; size_t n; };
        auto bufs = [&](int n_tok, const half* last_hc) {
            std::vector<Buf> v;
            for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                std::string L = "L" + std::to_string(l) + ".";
                if (!layers[l].is_full_attn) {
                    v.push_back({L + "la_state", la_state[l], (size_t)Q4_LA_VH * 128 * 128 * 4});
                    v.push_back({L + "la_conv", la_conv_st[l], (size_t)3 * Q4_LA_QKV * 4});
                } else {
                    v.push_back({L + "k_q", sa_k_q[l], (size_t)n_tok * Q4_SA_NKV * 128});
                    v.push_back({L + "v_q", sa_v_q[l], (size_t)n_tok * Q4_SA_NKV * 128});
                    v.push_back({L + "k_s", sa_k_s[l], (size_t)n_tok * Q4_SA_NKV * 2});
                    v.push_back({L + "v_s", sa_v_s[l], (size_t)n_tok * Q4_SA_NKV * 2});
                }
            }
            v.push_back({"ple_conv", ple_conv_st, (size_t)9 * Q4_HCH * 4});
            v.push_back({"last_hidden", last_hc, (size_t)Q4_HCH * 2});
            return v;
        };
        auto grab = [&](const std::vector<Buf>& v) {
            std::vector<std::vector<uint8_t>> h(v.size());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (size_t i = 0; i < v.size(); ++i) { h[i].resize(v[i].n); CUDA_CHECK(cudaMemcpy(h[i].data(), v[i].d, v[i].n, cudaMemcpyDeviceToHost)); }
            return h;
        };
        const int n_tok = n_pf - 1;
        reset_states(); kv_tokens.clear();
        auto t0 = std::chrono::steady_clock::now();
        int p = 0, lastB = 0;
        while (p < n_tok) { int c = std::min(PF_MAX_B, n_tok - p); kvm.ensure(cur_slot, p + c); run_prefill_chunk(r_ids, r_vmap, req_vis, p, c, false); p += c; lastB = c; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double t_old = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto ref = grab(bufs(n_tok, pf_hc + (size_t)(lastB - 1) * Q4_HCH));
        reset_states();
        t0 = std::chrono::steady_clock::now();
        p = 0;
        while (p < n_tok) { int c = std::min(pf_nb, n_tok - p); kvm.ensure(cur_slot, p + c); run_prefill_big(r_ids, r_vmap, req_vis, p, c, p + c, std::min(pf_nb, n_tok - p - c)); p += c; lastB = c; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double t_new = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto bv = bufs(n_tok, bp_hc + (size_t)(lastB - 1) * Q4_HCH);
        auto got = grab(bv);
        size_t bad_bufs = 0, bad_bytes = 0;
        for (size_t i = 0; i < bv.size(); ++i) {
            size_t nb = 0, first = SIZE_MAX;
            for (size_t k = 0; k < bv[i].n; ++k) if (ref[i][k] != got[i][k]) { nb++; if (first == SIZE_MAX) first = k; }
            if (nb) {
                bad_bufs++; bad_bytes += nb;
                if (bad_bufs <= 12) fprintf(stderr, "[PF-CHECK] %-12s %zu/%zu bytes differ (first at byte %zu)\n", bv[i].name.c_str(), nb, bv[i].n, first);
            }
        }
        fprintf(stderr, "[PF-CHECK] %d tokens: %s (%zu buffers, %zu bytes differ) | 32-token path %.3fs (%.1f tok/s), %d-token path %.3fs (%.1f tok/s)\n",
                n_tok, bad_bufs ? "MISMATCH" : "bit-identical", bad_bufs, bad_bytes,
                t_old, n_tok / std::max(t_old, 1e-9), pf_nb, t_new, n_tok / std::max(t_new, 1e-9));
        reset_states();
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
        kvm.release(cur_slot, std::max(pos, n_pf));   // KV past this prompt is stale: give its pages back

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

        // Batched prefill for all tokens except the final one: large tensor-core chunks (--pf-batch) when there is
        // no MTP/DFlash, else chunks of up to PF_MAX_B=32.
        const bool use_big = pf_nb > 0 && !mtp.loaded && !dflash.loaded;
        if (pf_check && use_big && pos == 0 && n_pf > 1) pf_check_run(r_ids, r_vmap, req_vis, n_pf);
        while (pos + 1 < n_pf) {
            int limit = (n_pf - 1) - pos;
            if (sys_boundary > pos && sys_boundary < n_pf) limit = std::min(limit, sys_boundary - pos);
            int chunk = std::min(use_big ? pf_nb : PF_MAX_B, limit);
            kvm.ensure(cur_slot, pos + chunk);
            if (use_big) run_prefill_big(r_ids, r_vmap, req_vis, pos, chunk, pos + chunk, bp_next_len(pos + chunk, n_pf, sys_boundary));
            else run_prefill_chunk(r_ids, r_vmap, req_vis, pos, chunk, false);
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
            kvm.ensure(cur_slot, pos + 1);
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
                launch_lmhead_argmax(d_lm_head, V, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_logits, d_am_val, d_am_idx, d_token_id, stream);
            } else {
                int tid = r_ids[pos];
                upload_ple_for_token(tid);
                CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_token_id, &tid, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(exec_dec, stream));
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

        if (vq6_on) vq6.reset_stats();
        auto t_dec0 = std::chrono::steady_clock::now();
        int generated = 0;
        int mtp_total_drafts = 0, mtp_total_accepted = 0;
        if (!mtp.loaded && !dflash.loaded) {
            for (int step = 0; step < req_max_tok && pos < max_ctx; ++step) {
                if (next_tok == (int)hdr.eos_token_id || next_tok == im_end) break;
                emit_piece(next_tok);
                generated++;
                if (step + 1 < req_max_tok && pos < max_ctx) {
                    kvm.ensure(cur_slot, pos + 1);
                    upload_ple_for_token(next_tok);
                    CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaGraphLaunch(exec_dec, stream));
                    if (req_nvis == 0) kv_tokens.push_back(next_tok);
                    CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_token_id, 4, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (vq6_trace_fp) {
                        std::vector<int> tr(hdr.num_layers * Q4_TOPK), pr(hdr.num_layers * vq6.P, -1);
                        CUDA_CHECK(cudaMemcpy(tr.data(), d_vq6_trace, tr.size() * sizeof(int), cudaMemcpyDeviceToHost));
                        for (uint32_t l = 1; l < hdr.num_layers; ++l)
                            CUDA_CHECK(cudaMemcpy(pr.data() + l * vq6.P, vq6.layers[l].d_pred, vq6.P * sizeof(int), cudaMemcpyDeviceToHost));
                        fwrite(tr.data(), sizeof(int), tr.size(), vq6_trace_fp);
                        fwrite(pr.data(), sizeof(int), pr.size(), vq6_trace_fp);
                        fflush(vq6_trace_fp);
                    }
                    pos++;
                }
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
                launch_lmhead_batch_argmax(
                    B, d_lm_head, V, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc,
                    d_logits, dflash.d_lm_am_v, dflash.d_lm_am_i, d_am_val, d_am_idx, dflash.d_lm_toks, stream);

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
                    launch_lmhead_argmax(d_lm_head, V, d_cb4_i1, cb4_scale, (const int4*)d_x_i8, d_x_sc, d_logits, d_am_val, d_am_idx, d_token_id, stream);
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
            if (vq6_on) {
                unsigned long long st3[4]; vq6.read_stats(st3);
                double tot = (double)(st3[0] + st3[1] + st3[2]);
                double gen = std::max(1, generated - 1);
                double host_mb = 0; for (auto& ly : vq6.layers) host_mb += (double)(ly.gu.expert_bytes() + ly.dn.expert_bytes());
                double per_mb = host_mb / vq6.L / 1048576.0;
                fprintf(stderr, "\n[VQ6] decode expert hits: pinned %.1f%% | ring %.1f%% | host(zero-copy) %.1f%% | PCIe/token: %.1f MiB zero-copy + %.1f MiB prefetch | RSS %ld MiB",
                        100.0 * st3[0] / std::max(1.0, tot), 100.0 * st3[1] / std::max(1.0, tot), 100.0 * st3[2] / std::max(1.0, tot),
                        per_mb * (double)st3[2] / gen, per_mb * (double)st3[3] / gen, vq6_rss_kb("VmRSS:") / 1024);
                fprintf(stderr, " | peak RSS %ld MiB", vq6_rss_kb("VmHWM:") / 1024);
            }
            if (vq6_on && vq6.total_disk) fprintf(stderr, " | SSD-tier loads %llu", (unsigned long long)vq6.disk_loads.load());
            if (vq6_on) fprintf(stderr, " | process VRAM now %.0f MiB", (double)vq6_proc_vram_bytes() / 1048576.0);
            if (vq6.kvg) fprintf(stderr, "\n[VQ6 kv-grow] KV pages mapped %zu | elastic groups resident %d/%zu | evictions %llu, restores %llu | RSS %ld MiB",
                                 kvm.pages_mapped(), vq6.resident_groups(), vq6.egroups.size(), vq6.n_evict, vq6.n_restore, vq6_rss_kb("VmRSS:") / 1024);
            fprintf(stderr,
                    "\n\n[VortexQ Qwen4-35B-A3B] prompt=%zu tok (%.3fs, %.1f tok/s) | decode=%d tok (%.3fs, %.2f tok/s)\n",
                    r_ids.size(), pf_s, (double)r_ids.size() / std::max(pf_s, 1e-6),
                    generated, dec_s, (double)generated / std::max(dec_s, 1e-6));
        }
    };

    if (serve_mode) {
        // ------------------------------------------------------------------------------------------
        // Concurrent multi-slot server loop.
        //   stdin : "R <rid> <max_tokens> <nbytes> [<image path>]\n<prompt bytes>" (prompt already chat-templated;
        //           with an image, "<|image_pad|>" in the prompt marks where its tokens go)
        //           "X <rid>\n" cancel | "Q\n" status
        //   stdout: "S <rid> <slot> <reused_tokens> <restored> <n_prompt>" | "T <rid> <hex piece>" |
        //           "E <rid> <n_prompt> <n_gen> <prefill_s> <decode_s> <reused> <vis_ms>" | "F <rid> <reason>" | "Q <json>"
        // One active slot  -> that slot's own decode CUDA graph (bit-exact single-stream path + prefetch).
        // 2..N active slots -> one batched step: weights/experts read once for all rows.
        // KV (--kv-grow): every slot reserves the whole context as virtual addresses; physical pages come from one
        // shared budget (--kv-budget-tokens). A request is admitted only when its prompt + max_tokens fit the budget
        // (reservation), so a running request never runs out of pages. Idle slots are spilled (least recently used
        // first) to --spill-dir: KV of their tokens + DeltaNet/conv/PLE state + token list. A later prompt that starts
        // with a spilled token list restores it instead of prefilling it again. The first system turn (system prompt +
        // tools) is also checkpointed to disk, so new conversations with the same harness prompt skip its prefill.
        // ------------------------------------------------------------------------------------------
        std::vector<cudaGraphExec_t> exec_dec_s(num_slots, nullptr);
        for (int sidx = 0; sidx < num_slots; ++sidx) {
            bind_slot(sidx);
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            emit_forward(true, false);
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec_dec_s[sidx], g, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        bind_slot(0);
        std::unordered_map<unsigned, cudaGraphExec_t> exec_ms;   // batched step graph per active-slot set
        struct Req {
            bool active = false, prepared = false; long rid = -1; int max_tok = 0, n_pf = 0, pos = 0, next_tok = 0, gen = 0, phase = 0, reused = 0;
            int res_rows = 0, ckpt_b = -1, restored = 0, nvis = 0;
            double pf_ms_tok = 0;   // measured prefill cost (ms/token) of this request's last chunk
            int snap_at = -1;       // rollback snapshot position: the last <|im_start|> (-1: none, so n_pf - 1; -2: taken)
            std::string text, img;
            std::vector<int> ids, vmap, keys;   // keys: ids, with image tokens replaced by per-image hashed ids
            half* vis = nullptr; double vis_ms = 0;
            std::chrono::steady_clock::time_point t0, t_dec;
            double pf_s = 0;
            int sfx_steps = 0, sfx_draft = 0, sfx_acc = 0, sfx_fail = 0, sfx_kcur = 0;
        };
        std::vector<Req> sl(num_slots);
        std::vector<int> sfx_ids, sfx_vm;
        unsigned long long sfx_steps_all = 0, sfx_draft_all = 0, sfx_acc_all = 0;
        std::vector<std::vector<int>> proc(num_slots);   // keys already folded into each slot's state
        std::vector<long> last_used(num_slots, 0);
        std::deque<Req> queue;
        std::string inbuf;
        long tick = 0;
        bool eof = false;
        unsigned long long steps_single = 0, steps_batched = 0, rows_batched = 0;
        auto now = [] { return std::chrono::steady_clock::now(); };
        auto secs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double>(b - a).count();
        };
        // ---- KV budget (page rows; 0 = no --kv-grow, every slot owns its full KV) ----
        const int row_tokens = kv_grow ? (int)(vq6.gran / kvm.bpt) : max_ctx;
        auto rows_for = [&](int tokens) -> int { return kv_grow ? kvm.pages_for(tokens) : 0; };
        auto slot_rows = [&](int k) -> int {   // budget rows charged to slot k (active: its reservation)
            if (!kv_grow) return 0;
            return sl[k].active ? std::max(kvm.mapped[k], sl[k].res_rows) : kvm.mapped[k];
        };

        // ---- spill store ----
        // vq_ld rollback snapshots: the recurrent (DeltaNet/conv/PLE) state of a slot after its first n tokens, taken at
        // every prompt boundary (~63 MiB file). KV is position-major and never rewritten below the resume point, so a
        // snapshot lets a slot, a copy of a busy slot's KV, or a spilled conversation resume at n whenever its first n
        // tokens prefix a new prompt: retries, re-sent requests, branches and truncated replies no longer fall back to
        // the system-prompt checkpoint. Files are shared between a slot and its spill entries (shared_ptr).
        struct Snap {
            int n = 0; std::string path; int64_t hist[3] = {0, 0, 0}; size_t bytes = 0; size_t* acct = nullptr;
            ~Snap() { if (!path.empty()) unlink(path.c_str()); if (acct) *acct -= bytes; }
        };
        using SnapP = std::shared_ptr<Snap>;
        std::vector<std::vector<SnapP>> snaps(num_slots);
        struct SpillEnt { std::string path; std::vector<int> keys; int64_t hist[3]; size_t bytes; long used; bool prefix; std::vector<SnapP> snaps; };
        std::vector<SpillEnt> spills;
        size_t spill_bytes = 0, spill_cap = (size_t)std::max(0L, spill_cap_mb) << 20, spill_keep = (size_t)std::max(0L, spill_keep_free_mb) << 20;
        long spill_tick = 0, spill_seq = 0;
        unsigned long long n_spill = 0, n_restore = 0, n_ckpt = 0, n_ckpt_hit = 0, n_spill_skip = 0, n_drop = 0;
        unsigned long long n_snap = 0, n_rb = 0, n_cow = 0, n_part = 0;
        double t_spill = 0, t_restore = 0; size_t b_spill = 0, b_restore = 0;
        const size_t SPB = (size_t)16 << 20;   // pinned staging: 2 x 16 MiB, double buffered
        uint8_t* spb[2] = {nullptr, nullptr}; cudaEvent_t spe[2] = {nullptr, nullptr}; cudaStream_t sps = nullptr;
        uint8_t* sp_head = nullptr;
        const bool spill_on = !spill_dir.empty();
        if (spill_on) {
            mkdir(spill_dir.c_str(), 0700);
            struct stat sst{};
            if (stat(spill_dir.c_str(), &sst) != 0 || !S_ISDIR(sst.st_mode)) { fprintf(stderr, "[KV] cannot use --spill-dir %s\n", spill_dir.c_str()); return 1; }
            // Spill files belong to one engine run (one model, one binary): drop the previous run's files.
            if (DIR* d = opendir(spill_dir.c_str())) {
                while (dirent* de = readdir(d)) {
                    std::string n = de->d_name;
                    if (n.size() > 8 && n.rfind("vqs_", 0) == 0 && n.compare(n.size() - 4, 4, ".kvs") == 0) unlink((spill_dir + "/" + n).c_str());
                }
                closedir(d);
            }
            for (int i = 0; i < 2; ++i) { CUDA_CHECK(cudaHostAlloc(&spb[i], SPB, cudaHostAllocDefault)); CUDA_CHECK(cudaEventCreateWithFlags(&spe[i], cudaEventDisableTiming)); }
            CUDA_CHECK(cudaStreamCreateWithFlags(&sps, cudaStreamNonBlocking));
            sp_head = (uint8_t*)aligned_alloc(4096, 4096);
        }
        // Device sections of slot k's state after n tokens (KV entries are position-major: token t at t * 256 B).
        auto slot_sections = [&](int k, int n, std::vector<std::pair<uint8_t*, size_t>>& v, std::vector<char>* kvf = nullptr) {
            v.clear(); if (kvf) kvf->clear();
            for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                if (layers[l].is_full_attn) {
                    v.push_back({sa_k_q_base[l] + (size_t)k * SL_KQ, (size_t)n * Q4_SA_NKV * (Q4_SA_D / 2)});
                    v.push_back({sa_v_q_base[l] + (size_t)k * SL_KQ, (size_t)n * Q4_SA_NKV * (Q4_SA_D / 2)});
                    v.push_back({(uint8_t*)(sa_k_s_base[l] + (size_t)k * SL_KS), (size_t)n * Q4_SA_NKV * sizeof(half)});
                    v.push_back({(uint8_t*)(sa_v_s_base[l] + (size_t)k * SL_KS), (size_t)n * Q4_SA_NKV * sizeof(half)});
                    if (kvf) kvf->insert(kvf->end(), 4, 1);
                } else {
                    v.push_back({(uint8_t*)(la_state_base[l] + (size_t)k * SL_ST), SL_ST * sizeof(float)});
                    v.push_back({(uint8_t*)(la_conv_base[l] + (size_t)k * SL_CV), SL_CV * sizeof(float)});
                    if (kvf) kvf->insert(kvf->end(), 2, 0);
                }
            }
            v.push_back({(uint8_t*)(ple_conv_base + (size_t)k * SL_PLE), SL_PLE * sizeof(float)});
            if (kvf) kvf->push_back(0);
        };
        // The recurrent part only (what a rollback snapshot holds), in slot_sections order.
        auto state_sections = [&](int k, std::vector<std::pair<uint8_t*, size_t>>& v) {
            v.clear();
            for (uint32_t l = 0; l < hdr.num_layers; ++l)
                if (!layers[l].is_full_attn) {
                    v.push_back({(uint8_t*)(la_state_base[l] + (size_t)k * SL_ST), SL_ST * sizeof(float)});
                    v.push_back({(uint8_t*)(la_conv_base[l] + (size_t)k * SL_CV), SL_CV * sizeof(float)});
                }
            v.push_back({(uint8_t*)(ple_conv_base + (size_t)k * SL_PLE), SL_PLE * sizeof(float)});
        };
        struct Piece { uint8_t* dev; size_t n, padn; off_t off; };
        auto make_pieces = [&](const std::vector<std::pair<uint8_t*, size_t>>& secs, std::vector<Piece>& ps) -> size_t {
            ps.clear(); size_t off = 4096;   // 4 KiB header first
            for (auto& sc : secs)
                for (size_t done = 0; done < sc.second;) {
                    size_t n = std::min(SPB, sc.second - done), padn = (n + 4095) & ~(size_t)4095;
                    ps.push_back({sc.first + done, n, padn, (off_t)off}); off += padn; done += n;
                }
            return off;
        };
        auto pio = [](bool wr, int fd, uint8_t* b, size_t n, off_t off) -> bool {
            while (n) {
                ssize_t k = wr ? pwrite(fd, b, n, off) : pread(fd, b, n, off);
                if (k <= 0) { if (k < 0 && errno == EINTR) continue; return false; }
                b += k; n -= (size_t)k; off += k;
            }
            return true;
        };
        auto open_spill = [&](const std::string& path, bool wr, bool& direct) -> int {
            int fl = wr ? (O_WRONLY | O_CREAT | O_TRUNC) : O_RDONLY;
            int fd = open(path.c_str(), fl | O_DIRECT, 0600);
            direct = fd >= 0;
            if (fd < 0) fd = open(path.c_str(), fl, 0600);
            return fd;
        };
        auto disk_free = [&]() -> size_t { struct statvfs v{}; return statvfs(spill_dir.c_str(), &v) == 0 ? (size_t)v.f_bavail * v.f_frsize : 0; };
        auto drop_spill = [&](size_t i) { unlink(spills[i].path.c_str()); spill_bytes -= spills[i].bytes; spills.erase(spills.begin() + i); };
        // Make room for `need` bytes: delete least recently used files beyond the cap or the disk reserve.
        auto spill_room = [&](size_t need) -> bool {
            while (!spills.empty() && (spill_bytes + need > spill_cap || disk_free() < need + spill_keep)) {
                size_t v = 0;
                for (size_t i = 1; i < spills.size(); ++i) if (spills[i].used < spills[v].used) v = i;
                drop_spill(v); n_drop++;
            }
            return spill_bytes + need <= spill_cap && disk_free() >= need + spill_keep;
        };
        // Write the bound slot k's first n tokens (+ its recurrent state, which must be the state after exactly
        // those n tokens) to a new spill file. Device must be idle for slot k (callers synchronize first).
        auto spill_write = [&](int k, int n, bool prefix) -> bool {
            if (!spill_on || n <= 0) return false;
            for (auto& e : spills)
                if ((int)e.keys.size() == n && std::equal(e.keys.begin(), e.keys.end(), proc[k].begin())) {
                    e.used = ++spill_tick;
                    if (!prefix) for (auto& sn : snaps[k]) if (sn->n < n && std::find(e.snaps.begin(), e.snaps.end(), sn) == e.snaps.end()) e.snaps.push_back(sn);
                    return true;
                }
            auto t0 = now();
            std::vector<std::pair<uint8_t*, size_t>> sect; slot_sections(k, n, sect);
            std::vector<Piece> ps; size_t fsize = make_pieces(sect, ps);
            if (!spill_room(fsize)) { n_spill_skip++; fprintf(stderr, "[KV] spill skipped (cap %zu MiB / disk reserve): %d tokens\n", spill_cap >> 20, n); return false; }
            std::string path = spill_dir + "/vqs_" + std::to_string(getpid()) + "_" + std::to_string(++spill_seq) + ".kvs";
            bool direct = false; int fd = open_spill(path, true, direct);
            if (fd < 0) { perror("[KV] spill open"); return false; }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            memset(sp_head, 0, 4096);
            int64_t meta[8] = {0x31304b53564b5156LL /*VQKVSK01*/, n, prefix, hist[0], hist[1], hist[2], (int64_t)fsize, (int64_t)ps.size()};
            memcpy(sp_head, meta, sizeof(meta));
            bool ok = pio(true, fd, sp_head, 4096, 0);
            for (size_t i = 0; ok && i <= ps.size(); ++i) {
                if (i < ps.size()) {
                    int b = (int)(i & 1); const Piece& p = ps[i];
                    if (p.padn > p.n) memset(spb[b] + p.n, 0, p.padn - p.n);
                    CUDA_CHECK(cudaMemcpyAsync(spb[b], p.dev, p.n, cudaMemcpyDeviceToHost, sps));
                    CUDA_CHECK(cudaEventRecord(spe[b], sps));
                }
                if (i > 0) {
                    int b = (int)((i - 1) & 1); const Piece& p = ps[i - 1];
                    CUDA_CHECK(cudaEventSynchronize(spe[b]));
                    ok = pio(true, fd, spb[b], p.padn, p.off);
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(sps));
            if (ok && !direct) { fdatasync(fd); posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); }
            close(fd);
            if (!ok) { unlink(path.c_str()); fprintf(stderr, "[KV] spill write failed: %s\n", strerror(errno)); return false; }
            SpillEnt e; e.path = path; e.keys.assign(proc[k].begin(), proc[k].begin() + n);
            e.hist[0] = hist[0]; e.hist[1] = hist[1]; e.hist[2] = hist[2]; e.bytes = fsize; e.used = ++spill_tick; e.prefix = prefix;
            if (!prefix) for (auto& sn : snaps[k]) if (sn->n < n) e.snaps.push_back(sn);
            spills.push_back(std::move(e)); spill_bytes += fsize;
            double dt = secs(t0, now());
            if (prefix) n_ckpt++; else n_spill++;
            t_spill += dt; b_spill += fsize;
            fprintf(stderr, "[KV] %s slot %d: %d tokens, %.0f MiB in %.3f s (%.0f MiB/s) | store %zu files %.0f MiB\n",
                    prefix ? "checkpoint" : "spill", k, n, fsize / 1048576.0, dt, fsize / 1048576.0 / std::max(dt, 1e-6),
                    spills.size(), spill_bytes / 1048576.0);
            return true;
        };
        // Load spill entry ei into the bound slot k (pages mapped first). Conversation entries are deleted: the slot
        // now holds that state and will spill a longer one later. Checkpoints stay for other conversations.
        auto spill_restore = [&](size_t ei, int k) -> int {
            auto t0 = now();
            SpillEnt& e = spills[ei];
            int n = (int)e.keys.size();
            std::vector<std::pair<uint8_t*, size_t>> sect; slot_sections(k, n, sect);
            std::vector<Piece> ps; size_t fsize = make_pieces(sect, ps);
            bool direct = false; int fd = open_spill(e.path, false, direct);
            bool ok = fd >= 0 && fsize == e.bytes && pio(false, fd, sp_head, 4096, 0);
            if (ok) { int64_t meta[8]; memcpy(meta, sp_head, sizeof(meta)); ok = meta[0] == 0x31304b53564b5156LL && meta[1] == n; }
            if (ok) kvm.ensure(k, n);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (size_t i = 0; ok && i < ps.size(); ++i) {
                int b = (int)(i & 1); const Piece& p = ps[i];
                if (i >= 2) CUDA_CHECK(cudaEventSynchronize(spe[b]));
                ok = pio(false, fd, spb[b], p.padn, p.off);
                if (!ok) break;
                CUDA_CHECK(cudaMemcpyAsync(p.dev, spb[b], p.n, cudaMemcpyHostToDevice, sps));
                CUDA_CHECK(cudaEventRecord(spe[b], sps));
            }
            CUDA_CHECK(cudaStreamSynchronize(sps));
            if (fd >= 0) close(fd);
            if (!ok) { fprintf(stderr, "[KV] restore of %s failed; prefilling instead\n", e.path.c_str()); drop_spill(ei); return -1; }
            hist[0] = e.hist[0]; hist[1] = e.hist[1]; hist[2] = e.hist[2];
            proc[k] = e.keys;
            snaps[k] = e.prefix ? std::vector<SnapP>() : e.snaps;
            double dt = secs(t0, now());
            n_restore++; t_restore += dt; b_restore += fsize;
            if (e.prefix) { n_ckpt_hit++; e.used = ++spill_tick; }
            fprintf(stderr, "[KV] restore slot %d: %d tokens (%s), %.0f MiB in %.3f s (%.0f MiB/s)\n", k, n, e.prefix ? "checkpoint" : "conversation",
                    fsize / 1048576.0, dt, fsize / 1048576.0 / std::max(dt, 1e-6));
            if (!e.prefix) drop_spill(ei);
            return n;
        };
        // Free idle slot k: spill its conversation (if long enough), then give all its pages back.
        auto evict_slot = [&](int k) {
            if (sl[k].active) return;
            int n = (int)proc[k].size();
            if (n >= spill_min && spill_on) { bind_slot(k); spill_write(k, n, false); }
            proc[k].clear(); snaps[k].clear();
            kvm.release(k, 0);
        };
        // ---- vq_ld rollback snapshots ----
        // Read `want[i]` leading bytes of section i of file `path` (laid out by make_pieces(sect)) into the device.
        auto sect_read = [&](const std::string& path, const std::vector<std::pair<uint8_t*, size_t>>& sect,
                             const std::vector<size_t>& want, int64_t* meta8) -> bool {
            std::vector<Piece> ps; make_pieces(sect, ps);
            bool direct = false; int fd = open_spill(path, false, direct);
            bool ok = fd >= 0 && pio(false, fd, sp_head, 4096, 0);
            if (ok && meta8) memcpy(meta8, sp_head, 64);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            size_t pi = 0; int b = 0; bool busy[2] = {false, false};
            for (size_t si = 0; ok && si < sect.size(); ++si)
                for (size_t done = 0; ok && done < sect[si].second;) {
                    const Piece& p = ps[pi++]; size_t start = done; done += p.n;
                    if (start >= want[si]) continue;
                    size_t need = std::min(p.n, want[si] - start), rd = (need + 4095) & ~(size_t)4095;
                    if (busy[b]) CUDA_CHECK(cudaEventSynchronize(spe[b]));
                    ok = pio(false, fd, spb[b], rd, p.off);
                    if (!ok) break;
                    CUDA_CHECK(cudaMemcpyAsync(p.dev, spb[b], need, cudaMemcpyHostToDevice, sps));
                    CUDA_CHECK(cudaEventRecord(spe[b], sps)); busy[b] = true; b ^= 1;
                }
            CUDA_CHECK(cudaStreamSynchronize(sps));
            if (fd >= 0) close(fd);
            return ok;
        };
        // Snapshot the bound slot k's recurrent state (after its proc[k].size() tokens). Device idle for slot k.
        double t_snap = 0;
        auto snap_take = [&](int k) {
            const int n = (int)proc[k].size();
            if (!spill_on || rb_keep <= 0 || n < rb_min) return;
            if (!snaps[k].empty() && snaps[k].back()->n >= n) return;
            auto t0 = now();
            std::vector<std::pair<uint8_t*, size_t>> sect; state_sections(k, sect);
            std::vector<Piece> ps; size_t fsize = make_pieces(sect, ps);
            if (!spill_room(fsize)) { n_spill_skip++; return; }
            std::string path = spill_dir + "/vqs_" + std::to_string(getpid()) + "_r" + std::to_string(++spill_seq) + ".kvs";
            bool direct = false; int fd = open_spill(path, true, direct);
            if (fd < 0) return;
            CUDA_CHECK(cudaStreamSynchronize(stream));
            memset(sp_head, 0, 4096);
            int64_t meta[8] = {0x31304e53564b5156LL /*VQKVSN01*/, n, 2, hist[0], hist[1], hist[2], (int64_t)fsize, (int64_t)ps.size()};
            memcpy(sp_head, meta, sizeof(meta));
            bool ok = pio(true, fd, sp_head, 4096, 0);
            for (size_t i = 0; ok && i <= ps.size(); ++i) {
                if (i < ps.size()) {
                    int b = (int)(i & 1); const Piece& p = ps[i];
                    if (p.padn > p.n) memset(spb[b] + p.n, 0, p.padn - p.n);
                    CUDA_CHECK(cudaMemcpyAsync(spb[b], p.dev, p.n, cudaMemcpyDeviceToHost, sps));
                    CUDA_CHECK(cudaEventRecord(spe[b], sps));
                }
                if (i > 0) {
                    int b = (int)((i - 1) & 1); const Piece& p = ps[i - 1];
                    CUDA_CHECK(cudaEventSynchronize(spe[b]));
                    ok = pio(true, fd, spb[b], p.padn, p.off);
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(sps));
            if (ok && !direct) { fdatasync(fd); posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); }
            close(fd);
            if (!ok) { unlink(path.c_str()); return; }
            auto sn = std::make_shared<Snap>();
            sn->n = n; sn->path = path; sn->hist[0] = hist[0]; sn->hist[1] = hist[1]; sn->hist[2] = hist[2];
            sn->bytes = fsize; sn->acct = &spill_bytes; spill_bytes += fsize;
            snaps[k].push_back(sn);
            while ((int)snaps[k].size() > rb_keep) snaps[k].erase(snaps[k].begin());
            double dt = secs(t0, now());
            n_snap++; t_snap += dt;
            fprintf(stderr, "[KV] snapshot slot %d: state at %d tokens, %.0f MiB in %.3f s | store %.0f MiB\n", k, n,
                    fsize / 1048576.0, dt, spill_bytes / 1048576.0);
        };
        // Load snapshot sn into the bound slot k's recurrent state.
        auto snap_load = [&](int k, const SnapP& sn) -> bool {
            std::vector<std::pair<uint8_t*, size_t>> sect; state_sections(k, sect);
            std::vector<size_t> want(sect.size()); for (size_t i = 0; i < sect.size(); ++i) want[i] = sect[i].second;
            int64_t meta[8] = {0};
            bool ok = sect_read(sn->path, sect, want, meta) && meta[0] == 0x31304e53564b5156LL && meta[1] == sn->n;
            if (ok) { hist[0] = sn->hist[0]; hist[1] = sn->hist[1]; hist[2] = sn->hist[2]; }
            else fprintf(stderr, "[KV] snapshot %s unreadable\n", sn->path.c_str());
            return ok;
        };
        auto keep_snaps_upto = [&](std::vector<SnapP>& v, int n) {
            v.erase(std::remove_if(v.begin(), v.end(), [&](const SnapP& x) { return x->n > n; }), v.end());
        };
        // Copy-on-write: KV of the first sn->n tokens of slot src (busy or idle) + snapshot state into the bound slot T.
        auto slot_copy_at = [&](int src, int T, const SnapP& sn) -> int {
            auto t0 = now();
            const int u = sn->n;
            kvm.ensure(T, u);
            for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                if (!layers[l].is_full_attn) continue;
                const size_t bq = (size_t)u * Q4_SA_NKV * (Q4_SA_D / 2), bs = (size_t)u * Q4_SA_NKV * sizeof(half);
                CUDA_CHECK(cudaMemcpyAsync(sa_k_q_base[l] + (size_t)T * SL_KQ, sa_k_q_base[l] + (size_t)src * SL_KQ, bq, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(sa_v_q_base[l] + (size_t)T * SL_KQ, sa_v_q_base[l] + (size_t)src * SL_KQ, bq, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(sa_k_s_base[l] + (size_t)T * SL_KS, sa_k_s_base[l] + (size_t)src * SL_KS, bs, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(sa_v_s_base[l] + (size_t)T * SL_KS, sa_v_s_base[l] + (size_t)src * SL_KS, bs, cudaMemcpyDeviceToDevice, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (!snap_load(T, sn)) return -1;
            proc[T].assign(proc[src].begin(), proc[src].begin() + u);
            snaps[T] = snaps[src]; keep_snaps_upto(snaps[T], u);
            n_cow++;
            fprintf(stderr, "[KV] copy slot %d -> %d: %d tokens (KV copy + snapshot) in %.3f s\n", src, T, u, secs(t0, now()));
            return u;
        };
        // Restore the first sn->n tokens of spilled conversation ei (KV prefix from its file + snapshot state) into the
        // bound slot k. The entry stays: its full conversation may still be continued.
        auto spill_restore_at = [&](size_t ei, int k, const SnapP& sn) -> int {
            auto t0 = now();
            SpillEnt& e = spills[ei];
            const int n = (int)e.keys.size(), u = sn->n;
            std::vector<std::pair<uint8_t*, size_t>> sect; std::vector<char> kvf;
            slot_sections(k, n, sect, &kvf);
            std::vector<size_t> want(sect.size());
            for (size_t i = 0; i < sect.size(); ++i) want[i] = kvf[i] ? sect[i].second / (size_t)n * (size_t)u : 0;
            kvm.ensure(k, u + 16);   // reads are rounded up to 4 KiB (16 tokens of K/V)
            int64_t meta[8] = {0};
            bool ok = sect_read(e.path, sect, want, meta) && meta[1] == n;
            if (ok) ok = snap_load(k, sn);
            if (!ok) { fprintf(stderr, "[KV] partial restore of %s failed; prefilling instead\n", e.path.c_str()); return -1; }
            proc[k].assign(e.keys.begin(), e.keys.begin() + u);
            snaps[k] = e.snaps; keep_snaps_upto(snaps[k], u);
            e.used = ++spill_tick;
            n_part++; n_restore++;
            fprintf(stderr, "[KV] restore slot %d: %d of %d tokens (conversation + snapshot) in %.3f s\n", k, u, n, secs(t0, now()));
            return u;
        };

        auto emit_tok = [&](long rid, int tid) {
            std::string piece = tok.decode_token(tid);
            fprintf(stdout, "T %ld ", rid);
            for (unsigned char c : piece) fprintf(stdout, "%02x", c);
            fputc('\n', stdout);
        };
        auto finish = [&](int sidx) {
            Req& r = sl[sidx];
            double dec_s = r.phase == 1 ? secs(r.t_dec, now()) : 0.0;
            fprintf(stdout, "E %ld %d %d %.4f %.4f %d %.2f\n", r.rid, r.n_pf, r.gen, r.pf_s, dec_s, r.reused, r.vis_ms);
            if (sfx_k > 0)
                fprintf(stderr, "[SFX] rid %ld: gen %d in %.2f s (%.1f tok/s) | verify steps %d, drafted %d, accepted %d (%.1f%%), rejected-at-0 %d\n",
                        r.rid, r.gen, dec_s, dec_s > 0 ? r.gen / dec_s : 0.0, r.sfx_steps, r.sfx_draft, r.sfx_acc,
                        100.0 * r.sfx_acc / std::max(r.sfx_draft, 1), r.sfx_fail);
            if (sfx_prof) {
                fprintf(stderr, "[SFX prof] ms total: snapshot %.1f | verify fwd %.1f | lm_head %.1f | rollback+replay %.1f\n", sfx_t[0], sfx_t[1], sfx_t[2], sfx_t[3]);
                for (int b = 1; b <= 32; ++b) if (sfx_tn[b]) fprintf(stderr, "[SFX prof] B=%d: %ld verifies, %.2f ms avg fwd\n", b, sfx_tn[b], sfx_tb[b] / sfx_tn[b]);
                for (int i = 0; i < 4; ++i) sfx_t[i] = 0;
                for (int b = 0; b <= 32; ++b) { sfx_tn[b] = 0; sfx_tb[b] = 0; }
                if (sfx_prof_on) { cudaProfilerStop(); }
            }
            if (r.vis) { cudaFree(r.vis); r.vis = nullptr; }
            r.active = false;
            last_used[sidx] = ++tick;
        };
        // Tokenize (and encode the image) when the request reaches the head of the queue.
        auto prepare = [&](Req& r) -> bool {
            r.prepared = true;
            uint32_t ih = 2166136261u;
            if (!r.img.empty() && r.img != "-" && vision.loaded) {
                auto tv = now();
                if (vision.encode_image(r.img, max_edge, &r.vis, &r.nvis, stream)) {
                    r.vis_ms = secs(tv, now()) * 1000.0;
                    if (FILE* f = fopen(r.img.c_str(), "rb")) {   // image identity for prefix matching
                        unsigned char b[65536]; size_t k;
                        while ((k = fread(b, 1, sizeof(b), f)) > 0) for (size_t i = 0; i < k; ++i) { ih ^= b[i]; ih *= 16777619u; }
                        fclose(f);
                    }
                } else { r.vis = nullptr; r.nvis = 0; }
            }
            auto ptok = [&](int id, int vi) { r.ids.push_back(id); r.vmap.push_back(vi); r.keys.push_back(vi < 0 ? id : -1 - (int)((ih * 2654435761u + (uint32_t)vi) & 0x3fffffff)); };
            auto pstr = [&](const std::string& s) { for (int id : tok.encode(s)) ptok(id, -1); };
            auto pvis = [&]() { ptok(vis_start, -1); for (int v = 0; v < r.nvis; ++v) ptok(img_pad, v); ptok(vis_end, -1); };
            const std::string pad_tag = "<|image_pad|>";
            size_t pp = r.nvis > 0 ? r.text.find(pad_tag) : std::string::npos;
            if (r.nvis > 0 && pp != std::string::npos) { pstr(r.text.substr(0, pp)); pvis(); pstr(r.text.substr(pp + pad_tag.size())); }
            else { if (r.nvis > 0) pvis(); pstr(r.text); }
            std::string().swap(r.text);
            if (r.ids.empty()) ptok(im_start >= 0 ? im_start : 0, -1);
            if ((int)r.ids.size() >= max_ctx) {
                fprintf(stdout, "F %ld context_exceeded %zu %d\n", r.rid, r.ids.size(), max_ctx);
                if (r.vis) { cudaFree(r.vis); r.vis = nullptr; }
                return false;
            }
            r.n_pf = (int)r.ids.size();
            r.max_tok = std::max(1, std::min(r.max_tok, max_ctx - r.n_pf));
            return true;
        };
        auto parse_input = [&]() {
            while (true) {
                size_t nl = inbuf.find('\n');
                if (nl == std::string::npos) return;
                std::string line = inbuf.substr(0, nl);
                if (line.rfind("R ", 0) == 0) {
                    long rid = 0; int mt = 0; size_t nb = 0; int used = 0;
                    if (sscanf(line.c_str() + 2, "%ld %d %zu%n", &rid, &mt, &nb, &used) != 3) { inbuf.erase(0, nl + 1); continue; }
                    if (inbuf.size() < nl + 1 + nb) return;   // wait for the full prompt
                    Req r; r.rid = rid; r.max_tok = std::max(1, mt);
                    std::string img = line.substr(2 + used);
                    while (!img.empty() && img.front() == ' ') img.erase(0, 1);
                    r.img = img;
                    r.text = inbuf.substr(nl + 1, nb);
                    r.t0 = now();
                    queue.push_back(std::move(r));
                    inbuf.erase(0, nl + 1 + nb);
                } else if (line.rfind("X ", 0) == 0) {
                    long rid = atol(line.c_str() + 2);
                    for (auto it = queue.begin(); it != queue.end(); ++it)
                        if (it->rid == rid) { if (it->vis) cudaFree(it->vis); queue.erase(it); fprintf(stdout, "E %ld 0 0 0 0 0 0\n", rid); break; }
                    for (int k = 0; k < num_slots; ++k) if (sl[k].active && sl[k].rid == rid) finish(k);
                    inbuf.erase(0, nl + 1);
                } else if (line == "Z") {   // spill + free every idle slot (ops/test hook)
                    for (int k = 0; k < num_slots; ++k) if (!sl[k].active && (kv_grow ? kvm.mapped[k] > 0 : !proc[k].empty())) evict_slot(k);
                    fprintf(stdout, "Z %zu\n", spills.size()); fflush(stdout);
                    inbuf.erase(0, nl + 1);
                } else if (line == "Q") {
                    size_t mapped_rows = 0, res_rows = 0; for (int k = 0; k < num_slots; ++k) { mapped_rows += kv_grow ? kvm.mapped[k] : 0; res_rows += slot_rows(k); }
                    std::string js = "{\"slots\":[";
                    for (int k = 0; k < num_slots; ++k) {
                        const Req& r = sl[k];
                        char b[320];
                        snprintf(b, sizeof(b), "%s{\"slot\":%d,\"state\":\"%s\",\"rid\":%ld,\"tokens\":%zu,\"kv_tokens\":%ld,\"reserved_tokens\":%ld}",
                                 k ? "," : "", k, r.active ? (r.phase ? "decode" : "prefill") : (proc[k].empty() ? "empty" : "idle"),
                                 r.active ? r.rid : -1L, proc[k].size(), kv_grow ? (long)kvm.mapped[k] * row_tokens : (long)max_ctx,
                                 (long)slot_rows(k) * row_tokens);
                        js += b;
                    }
                    char b[1400];
                    snprintf(b, sizeof(b), "],\"queue\":%zu,\"kv_budget_tokens\":%ld,\"kv_mapped_tokens\":%ld,\"kv_charged_tokens\":%ld,\"kv_page_tokens\":%d,"
                             "\"kv_bytes_per_token\":%d,\"elastic_groups_resident\":%d,\"elastic_groups\":%zu,\"vram_mib\":%.0f,"
                             "\"spill\":{\"dir\":\"%s\",\"files\":%zu,\"mib\":%.0f,\"cap_mib\":%zu,\"spills\":%llu,\"checkpoints\":%llu,\"restores\":%llu,"
                             "\"checkpoint_hits\":%llu,\"skipped\":%llu,\"dropped\":%llu,\"spill_mib_s\":%.0f,\"restore_mib_s\":%.0f,"
                             "\"snapshots\":%llu,\"rollbacks\":%llu,\"copies\":%llu,\"partial_restores\":%llu},"
                             "\"steps_single\":%llu,\"steps_batched\":%llu}",
                             queue.size(), kv_grow ? (long)kv_budget_rows * row_tokens : (long)num_slots * max_ctx,
                             (long)mapped_rows * row_tokens, (long)res_rows * row_tokens, row_tokens,
                             Q4_SA_NKV * (Q4_SA_D / 2 + 2) * 2 * 10, vq6.kvg ? vq6.resident_groups() : 0, vq6.egroups.size(),
                             (double)vq6_proc_vram_bytes() / 1048576.0, spill_dir.c_str(), spills.size(), spill_bytes / 1048576.0, spill_cap >> 20,
                             n_spill, n_ckpt, n_restore, n_ckpt_hit, n_spill_skip, n_drop,
                             t_spill > 0 ? b_spill / 1048576.0 / t_spill : 0.0, t_restore > 0 ? b_restore / 1048576.0 / t_restore : 0.0,
                             n_snap, n_rb, n_cow, n_part,
                             steps_single, steps_batched);
                    js += b;
                    fprintf(stdout, "Q %s\n", js.c_str());
                    fflush(stdout);
                    inbuf.erase(0, nl + 1);
                } else {
                    inbuf.erase(0, nl + 1);
                }
            }
        };
        // Longest common prefix of a with q's keys, capped at n_pf - 1 (the last prompt token always runs).
        auto lcp_len = [](const std::vector<int>& a, const Req& q) -> int {
            const int m = (int)std::min(a.size(), (size_t)std::max(0, std::min(q.n_pf - 1, (int)q.keys.size())));
            int i = 0; while (i < m && a[i] == q.keys[i]) ++i;
            return i;
        };
        auto best_snap = [](const std::vector<SnapP>& v, int lim) -> SnapP {
            SnapP b; for (auto& x : v) if (x->n <= lim && (!b || x->n > b->n)) b = x; return b;
        };
        // Admit the head of the queue if a slot and the KV budget allow it. Returns false when it has to wait.
        // Source of the reused prefix, longest first (ties: cheapest):
        //   0 idle slot whose whole content prefixes the prompt (continue in place)
        //   1 a slot's rollback snapshot within the common prefix (idle: roll back in place, or copy into an empty
        //     slot; busy: copy its KV, copy-on-write)
        //   2 spilled conversation or checkpoint whose whole content prefixes the prompt
        //   3 spilled conversation's snapshot within the common prefix (KV prefix from the file + snapshot)
        auto admit_one = [&]() -> bool {
            Req& q = queue.front();
            if (!q.prepared && !prepare(q)) { queue.pop_front(); return true; }
            int kind = -1, src = -1, reuse = 0, best_lcp = 0, lcp_src = -1; SnapP ssn; std::string spath;
            auto consider = [&](int kd, int sk, const std::string& sp, int len, const SnapP& sn) {
                bool better = len > reuse || (len == reuse && len > 0 && kd < kind) ||
                              (len == reuse && len > 0 && kd == 0 && kind == 0 && last_used[sk] > last_used[src]);
                if (better) { kind = kd; src = sk; spath = sp; reuse = len; ssn = sn; }
            };
            for (int k = 0; k < num_slots; ++k) {
                if (proc[k].empty()) continue;
                int L = lcp_len(proc[k], q);
                if (L > best_lcp) { best_lcp = L; lcp_src = k; }
                if (!sl[k].active && L == (int)proc[k].size()) consider(0, k, "", L, nullptr);
                else if (SnapP sn = best_snap(snaps[k], L)) consider(1, k, "", sn->n, sn);
            }
            for (size_t i = 0; i < spills.size(); ++i) {
                int L = lcp_len(spills[i].keys, q);
                if (L > best_lcp) { best_lcp = L; lcp_src = 100 + (int)i; }
                if (L == (int)spills[i].keys.size()) consider(2, -1, spills[i].path, L, nullptr);
                else if (SnapP sn = best_snap(spills[i].snaps, L)) consider(3, -1, spills[i].path, sn->n, sn);
            }
            auto find_spill = [&](const std::string& path) -> int {
                for (size_t i = 0; i < spills.size(); ++i) if (spills[i].path == path) return (int)i;
                return -1;
            };
            if (kind >= 2) { int i = find_spill(spath); if (i >= 0) spills[i].used = ++spill_tick; }   // not the LRU victim
            // Target slot: an empty slot, else the least recently used idle one (never the copy source).
            auto pick_free = [&](int avoid) -> int {
                int t = -1;
                for (int k = 0; k < num_slots; ++k) {
                    if (sl[k].active || k == avoid) continue;
                    if (t < 0) { t = k; continue; }
                    bool ek = proc[k].empty(), et = proc[t].empty();
                    if ((ek && !et) || (ek == et && last_used[k] < last_used[t])) t = k;
                }
                return t;
            };
            int T = -1, keep = -1;   // keep: idle copy source that must not be evicted during this admission
            if (kind == 0) T = src;
            else if (kind == 1) {
                int f = pick_free(src);
                if (sl[src].active) T = f;
                else if (f >= 0 && proc[f].empty()) { T = f; keep = src; }
                else T = src;
            } else T = pick_free(-1);
            if (T < 0) return false;   // every slot is generating
            const int need = rows_for(std::min(q.n_pf + q.max_tok, max_ctx));
            // ctx256 fix: copying an idle slot's snapshot into an empty slot keeps the source charged. If running
            // requests + the source + the new reservation exceed the budget (long contexts, ctx > budget / 2), the
            // admission could never succeed and blocked the queue forever. Roll back in place in the source instead.
            if (kv_grow && kind == 1 && keep >= 0) {
                long pinned = 0;
                for (int k = 0; k < num_slots; ++k) if (k != T && k != keep && sl[k].active) pinned += slot_rows(k);
                if (pinned + slot_rows(keep) + need > kv_budget_rows) { T = keep; keep = -1; }
            }
            if (kv_grow) {
                while (true) {
                    long used = 0; for (int k = 0; k < num_slots; ++k) if (k != T) used += slot_rows(k);
                    if (used + need <= kv_budget_rows) break;
                    int v = -1;
                    for (int k = 0; k < num_slots; ++k)
                        if (k != T && k != keep && !sl[k].active && kvm.mapped[k] > 0 && (v < 0 || last_used[k] < last_used[v])) v = k;
                    if (v < 0) return false;   // the budget is held by running requests: wait for one to finish
                    evict_slot(v);
                }
            }
            Req r = std::move(queue.front()); queue.pop_front();
            int start = 0; const char* via = "prefill";
            if (kind == 0) { bind_slot(T); start = reuse; via = "slot"; }
            else if (kind == 1 && T == src) {   // roll the idle slot back; its longer conversation goes to disk first
                if ((int)proc[T].size() - reuse >= spill_min && spill_on) { bind_slot(T); spill_write(T, (int)proc[T].size(), false); }
                bind_slot(T);
                if (snap_load(T, ssn)) { proc[T].resize(reuse); keep_snaps_upto(snaps[T], reuse); start = reuse; via = "rollback"; n_rb++; }
            } else {
                if (!proc[T].empty()) {
                    int ei = kind >= 2 ? find_spill(spath) : -1;
                    bool sub = ei >= 0 && proc[T].size() <= spills[ei].keys.size() &&
                               std::equal(proc[T].begin(), proc[T].end(), spills[ei].keys.begin());
                    if (sub) { proc[T].clear(); snaps[T].clear(); } else evict_slot(T);   // keep T's old conversation on disk
                }
                bind_slot(T);
                if (kind == 1) { int n = slot_copy_at(src, T, ssn); if (n > 0) { start = n; via = "copy"; } }
                else if (kind >= 2) {
                    int ei = find_spill(spath);
                    if (ei >= 0) {
                        bool ck = spills[ei].prefix;
                        int n = kind == 2 ? spill_restore((size_t)ei, T) : spill_restore_at((size_t)ei, T, ssn);
                        if (n > 0) { start = n; r.restored = 1; via = kind == 3 ? "spill+snapshot" : ck ? "checkpoint" : "spill"; }
                    }
                }
            }
            if (start == 0) { reset_states(); proc[T].clear(); snaps[T].clear(); }
            else keep_snaps_upto(snaps[T], start);
            fprintf(stderr, "[KV] admit %ld: prompt %d -> slot %d, reuse %d via %s | longest common prefix %d (%s %d)\n",
                    r.rid, r.n_pf, T, start, via, best_lcp, lcp_src >= 100 ? "spill" : "slot", lcp_src >= 100 ? lcp_src - 100 : lcp_src);
            r.pos = start; r.reused = start;
            kvm.release(T, r.n_pf);   // KV past the new prompt is stale
            r.res_rows = need;
            // Checkpoint the first system turn (system prompt + tools) once, if this prefill passes through it.
            r.ckpt_b = -1;
            if (spill_on && ckpt_min > 0 && im_end >= 0) {
                int b = -1;
                for (int k = 0; k + 1 < r.n_pf; ++k) if (r.ids[k] == im_end) { b = k + 1; break; }
                if (b >= ckpt_min && b < r.n_pf - 1 && b > r.pos) {
                    bool have = false;
                    for (auto& e : spills) if ((int)e.keys.size() == b && std::equal(e.keys.begin(), e.keys.end(), r.keys.begin())) { have = true; break; }
                    if (!have) r.ckpt_b = b;
                }
            }
            // Snapshot right before the generation prompt: a retry, a re-sent request, a reply cut by `stop` and a
            // branch that appends another message to the same history all share the tokens up to that point.
            r.snap_at = -1;
            if (spill_on && rb_keep > 0 && im_start >= 0)
                for (int k = r.n_pf - 2; k > r.pos; --k) if (r.ids[k] == im_start) { if (k >= rb_min) r.snap_at = k; break; }
            r.active = true; r.phase = 0;
            fprintf(stdout, "S %ld %d %d %d %d\n", r.rid, T, r.reused, r.restored, r.n_pf);
            sl[T] = std::move(r);
            return true;
        };
        if (!bench_decode.empty()) {
            // vq_ld decode benchmark: time decode steps of 1 and --bench-streams slots whose KV holds N (zeroed)
            // tokens. Attention cost does not depend on KV values, so this measures the long-context decode rate
            // without minutes of prefill. Real tokens drive the MoE routing and n-gram rows.
            std::vector<int> bpos; { size_t a = 0; while (a < bench_decode.size()) { size_t c = bench_decode.find(',', a); if (c == std::string::npos) c = bench_decode.size(); bpos.push_back(atoi(bench_decode.substr(a, c - a).c_str())); a = c + 1; } }
            std::vector<int> src = tok.encode("Here is a long technical report about distributed systems, caching, consensus protocols, storage engines, "
                                              "network failures and the practical trade-offs engineers make when they build reliable services at scale. ");
            auto zero_kv = [&](int k, int n) {
                for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                    if (!layers[l].is_full_attn) continue;
                    CUDA_CHECK(cudaMemsetAsync(sa_k_q_base[l] + (size_t)k * SL_KQ, 0x88, (size_t)n * Q4_SA_NKV * (Q4_SA_D / 2), stream));
                    CUDA_CHECK(cudaMemsetAsync(sa_v_q_base[l] + (size_t)k * SL_KQ, 0x88, (size_t)n * Q4_SA_NKV * (Q4_SA_D / 2), stream));
                    CUDA_CHECK(cudaMemsetAsync(sa_k_s_base[l] + (size_t)k * SL_KS, 0, (size_t)n * Q4_SA_NKV * sizeof(half), stream));
                    CUDA_CHECK(cudaMemsetAsync(sa_v_s_base[l] + (size_t)k * SL_KS, 0, (size_t)n * Q4_SA_NKV * sizeof(half), stream));
                }
            };
            for (int N : bpos) {
                for (int B : {1, bench_streams}) {
                    if (B < 1 || B > num_slots || N + bench_steps + 8 >= max_ctx) continue;
                    for (int b = 0; b < B; ++b) { kvm.ensure(b, N + bench_steps + 8); zero_kv(b, N + bench_steps + 8); bind_slot(b); reset_states(); }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<int> pos(B, N), nt(B);
                    for (int b = 0; b < B; ++b) nt[b] = src[(b * 7) % src.size()];
                    int si = 0;
                    auto step = [&]() {
                        if (B == 1) {
                            bind_slot(0);
                            int tid = src[si++ % src.size()];
                            upload_ple_for_token(tid);
                            CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos[0], 4, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(d_token_id, &tid, 4, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaGraphLaunch(exec_dec_s[0], stream));
                            CUDA_CHECK(cudaMemcpyAsync(&nt[0], d_token_id, 4, cudaMemcpyDeviceToHost, stream));
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                            pos[0]++;
                        } else {
                            std::vector<int> toks(B), vm(B, -1), grp(B), outt(B);
                            for (int b = 0; b < B; ++b) { toks[b] = src[(si + 13 * b) % src.size()]; grp[b] = b; }
                            si++;
                            run_prefill_chunk(toks, vm, nullptr, 0, B, false, grp.data(), pos.data(), 1);
                            run_prefill_chunk(toks, vm, nullptr, 0, B, false, grp.data(), pos.data(), 2);
                            CUDA_CHECK(cudaMemcpyAsync(outt.data(), d_ms_tok, B * sizeof(int), cudaMemcpyDeviceToHost, stream));
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                            for (int b = 0; b < B; ++b) pos[b]++;
                        }
                    };
                    for (int i = 0; i < 6; ++i) step();
                    auto t0 = now();
                    for (int i = 0; i < bench_steps; ++i) step();
                    double dt = secs(t0, now());
                    fprintf(stderr, "[BENCH] decode at %d tokens, %d stream%s: %.2f ms/step | %.1f tok/s per stream | %.1f tok/s total%s\n",
                            N, B, B > 1 ? "s" : "", dt * 1000.0 / bench_steps, bench_steps / dt, B * bench_steps / dt,
                            g_fd_old ? " (old attention)" : "");
                    for (int b = 0; b < B; ++b) kvm.release(b, 0);
                }
            }
            fflush(stderr);
            return 0;
        }
        if (kv_grow)
            fprintf(stderr, "[KV] %d slots x %d ctx | KV budget %ld tokens (%d page rows of %d tokens, %.0f MiB) | spill %s (cap %zu MiB)\n",
                    num_slots, max_ctx, (long)kv_budget_rows * row_tokens, kv_budget_rows, row_tokens,
                    (double)kv_budget_rows * kvm.bufs.size() * vq6.gran / 1048576.0, spill_on ? spill_dir.c_str() : "off", spill_cap >> 20);
        fprintf(stdout, "READY %.2f %.2f %d %d %ld\n", (double)vq6_proc_vram_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)total_b / (1024.0 * 1024.0 * 1024.0), num_slots, max_ctx, kv_grow ? (long)kv_budget_rows * row_tokens : (long)num_slots * max_ctx);
        fflush(stdout);
        int rr = 0;
        while (true) {
            bool busy = !queue.empty();
            for (auto& r : sl) busy |= r.active;
            if (!busy && eof) break;
            if (!eof) {
                fd_set fds; FD_ZERO(&fds); FD_SET(0, &fds);
                timeval tv{0, 0};
                int rs = select(1, &fds, nullptr, nullptr, busy ? &tv : nullptr);
                if (rs > 0) {
                    char buf[1 << 16];
                    ssize_t n = read(0, buf, sizeof(buf));
                    if (n <= 0) eof = true; else inbuf.append(buf, (size_t)n);
                }
                parse_input();
            }
            while (!queue.empty() && admit_one()) {}
            bool any_dec = false;
            for (auto& r : sl) any_dec |= r.active && r.phase == 1;
            // One prefill chunk for one prefilling slot (round-robin), interleaved with decode steps. While other
            // slots are decoding the chunk is capped (--pf-chunk-busy) so their token rate does not stall.
            for (int k = 0; k < num_slots; ++k) {
                int sidx = (rr + k) % num_slots;
                Req& r = sl[sidx];
                if (!r.active || r.phase != 0) continue;
                bind_slot(sidx);
                if (r.pos + 1 < r.n_pf) {
                    const bool use_big = pf_nb > 0 && !mtp.loaded && !dflash.loaded;
                    int cmax = use_big ? (any_dec ? std::min(pf_nb, pf_chunk_busy) : pf_nb) : PF_MAX_B;
                    // While other slots decode, size the chunk so it takes about --pf-busy-ms (cost measured on the
                    // previous chunk; attention makes it grow with the position), so their token rate stays usable.
                    if (use_big && any_dec && pf_busy_ms > 0 && r.pf_ms_tok > 0)
                        cmax = std::max(32, std::min(pf_nb, (int)(pf_busy_ms / r.pf_ms_tok) / 32 * 32));
                    int lim = r.n_pf - 1 - r.pos;
                    if (r.ckpt_b > r.pos) lim = std::min(lim, r.ckpt_b - r.pos);
                    if (r.snap_at > r.pos) lim = std::min(lim, r.snap_at - r.pos);
                    int chunk = std::min(cmax, lim);
                    kvm.ensure(sidx, r.pos + chunk);
                    auto tc0 = now();
                    if (use_big) {
                        int nx = r.pos + chunk, nl2 = std::min(cmax, r.n_pf - 1 - nx);
                        if (r.ckpt_b > nx) nl2 = std::min(nl2, r.ckpt_b - nx);
                        if (r.snap_at > nx) nl2 = std::min(nl2, r.snap_at - nx);
                        run_prefill_big(r.ids, r.vmap, r.vis, r.pos, chunk, nx, std::max(0, nl2));
                    } else run_prefill_chunk(r.ids, r.vmap, r.vis, r.pos, chunk, false);
                    proc[sidx].insert(proc[sidx].end(), r.keys.begin() + r.pos, r.keys.begin() + r.pos + chunk);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (chunk >= 32) r.pf_ms_tok = secs(tc0, now()) * 1000.0 / chunk;
                    r.pos += chunk;
                    if (r.pos == r.ckpt_b) { CUDA_CHECK(cudaStreamSynchronize(stream)); spill_write(sidx, r.pos, true); r.ckpt_b = -1; }
                    if (r.pos == r.snap_at) { snap_take(sidx); r.snap_at = -2; }
                } else {
                    if (spill_on && rb_keep > 0 && r.snap_at == -1 && r.pos > r.reused) { CUDA_CHECK(cudaStreamSynchronize(stream)); snap_take(sidx); }
                    int tid = r.ids[r.pos];
                    kvm.ensure(sidx, r.pos + 1);
                    upload_ple_for_token(tid);
                    CUDA_CHECK(cudaMemcpyAsync(d_pos, &r.pos, 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_token_id, &tid, 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaGraphLaunch(exec_dec_s[sidx], stream));
                    CUDA_CHECK(cudaMemcpyAsync(&r.next_tok, d_token_id, 4, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    proc[sidx].push_back(r.keys[r.pos]);
                    r.pos++;
                    r.phase = 1;
                    r.pf_s = secs(r.t0, now());
                    r.t_dec = now();
                    if (r.vis) { cudaFree(r.vis); r.vis = nullptr; }
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                rr = sidx + 1;
                break;
            }
            // Decode: emit each slot's pending token, then advance all decoding slots by one token.
            std::vector<int> ds;
            for (int k = 0; k < num_slots; ++k) {
                Req& r = sl[k];
                if (!r.active || r.phase != 1) continue;
                if (r.next_tok == (int)hdr.eos_token_id || r.next_tok == im_end || r.pos >= max_ctx) { finish(k); continue; }
                emit_tok(r.rid, r.next_tok);
                r.gen++;
                if (r.gen >= r.max_tok) { finish(k); continue; }
                ds.push_back(k);
            }
            for (size_t g0 = 0; g0 < ds.size(); g0 += batch_max) {
            std::vector<int> grp(ds.begin() + g0, ds.begin() + std::min(ds.size(), g0 + (size_t)batch_max));
            // ---- suffix draft for a lone decoding slot ----
            int sfx_D = 0; int sfx_draft[PF_MAX_B] = {};
            if (grp.size() == 1 && sfx_k > 0) {
                const int sidx = grp[0]; Req& r = sl[sidx];
                const std::vector<int>& H = proc[sidx];
                const int n = (int)H.size();
                int K = std::min(r.sfx_kcur > 0 ? r.sfx_kcur : sfx_k, std::min(r.max_tok - r.gen - 1, max_ctx - r.pos - 2));
                int best_len = 0, best_j = -1;
                if (K > 0 && n >= 2) {
                    // context = H + [next_tok]; find the latest j with H[j] == next_tok and the longest matching tail
                    for (int j = n - 2; j >= 0; --j) {
                        if (H[j] != r.next_tok) continue;
                        int len = 1;
                        while (len < 64 && j - len >= 0 && H[j - len] == H[n - len]) ++len;
                        if (len > best_len) { best_len = len; best_j = j; if (len >= 64) break; }
                    }
                }
                if (best_len >= sfx_min) {
                    int avail = n - 1 - best_j;
                    int D = std::min(K, avail);
                    for (int k = 0; k < D; ++k) {
                        int t = H[best_j + 1 + k];
                        if (t < 0 || t >= V || t == (int)hdr.eos_token_id || t == im_end) { D = k; break; }
                        sfx_draft[k] = t;
                    }
                    sfx_D = D;
                }
            }
            if (sfx_D > 0) {
                const int sidx = grp[0]; Req& r = sl[sidx];
                const int D = sfx_D, B = D + 1;
                if (sfx_prof && !sfx_prof_on) { cudaProfilerStart(); sfx_prof_on = true; }
                auto pt = [&](int i, std::chrono::steady_clock::time_point& t) { if (sfx_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); auto n2 = std::chrono::steady_clock::now(); sfx_t[i] += std::chrono::duration<double>(n2 - t).count() * 1e3; t = n2; } };
                auto tp = std::chrono::steady_clock::now();
                bind_slot(sidx);
                kvm.ensure(sidx, r.pos + B);
                for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                    if (sfx_st[l]) {
                        CUDA_CHECK(cudaMemcpyAsync(sfx_st[l], la_state[l], (size_t)Q4_LA_VH * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(sfx_cv[l], la_conv_st[l], (size_t)3 * Q4_LA_QKV * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    }
                }
                CUDA_CHECK(cudaMemcpyAsync(sfx_ple, ple_conv_st, (size_t)9 * Q4_HCH * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                int64_t h0[3] = {hist[0], hist[1], hist[2]};
                if ((int)sfx_ids.size() < r.pos + B) { sfx_ids.resize(r.pos + B + 4096); sfx_vm.resize(r.pos + B + 4096, -1); }
                sfx_ids[r.pos] = r.next_tok;
                for (int k = 0; k < D; ++k) sfx_ids[r.pos + 1 + k] = sfx_draft[k];
                for (int b = 0; b < B; ++b) sfx_vm[r.pos + b] = -1;
                pt(0, tp);
                auto tv0 = tp;
                if (sfx_big) run_prefill_big(sfx_ids, sfx_vm, nullptr, r.pos, B, 0, 0);
                else run_prefill_chunk(sfx_ids, sfx_vm, nullptr, r.pos, B, false);
                pt(1, tp);
                if (sfx_prof) { sfx_tn[B]++; sfx_tb[B] += std::chrono::duration<double>(tp - tv0).count() * 1e3; }
                half* vh = sfx_big ? bp_hc : pf_hc;
                // final HC + batched lm_head + argmax (lm_head read once per 8 rows)
                qwen4_group_rmsnorm_batch_kernel<<<dim3(Q4_HC, B), 256, 0, stream>>>(vh, final_hc.norm, Q4_H, hdr.rms_norm_eps, pf_hn);
                rht256_i8_batch_kernel<<<dim3(Q4_HCH / 256, B), 32, 0, stream>>>(pf_hn, Q4_HCH, d_signs, pf_x_i8, pf_x_sc);
                launch_vq4_batch(B, final_hc.down, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_hc_down, stream);
                hc_silu_div4_rht256_i8_batch_kernel<<<dim3(1, B), 32, 0, stream>>>(pf_hc_down, d_signs, pf_x_i8, pf_x_sc);
                launch_vq4_batch(B, final_hc.up, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, pf_hc_up, stream);
                hc_mix_batch_kernel<<<dim3(Q4_H / 256, B), 256, 0, stream>>>(pf_hn, pf_hc_up, pf_x);
                rht256_i8_batch_kernel<<<dim3(Q4_H / 256, B), 32, 0, stream>>>(pf_x, Q4_H, d_signs, pf_x_i8, pf_x_sc);
                if (g_sfx_mma && B <= 16 && (d_lm_head.qtype & ~TYPE_U8_BIT) == TYPE_VQ4) {
                    launch_vq4_mma<float>(B, V, Q4_H, d_lm_head.s0, d_lm_head.s1, (const uint32_t*)d_lm_head.i0, (const uint32_t*)d_lm_head.i1,
                                          d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc, sfx_logits, stream);
                    for (int b = 0; b < B; ++b) {
                        argmax_stage1_kernel<<<ARGMAX_CTAS, 256, 0, stream>>>(sfx_logits + (size_t)b * V, V, d_am_val, d_am_idx);
                        argmax_stage2_kernel<<<1, 32, 0, stream>>>(d_am_val, d_am_idx, sfx_toks + b);
                    }
                } else {
                    launch_lmhead_batch_argmax(
                        B, d_lm_head, V, d_cb4_i1, cb4_scale, (const int4*)pf_x_i8, pf_x_sc,
                        d_logits, sfx_am_v, sfx_am_i, d_am_val, d_am_idx, sfx_toks, stream);
                }
                int vtok[PF_MAX_B] = {};
                CUDA_CHECK(cudaMemcpyAsync(vtok, sfx_toks, (size_t)B * 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                pt(2, tp);
                int acc = 0;
                while (acc < D && vtok[acc] == sfx_draft[acc]) ++acc;
                if (acc < D) {
                    // roll back to the pre-verify state and replay the accepted prefix (next_tok + acc drafts)
                    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                        if (sfx_st[l]) {
                            CUDA_CHECK(cudaMemcpyAsync(la_state[l], sfx_st[l], (size_t)Q4_LA_VH * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(la_conv_st[l], sfx_cv[l], (size_t)3 * Q4_LA_QKV * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                    CUDA_CHECK(cudaMemcpyAsync(ple_conv_st, sfx_ple, (size_t)9 * Q4_HCH * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    hist[0] = h0[0]; hist[1] = h0[1]; hist[2] = h0[2];
                    if (acc == 0) {
                        upload_ple_for_token(r.next_tok);
                        CUDA_CHECK(cudaMemcpyAsync(d_pos, &r.pos, 4, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_token_id, &r.next_tok, 4, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaGraphLaunch(exec_dec_s[sidx], stream));
                    } else {
                        if (sfx_big) run_prefill_big(sfx_ids, sfx_vm, nullptr, r.pos, acc + 1, 0, 0);
                        else run_prefill_chunk(sfx_ids, sfx_vm, nullptr, r.pos, acc + 1, false);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                pt(3, tp);
                proc[sidx].push_back(r.next_tok);
                for (int k = 0; k < acc; ++k) {
                    emit_tok(r.rid, sfx_draft[k]);
                    r.gen++;
                    proc[sidx].push_back(sfx_draft[k]);
                }
                r.next_tok = vtok[acc];
                r.pos += acc + 1;
                r.sfx_steps++; r.sfx_draft += D; r.sfx_acc += acc; if (acc == 0) r.sfx_fail++;
                // adaptive draft length: grow after a full accept, shrink after a mostly rejected draft
                { int kc = r.sfx_kcur > 0 ? r.sfx_kcur : sfx_k;
                  if (acc == D) kc = std::min(sfx_k, kc * 2); else if (2 * acc < D) kc = std::max(sfx_kmin, kc / 2);
                  r.sfx_kcur = kc; }
                sfx_steps_all++; sfx_draft_all += D; sfx_acc_all += acc;
                steps_single++;
            } else if (grp.size() == 1) {
                int sidx = grp[0]; Req& r = sl[sidx];
                bind_slot(sidx);
                kvm.ensure(sidx, r.pos + 1);
                int tid = r.next_tok;
                upload_ple_for_token(tid);
                CUDA_CHECK(cudaMemcpyAsync(d_pos, &r.pos, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_token_id, &tid, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(exec_dec_s[sidx], stream));
                CUDA_CHECK(cudaMemcpyAsync(&r.next_tok, d_token_id, 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                proc[sidx].push_back(tid);
                r.pos++;
                steps_single++;
            } else {
                int B = (int)grp.size();
                std::vector<int> toks(B), vm(B, -1), poss(B), outt(B);
                for (int b = 0; b < B; ++b) { toks[b] = sl[grp[b]].next_tok; poss[b] = sl[grp[b]].pos; kvm.ensure(grp[b], poss[b] + 1); }
                run_prefill_chunk(toks, vm, nullptr, 0, B, false, grp.data(), poss.data(), 1);
                unsigned mask = 0; for (int k : grp) mask |= 1u << k;
                cudaGraphExec_t& ge = exec_ms[mask];
                if (!ms_graphs) {
                    run_prefill_chunk(toks, vm, nullptr, 0, B, false, grp.data(), poss.data(), 2);
                } else if (!ge) {
                    cudaGraph_t g = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                    run_prefill_chunk(toks, vm, nullptr, 0, B, false, grp.data(), poss.data(), 2);
                    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
                    CUDA_CHECK(cudaGraphDestroy(g));
                }
                if (ms_graphs) CUDA_CHECK(cudaGraphLaunch(ge, stream));
                CUDA_CHECK(cudaMemcpyAsync(outt.data(), d_ms_tok, B * sizeof(int), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int b = 0; b < B; ++b) {
                    Req& r = sl[grp[b]];
                    proc[grp[b]].push_back(toks[b]);
                    r.next_tok = outt[b];
                    r.pos++;
                }
                steps_batched++; rows_batched += B;
            }
            }
            fflush(stdout);
        }
        fprintf(stderr, "[VQ6 serve] steps: single %llu | batched %llu (avg %.2f rows) | process VRAM %.0f MiB | n-gram rows %llu, %llu not cached\n",
                steps_single, steps_batched, steps_batched ? (double)rows_batched / steps_batched : 0.0,
                (double)vq6_proc_vram_bytes() / 1048576.0, ng_rows_total, ng_rows_miss);
        if (vq6.kvg) fprintf(stderr, "[VQ6 kv-grow] KV pages mapped %zu | elastic groups resident %d/%zu | evictions %llu, restores %llu | RSS %ld MiB\n",
                             kvm.pages_mapped(), vq6.resident_groups(), vq6.egroups.size(), vq6.n_evict, vq6.n_restore, vq6_rss_kb("VmRSS:") / 1024);
        for (auto& v : snaps) v.clear();
        for (auto& e : spills) { e.snaps.clear(); unlink(e.path.c_str()); }
        return 0;
    }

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
