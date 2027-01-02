// VortexQ v8 Standalone C++17 + CUDA Engine for Tencent Hy4.1-flash (220B / 47 GiB 4-Shard VXQ2)
// Architecture:
//   - 42 Layers: 11 Sparse/Full Gated MLA (32 heads, rope_theta=10M) + 31 SWA Gated MLA (64 heads, win=512, rope_theta=10k)
//   - Learnable Attention Sinks, Sandwich RMSNorm, Identity Hyper-Connections (iHC, hc_mult=4, hc_mag=2.0, hc_eps=1e-6)
//   - Layer 0 Dense SwiGLU (13824) + Layers 1..41 Latent Routed MoE (512 experts, top-16, latent=1536, swiglu_limit=10.0) + Shared Expert
//   - Zero-copy-friendly absorbed MLA in RHT-256 space (no un-rotation of kv_b_proj needed!)
//   - Multi-shard VXQ2 loader (auto-discovers *.shard-XX-of-YY.vxq; maps one shard at a time -> exact ~47.1 GiB footprint)
//   - Zero external dependencies (no PyTorch, no cuBLAS, no llama.cpp). Portable ARM64 (DGX Spark sm_121) & x86_64.
//
// Compile on DGX Spark: make hy41_spark
// Run:                  ./vortexq_hy41_spark ./models/Hy4.1-flash-v8-spark-56gb.shard-01-of-04.vxq --chat -p "Hello!"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "qwen_pretok.h"
#include "vortexq_progressive.cuh"

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err = (call);                                                         \
        if (err != cudaSuccess) {                                                         \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                 \
                    cudaGetErrorString(err));                                             \
            exit(1);                                                                      \
        }                                                                                 \
    } while (0)

constexpr int GROUP_SIZE     = 128;
constexpr int TYPE_VQ15      = 15;
constexpr int TYPE_VQ2       = 2;
constexpr int TYPE_VQ4       = 4;
constexpr int TYPE_VQ6       = 6;
constexpr int TYPE_Q8        = 7;
constexpr int TYPE_BF16      = 8;
constexpr int TYPE_FP16      = 16;
constexpr int TYPE_MOE_MIXED = 20;
constexpr int TYPE_FP32      = 32;
constexpr int TYPE_U8_BIT    = 64;

// Tencent Hy4.1-flash architectural constants (verified against config.json & llama.cpp PR #32960)
constexpr int HY_H           = 3072;
constexpr int HY_HC          = 4;
constexpr int HY_HCH         = HY_H * HY_HC;  // 12288
constexpr int HY_LAYERS      = 42;
constexpr int HY_DENSE_FF    = 13824;
constexpr int HY_EXPERTS     = 512;
constexpr int HY_TOPK        = 16;
constexpr int HY_MOE_LAT     = 1536;
constexpr int HY_MOE_I       = 1536;
constexpr int HY_Q_RANK      = 1024;
constexpr int HY_KV_RANK     = 512;
constexpr int HY_QK_NOPE     = 192;
constexpr int HY_QK_ROPE     = 64;
constexpr int HY_QK_DIM      = 256;
constexpr int HY_V_DIM       = 256;
constexpr int HY_KV_STRIDE   = HY_KV_RANK + HY_QK_ROPE;  // 576
constexpr int HY_NH_FULL     = 32;
constexpr int HY_NH_SWA      = 64;
constexpr int HY_NH_MAX      = 64;
constexpr int HY_SWA_WIN     = 512;
constexpr float HY_RMS_EPS   = 1e-5f;
constexpr float HY_HC_EPS    = 1e-6f;
constexpr float HY_HC_MAG    = 2.0f;
constexpr float HY_ROPE_FULL = 10000000.0f;
constexpr float HY_ROPE_SWA  = 10000.0f;
constexpr float HY_ROUTED_SC = 3.998f;
constexpr float HY_SWIGLU_CL = 10.0f;

static constexpr uint8_t HY_IS_SWA[HY_LAYERS] = {
    0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1,
    0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0
};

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
    int qtype = 0, rows = 0, cols = 0;
    uint64_t offset = 0, nbytes = 0;
};

struct ExpMeta {
    uint64_t byte_off;
    uint32_t qtype;
    uint32_t pad;
};

static std::vector<TensorMeta> parse_dir_json(const std::string& s) {
    std::vector<TensorMeta> out;
    size_t i = 0;
    auto skip_ws = [&]() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t' || s[i] == ',')) i++;
    };
    auto parse_str = [&]() -> std::string {
        skip_ws();
        std::string r;
        if (i < s.size() && s[i] == '"') i++;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) { i++; r.push_back(s[i++]); }
            else r.push_back(s[i++]);
        }
        if (i < s.size() && s[i] == '"') i++;
        return r;
    };
    auto parse_u64 = [&]() -> uint64_t {
        skip_ws();
        uint64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (uint64_t)(s[i++] - '0');
        return v;
    };
    while (i < s.size()) {
        skip_ws();
        if (i < s.size() && s[i] == '{') {
            i++;
            TensorMeta m;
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
        } else {
            i++;
        }
    }
    return out;
}

// ============================================================================
// Pure C++17 GPT-2 Byte-Level BPE Tokenizer (adapted for Hy4.1-flash specials)
// ============================================================================
class Hy41Tokenizer {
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
        // Automatically detect special tokens (angle-bracketed control tokens in vocab, >= 120000 or <...>)
        special_tokens.clear();
        for (uint32_t i = 0; i < vocab_size; ++i) {
            const std::string& t = id_to_token[i];
            if (t.size() >= 4 && t.front() == '<' && t.back() == '>') {
                if (i >= 120000 || t.find("hy_") != std::string::npos || t.find("think") != std::string::npos ||
                    t.find("tool") != std::string::npos) {
                    special_tokens.emplace_back(t, (int)i);
                }
            }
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

    std::vector<int> encode_piece(const std::string& piece) const {
        std::string sym;
        sym.reserve(piece.size() * 2);
        for (unsigned char c : piece) sym += byte_to_utf8[c];
        auto it = token_to_id.find(sym);
        if (it != token_to_id.end()) return {it->second};
        return encode_bpe_piece(piece);
    }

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
                for (const auto& sp : special_tokens)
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
        if (tok.size() >= 4 && tok.front() == '<' && tok.back() == '>' && id >= 120000) return tok;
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
// Device Primitives: dp4a, H8 flips, FWHT-256, Block-256 INT8 Quantization
// ============================================================================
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

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ float bf16_dot4(const uint2* w4, int x_packed) {
    uint2 u = __ldg(w4);
    float w0 = bf16_to_f32((uint16_t)(u.x & 0xFFFFu));
    float w1 = bf16_to_f32((uint16_t)(u.x >> 16));
    float w2 = bf16_to_f32((uint16_t)(u.y & 0xFFFFu));
    float w3 = bf16_to_f32((uint16_t)(u.y >> 16));
    float x0 = (float)((int8_t)(x_packed & 0xFF));
    float x1 = (float)((int8_t)((x_packed >> 8) & 0xFF));
    float x2 = (float)((int8_t)((x_packed >> 16) & 0xFF));
    float x3 = (float)((int8_t)((x_packed >> 24) & 0xFF));
    return fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
}

__device__ __forceinline__ float bf16_dot16(const uint2* w16, int4 xv) {
    return bf16_dot4(w16 + 0, xv.x) + bf16_dot4(w16 + 1, xv.y)
         + bf16_dot4(w16 + 2, xv.z) + bf16_dot4(w16 + 3, xv.w);
}

__device__ __forceinline__ void fwht256_warp(float v[8], int lane) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i + 1]; v[i] = a + b; v[i + 1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i + 2], a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0; v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i + 4]; v[i] = a + b; v[i + 4] = a - b; }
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

// ============================================================================
// Core Quantized Linear, Embedding, and Mixed-Precision MoE Kernels
// ============================================================================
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

// Forward RHT-256 in FP16 (used to store rotated MLA latent kv_cmpr[512] in KV cache!)
__global__ void rht256_f16_kernel(
    const half* __restrict__ x, const float* __restrict__ signs, half* __restrict__ out) {
    int blk = blockIdx.x, lane = threadIdx.x;
    int base_col = blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = __half2float(x[base_col + r]) * signs[lane * 8 + r];
    fwht256_warp(v, lane);
    #pragma unroll
    for (int r = 0; r < 8; ++r) out[base_col + r] = __float2half(v[r]);
}

// On-the-fly GPU RHT-256 + Group-128 symmetric INT8 quantization for FP16 weights (e.g. linear_gate)
// Grid = (K / 256, M), Block = (32)
__global__ void fp16_to_q8_rht256_kernel(
    int M, int K, const half* __restrict__ w_f16, const float* __restrict__ signs,
    half* __restrict__ out_s0, int2* __restrict__ out_q_i2) {
    int blk = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (row >= M) return;
    int ng = K >> 7;
    union { int4 v; half h[8]; } ld;
    ld.v = __ldg((const int4*)(w_f16 + (size_t)row * K + blk * 256) + lane);
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = __half2float(ld.h[r]) * signs[lane * 8 + r];
    fwht256_warp(v, lane);

    // Group-128 max across half-warp (lanes 0..15 -> group blk*2, lanes 16..31 -> group blk*2+1)
    float mx = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) mx = fmaxf(mx, fabsf(v[r]));
    #pragma unroll
    for (int m = 8; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    half sc_h = __float2half(fmaxf(mx / 127.0f, 1e-6f));
    float inv = 1.0f / fmaxf(__half2float(sc_h), 1e-6f);
    if ((lane & 15) == 0) out_s0[(size_t)row * ng + blk * 2 + (lane >> 4)] = sc_h;

    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int q0 = max(-127, min(127, __float2int_rn(v[r] * inv)));
        int q1 = max(-127, min(127, __float2int_rn(v[r + 4] * inv)));
        w0 |= ((uint32_t)(q0 & 0xFF)) << (r * 8);
        w1 |= ((uint32_t)(q1 & 0xFF)) << (r * 8);
    }
    out_q_i2[(size_t)row * (K >> 3) + blk * 32 + lane] = make_int2((int)w0, (int)w1);
}

// Embed lookup for rotated TYPE_Q8 embed_tokens -> inverse RHT-256 -> broadcast to 4 iHC streams [4 * HY_H]
__global__ void embed_q8_hc4_kernel(
    const int* __restrict__ d_token_id, const half* __restrict__ s0_all, const int8_t* __restrict__ q_all,
    const float* __restrict__ signs, half* __restrict__ hc_out) {
    int token_id = *d_token_id;
    int blk = blockIdx.x, lane = threadIdx.x;
    int ng = HY_H >> 7;
    int g = blk * 2 + (lane >> 4);
    float s0 = __half2float(s0_all[(size_t)token_id * ng + g]);
    const int8_t* qp = q_all + (size_t)token_id * HY_H + blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = (float)qp[r] * s0;
    fwht256_warp(v, lane);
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

__global__ void embed_bf16_hc4_kernel(
    const int* __restrict__ d_token_id, const uint16_t* __restrict__ emb_bf16, half* __restrict__ hc_out) {
    int token_id = *d_token_id;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= HY_H) return;
    half hv = __float2half(bf16_to_f32(emb_bf16[(size_t)token_id * HY_H + tid]));
    hc_out[0 * HY_H + tid] = hv;
    hc_out[1 * HY_H + tid] = hv;
    hc_out[2 * HY_H + tid] = hv;
    hc_out[3 * HY_H + tid] = hv;
}

template <typename OutT>
__global__ void __launch_bounds__(256) q8_dp4a_gemv_kernel(
    int M, int K, const half* __restrict__ s0, const int4* __restrict__ q_i8,
    const int4* __restrict__ x4, const float* __restrict__ xsc, OutT* __restrict__ out) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int n_u32 = K >> 4, ng = K >> 7;
    const half* rs0 = s0 + (size_t)row0 * ng;
    const int4* rq0 = q_i8 + (size_t)row0 * n_u32;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < n_u32; idx += 32) {
        int4 xv = __ldg(x4 + idx);
        float xs = __ldg(xsc + (idx >> 4));
        int4 w0 = __ldg(rq0 + idx);
        int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
        acc0 = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xs, (float)d0, acc0);
        if (row0 + 1 < M) {
            int4 w1 = __ldg(rq0 + n_u32 + idx);
            int d1 = dp4a(w1.x, xv.x, dp4a(w1.y, xv.y, dp4a(w1.z, xv.z, dp4a(w1.w, xv.w, 0))));
            acc1 = fmaf(__half2float(__ldg(rs0 + ng + (idx >> 3))) * xs, (float)d1, acc1);
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        if constexpr (std::is_same<OutT, half>::value) {
            out[row0] = __float2half(acc0);
            if (row0 + 1 < M) out[row0 + 1] = __float2half(acc1);
        } else {
            out[row0] = acc0;
            if (row0 + 1 < M) out[row0 + 1] = acc1;
        }
    }
}

// Vectorized 128-bit FP16 GEMV (for unrotated FP16 weights like router gate.weight and optional --fp16-gate)
template <typename OutT>
__global__ void __launch_bounds__(256) fp16_gemv_kernel(
    int M, int K, const int4* __restrict__ w8, const int4* __restrict__ x8, OutT* __restrict__ out) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int k8 = K >> 3;
    const int4* rw0 = w8 + (size_t)row0 * k8;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        union { int4 v; half2 h[4]; } xv, w0v, w1v;
        xv.v = __ldg(x8 + i);
        w0v.v = __ldg(rw0 + i);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xv.h[j]);
            float2 wf = __half22float2(w0v.h[j]);
            acc0 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc0));
        }
        if (row0 + 1 < M) {
            w1v.v = __ldg(rw0 + k8 + i);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xv.h[j]);
                float2 wf = __half22float2(w1v.h[j]);
                acc1 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc1));
            }
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        if constexpr (std::is_same<OutT, half>::value) {
            out[row0] = __float2half(acc0);
            if (row0 + 1 < M) out[row0 + 1] = __float2half(acc1);
        } else {
            out[row0] = acc0;
            if (row0 + 1 < M) out[row0 + 1] = acc1;
        }
    }
}

// Per-Expert Mixed Precision MoE Decode (TYPE_MOE_MIXED = 20): VQ15+u8 / VQ2+u8 / VQ4+u8 / VQ6+u8 / Q8 / BF16
__global__ void __launch_bounds__(256) moe_mixed_dp4a_kernel(
    int M, int K, bool per_slot_x,
    const int* __restrict__ topk_ids,
    const uint8_t* __restrict__ raw_base,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int2* __restrict__ cb8_i2, float cb8_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    half* __restrict__ out_all) {
    __shared__ int sm_cb4[256];
    __shared__ int2 sm_cb8[256];
    int tid = threadIdx.x;
    int slot = blockIdx.y;
    int expert = topk_ids[slot];
    ExpMeta meta = ((const ExpMeta*)raw_base)[expert];
    const uint8_t* ep = raw_base + meta.byte_off;
    bool prog_symm = (meta.qtype & vxq_prog::TYPE_PROG_SYMM_BIT) != 0;
    int bqt = (int)(meta.qtype & ~(TYPE_U8_BIT | vxq_prog::TYPE_PROG_SYMM_BIT));

    if (bqt == TYPE_VQ15) {
        sm_cb8[tid] = __ldg(cb8_i2 + tid);
        __syncthreads();
    } else if (bqt == TYPE_VQ2 || bqt == TYPE_VQ4 || bqt == TYPE_VQ6) {
        sm_cb4[tid] = __ldg(cb4_i1 + tid);
        __syncthreads();
    }

    int warp = tid >> 5, lane = tid & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;

    int n_groups = K >> 7;
    size_t bmax_bytes = ((size_t)M >> 4) * sizeof(half);
    size_t su8_bytes  = (size_t)M * n_groups;
    const int4* x4 = per_slot_x ? (x_i8_4 + (size_t)slot * (K >> 4)) : x_i8_4;
    const float* xsc_p = per_slot_x ? (x_scales + (size_t)slot * (K >> 8)) : x_scales;

    float acc0 = 0.0f, acc1 = 0.0f;
    float out_scale = cb4_scale;

    if (bqt == TYPE_VQ15) {
        out_scale = cb8_scale;
        int n_u32 = K >> 5;
        const half* bmax = (const half*)ep;
        const uint8_t* su8 = ep + bmax_bytes;
        const uint32_t* base_p = (const uint32_t*)(su8 + su8_bytes);
        const uint16_t* sym_p  = (const uint16_t*)((const uint8_t*)base_p + (size_t)M * n_groups * 16);
        float bm = __half2float(__ldg(bmax + (row0 >> 4))) * (1.0f / 255.0f);
        out_scale *= bm;
        const uint8_t* rsu0 = su8 + (size_t)row0 * n_groups;
        const uint32_t* rb0 = base_p + (size_t)row0 * n_u32;
        const uint16_t* ry0 = sym_p  + (size_t)row0 * n_u32;

        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xa = __ldg(x4 + idx * 2 + 0);
            int4 xb = __ldg(x4 + idx * 2 + 1);
            int xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float xsc = __ldg(xsc_p + (idx >> 3));
            uint32_t b4_0 = __ldg(rb0 + idx), b4_1 = __ldg(rb0 + n_u32 + idx);
            uint16_t y4_0 = __ldg(ry0 + idx), y4_1 = __ldg(ry0 + n_u32 + idx);
            float s0 = (float)__ldg(rsu0 + (idx >> 2)) * xsc;
            float s1 = (float)__ldg(rsu0 + n_groups + (idx >> 2)) * xsc;
            int i0 = 0, i1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t fl0, fh0, fl1, fh1;
                int2 c0 = sm_cb8[(b4_0 >> (k * 8)) & 255u];
                h8_flips((y4_0 >> (k * 4)) & 15u, fl0, fh0);
                i0 = dp4a((int)((uint32_t)c0.x ^ fl0), xs[2*k], i0);
                i0 = dp4a((int)((uint32_t)c0.y ^ fh0), xs[2*k+1], i0);
                int2 c1 = sm_cb8[(b4_1 >> (k * 8)) & 255u];
                h8_flips((y4_1 >> (k * 4)) & 15u, fl1, fh1);
                i1 = dp4a((int)((uint32_t)c1.x ^ fl1), xs[2*k], i1);
                i1 = dp4a((int)((uint32_t)c1.y ^ fh1), xs[2*k+1], i1);
            }
            acc0 = fmaf(s0, (float)i0, acc0);
            acc1 = fmaf(s1, (float)i1, acc1);
        }
    } else if (bqt == TYPE_VQ2) {
        int n_u32 = K >> 4;
        const half* bmax = (const half*)ep;
        const uint8_t* su8 = ep + bmax_bytes;
        const uint32_t* i0_p = (const uint32_t*)(su8 + su8_bytes);
        float bm = __half2float(__ldg(bmax + (row0 >> 4))) * (1.0f / 255.0f);
        out_scale *= bm;
        const uint8_t* rsu0 = su8 + (size_t)row0 * n_groups;
        const uint32_t* ri0 = i0_p + (size_t)row0 * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            uint32_t a0 = __ldg(ri0 + idx), a1 = __ldg(ri0 + n_u32 + idx);
            int d0 = dp4a(sm_cb4[a0 & 255], xv.x, dp4a(sm_cb4[(a0 >> 8) & 255], xv.y, dp4a(sm_cb4[(a0 >> 16) & 255], xv.z, dp4a(sm_cb4[a0 >> 24], xv.w, 0))));
            int d1 = dp4a(sm_cb4[a1 & 255], xv.x, dp4a(sm_cb4[(a1 >> 8) & 255], xv.y, dp4a(sm_cb4[(a1 >> 16) & 255], xv.z, dp4a(sm_cb4[a1 >> 24], xv.w, 0))));
            acc0 = fmaf((float)__ldg(rsu0 + (idx >> 3)) * xsc, (float)d0, acc0);
            acc1 = fmaf((float)__ldg(rsu0 + n_groups + (idx >> 3)) * xsc, (float)d1, acc1);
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
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            uint32_t a0 = __ldg(ri0 + idx), b0 = __ldg(ri1 + idx);
            uint32_t a1 = __ldg(ri0 + n_u32 + idx), b1 = __ldg(ri1 + n_u32 + idx);
            int d0a = dp4a(sm_cb4[a0 & 255], xv.x, dp4a(sm_cb4[(a0 >> 8) & 255], xv.y, dp4a(sm_cb4[(a0 >> 16) & 255], xv.z, dp4a(sm_cb4[a0 >> 24], xv.w, 0))));
            int d0b = dp4a(sm_cb4[b0 & 255], xv.x, dp4a(sm_cb4[(b0 >> 8) & 255], xv.y, dp4a(sm_cb4[(b0 >> 16) & 255], xv.z, dp4a(sm_cb4[b0 >> 24], xv.w, 0))));
            int d1a = dp4a(sm_cb4[a1 & 255], xv.x, dp4a(sm_cb4[(a1 >> 8) & 255], xv.y, dp4a(sm_cb4[(a1 >> 16) & 255], xv.z, dp4a(sm_cb4[a1 >> 24], xv.w, 0))));
            int d1b = dp4a(sm_cb4[b1 & 255], xv.x, dp4a(sm_cb4[(b1 >> 8) & 255], xv.y, dp4a(sm_cb4[(b1 >> 16) & 255], xv.z, dp4a(sm_cb4[b1 >> 24], xv.w, 0))));
            acc0 = fmaf((float)__ldg(rsu0 + (idx >> 3)) * bm0 * xsc, (float)d0a,
                   fmaf((float)__ldg(rsu1 + (idx >> 3)) * bm1 * xsc, (float)d0b, acc0));
            acc1 = fmaf((float)__ldg(rsu0 + n_groups + (idx >> 3)) * bm0 * xsc, (float)d1a,
                   fmaf((float)__ldg(rsu1 + n_groups + (idx >> 3)) * bm1 * xsc, (float)d1b, acc1));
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
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            uint32_t a0 = __ldg(ri0 + idx), b0 = __ldg(ri1 + idx), c0 = __ldg(ri2 + idx);
            uint32_t a1 = __ldg(ri0 + n_u32 + idx), b1 = __ldg(ri1 + n_u32 + idx), c1 = __ldg(ri2 + n_u32 + idx);
            int d0a = dp4a(sm_cb4[a0 & 255], xv.x, dp4a(sm_cb4[(a0 >> 8) & 255], xv.y, dp4a(sm_cb4[(a0 >> 16) & 255], xv.z, dp4a(sm_cb4[a0 >> 24], xv.w, 0))));
            int d0b = dp4a(sm_cb4[b0 & 255], xv.x, dp4a(sm_cb4[(b0 >> 8) & 255], xv.y, dp4a(sm_cb4[(b0 >> 16) & 255], xv.z, dp4a(sm_cb4[b0 >> 24], xv.w, 0))));
            int d0c = dp4a(sm_cb4[c0 & 255], xv.x, dp4a(sm_cb4[(c0 >> 8) & 255], xv.y, dp4a(sm_cb4[(c0 >> 16) & 255], xv.z, dp4a(sm_cb4[c0 >> 24], xv.w, 0))));
            int d1a = dp4a(sm_cb4[a1 & 255], xv.x, dp4a(sm_cb4[(a1 >> 8) & 255], xv.y, dp4a(sm_cb4[(a1 >> 16) & 255], xv.z, dp4a(sm_cb4[a1 >> 24], xv.w, 0))));
            int d1b = dp4a(sm_cb4[b1 & 255], xv.x, dp4a(sm_cb4[(b1 >> 8) & 255], xv.y, dp4a(sm_cb4[(b1 >> 16) & 255], xv.z, dp4a(sm_cb4[b1 >> 24], xv.w, 0))));
            int d1c = dp4a(sm_cb4[c1 & 255], xv.x, dp4a(sm_cb4[(c1 >> 8) & 255], xv.y, dp4a(sm_cb4[(c1 >> 16) & 255], xv.z, dp4a(sm_cb4[c1 >> 24], xv.w, 0))));
            acc0 = fmaf((float)__ldg(rsu0 + (idx >> 3)) * bm0 * xsc, (float)d0a,
                   fmaf((float)__ldg(rsu1 + (idx >> 3)) * bm1 * xsc, (float)d0b,
                   fmaf((float)__ldg(rsu2 + (idx >> 3)) * bm2 * xsc, (float)d0c, acc0)));
            acc1 = fmaf((float)__ldg(rsu0 + n_groups + (idx >> 3)) * bm0 * xsc, (float)d1a,
                   fmaf((float)__ldg(rsu1 + n_groups + (idx >> 3)) * bm1 * xsc, (float)d1b,
                   fmaf((float)__ldg(rsu2 + n_groups + (idx >> 3)) * bm2 * xsc, (float)d1c, acc1)));
        }
    } else if (bqt == TYPE_Q8) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        const half* s0_p = (const half*)ep;
        const int4* q_p = (const int4*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs0 = s0_p + (size_t)row0 * n_groups;
        const int4* rq0 = q_p + (size_t)row0 * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            int4 w0 = __ldg(rq0 + idx), w1 = __ldg(rq0 + n_u32 + idx);
            int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
            int d1 = dp4a(w1.x, xv.x, dp4a(w1.y, xv.y, dp4a(w1.z, xv.z, dp4a(w1.w, xv.w, 0))));
            acc0 = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xsc, (float)d0, acc0);
            acc1 = fmaf(__half2float(__ldg(rs0 + n_groups + (idx >> 3))) * xsc, (float)d1, acc1);
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q3) {
        out_scale = 1.0f;
        int n32 = K >> 5;
        float neg_bias = prog_symm ? -112.5f : -112.0f;
        const half* s0_p = (const half*)ep;
        const uint32_t* p0_p = (const uint32_t*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs0 = s0_p + (size_t)row0 * n_groups;
        const uint32_t* rp0 = p0_p + (size_t)row0 * (size_t)n32 * 3;
        const uint32_t* rp1 = rp0 + (size_t)n32 * 3;
        for (int i32 = lane; i32 < n32; i32 += 32) {
            int4 xa = __ldg(x4 + i32 * 2 + 0), xb = __ldg(x4 + i32 * 2 + 1);
            float xsc = __ldg(xsc_p + (i32 >> 3));
            uint32_t v0, v1, v2, v3, v4, v5, v6, v7, w0, w1, w2, w3, w4, w5, w6, w7;
            vxq_prog::unpack_p0_32(__ldg(rp0 + i32 * 3 + 0), __ldg(rp0 + i32 * 3 + 1), __ldg(rp0 + i32 * 3 + 2),
                                   v0, v1, v2, v3, v4, v5, v6, v7);
            vxq_prog::unpack_p0_32(__ldg(rp1 + i32 * 3 + 0), __ldg(rp1 + i32 * 3 + 1), __ldg(rp1 + i32 * 3 + 2),
                                   w0, w1, w2, w3, w4, w5, w6, w7);
            int xsum = dp4a(0x01010101, xa.x, dp4a(0x01010101, xa.y, dp4a(0x01010101, xa.z, dp4a(0x01010101, xa.w,
                       dp4a(0x01010101, xb.x, dp4a(0x01010101, xb.y, dp4a(0x01010101, xb.z, dp4a(0x01010101, xb.w, 0))))))));
            int d0 = dp4a((int)v0, xa.x, dp4a((int)v1, xa.y, dp4a((int)v2, xa.z, dp4a((int)v3, xa.w,
                     dp4a((int)v4, xb.x, dp4a((int)v5, xb.y, dp4a((int)v6, xb.z, dp4a((int)v7, xb.w, 0))))))));
            int d1 = dp4a((int)w0, xa.x, dp4a((int)w1, xa.y, dp4a((int)w2, xa.z, dp4a((int)w3, xa.w,
                     dp4a((int)w4, xb.x, dp4a((int)w5, xb.y, dp4a((int)w6, xb.z, dp4a((int)w7, xb.w, 0))))))));
            acc0 = fmaf(__half2float(__ldg(rs0 + (i32 >> 2))) * xsc, fmaf(32.0f, (float)d0, neg_bias * (float)xsum), acc0);
            acc1 = fmaf(__half2float(__ldg(rs0 + n_groups + (i32 >> 2))) * xsc, fmaf(32.0f, (float)d1, neg_bias * (float)xsum), acc1);
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q4) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        float neg_bias = prog_symm ? -120.5f : -120.0f;
        const half* s0_p = (const half*)ep;
        const int2* q4_p = (const int2*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs0 = s0_p + (size_t)row0 * n_groups;
        const int2* rq0 = q4_p + (size_t)row0 * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            int2 p0v = __ldg(rq0 + idx), p1v = __ldg(rq0 + n_u32 + idx);
            uint32_t u0a = (uint32_t)p0v.x & 0x0F0F0F0Fu, u0b = ((uint32_t)p0v.x >> 4) & 0x0F0F0F0Fu;
            uint32_t u0c = (uint32_t)p0v.y & 0x0F0F0F0Fu, u0d = ((uint32_t)p0v.y >> 4) & 0x0F0F0F0Fu;
            uint32_t u1a = (uint32_t)p1v.x & 0x0F0F0F0Fu, u1b = ((uint32_t)p1v.x >> 4) & 0x0F0F0F0Fu;
            uint32_t u1c = (uint32_t)p1v.y & 0x0F0F0F0Fu, u1d = ((uint32_t)p1v.y >> 4) & 0x0F0F0F0Fu;
            int xsum = dp4a(0x01010101, xv.x, dp4a(0x01010101, xv.y, dp4a(0x01010101, xv.z, dp4a(0x01010101, xv.w, 0))));
            int d0 = dp4a((int)u0a, xv.x, dp4a((int)u0b, xv.y, dp4a((int)u0c, xv.z, dp4a((int)u0d, xv.w, 0))));
            int d1 = dp4a((int)u1a, xv.x, dp4a((int)u1b, xv.y, dp4a((int)u1c, xv.z, dp4a((int)u1d, xv.w, 0))));
            acc0 = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xsc, fmaf(16.0f, (float)d0, neg_bias * (float)xsum), acc0);
            acc1 = fmaf(__half2float(__ldg(rs0 + n_groups + (idx >> 3))) * xsc, fmaf(16.0f, (float)d1, neg_bias * (float)xsum), acc1);
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q6) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        float neg_bias = prog_symm ? -126.5f : -126.0f;
        const half* s0_p = (const half*)ep;
        const int2* q4_p = (const int2*)(ep + (size_t)M * n_groups * sizeof(half));
        const uint32_t* p2_p = (const uint32_t*)((const uint8_t*)q4_p + (size_t)M * (K >> 1));
        const half* rs0 = s0_p + (size_t)row0 * n_groups;
        const int2* rq0 = q4_p + (size_t)row0 * n_u32;
        const uint32_t* rp2 = p2_p + (size_t)row0 * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            int2 p0v = __ldg(rq0 + idx), p1v = __ldg(rq0 + n_u32 + idx);
            uint32_t w2_0 = __ldg(rp2 + idx), w2_1 = __ldg(rp2 + n_u32 + idx);
            uint32_t u0a, u0b, u0c, u0d, u1a, u1b, u1c, u1d;
            vxq_prog::unpack_q6_16((uint32_t)p0v.x, (uint32_t)p0v.y, w2_0, u0a, u0b, u0c, u0d);
            vxq_prog::unpack_q6_16((uint32_t)p1v.x, (uint32_t)p1v.y, w2_1, u1a, u1b, u1c, u1d);
            int xsum = dp4a(0x01010101, xv.x, dp4a(0x01010101, xv.y, dp4a(0x01010101, xv.z, dp4a(0x01010101, xv.w, 0))));
            int d0 = dp4a((int)u0a, xv.x, dp4a((int)u0b, xv.y, dp4a((int)u0c, xv.z, dp4a((int)u0d, xv.w, 0))));
            int d1 = dp4a((int)u1a, xv.x, dp4a((int)u1b, xv.y, dp4a((int)u1c, xv.z, dp4a((int)u1d, xv.w, 0))));
            acc0 = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xsc, fmaf(4.0f, (float)d0, neg_bias * (float)xsum), acc0);
            acc1 = fmaf(__half2float(__ldg(rs0 + n_groups + (idx >> 3))) * xsc, fmaf(4.0f, (float)d1, neg_bias * (float)xsum), acc1);
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q8) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        float bias = prog_symm ? 0.0f : 0.5f;
        const half* s0_p = (const half*)ep;
        const int4* q_p = (const int4*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs0 = s0_p + (size_t)row0 * n_groups;
        const int4* rq0 = q_p + (size_t)row0 * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            int4 w0 = __ldg(rq0 + idx), w1 = __ldg(rq0 + n_u32 + idx);
            int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
            int d1 = dp4a(w1.x, xv.x, dp4a(w1.y, xv.y, dp4a(w1.z, xv.z, dp4a(w1.w, xv.w, 0))));
            int xsum = prog_symm ? 0 : dp4a(0x01010101, xv.x, dp4a(0x01010101, xv.y, dp4a(0x01010101, xv.z, dp4a(0x01010101, xv.w, 0))));
            acc0 = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xsc, fmaf(bias, (float)xsum, (float)d0), acc0);
            acc1 = fmaf(__half2float(__ldg(rs0 + n_groups + (idx >> 3))) * xsc, fmaf(bias, (float)xsum, (float)d1), acc1);
        }
    } else if (bqt == TYPE_BF16) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        const uint2* rw0 = (const uint2*)ep + (size_t)row0 * (K >> 2);
        const uint2* rw1 = rw0 + (K >> 2);
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            acc0 = fmaf(xsc, bf16_dot16(rw0 + idx * 4, xv), acc0);
            acc1 = fmaf(xsc, bf16_dot16(rw1 + idx * 4, xv), acc1);
        }
    }

    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        half* dst = out_all + (size_t)slot * M;
        dst[row0] = __float2half(acc0 * out_scale);
        dst[row0 + 1] = __float2half(acc1 * out_scale);
    }
}

// ============================================================================
// Hy4.1-flash Architecture Kernels: RMSNorm, iHC, Absorbed MLA+SWA+Sink, Router, Clamped SwiGLU
// ============================================================================
__global__ void rmsnorm_kernel(
    const half* __restrict__ x, const float* __restrict__ w, int dim, float eps, half* __restrict__ out) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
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

// Identity Hyper-Connection Pre-mix:
//   flat_norm = rms_norm(H[4*3072], eps=1e-5)
//   mixes[0..7] = hc_fn[8, 12288] @ flat_norm
//   pre[i] = sigmoid(mixes[i]*scale[0] + base[i]) + hc_eps
//   post[i] = 2.0 * sigmoid(mixes[4+i]*scale[1] + base[4+i]) + hc_eps
//   out[d] = sum_i pre[i] * H[i][d]
__global__ void ihc_pre_kernel(
    const half* __restrict__ H,
    const float* __restrict__ hc_fn,     // [8, 12288]
    const float* __restrict__ hc_base,   // [8]
    const float* __restrict__ hc_scale,  // [2]
    half* __restrict__ out,              // [3072]
    float* __restrict__ post_out) {      // [4]
    __shared__ float smem[8];
    __shared__ float sm_mix[8];
    __shared__ float sm_pre[4];
    int tid = threadIdx.x;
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

    // 8 warps compute the 8 rows of hc_fn @ flat_norm in parallel!
    int warp = tid >> 5, lane = tid & 31;
    const float* fn_row = hc_fn + (size_t)warp * HY_HCH;
    float acc = 0.0f;
    for (int i = lane; i < HY_HCH; i += 32) {
        acc = fmaf(fn_row[i], __half2float(H[i]) * inv, acc);
    }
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
        float s = p0 * __half2float(H[0 * HY_H + d])
                + p1 * __half2float(H[1 * HY_H + d])
                + p2 * __half2float(H[2 * HY_H + d])
                + p3 * __half2float(H[3 * HY_H + d]);
        out[d] = __float2half(s);
    }
}

__global__ void ihc_post_kernel(half* __restrict__ H, const half* __restrict__ block_out, const float* __restrict__ post) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= HY_H) return;
    float x = __half2float(block_out[d]);
    #pragma unroll
    for (int s = 0; s < HY_HC; ++s) {
        H[s * HY_H + d] = __float2half(__half2float(H[s * HY_H + d]) + post[s] * x);
    }
}

__global__ void ihc_head_kernel(
    const half* __restrict__ H,
    const float* __restrict__ hc_fn,     // [4, 12288]
    const float* __restrict__ hc_base,   // [4]
    const float* __restrict__ hc_scale,  // [1]
    half* __restrict__ out) {            // [3072]
    __shared__ float smem[8];
    __shared__ float sm_pre[4];
    int tid = threadIdx.x;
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
        for (int i = lane; i < HY_HCH; i += 32) acc = fmaf(fn_row[i], __half2float(H[i]) * inv, acc);
        for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
        if (lane == 0) {
            float p = 1.0f / (1.0f + __expf(-(acc * hc_scale[0] + hc_base[warp])));
            sm_pre[warp] = p + HY_HC_EPS;
        }
    }
    __syncthreads();

    float p0 = sm_pre[0], p1 = sm_pre[1], p2 = sm_pre[2], p3 = sm_pre[3];
    for (int d = tid; d < HY_H; d += 256) {
        float s = p0 * __half2float(H[0 * HY_H + d])
                + p1 * __half2float(H[1 * HY_H + d])
                + p2 * __half2float(H[2 * HY_H + d])
                + p3 * __half2float(H[3 * HY_H + d]);
        out[d] = __float2half(s);
    }
}

// Interleaved RoPE on q_pe (n_head heads, stride 256, offset 192) and k_pe (1 head, offset 512 in kv_a)
__global__ void hy_interleaved_rope_q_kernel(half* __restrict__ q_all, int n_head, const int* __restrict__ d_pos, float rope_theta) {
    int h = blockIdx.x;
    int i = threadIdx.x;  // 0..31 -> pair (2*i, 2*i+1) inside [192..255]
    if (h >= n_head || i >= 32) return;
    int pos = *d_pos;
    float freq = powf(rope_theta, -2.0f * (float)i / (float)HY_QK_ROPE);
    float ang = (float)pos * freq;
    float c = cosf(ang), s = sinf(ang);
    half* qp = q_all + h * HY_QK_DIM + HY_QK_NOPE;
    float x0 = __half2float(qp[2 * i]);
    float x1 = __half2float(qp[2 * i + 1]);
    qp[2 * i]     = __float2half(x0 * c - x1 * s);
    qp[2 * i + 1] = __float2half(x0 * s + x1 * c);
}

__global__ void hy_kv_norm_rot_store_kernel(
    const half* __restrict__ kv_a,         // [576] = [kv_cmpr(512), k_pe(64)]
    const float* __restrict__ kv_norm_w,   // [512]
    const float* __restrict__ signs,       // [256]
    const int* __restrict__ d_pos, int cache_cap, int is_swa, float rope_theta,
    half* __restrict__ kv_cache_base) {    // [cache_cap, 576]
    __shared__ float sm_kv[512];
    __shared__ float sm_red[8];
    int tid = threadIdx.x;  // 256 threads
    int pos = *d_pos;
    int slot = is_swa ? (pos % cache_cap) : pos;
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
    for (int i = tid; i < 512; i += 256) {
        sm_kv[i] = sm_kv[i] * inv * kv_norm_w[i];
    }
    __syncthreads();

    // 2 warps (warp 0 -> blk 0 [0..255], warp 1 -> blk 1 [256..511]) apply RHT-256 and write kv_cache_slot[0..511]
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
    // Warp 2 applies interleaved RoPE to k_pe[64] and writes kv_cache_slot[512..575]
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

// Absorbed MLA Q_nope -> Q_abs_rot[h][512] = W_kb_rot[h]^T @ q_nope[h]
// Vectorized: Grid = (n_head), Block = (128): each thread computes 4 contiguous columns (coalesced uint32_t load!)
// All 32 threads in warp g (0..3) share the exact same scale group g = tid >> 5.
__global__ void __launch_bounds__(128) mla_q_absorb_q8_kernel(
    const half* __restrict__ q_all,        // [n_head, 256]
    const half* __restrict__ kvb_s0,       // [n_head * 448, 4]
    const uint32_t* __restrict__ kvb_u32,  // [n_head * 448, 128]
    half* __restrict__ q_abs_rot) {        // [n_head, 512]
    __shared__ float sm_qn[HY_QK_NOPE];
    int h = blockIdx.x, tid = threadIdx.x;
    sm_qn[tid] = __half2float(q_all[h * HY_QK_DIM + tid]);
    if (tid < HY_QK_NOPE - 128) sm_qn[tid + 128] = __half2float(q_all[h * HY_QK_DIM + tid + 128]);
    __syncthreads();

    int row_base = h * (HY_QK_NOPE + HY_V_DIM);
    int g = tid >> 5;  // 0..3 (uniform across warp!)
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = 0; j < HY_QK_NOPE; ++j) {
        int r = row_base + j;
        float qv = sm_qn[j] * __half2float(__ldg(kvb_s0 + (size_t)r * 4 + g));
        uint32_t w4 = __ldg(kvb_u32 + (size_t)r * 128 + tid);
        a0 = fmaf(qv, (float)(int8_t)(w4 & 0xFF), a0);
        a1 = fmaf(qv, (float)(int8_t)((w4 >> 8) & 0xFF), a1);
        a2 = fmaf(qv, (float)(int8_t)((w4 >> 16) & 0xFF), a2);
        a3 = fmaf(qv, (float)(int8_t)((w4 >> 24) & 0xFF), a3);
    }
    half2* dst2 = (half2*)(q_abs_rot + h * HY_KV_RANK);
    dst2[2 * tid + 0] = __float22half2_rn(make_float2(a0, a1));
    dst2[2 * tid + 1] = __float22half2_rn(make_float2(a2, a3));
}

// Absorbed MLA attention + Learnable Sink + Sliding Window (online softmax, vectorized half2 loads)
// Grid = (n_head), Block = (256)
__global__ void __launch_bounds__(256) mla_attn_sink_kernel(
    const half* __restrict__ q_abs_rot,    // [n_head, 512]
    const half* __restrict__ q_all,        // [n_head, 256] (q_pe at +192)
    const half* __restrict__ kv_cache,     // [cache_cap, 576]
    const float* __restrict__ sinks,       // [n_head]
    const int* __restrict__ d_pos, int cache_cap, int is_swa,
    half* __restrict__ o_lat_rot) {        // [n_head, 512]
    __shared__ float2 sm_qabs[256];
    __shared__ float2 sm_qpe[32];
    __shared__ float sm_red[8];
    int h = blockIdx.x, tid = threadIdx.x;
    sm_qabs[tid] = __half22float2(((const half2*)(q_abs_rot + h * 512))[tid]);
    if (tid < 32) sm_qpe[tid] = __half22float2(((const half2*)(q_all + h * 256 + HY_QK_NOPE))[tid]);
    __syncthreads();

    int pos = *d_pos;
    int t_start = is_swa ? max(0, pos - HY_SWA_WIN + 1) : 0;
    float scale = 0.0625f;  // 1 / sqrt(256)
    float m_max = sinks[h]; // Learnable sink initializes running max!
    float denom = 1.0f;     // exp(sink - sink) = 1.0 (sink contributes 0 to value)
    float2 o = make_float2(0.0f, 0.0f);
    float2 qa = sm_qabs[tid];
    float2 qp = (tid < 32) ? sm_qpe[tid] : make_float2(0.0f, 0.0f);

    for (int t = t_start; t <= pos; ++t) {
        int slot = is_swa ? (t % cache_cap) : t;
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
    ((half2*)(o_lat_rot + h * 512))[tid] = __float22half2_rn(make_float2(o.x * inv_d, o.y * inv_d));
}

// Coalesced dp4a Absorbed MLA V projection + Gated MLA output:
//   attn_out[h][j] = (W_vb_rot[h][j, :] @ o_lat_rot[h]) * sigmoid(gate[h*256 + j])
// Grid = (n_head, 4), Block = (256 = 8 warps): each block computes 64 rows (4 iters x 8 warps x 2 rows).
// Each lane holds 1 int4 (16 elems) of o_lat_rot[h], doing 1 coalesced int4 load + dp4a per row!
__global__ void __launch_bounds__(256) mla_v_proj_gate_q8_kernel(
    const half* __restrict__ o_lat_rot,    // [n_head, 512]
    const half* __restrict__ kvb_s0,       // [n_head * 448, 4]
    const int4* __restrict__ kvb_q4,       // [n_head * 448, 32]
    const half* __restrict__ gate,         // [n_head * 256]
    half* __restrict__ attn_out) {         // [n_head * 256]
    __shared__ int4 sm_o4[32];
    __shared__ float sm_osc[4];
    int h = blockIdx.x, by = blockIdx.y, tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;

    // Warps 0 & 1 quantize o_lat_rot[h][0..511] into 4 group-128 INT8 blocks in shared memory
    if (warp < 2) {
        union { int4 v; half h[8]; } ld;
        ld.v = __ldg((const int4*)(o_lat_rot + h * 512 + warp * 256) + lane);
        float v[8];
        float mx = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) { v[r] = __half2float(ld.h[r]); mx = fmaxf(mx, fabsf(v[r])); }
        #pragma unroll
        for (int m = 8; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
        float sc = fmaxf(mx / 127.0f, 1e-8f);
        float inv = 1.0f / sc;
        if ((lane & 15) == 0) sm_osc[warp * 2 + (lane >> 4)] = sc;
        uint32_t w0 = 0, w1 = 0;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int q0 = max(-127, min(127, __float2int_rn(v[r] * inv)));
            int q1 = max(-127, min(127, __float2int_rn(v[r + 4] * inv)));
            w0 |= ((uint32_t)(q0 & 0xFF)) << (r * 8);
            w1 |= ((uint32_t)(q1 & 0xFF)) << (r * 8);
        }
        ((int2*)sm_o4)[warp * 32 + lane] = make_int2((int)w0, (int)w1);
    }
    __syncthreads();

    int4 xv = sm_o4[lane];
    int g = lane >> 3;  // 0..3
    float xsc = sm_osc[g];
    int row_head = h * (HY_QK_NOPE + HY_V_DIM) + HY_QK_NOPE;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int j0 = by * 64 + (it * 8 + warp) * 2;
        int r0 = row_head + j0;
        int4 w0 = __ldg(kvb_q4 + (size_t)r0 * 32 + lane);
        int4 w1 = __ldg(kvb_q4 + (size_t)(r0 + 1) * 32 + lane);
        int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
        int d1 = dp4a(w1.x, xv.x, dp4a(w1.y, xv.y, dp4a(w1.z, xv.z, dp4a(w1.w, xv.w, 0))));
        float acc0 = __half2float(__ldg(kvb_s0 + (size_t)r0 * 4 + g)) * xsc * (float)d0;
        float acc1 = __half2float(__ldg(kvb_s0 + (size_t)(r0 + 1) * 4 + g)) * xsc * (float)d1;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
        }
        if (lane == 0) {
            float g0 = 1.0f / (1.0f + __expf(-__half2float(gate[h * HY_V_DIM + j0])));
            float g1 = 1.0f / (1.0f + __expf(-__half2float(gate[h * HY_V_DIM + j0 + 1])));
            attn_out[h * HY_V_DIM + j0]     = __float2half(acc0 * g0);
            attn_out[h * HY_V_DIM + j0 + 1] = __float2half(acc1 * g1);
        }
    }
}

// Fast 2-stage GPU Argmax for greedy decoding (copies 4 bytes instead of 483 KB!)
__global__ void argmax_stage1_kernel(const float* __restrict__ x, int n, float* __restrict__ b_val, int* __restrict__ b_idx) {
    __shared__ float sv[8];
    __shared__ int si[8];
    int tid = threadIdx.x;
    int i = blockIdx.x * 256 + tid;
    float best_v = -1e38f;
    int best_i = 0;
    for (int idx = i; idx < n; idx += gridDim.x * 256) {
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
        b_val[blockIdx.x] = mv;
        b_idx[blockIdx.x] = mi;
    }
}

__global__ void argmax_stage2_kernel(const float* __restrict__ b_val, const int* __restrict__ b_idx, int nb, int* __restrict__ out) {
    __shared__ float sv[8];
    __shared__ int si[8];
    int tid = threadIdx.x;
    float best_v = (tid < nb) ? b_val[tid] : -1e38f;
    int best_i = (tid < nb) ? b_idx[tid] : 0;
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
        *out = mi;
    }
}

// Hy4.1 Sigmoid + Bias Top-16 MoE Router (routed_scaling_factor = 3.998)
__global__ void hy_router_top16_kernel(
    const float* __restrict__ logits,     // [512]
    const float* __restrict__ corr_bias,  // [512]
    int* __restrict__ topk_ids,           // [16]
    float* __restrict__ topk_w) {         // [16]
    __shared__ float sm_prob[HY_EXPERTS];
    __shared__ float sm_sel[HY_EXPERTS];
    int tid = threadIdx.x;  // 256 threads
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

// Clamped SwiGLU (swiglu_limit = 10.0) + RHT-256 + INT8 quantization for routed experts [16, 3072] -> [16, 1536]
// Grid = (1536/256 = 6, 16), Block = (32)
__global__ void moe_clamped_swiglu_rht256_i8_kernel(
    const half* __restrict__ gu_all,      // [16, 3072]: [gate(0..1535), up(1536..3071)]
    const float* __restrict__ signs,
    int2* __restrict__ out_i8_all,        // [16, 1536/8]
    float* __restrict__ out_sc_all) {     // [16, 6]
    int blk = blockIdx.x, slot = blockIdx.y, lane = threadIdx.x;
    const half* g_ptr = gu_all + (size_t)slot * (2 * HY_MOE_I) + blk * 256 + lane * 8;
    const half* u_ptr = g_ptr + HY_MOE_I;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float g = fminf(__half2float(g_ptr[r]), HY_SWIGLU_CL);
        float u = __half2float(u_ptr[r]);
        float ga = g / (1.0f + __expf(-g));
        float ua = fminf(fmaxf(u, -HY_SWIGLU_CL), HY_SWIGLU_CL);
        v[r] = (ga * ua) * signs[lane * 8 + r];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8_all + (size_t)slot * (HY_MOE_I / 8), out_sc_all + (size_t)slot * (HY_MOE_I / 256));
}

// Weighted sum of 16 routed experts [16, 1536] -> moe_lat[1536]
__global__ void moe_weighted_sum_kernel(
    const half* __restrict__ dn_all, const float* __restrict__ topk_w, half* __restrict__ out) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= HY_MOE_LAT) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < HY_TOPK; ++k) {
        acc = fmaf(topk_w[k], __half2float(dn_all[(size_t)k * HY_MOE_LAT + d]), acc);
    }
    out[d] = __float2half(acc);
}

// Unclamped SwiGLU + RHT-256 + INT8 quantization (for L0 dense [13824] and shared expert [1536])
__global__ void swiglu_rht256_i8_kernel(
    const half* __restrict__ g_in, const half* __restrict__ u_in, const float* __restrict__ signs,
    int2* __restrict__ out_i8, float* __restrict__ out_sc) {
    int blk = blockIdx.x, lane = threadIdx.x;
    int base = blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float g = __half2float(g_in[base + r]);
        float u = __half2float(u_in[base + r]);
        v[r] = ((g / (1.0f + __expf(-g))) * u) * signs[lane * 8 + r];
    }
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8, out_sc);
}

__global__ void add_vec_kernel(const half* __restrict__ a, const half* __restrict__ b, int n, half* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
}

#include "vortexq_hy41_dfly.cuh"

// ============================================================================
// GPU Tensor Wrappers & Multi-Shard VXQ2 Model Loader
// ============================================================================
struct Q8Mat {
    int M = 0, K = 0;
    bool is_q4 = false;
    int prog_bits = 0;       // 0 = legacy Q8/Q4, 3/4/6/8 = progressive mid-riser/lossless
    bool prog_symm = false;  // true = lossless symmetric grid (u-128)*s
    const half* s0 = nullptr;
    const int4* q = nullptr;
    const int2* q4 = nullptr;
    const uint32_t* p0 = nullptr;  // TYPE_PROG_Q3 packed 3-bit planes
    const uint32_t* p2 = nullptr;  // TYPE_PROG_Q6 bottom 2-bit planes
    bool valid() const { return q != nullptr || q4 != nullptr || p0 != nullptr; }
};

struct FP16Mat {
    int M = 0, K = 0;
    const half* w = nullptr;
};

struct DFlyLayerWeights {
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    const float *q_a_norm = nullptr, *kv_a_norm = nullptr;
    const float *attn_post_norm = nullptr, *attn_sinks = nullptr;
    Q8Mat wq_a, wq_b, wkv_a, wkv_b, wo, linear_gate_q8;
    FP16Mat linear_gate;
    Q8Mat mlp_gate, mlp_up, mlp_down;
};

struct DFlyWeights {
    bool has_dfly = false;
    DFlyLayerWeights layers[DFLY_LAYERS];
    const float *final_norm = nullptr;
    const float *enorm = nullptr, *hnorm = nullptr;
    const float *fuse_g0 = nullptr, *fuse_g1 = nullptr, *fuse_g2 = nullptr;
    Q8Mat eh_proj;
    const float *lc_hnorm = nullptr, *lc_enorm = nullptr, *lc_slot_scale = nullptr;
    Q8Mat lc_gate, lc_up, lc_down, lc_out_q8;
};

struct LayerWeights {
    bool is_swa = false;
    bool is_dense = false;
    int n_head = HY_NH_FULL;

    // iHC
    const float *hc_attn_base = nullptr, *hc_attn_fn = nullptr, *hc_attn_scale = nullptr;
    const float *hc_mlp_base = nullptr, *hc_mlp_fn = nullptr, *hc_mlp_scale = nullptr;

    // Attention
    const float *attn_norm = nullptr, *q_a_norm = nullptr, *kv_a_norm = nullptr;
    const float *attn_post_norm = nullptr, *attn_sinks = nullptr;
    Q8Mat wq_a, wq_b, wkv_a, wkv_b, wo;
    FP16Mat linear_gate;
    Q8Mat linear_gate_q8;

    // FFN / Latent MoE
    const float *ffn_norm = nullptr, *ffn_post_norm = nullptr;
    Q8Mat dense_gate, dense_up, dense_down;

    FP16Mat moe_gate;
    const float* moe_bias = nullptr;
    Q8Mat routed_down, routed_up;
    Q8Mat sh_gate, sh_up, sh_down;
    const uint8_t *moe_gu = nullptr, *moe_dn = nullptr;
};

static void pread_all(int fd, void* dst, size_t nbytes, off_t off) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, off + (off_t)done);
        if (r <= 0) {
            perror("pread");
            exit(1);
        }
        done += (size_t)r;
    }
}

struct Hy41Model {
    VXQHeader hdr{};
    Hy41Tokenizer tok;
    bool use_q8_gate = true;
    bool use_q4_dense = true;

    // Codebooks & signs
    int* d_cb4_i1 = nullptr;
    int2* d_cb8_i2 = nullptr;
    float* d_signs = nullptr;
    float cb4_scale = 0.0f, cb8_scale = 0.0f;

    // Top-level weights
    int embed_qtype = TYPE_Q8;
    const half* embed_s0 = nullptr;
    const int8_t* embed_q = nullptr;
    const uint16_t* embed_bf16 = nullptr;
    const float *final_norm = nullptr, *hc_head_base = nullptr, *hc_head_fn = nullptr, *hc_head_scale = nullptr;
    Q8Mat lm_head;

    LayerWeights layers[HY_LAYERS];
    DFlyWeights dfly;
    std::vector<void*> gpu_arenas;
    size_t total_gpu_bytes = 0;

    ~Hy41Model() {
        for (void* p : gpu_arenas) cudaFree(p);
        if (d_cb4_i1) cudaFree(d_cb4_i1);
        if (d_cb8_i2) cudaFree(d_cb8_i2);
        if (d_signs) cudaFree(d_signs);
    }

    static bool is_dfly_kept_tensor(const std::string& name) {
        if (name.rfind("dfly_layers.", 0) != 0) return false;
        std::string tail = name.substr(12);
        if (tail == "final_norm.weight" ||
            tail == "mtp_fusion.enorm.weight" || tail == "mtp_fusion.hnorm.weight" ||
            tail == "mtp_fusion.eh_proj.weight" || tail == "mtp_fusion.gate" ||
            tail == "mtp_fusion.gate1" || tail == "mtp_fusion.gate2" ||
            tail == "logit_correction.hidden_norm.weight" || tail == "logit_correction.embed_norm.weight" ||
            tail == "logit_correction.gate_proj.weight" || tail == "logit_correction.up_proj.weight" ||
            tail == "logit_correction.down_proj.weight" || tail == "logit_correction.out_proj.weight" ||
            tail == "logit_correction.slot_scale") {
            return true;
        }
        size_t dot = tail.find('.');
        if (dot == std::string::npos || tail[0] < '0' || tail[0] > '9') return false;
        int di = std::atoi(tail.c_str());
        if (di < 0 || di >= DFLY_LAYERS) return false;
        std::string sub = tail.substr(dot + 1);
        return sub == "input_layernorm.weight" || sub == "post_attention_layernorm.weight" ||
               sub == "self_attn.q_a_layernorm.weight" || sub == "self_attn.kv_a_layernorm.weight" ||
               sub == "self_attn.post_proj_norm.weight" || sub == "self_attn.learnable_sink_param" ||
               sub == "self_attn.q_a_proj.weight" || sub == "self_attn.q_b_proj.weight" ||
               sub == "self_attn.kv_a_proj_with_mqa.weight" || sub == "self_attn.kv_b_proj.weight" ||
               sub == "self_attn.o_proj.weight" || sub == "self_attn.linear_gate.weight" ||
               sub == "mlp.gate_proj.weight" || sub == "mlp.up_proj.weight" || sub == "mlp.down_proj.weight";
    }

    static bool is_kept_tensor(const std::string& name, bool load_dfly) {
        if (name.rfind("dfly_layers.", 0) == 0) return load_dfly && is_dfly_kept_tensor(name);
        if (name.find(".engram_layer.") != std::string::npos ||
            name.find(".compressed_indexer.") != std::string::npos) {
            return false;
        }
        if (name == "embed_tokens" || name == "lm_head" || name == "norm.weight" ||
            name == "hc_head.hc_head_base" || name == "hc_head.hc_head_fn" || name == "hc_head.hc_head_scale") {
            return true;
        }
        if (name.size() >= 3 && name[0] == 'L') {
            size_t dot = name.find('.');
            if (dot == std::string::npos) return false;
            int li = std::atoi(name.c_str() + 1);
            if (li < 0 || li >= HY_LAYERS) return false;
            std::string sub = name.substr(dot + 1);
            return sub == "hc_attn_layer.hc_pre.hc_base" || sub == "hc_attn_layer.hc_pre.hc_fn" ||
                   sub == "hc_attn_layer.hc_pre.hc_scale" || sub == "hc_mlp_layer.hc_pre.hc_base" ||
                   sub == "hc_mlp_layer.hc_pre.hc_fn" || sub == "hc_mlp_layer.hc_pre.hc_scale" ||
                   sub == "input_layernorm.weight" || sub == "post_attention_layernorm.weight" ||
                   sub == "self_attn.q_a_layernorm.weight" || sub == "self_attn.kv_a_layernorm.weight" ||
                   sub == "self_attn.post_proj_norm.weight" || sub == "self_attn.learnable_sink_param" ||
                   sub == "self_attn.q_a_proj.weight" || sub == "self_attn.q_b_proj.weight" ||
                   sub == "self_attn.kv_a_proj_with_mqa.weight" || sub == "self_attn.kv_b_proj.weight" ||
                   sub == "self_attn.o_proj.weight" || sub == "self_attn.linear_gate.weight" ||
                   sub == "mlp.post_fc2_norm.weight" || sub == "mlp.combine_output_norm.weight" ||
                   sub == "mlp.gate_proj.weight" || sub == "mlp.up_proj.weight" || sub == "mlp.down_proj.weight" ||
                   sub == "mlp.gate.weight" || sub == "mlp.gate.e_score_correction_bias" ||
                   sub == "mlp.routed_expert_down_proj.weight" || sub == "mlp.routed_expert_up_proj.weight" ||
                   sub == "mlp.shared_experts.gate_proj.weight" || sub == "mlp.shared_experts.up_proj.weight" ||
                   sub == "mlp.shared_experts.down_proj.weight" || sub == "moe.gu" || sub == "moe.dn";
        }
        return false;
    }

    static bool is_quantized_gate(const TensorMeta& m, bool q8_gate) {
        return q8_gate && m.qtype == TYPE_FP16 && m.cols % 256 == 0 &&
               m.name.size() > 28 && m.name.compare(m.name.size() - 28, 28, "self_attn.linear_gate.weight") == 0;
    }

    static bool is_quantized_lc_out(const TensorMeta& m) {
        return m.qtype == TYPE_FP16 && m.cols == DFLY_LC_RANK &&
               m.name == "dfly_layers.logit_correction.out_proj.weight";
    }

    static bool is_q4_dense_tensor(const TensorMeta& m, bool q4_dense) {
        if (!q4_dense || m.qtype != TYPE_Q8 || (m.cols % GROUP_SIZE) != 0) return false;
        if (m.name.rfind("dfly_layers.", 0) == 0) {
            std::string tail = m.name.substr(12);
            if (tail == "logit_correction.gate_proj.weight" || tail == "logit_correction.up_proj.weight") return true;
            size_t dot = tail.find('.');
            if (dot == std::string::npos || tail[0] < '0' || tail[0] > '9') return false;
            std::string sub = tail.substr(dot + 1);
            return sub == "self_attn.o_proj.weight" || sub == "self_attn.q_b_proj.weight" ||
                   sub == "mlp.gate_proj.weight" || sub == "mlp.up_proj.weight" || sub == "mlp.down_proj.weight";
        }
        if (m.name.size() >= 3 && m.name[0] == 'L') {
            size_t dot = m.name.find('.');
            if (dot == std::string::npos) return false;
            std::string sub = m.name.substr(dot + 1);
            return sub == "self_attn.o_proj.weight" || sub == "self_attn.q_b_proj.weight" ||
                   sub == "mlp.gate_proj.weight" || sub == "mlp.up_proj.weight" || sub == "mlp.down_proj.weight" ||
                   sub == "mlp.routed_expert_down_proj.weight" || sub == "mlp.routed_expert_up_proj.weight" ||
                   sub == "mlp.shared_experts.gate_proj.weight" || sub == "mlp.shared_experts.up_proj.weight" ||
                   sub == "mlp.shared_experts.down_proj.weight";
        }
        return false;
    }

    static size_t q8_nbytes(int rows, int cols) {
        return (size_t)rows * (cols / GROUP_SIZE) * sizeof(half) + (size_t)rows * cols;
    }

    static size_t q4_nbytes(int rows, int cols) {
        return (size_t)rows * (cols / GROUP_SIZE) * sizeof(half) + (size_t)rows * (cols / 2);
    }

    static bool contains_hy41_ci(const std::string& s) {
        std::string lo = s;
        for (char& c : lo) c = (char)std::tolower((unsigned char)c);
        return lo.find("hy4.1") != std::string::npos || lo.find("hy41") != std::string::npos;
    }

    static std::vector<std::string> discover_shards(const std::string& input_path) {
        struct stat st{};
        if (stat(input_path.c_str(), &st) != 0) {
            fprintf(stderr, "Cannot open path: %s\n", input_path.c_str());
            exit(1);
        }
        std::string dir_path, match_prefix;
        if (S_ISDIR(st.st_mode)) {
            dir_path = input_path;
        } else {
            size_t pos = input_path.find(".shard-");
            if (pos == std::string::npos) return {input_path};
            size_t slash = input_path.find_last_of('/');
            dir_path = (slash == std::string::npos) ? "." : input_path.substr(0, slash);
            std::string fname = (slash == std::string::npos) ? input_path : input_path.substr(slash + 1);
            match_prefix = fname.substr(0, fname.find(".shard-") + 7);
        }
        DIR* dp = opendir(dir_path.c_str());
        if (!dp) return {input_path};
        std::vector<std::string> all_vxq;
        std::map<std::string, std::vector<std::string>> shard_groups;
        while (struct dirent* de = readdir(dp)) {
            std::string fn = de->d_name;
            if (fn.size() < 4 || fn.substr(fn.size() - 4) != ".vxq") continue;
            // Skip companion progressive plane-delta files (auto-opened next to .p0_q3.vxq)
            if (fn.size() > 10 &&
                (fn.compare(fn.size() - 10, 10, ".p1_q4.vxq") == 0 ||
                 fn.compare(fn.size() - 10, 10, ".p2_q6.vxq") == 0 ||
                 fn.compare(fn.size() - 10, 10, ".p3_q8.vxq") == 0)) continue;
            if (!match_prefix.empty()) {
                if (fn.rfind(match_prefix, 0) == 0) all_vxq.push_back(dir_path + "/" + fn);
                continue;
            }
            size_t spos = fn.find(".shard-");
            if (spos != std::string::npos) {
                shard_groups[fn.substr(0, spos + 7)].push_back(dir_path + "/" + fn);
            }
            all_vxq.push_back(dir_path + "/" + fn);
        }
        closedir(dp);
        if (!match_prefix.empty()) {
            std::sort(all_vxq.begin(), all_vxq.end());
            return all_vxq.empty() ? std::vector<std::string>{input_path} : all_vxq;
        }
        // Directory mode: avoid mixing shards from different models in the same directory!
        if (!shard_groups.empty()) {
            const std::vector<std::string>* best = nullptr;
            for (const auto& kv : shard_groups) {
                if (contains_hy41_ci(kv.first)) {
                    if (!best || kv.second.size() > best->size()) best = &kv.second;
                }
            }
            if (!best) {
                for (const auto& kv : shard_groups) {
                    if (!best || kv.second.size() > best->size()) best = &kv.second;
                }
            }
            std::vector<std::string> shards = *best;
            std::sort(shards.begin(), shards.end());
            return shards;
        }
        for (const auto& p : all_vxq) {
            if (contains_hy41_ci(p)) return {p};
        }
        std::sort(all_vxq.begin(), all_vxq.end());
        return all_vxq.empty() ? std::vector<std::string>{input_path} : all_vxq;
    }

    void load(const std::vector<std::string>& shard_paths, bool q8_gate = true, bool load_dfly = true, bool q4_dense = true,
              const vxq_prog::ProgressiveConfig& prog_cfg = {}) {
        use_q8_gate = q8_gate;
        use_q4_dense = q4_dense;
        auto t0 = std::chrono::steady_clock::now();
        for (int li = 0; li < HY_LAYERS; ++li) {
            layers[li].is_swa = (HY_IS_SWA[li] != 0);
            layers[li].is_dense = (li == 0);
            layers[li].n_head = layers[li].is_swa ? HY_NH_SWA : HY_NH_FULL;
        }

        // Reusable double-buffered pinned host staging (2 x 32 MiB) + async load stream
        constexpr size_t STAGE_BYTES = 32ULL << 20;
        uint8_t* h_stage[2] = {nullptr, nullptr};
        CUDA_CHECK(cudaHostAlloc(&h_stage[0], STAGE_BYTES, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_stage[1], STAGE_BYTES, cudaHostAllocDefault));
        cudaStream_t load_stream = nullptr;
        CUDA_CHECK(cudaStreamCreate(&load_stream));
        cudaEvent_t stage_ev[2] = {nullptr, nullptr};
        CUDA_CHECK(cudaEventCreateWithFlags(&stage_ev[0], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&stage_ev[1], cudaEventDisableTiming));
        int cur_stage = 0;

        // Reusable GPU scratch for on-the-fly FP16/Q8 -> Q8/Q4 conversion (max 16384 * 3072 * 2 = 96 MiB)
        half* d_gate_tmp = nullptr;
        size_t d_gate_tmp_bytes = 0;
        if (use_q8_gate || use_q4_dense || load_dfly) {
            d_gate_tmp_bytes = (size_t)HY_NH_MAX * HY_V_DIM * HY_H * sizeof(half);
            CUDA_CHECK(cudaMalloc(&d_gate_tmp, d_gate_tmp_bytes));
        }

        // Reusable GPU staging buffers for progressive bit-plane merging (allocated on demand)
        uint8_t* d_prog_stage[4] = {nullptr, nullptr, nullptr, nullptr};
        size_t d_prog_stage_cap[4] = {0, 0, 0, 0};
        auto ensure_prog_stage = [&](int pid, size_t need) -> uint8_t* {
            if (need > d_prog_stage_cap[pid]) {
                if (d_prog_stage[pid]) cudaFree(d_prog_stage[pid]);
                CUDA_CHECK(cudaMalloc(&d_prog_stage[pid], need));
                d_prog_stage_cap[pid] = need;
            }
            return d_prog_stage[pid];
        };

        auto stream_file_to_gpu = [&](int fd, off_t file_off, size_t nbytes, void* gpu_dst) {
            uint8_t* dst = (uint8_t*)gpu_dst;
            size_t done = 0;
            while (done < nbytes) {
                size_t chunk = std::min(STAGE_BYTES, nbytes - done);
                CUDA_CHECK(cudaEventSynchronize(stage_ev[cur_stage]));
                pread_all(fd, h_stage[cur_stage], chunk, file_off + (off_t)done);
                CUDA_CHECK(cudaMemcpyAsync(dst + done, h_stage[cur_stage], chunk, cudaMemcpyHostToDevice, load_stream));
                CUDA_CHECK(cudaEventRecord(stage_ev[cur_stage], load_stream));
                posix_fadvise(fd, file_off + (off_t)done, (off_t)chunk, POSIX_FADV_DONTNEED);
                cur_stage ^= 1;
                done += chunk;
            }
        };

        // Cached host signs for FNV-1a checksum verification of progressive companion planes
        float h_signs[256] = {};

        for (size_t si = 0; si < shard_paths.size(); ++si) {
            auto st0 = std::chrono::steady_clock::now();
            const std::string& path = shard_paths[si];
            int fd = open(path.c_str(), O_RDONLY);
            if (fd < 0) { perror(path.c_str()); exit(1); }
            posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);

            VXQHeader h{};
            pread_all(fd, &h, sizeof(VXQHeader), 0);
            if (memcmp(h.magic, "VXQ2", 4) != 0) {
                fprintf(stderr, "Invalid VXQ2 magic in %s\n", path.c_str());
                exit(1);
            }

            if (si == 0) {
                hdr = h;
                std::vector<uint8_t> cb_buf(2048 + 1024 + 4096);
                pread_all(fd, cb_buf.data(), cb_buf.size(), (off_t)hdr.codebook_offset);
                const uint16_t* cb4_raw = (const uint16_t*)(cb_buf.data());
                const float* signs_raw  = (const float*)(cb_buf.data() + 2048);
                const uint16_t* cb8_raw = (const uint16_t*)(cb_buf.data() + 2048 + 1024);
                memcpy(h_signs, signs_raw, sizeof(h_signs));

                std::vector<float> cb4_f(256 * 4), cb8_f(256 * 8);
                float cb4_max = 1e-6f, cb8_max = 1e-6f;
                for (int i = 0; i < 256 * 4; ++i) {
                    half hv; memcpy(&hv, &cb4_raw[i], 2);
                    cb4_f[i] = __half2float(hv);
                    cb4_max = std::max(cb4_max, std::fabs(cb4_f[i]));
                }
                for (int i = 0; i < 256 * 8; ++i) {
                    half hv; memcpy(&hv, &cb8_raw[i], 2);
                    cb8_f[i] = __half2float(hv);
                    cb8_max = std::max(cb8_max, std::fabs(cb8_f[i]));
                }
                cb4_scale = cb4_max / 127.0f;
                cb8_scale = cb8_max / 127.0f;
                std::vector<int> cb4_i1(256);
                std::vector<int2> cb8_i2(256);
                for (int i = 0; i < 256; ++i) {
                    uint32_t w = 0;
                    for (int j = 0; j < 4; ++j)
                        w |= ((uint32_t)(std::max(-127, std::min(127, (int)std::lrintf(cb4_f[i * 4 + j] / cb4_scale))) & 0xFF)) << (j * 8);
                    cb4_i1[i] = (int)w;
                    uint32_t w0 = 0, w1 = 0;
                    for (int j = 0; j < 4; ++j) {
                        w0 |= ((uint32_t)(std::max(-127, std::min(127, (int)std::lrintf(cb8_f[i * 8 + j] / cb8_scale))) & 0xFF)) << (j * 8);
                        w1 |= ((uint32_t)(std::max(-127, std::min(127, (int)std::lrintf(cb8_f[i * 8 + 4 + j] / cb8_scale))) & 0xFF)) << (j * 8);
                    }
                    cb8_i2[i] = make_int2((int)w0, (int)w1);
                }
                CUDA_CHECK(cudaMalloc(&d_cb4_i1, 256 * sizeof(int)));
                CUDA_CHECK(cudaMemcpy(d_cb4_i1, cb4_i1.data(), 256 * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&d_cb8_i2, 256 * sizeof(int2)));
                CUDA_CHECK(cudaMemcpy(d_cb8_i2, cb8_i2.data(), 256 * sizeof(int2), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&d_signs, 256 * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(d_signs, signs_raw, 256 * sizeof(float), cudaMemcpyHostToDevice));

                uint64_t dlen0 = 0;
                pread_all(fd, &dlen0, 8, (off_t)h.dir_offset);
                std::string djson0((size_t)dlen0, '\0');
                pread_all(fd, djson0.data(), (size_t)dlen0, (off_t)(h.dir_offset + 8));
                auto e0 = parse_dir_json(djson0);
                uint64_t tok_end = h.dir_offset;
                for (const auto& m : e0) if (m.offset > hdr.tokenizer_offset) tok_end = std::min(tok_end, m.offset);
                std::vector<uint8_t> tok_buf((size_t)(tok_end - hdr.tokenizer_offset));
                pread_all(fd, tok_buf.data(), tok_buf.size(), (off_t)hdr.tokenizer_offset);
                tok.load(tok_buf.data());
            }

            uint64_t dlen = 0;
            pread_all(fd, &dlen, 8, (off_t)h.dir_offset);
            std::string djson((size_t)dlen, '\0');
            pread_all(fd, djson.data(), (size_t)dlen, (off_t)(h.dir_offset + 8));
            auto entries = parse_dir_json(djson);

            // Auto-discover companion progressive planes (.p1_q4, .p2_q6, .p3_q8) next to .p0_q3.vxq
            vxq_prog::ProgressivePlaneSet pset;
            if (vxq_prog::ProgressivePlaneSet::has_p0_suffix(path)) {
                uint64_t ck = vxq_prog::fnv1a64_update(vxq_prog::FNV1A64_INIT, h_signs, sizeof(h_signs));
                for (const auto& m : entries) {
                    if (vxq_prog::is_prog_qtype(m.qtype) || vxq_prog::is_moe_prog_qtype(m.qtype)) {
                        ck = vxq_prog::fnv1a64_tensor_meta(ck, m.name, (uint32_t)m.rows, (uint32_t)m.cols);
                    }
                }
                pset.open_companions(path, ck);
                fprintf(stderr, "[hy41-prog] Shard %zu: progressive bit-sliced (max available = Q%d)\n",
                        si + 1, pset.max_avail_bits);
            }

            // Precompute per-layer expert salience from router gate weights + bias if progressive MoE is present
            std::unordered_map<int, std::vector<float>> layer_salience;
            if (pset.is_progressive) {
                std::unordered_map<std::string, const TensorMeta*> by_name;
                for (const auto& m : entries) by_name[m.name] = &m;
                for (int li = 0; li < HY_LAYERS; ++li) {
                    auto it_g = by_name.find("L" + std::to_string(li) + ".mlp.gate.weight");
                    if (it_g == by_name.end()) continue;
                    const TensorMeta& mg = *it_g->second;
                    std::vector<uint16_t> gw((size_t)mg.rows * mg.cols);
                    pread_all(fd, gw.data(), gw.size() * 2, (off_t)mg.offset);
                    std::vector<float> sal(mg.rows, 1.0f);
                    for (int e = 0; e < mg.rows; ++e) {
                        double sq = 0.0;
                        for (int k = 0; k < mg.cols; ++k) {
                            half hv; memcpy(&hv, &gw[(size_t)e * mg.cols + k], 2);
                            float fv = __half2float(hv);
                            sq += (double)fv * fv;
                        }
                        sal[e] = (float)std::sqrt(sq);
                    }
                    auto it_b = by_name.find("L" + std::to_string(li) + ".mlp.gate.e_score_correction_bias");
                    if (it_b != by_name.end()) {
                        std::vector<float> bv(mg.rows);
                        pread_all(fd, bv.data(), bv.size() * sizeof(float), (off_t)it_b->second->offset);
                        for (int e = 0; e < mg.rows; ++e) {
                            float c = std::max(-10.0f, std::min(10.0f, bv[e]));
                            sal[e] *= 1.0f / (1.0f + std::exp(-c));
                        }
                    }
                    layer_salience[li] = std::move(sal);
                }
            }

            // Decide bit-width per progressive tensor & per-expert plan for TYPE_MOE_PROG
            std::unordered_map<std::string, int> prog_tensor_bits;
            std::unordered_map<std::string, std::vector<int>> prog_moe_plans;
            auto is_kvb_name = [](const std::string& name) {
                return name.size() >= 22 && name.compare(name.size() - 22, 22, "self_attn.kv_b_proj.weight") == 0;
            };
            if (pset.is_progressive) {
                size_t shard_budget = (prog_cfg.vram_budget_gb > 0.0)
                    ? (size_t)((prog_cfg.vram_budget_gb * 1024.0 * 1024.0 * 1024.0) / (double)shard_paths.size())
                    : 0;
                if (shard_budget > 0) {
                    // Build global budget target list for this shard
                    size_t fixed_b = 0;
                    std::vector<vxq_prog::BudgetTarget> tgts;
                    struct MapRef { std::string name; int exp_idx; size_t tgt_idx; };
                    std::vector<MapRef> refs;
                    for (const auto& m : entries) {
                        if (!is_kept_tensor(m.name, load_dfly)) continue;
                        if (vxq_prog::is_prog_qtype(m.qtype)) {
                            int prio = (m.name == "lm_head" || m.name == "embed_tokens") ? 0 : 1;
                            refs.push_back({m.name, -1, tgts.size()});
                            tgts.push_back({m.rows, m.cols, prio, 1.0f, 3});
                        } else if (vxq_prog::is_moe_prog_qtype(m.qtype)) {
                            int li = (m.name[0] == 'L') ? std::atoi(m.name.c_str() + 1) : -1;
                            const float* sal = layer_salience.count(li) ? layer_salience[li].data() : nullptr;
                            int m_e = m.rows / HY_EXPERTS;
                            for (int e = 0; e < HY_EXPERTS; ++e) {
                                refs.push_back({m.name, e, tgts.size()});
                                tgts.push_back({m_e, m.cols, 2, sal ? sal[e] : 1.0f, 3});
                            }
                        } else {
                            fixed_b += (size_t)m.nbytes;
                        }
                    }
                    vxq_prog::solve_vram_budget(tgts, fixed_b, shard_budget, pset.max_avail_bits);
                    for (const auto& r : refs) {
                        if (r.exp_idx < 0) {
                            prog_tensor_bits[r.name] = tgts[r.tgt_idx].assigned_bits;
                        } else {
                            auto& vec = prog_moe_plans[r.name];
                            if ((int)vec.size() != HY_EXPERTS) vec.assign(HY_EXPERTS, 3);
                            vec[r.exp_idx] = tgts[r.tgt_idx].assigned_bits;
                        }
                    }
                } else {
                    int def_b = vxq_prog::clamp_prog_bits(prog_cfg.default_bits, pset.max_avail_bits);
                    int den_b = vxq_prog::clamp_prog_bits(prog_cfg.dense_bits > 0 ? prog_cfg.dense_bits : def_b, pset.max_avail_bits);
                    int lm_b  = vxq_prog::clamp_prog_bits(prog_cfg.lm_head_bits > 0 ? prog_cfg.lm_head_bits : den_b, pset.max_avail_bits);
                    int emb_b = vxq_prog::clamp_prog_bits(prog_cfg.embed_bits > 0 ? prog_cfg.embed_bits : den_b, pset.max_avail_bits);
                    for (const auto& m : entries) {
                        if (!is_kept_tensor(m.name, load_dfly)) continue;
                        if (vxq_prog::is_prog_qtype(m.qtype)) {
                            if (m.name == "lm_head") prog_tensor_bits[m.name] = lm_b;
                            else if (m.name == "embed_tokens") prog_tensor_bits[m.name] = emb_b;
                            else prog_tensor_bits[m.name] = den_b;
                        } else if (vxq_prog::is_moe_prog_qtype(m.qtype)) {
                            int li = (m.name[0] == 'L') ? std::atoi(m.name.c_str() + 1) : -1;
                            const float* sal = layer_salience.count(li) ? layer_salience[li].data() : nullptr;
                            prog_moe_plans[m.name] = vxq_prog::plan_moe_expert_bits(HY_EXPERTS, sal, prog_cfg, pset.max_avail_bits);
                        }
                    }
                }
            }

            std::vector<const TensorMeta*> kept;
            kept.reserve(entries.size());
            size_t arena_bytes = 0;
            for (const auto& m : entries) {
                if (!is_kept_tensor(m.name, load_dfly)) continue;
                kept.push_back(&m);
                size_t sz = (size_t)m.nbytes;
                if (vxq_prog::is_prog_qtype(m.qtype)) {
                    int tb = prog_tensor_bits.count(m.name) ? prog_tensor_bits[m.name] : pset.max_avail_bits;
                    // kv_b_proj and embed_tokens expand to signed int8 Q8 layout for specialized MLA/embed kernels
                    if (is_kvb_name(m.name) || m.name == "embed_tokens") {
                        sz = q8_nbytes(m.rows, m.cols);
                    } else {
                        sz = vxq_prog::gpu_mat_nbytes(m.rows, m.cols, tb);
                    }
                } else if (vxq_prog::is_moe_prog_qtype(m.qtype)) {
                    const auto& pl = prog_moe_plans[m.name];
                    int m_e = m.rows / HY_EXPERTS;
                    size_t tot = ((size_t)HY_EXPERTS * sizeof(ExpMeta) + 63ULL) & ~63ULL;
                    for (int e = 0; e < HY_EXPERTS; ++e) {
                        tot += (vxq_prog::gpu_mat_nbytes(m_e, m.cols, pl[e]) + 63ULL) & ~63ULL;
                    }
                    sz = tot;
                } else if (is_quantized_gate(m, use_q8_gate)) {
                    sz = use_q4_dense ? q4_nbytes(m.rows, m.cols) : q8_nbytes(m.rows, m.cols);
                } else if (is_quantized_lc_out(m)) {
                    sz = q8_nbytes(m.rows, m.cols);
                } else if (is_q4_dense_tensor(m, use_q4_dense)) {
                    sz = q4_nbytes(m.rows, m.cols);
                }
                arena_bytes += (sz + 255ULL) & ~255ULL;
            }
            std::sort(kept.begin(), kept.end(), [](const TensorMeta* a, const TensorMeta* b) { return a->offset < b->offset; });

            uint8_t* arena = nullptr;
            if (arena_bytes > 0) {
                CUDA_CHECK(cudaMalloc(&arena, arena_bytes));
                gpu_arenas.push_back(arena);
                total_gpu_bytes += arena_bytes;
            }
            size_t cursor = 0;
            auto alloc_in_arena = [&](size_t sz) -> uint8_t* {
                uint8_t* p = arena + cursor;
                cursor += (sz + 255ULL) & ~255ULL;
                return p;
            };
            auto upload_tensor = [&](const TensorMeta& m) -> uint8_t* {
                uint8_t* gp = alloc_in_arena((size_t)m.nbytes);
                stream_file_to_gpu(fd, (off_t)m.offset, (size_t)m.nbytes, gp);
                return gp;
            };

            auto stage_prog_planes = [&](const std::string& name, int rows, int cols,
                                         off_t p0_off, size_t p0_sz,
                                         int target_bits, uint8_t* out_ptrs[4],
                                         size_t expert_byte_off_p1 = 0, size_t expert_byte_off_p2 = 0, size_t expert_byte_off_p3 = 0) {
                out_ptrs[0] = ensure_prog_stage(0, p0_sz);
                stream_file_to_gpu(fd, p0_off, p0_sz, out_ptrs[0]);
                out_ptrs[1] = out_ptrs[2] = out_ptrs[3] = nullptr;
                int np = pset.planes_needed(target_bits);
                size_t exp_offs[4] = {0, expert_byte_off_p1, expert_byte_off_p2, expert_byte_off_p3};
                for (int pid = 1; pid < np; ++pid) {
                    const auto& pe = pset.dirs[pid].at(name);
                    size_t psz = vxq_prog::plane_payload_nbytes(rows, cols, pid);
                    out_ptrs[pid] = ensure_prog_stage(pid, psz);
                    stream_file_to_gpu(pset.fds[pid], (off_t)(pe.offset + exp_offs[pid]), psz, out_ptrs[pid]);
                }
            };

            auto bind_q8 = [&](Q8Mat& dst, const TensorMeta& m) {
                if (vxq_prog::is_prog_qtype(m.qtype)) {
                    int tb = prog_tensor_bits.count(m.name) ? prog_tensor_bits[m.name] : pset.max_avail_bits;
                    bool symm = vxq_prog::is_prog_symm(m.qtype);
                    dst.M = m.rows; dst.K = m.cols;
                    dst.is_q4 = false;
                    uint8_t* stg[4] = {};
                    stage_prog_planes(m.name, m.rows, m.cols, (off_t)m.offset, (size_t)m.nbytes, tb, stg);
                    size_t sb = vxq_prog::s0_nbytes(m.rows, m.cols);
                    if (is_kvb_name(m.name)) {
                        // Expand to signed int8 so absorbed MLA kernels work natively at any bit-width!
                        uint8_t* gp = alloc_in_arena(q8_nbytes(m.rows, m.cols));
                        vxq_prog::launch_gpu_expand_to_i8(m.rows, m.cols, tb, stg[0], stg[1], stg[2], stg[3], gp, load_stream);
                        dst.prog_bits = 0; dst.prog_symm = symm;
                        dst.s0 = (const half*)gp;
                        dst.q  = (const int4*)(gp + sb);
                        dst.q4 = nullptr; dst.p0 = nullptr; dst.p2 = nullptr;
                    } else {
                        size_t gsz = vxq_prog::gpu_mat_nbytes(m.rows, m.cols, tb);
                        uint8_t* gp = alloc_in_arena(gsz);
                        vxq_prog::launch_gpu_assemble_matrix(m.rows, m.cols, tb, stg[0], stg[1], stg[2], stg[3], gp, load_stream);
                        dst.prog_bits = tb; dst.prog_symm = symm;
                        dst.s0 = (const half*)gp;
                        dst.q = nullptr; dst.q4 = nullptr; dst.p0 = nullptr; dst.p2 = nullptr;
                        if (tb <= 3) dst.p0 = (const uint32_t*)(gp + sb);
                        else if (tb <= 4) dst.q4 = (const int2*)(gp + sb);
                        else if (tb <= 6) {
                            dst.q4 = (const int2*)(gp + sb);
                            dst.p2 = (const uint32_t*)(gp + sb + (size_t)m.rows * (m.cols / 2));
                        } else {
                            dst.q = (const int4*)(gp + sb);
                        }
                    }
                    return;
                }
                if (m.qtype != TYPE_Q8) {
                    fprintf(stderr, "Expected TYPE_Q8 or TYPE_PROG_Q3 for %s, got qtype=%d\n", m.name.c_str(), m.qtype);
                    exit(1);
                }
                dst.M = m.rows; dst.K = m.cols;
                dst.prog_bits = 0; dst.prog_symm = false; dst.p0 = nullptr; dst.p2 = nullptr;
                if (is_q4_dense_tensor(m, use_q4_dense)) {
                    if (m.nbytes > d_gate_tmp_bytes) {
                        fprintf(stderr, "Q4 conversion scratch too small for %s (%llu bytes)\n",
                                m.name.c_str(), (unsigned long long)m.nbytes);
                        exit(1);
                    }
                    stream_file_to_gpu(fd, (off_t)m.offset, (size_t)m.nbytes, d_gate_tmp);
                    size_t qsz = q4_nbytes(m.rows, m.cols);
                    uint8_t* gp = alloc_in_arena(qsz);
                    const uint8_t* src_b = (const uint8_t*)d_gate_tmp;
                    const half* src_s0 = (const half*)src_b;
                    const int4* src_q4 = (const int4*)(src_b + (size_t)m.rows * (m.cols / GROUP_SIZE) * sizeof(half));
                    dst.is_q4 = true;
                    dst.s0 = (const half*)gp;
                    dst.q  = nullptr;
                    dst.q4 = (const int2*)(gp + (size_t)m.rows * (m.cols / GROUP_SIZE) * sizeof(half));
                    q8_to_q4_kernel<<<dim3(m.cols / GROUP_SIZE, (m.rows + 31) / 32), 256, 0, load_stream>>>(
                        m.rows, m.cols, src_s0, src_q4, (half*)dst.s0, (int2*)dst.q4);
                } else {
                    uint8_t* gp = upload_tensor(m);
                    dst.is_q4 = false;
                    dst.s0 = (const half*)gp;
                    dst.q  = (const int4*)(gp + (size_t)m.rows * (m.cols / GROUP_SIZE) * sizeof(half));
                    dst.q4 = nullptr;
                }
            };
            auto bind_f16 = [&](FP16Mat& dst, const TensorMeta& m) {
                if (m.qtype != TYPE_FP16) {
                    fprintf(stderr, "Expected TYPE_FP16 for %s, got qtype=%d\n", m.name.c_str(), m.qtype);
                    exit(1);
                }
                dst.M = m.rows; dst.K = m.cols;
                dst.w = (const half*)upload_tensor(m);
            };
            auto bind_gate_q8 = [&](Q8Mat& dst, const TensorMeta& m) {
                if (m.nbytes > d_gate_tmp_bytes) {
                    fprintf(stderr, "linear_gate %s exceeds scratch buffer\n", m.name.c_str());
                    exit(1);
                }
                stream_file_to_gpu(fd, (off_t)m.offset, (size_t)m.nbytes, d_gate_tmp);
                dst.M = m.rows; dst.K = m.cols;
                if (use_q4_dense) {
                    size_t qsz = q4_nbytes(m.rows, m.cols);
                    uint8_t* gp = alloc_in_arena(qsz);
                    dst.is_q4 = true;
                    dst.s0 = (const half*)gp;
                    dst.q  = nullptr;
                    dst.q4 = (const int2*)(gp + (size_t)m.rows * (m.cols / GROUP_SIZE) * sizeof(half));
                    fp16_to_q4_rht256_kernel<<<dim3(m.cols / 256, m.rows), 32, 0, load_stream>>>(
                        m.rows, m.cols, d_gate_tmp, d_signs, (half*)dst.s0, (uint32_t*)dst.q4);
                } else {
                    size_t qsz = q8_nbytes(m.rows, m.cols);
                    uint8_t* gp = alloc_in_arena(qsz);
                    dst.is_q4 = false;
                    dst.s0 = (const half*)gp;
                    dst.q  = (const int4*)(gp + (size_t)m.rows * (m.cols / GROUP_SIZE) * sizeof(half));
                    dst.q4 = nullptr;
                    fp16_to_q8_rht256_kernel<<<dim3(m.cols / 256, m.rows), 32, 0, load_stream>>>(
                        m.rows, m.cols, d_gate_tmp, d_signs, (half*)dst.s0, (int2*)dst.q);
                }
            };
            auto bind_lc_out_q8 = [&](Q8Mat& dst, const TensorMeta& m) {
                size_t qsz = q8_nbytes(m.rows, m.cols);
                uint8_t* gp = alloc_in_arena(qsz);
                stream_file_to_gpu(fd, (off_t)m.offset, (size_t)m.nbytes, d_gate_tmp);
                dst.M = m.rows; dst.K = m.cols;
                dst.s0 = (const half*)gp;
                dst.q  = (const int4*)(gp + (size_t)m.rows * sizeof(half));
                fp16_to_q8_unrot128_kernel<<<(m.rows + 15) / 16, 256, 0, load_stream>>>(
                    m.rows, d_gate_tmp, (half*)dst.s0, (int2*)dst.q);
            };
            auto bind_f32 = [&](const TensorMeta& m) -> const float* {
                if (m.qtype != TYPE_FP32) {
                    fprintf(stderr, "Expected TYPE_FP32 for %s, got qtype=%d\n", m.name.c_str(), m.qtype);
                    exit(1);
                }
                return (const float*)upload_tensor(m);
            };
            auto bind_moe = [&](const TensorMeta& m) -> const uint8_t* {
                if (vxq_prog::is_moe_prog_qtype(m.qtype)) {
                    const auto& pl = prog_moe_plans.at(m.name);
                    bool symm = vxq_prog::is_prog_symm(m.qtype);
                    int m_e = m.rows / HY_EXPERTS;
                    size_t exp_p0_sz = vxq_prog::plane_payload_nbytes(m_e, m.cols, 0);
                    size_t exp_p1_sz = vxq_prog::plane_payload_nbytes(m_e, m.cols, 1);
                    size_t exp_p2_sz = vxq_prog::plane_payload_nbytes(m_e, m.cols, 2);
                    size_t exp_p3_sz = vxq_prog::plane_payload_nbytes(m_e, m.cols, 3);

                    std::vector<ExpMeta> h_meta(HY_EXPERTS);
                    size_t cur_off = ((size_t)HY_EXPERTS * sizeof(ExpMeta) + 63ULL) & ~63ULL;
                    for (int e = 0; e < HY_EXPERTS; ++e) {
                        h_meta[e].byte_off = cur_off;
                        h_meta[e].qtype = (uint32_t)vxq_prog::bits_to_prog_qtype(pl[e], symm);
                        h_meta[e].pad = 0;
                        cur_off += (vxq_prog::gpu_mat_nbytes(m_e, m.cols, pl[e]) + 63ULL) & ~63ULL;
                    }
                    uint8_t* gp = alloc_in_arena(cur_off);
                    CUDA_CHECK(cudaMemcpyAsync(gp, h_meta.data(), h_meta.size() * sizeof(ExpMeta), cudaMemcpyHostToDevice, load_stream));
                    for (int e = 0; e < HY_EXPERTS; ++e) {
                        uint8_t* stg[4] = {};
                        stage_prog_planes(
                            m.name, m_e, m.cols,
                            (off_t)(m.offset + (uint64_t)e * exp_p0_sz), exp_p0_sz,
                            pl[e], stg,
                            (size_t)e * exp_p1_sz, (size_t)e * exp_p2_sz, (size_t)e * exp_p3_sz);
                        vxq_prog::launch_gpu_assemble_matrix(
                            m_e, m.cols, pl[e], stg[0], stg[1], stg[2], stg[3],
                            gp + h_meta[e].byte_off, load_stream);
                    }
                    return (const uint8_t*)gp;
                }
                if (m.qtype != TYPE_MOE_MIXED) {
                    fprintf(stderr, "Expected TYPE_MOE_MIXED or TYPE_MOE_PROG for %s, got qtype=%d\n", m.name.c_str(), m.qtype);
                    exit(1);
                }
                return (const uint8_t*)upload_tensor(m);
            };

            for (const TensorMeta* mp : kept) {
                const TensorMeta& m = *mp;
                if (m.name == "embed_tokens") {
                    if (vxq_prog::is_prog_qtype(m.qtype)) {
                        int tb = prog_tensor_bits.count(m.name) ? prog_tensor_bits[m.name] : pset.max_avail_bits;
                        uint8_t* stg[4] = {};
                        stage_prog_planes(m.name, m.rows, m.cols, (off_t)m.offset, (size_t)m.nbytes, tb, stg);
                        uint8_t* gp = alloc_in_arena(q8_nbytes(m.rows, m.cols));
                        vxq_prog::launch_gpu_expand_to_i8(m.rows, m.cols, tb, stg[0], stg[1], stg[2], stg[3], gp, load_stream);
                        embed_qtype = TYPE_Q8;
                        embed_s0 = (const half*)gp;
                        embed_q  = (const int8_t*)(gp + (size_t)m.rows * (m.cols / GROUP_SIZE) * sizeof(half));
                    } else {
                        embed_qtype = m.qtype;
                        uint8_t* gp = upload_tensor(m);
                        if (m.qtype == TYPE_Q8) {
                            embed_s0 = (const half*)gp;
                            embed_q  = (const int8_t*)(gp + (size_t)m.rows * (m.cols / GROUP_SIZE) * sizeof(half));
                        } else if (m.qtype == TYPE_BF16) {
                            embed_bf16 = (const uint16_t*)gp;
                        }
                    }
                } else if (m.name == "lm_head") {
                    bind_q8(lm_head, m);
                } else if (m.name == "norm.weight") {
                    final_norm = bind_f32(m);
                } else if (m.name == "hc_head.hc_head_base") {
                    hc_head_base = bind_f32(m);
                } else if (m.name == "hc_head.hc_head_fn") {
                    hc_head_fn = bind_f32(m);
                } else if (m.name == "hc_head.hc_head_scale") {
                    hc_head_scale = bind_f32(m);
                } else if (m.name.rfind("dfly_layers.", 0) == 0) {
                    std::string tail = m.name.substr(12);
                    if (tail == "final_norm.weight") dfly.final_norm = bind_f32(m);
                    else if (tail == "mtp_fusion.enorm.weight") dfly.enorm = bind_f32(m);
                    else if (tail == "mtp_fusion.hnorm.weight") dfly.hnorm = bind_f32(m);
                    else if (tail == "mtp_fusion.eh_proj.weight") bind_q8(dfly.eh_proj, m);
                    else if (tail == "mtp_fusion.gate") dfly.fuse_g0 = bind_f32(m);
                    else if (tail == "mtp_fusion.gate1") dfly.fuse_g1 = bind_f32(m);
                    else if (tail == "mtp_fusion.gate2") dfly.fuse_g2 = bind_f32(m);
                    else if (tail == "logit_correction.hidden_norm.weight") dfly.lc_hnorm = bind_f32(m);
                    else if (tail == "logit_correction.embed_norm.weight") dfly.lc_enorm = bind_f32(m);
                    else if (tail == "logit_correction.gate_proj.weight") bind_q8(dfly.lc_gate, m);
                    else if (tail == "logit_correction.up_proj.weight") bind_q8(dfly.lc_up, m);
                    else if (tail == "logit_correction.down_proj.weight") bind_q8(dfly.lc_down, m);
                    else if (tail == "logit_correction.out_proj.weight") bind_lc_out_q8(dfly.lc_out_q8, m);
                    else if (tail == "logit_correction.slot_scale") dfly.lc_slot_scale = bind_f32(m);
                    else {
                        size_t dot = tail.find('.');
                        int di = std::atoi(tail.c_str());
                        std::string sub = tail.substr(dot + 1);
                        DFlyLayerWeights& DL = dfly.layers[di];
                        if (sub == "input_layernorm.weight") DL.attn_norm = bind_f32(m);
                        else if (sub == "post_attention_layernorm.weight") DL.ffn_norm = bind_f32(m);
                        else if (sub == "self_attn.q_a_layernorm.weight") DL.q_a_norm = bind_f32(m);
                        else if (sub == "self_attn.kv_a_layernorm.weight") DL.kv_a_norm = bind_f32(m);
                        else if (sub == "self_attn.post_proj_norm.weight") DL.attn_post_norm = bind_f32(m);
                        else if (sub == "self_attn.learnable_sink_param") DL.attn_sinks = bind_f32(m);
                        else if (sub == "self_attn.q_a_proj.weight") bind_q8(DL.wq_a, m);
                        else if (sub == "self_attn.q_b_proj.weight") bind_q8(DL.wq_b, m);
                        else if (sub == "self_attn.kv_a_proj_with_mqa.weight") bind_q8(DL.wkv_a, m);
                        else if (sub == "self_attn.kv_b_proj.weight") bind_q8(DL.wkv_b, m);
                        else if (sub == "self_attn.o_proj.weight") bind_q8(DL.wo, m);
                        else if (sub == "self_attn.linear_gate.weight") {
                            if (is_quantized_gate(m, use_q8_gate)) bind_gate_q8(DL.linear_gate_q8, m);
                            else bind_f16(DL.linear_gate, m);
                        }
                        else if (sub == "mlp.gate_proj.weight") bind_q8(DL.mlp_gate, m);
                        else if (sub == "mlp.up_proj.weight") bind_q8(DL.mlp_up, m);
                        else if (sub == "mlp.down_proj.weight") bind_q8(DL.mlp_down, m);
                    }
                } else if (m.name[0] == 'L') {
                    size_t dot = m.name.find('.');
                    int li = std::atoi(m.name.c_str() + 1);
                    std::string sub = m.name.substr(dot + 1);
                    LayerWeights& L = layers[li];

                    if (sub == "hc_attn_layer.hc_pre.hc_base") L.hc_attn_base = bind_f32(m);
                    else if (sub == "hc_attn_layer.hc_pre.hc_fn") L.hc_attn_fn = bind_f32(m);
                    else if (sub == "hc_attn_layer.hc_pre.hc_scale") L.hc_attn_scale = bind_f32(m);
                    else if (sub == "hc_mlp_layer.hc_pre.hc_base") L.hc_mlp_base = bind_f32(m);
                    else if (sub == "hc_mlp_layer.hc_pre.hc_fn") L.hc_mlp_fn = bind_f32(m);
                    else if (sub == "hc_mlp_layer.hc_pre.hc_scale") L.hc_mlp_scale = bind_f32(m);
                    else if (sub == "input_layernorm.weight") L.attn_norm = bind_f32(m);
                    else if (sub == "post_attention_layernorm.weight") L.ffn_norm = bind_f32(m);
                    else if (sub == "self_attn.q_a_layernorm.weight") L.q_a_norm = bind_f32(m);
                    else if (sub == "self_attn.kv_a_layernorm.weight") L.kv_a_norm = bind_f32(m);
                    else if (sub == "self_attn.post_proj_norm.weight") L.attn_post_norm = bind_f32(m);
                    else if (sub == "self_attn.learnable_sink_param") L.attn_sinks = bind_f32(m);
                    else if (sub == "self_attn.q_a_proj.weight") bind_q8(L.wq_a, m);
                    else if (sub == "self_attn.q_b_proj.weight") bind_q8(L.wq_b, m);
                    else if (sub == "self_attn.kv_a_proj_with_mqa.weight") bind_q8(L.wkv_a, m);
                    else if (sub == "self_attn.kv_b_proj.weight") bind_q8(L.wkv_b, m);
                    else if (sub == "self_attn.o_proj.weight") bind_q8(L.wo, m);
                    else if (sub == "self_attn.linear_gate.weight") {
                        if (is_quantized_gate(m, use_q8_gate)) bind_gate_q8(L.linear_gate_q8, m);
                        else bind_f16(L.linear_gate, m);
                    }
                    else if (sub == "mlp.post_fc2_norm.weight" || sub == "mlp.combine_output_norm.weight")
                        L.ffn_post_norm = bind_f32(m);
                    else if (sub == "mlp.gate_proj.weight") bind_q8(L.dense_gate, m);
                    else if (sub == "mlp.up_proj.weight") bind_q8(L.dense_up, m);
                    else if (sub == "mlp.down_proj.weight") bind_q8(L.dense_down, m);
                    else if (sub == "mlp.gate.weight") bind_f16(L.moe_gate, m);
                    else if (sub == "mlp.gate.e_score_correction_bias") L.moe_bias = bind_f32(m);
                    else if (sub == "mlp.routed_expert_down_proj.weight") bind_q8(L.routed_down, m);
                    else if (sub == "mlp.routed_expert_up_proj.weight") bind_q8(L.routed_up, m);
                    else if (sub == "mlp.shared_experts.gate_proj.weight") bind_q8(L.sh_gate, m);
                    else if (sub == "mlp.shared_experts.up_proj.weight") bind_q8(L.sh_up, m);
                    else if (sub == "mlp.shared_experts.down_proj.weight") bind_q8(L.sh_down, m);
                    else if (sub == "moe.gu") L.moe_gu = bind_moe(m);
                    else if (sub == "moe.dn") L.moe_dn = bind_moe(m);
                }
            }

            CUDA_CHECK(cudaStreamSynchronize(load_stream));
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            close(fd);
            double sdt = std::chrono::duration<double>(std::chrono::steady_clock::now() - st0).count();
            fprintf(stderr, "[hy41] Loaded shard %zu/%zu (%s) in %.1fs -> GPU total %.2f GiB\n",
                    si + 1, shard_paths.size(), path.c_str(), sdt, total_gpu_bytes / (1024.0 * 1024.0 * 1024.0));
        }

        if (d_gate_tmp) cudaFree(d_gate_tmp);
        for (int pid = 0; pid < 4; ++pid) if (d_prog_stage[pid]) cudaFree(d_prog_stage[pid]);
        cudaEventDestroy(stage_ev[0]);
        cudaEventDestroy(stage_ev[1]);
        cudaStreamDestroy(load_stream);
        cudaFreeHost(h_stage[0]);
        cudaFreeHost(h_stage[1]);

        validate();
        // Check if DFly2.1 drafter is completely loaded
        if (load_dfly && dfly.final_norm && dfly.enorm && dfly.hnorm && dfly.eh_proj.valid() &&
            dfly.fuse_g0 && dfly.fuse_g1 && dfly.fuse_g2 &&
            dfly.lc_hnorm && dfly.lc_enorm && dfly.lc_gate.valid() && dfly.lc_up.valid() &&
            dfly.lc_down.valid() && dfly.lc_out_q8.valid()) {
            bool ok = true;
            for (int di = 0; di < DFLY_LAYERS; ++di) {
                const auto& DL = dfly.layers[di];
                if (!DL.attn_norm || !DL.ffn_norm || !DL.q_a_norm || !DL.kv_a_norm ||
                    !DL.attn_post_norm || !DL.attn_sinks || !DL.wq_a.valid() || !DL.wq_b.valid() ||
                    !DL.wkv_a.valid() || !DL.wkv_b.valid() || !DL.wo.valid() ||
                    (!DL.linear_gate_q8.valid() && !DL.linear_gate.w) ||
                    !DL.mlp_gate.valid() || !DL.mlp_up.valid() || !DL.mlp_down.valid()) { ok = false; break; }
            }
            dfly.has_dfly = ok;
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[hy41] Model ready: %u vocab, %d layers, %.2f GiB GPU weights (dense=%s, gate=%s, dfly2.1=%s) loaded in %.1fs\n",
                hdr.vocab_size, HY_LAYERS, total_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
                use_q4_dense ? "Q4" : "Q8",
                use_q8_gate ? (use_q4_dense ? "Q4" : "Q8") : "FP16",
                dfly.has_dfly ? "ON" : "OFF", dt);
    }

    void validate() const {
        auto req = [](bool ok, const char* name, int li = -1) {
            if (!ok) {
                if (li >= 0) fprintf(stderr, "[hy41] FATAL: Missing weight L%d.%s (did you download all 4 shards?)\n", li, name);
                else fprintf(stderr, "[hy41] FATAL: Missing top-level weight %s (did you download all 4 shards?)\n", name);
                exit(1);
            }
        };
        req((embed_qtype == TYPE_Q8) ? (embed_q != nullptr) : (embed_bf16 != nullptr), "embed_tokens");
        req(final_norm != nullptr, "norm.weight");
        req(hc_head_base != nullptr, "hc_head.hc_head_base");
        req(hc_head_fn != nullptr, "hc_head.hc_head_fn");
        req(hc_head_scale != nullptr, "hc_head.hc_head_scale");
        req(lm_head.valid(), "lm_head");
        for (int li = 0; li < HY_LAYERS; ++li) {
            const LayerWeights& L = layers[li];
            req(L.hc_attn_base != nullptr, "hc_attn.base", li);
            req(L.hc_attn_fn != nullptr, "hc_attn.fn", li);
            req(L.hc_attn_scale != nullptr, "hc_attn.scale", li);
            req(L.hc_mlp_base != nullptr, "hc_mlp.base", li);
            req(L.hc_mlp_fn != nullptr, "hc_mlp.fn", li);
            req(L.hc_mlp_scale != nullptr, "hc_mlp.scale", li);
            req(L.attn_norm != nullptr, "input_layernorm", li);
            req(L.q_a_norm != nullptr, "q_a_layernorm", li);
            req(L.kv_a_norm != nullptr, "kv_a_layernorm", li);
            req(L.attn_post_norm != nullptr, "post_proj_norm", li);
            req(L.attn_sinks != nullptr, "learnable_sink_param", li);
            req(L.wq_a.valid(), "q_a_proj", li);
            req(L.wq_b.valid(), "q_b_proj", li);
            req(L.wkv_a.valid(), "kv_a_proj", li);
            req(L.wkv_b.valid(), "kv_b_proj", li);
            req(L.wo.valid(), "o_proj", li);
            req(L.linear_gate_q8.valid() || L.linear_gate.w != nullptr, "linear_gate", li);
            req(L.ffn_norm != nullptr, "post_attention_layernorm", li);
            req(L.ffn_post_norm != nullptr, "ffn_post_norm", li);
            if (L.is_dense) {
                req(L.dense_gate.valid(), "mlp.gate_proj", li);
                req(L.dense_up.valid(), "mlp.up_proj", li);
                req(L.dense_down.valid(), "mlp.down_proj", li);
            } else {
                req(L.moe_gate.w != nullptr, "mlp.gate", li);
                req(L.routed_down.valid(), "mlp.routed_expert_down_proj", li);
                req(L.routed_up.valid(), "mlp.routed_expert_up_proj", li);
                req(L.sh_gate.valid(), "mlp.shared_experts.gate_proj", li);
                req(L.sh_up.valid(), "mlp.shared_experts.up_proj", li);
                req(L.sh_down.valid(), "mlp.shared_experts.down_proj", li);
                req(L.moe_gu != nullptr, "moe.gu", li);
                req(L.moe_dn != nullptr, "moe.dn", li);
            }
        }
    }
};

// ============================================================================
// Runtime Workspace (Batched B<=8 + DFly2.1 Speculative Drafter) & Forward Pass
// ============================================================================
struct Hy41State {
    int max_ctx = 8192;
    half* d_hc = nullptr;         // [8 * 4 * 3072]
    half* d_cur = nullptr;        // [8 * 3072]
    half* d_norm = nullptr;       // [8 * 3072]
    float* d_post = nullptr;      // [8 * 4]

    int2* d_x_i8 = nullptr;       // [8 * max(13824, 16384) / 8]
    float* d_x_sc = nullptr;      // [8 * max / 256]

    // Attention scratch (batched B<=8)
    half* d_qr = nullptr;         // [8 * 1024]
    half* d_q = nullptr;          // [8 * 64 * 256]
    half* d_kv_a = nullptr;       // [8 * 576]
    half* d_q_abs = nullptr;      // [8 * 64 * 512]
    half* d_o_lat = nullptr;      // [8 * 64 * 512]
    half* d_attn_gate = nullptr;  // [8 * 64 * 256]
    half* d_attn_out = nullptr;   // [8 * 64 * 256]
    half* d_block_out = nullptr;  // [8 * 3072]

    // FFN / MoE scratch (batched B<=8 + deduplicated expert table)
    half* d_dense_g = nullptr;    // [8 * 13824]
    half* d_dense_u = nullptr;    // [8 * 13824]
    float* d_router_logits = nullptr;  // [8 * 512]
    int* d_topk_ids = nullptr;         // [8 * 16]
    float* d_topk_w = nullptr;         // [8 * 16]
    int* d_uniq_exp = nullptr;         // [8 * 16]
    int* d_uniq_cnt = nullptr;         // [8 * 16]
    int* d_uniq_slots = nullptr;       // [8 * 16 * 8]
    int* d_n_uniq = nullptr;           // [1]
    int* d_uniq_sum = nullptr;         // [1] (optional profile counter)
    half* d_routed_in = nullptr;       // [8 * 1536]
    half* d_moe_gu = nullptr;          // [8 * 16 * 3072]
    int2* d_moe_mid_i8 = nullptr;      // [8 * 16 * 1536 / 8]
    float* d_moe_mid_sc = nullptr;     // [8 * 16 * 6]
    half* d_moe_dn = nullptr;          // [8 * 16 * 1536]
    half* d_moe_lat = nullptr;         // [8 * 1536]
    half* d_moe_out = nullptr;         // [8 * 3072]
    half* d_sh_g = nullptr;            // [8 * 1536]
    half* d_sh_u = nullptr;            // [8 * 1536]
    half* d_sh_out = nullptr;          // [8 * 3072]

    float* d_logits = nullptr;         // [8 * vocab_size]
    std::vector<float> h_logits;

    // Device-side scalar/batch controls for CUDA Graph replay + GPU argmax
    int* d_batch_ids = nullptr;        // [8]
    int* d_base_pos = nullptr;         // [1]
    int* h_batch_ids = nullptr;        // pinned [8]
    int* h_base_pos = nullptr;         // pinned [1]
    float* d_arg_val = nullptr;        // [8 * 256]
    int* d_arg_idx = nullptr;          // [8 * 256]
    int* d_batch_argmax = nullptr;     // [8]
    int* h_batch_argmax = nullptr;     // pinned [8]

    // DFly2.1 scratch
    int* d_df_anchor_pos = nullptr;    // [2]: {bonus_tok, pos}
    int* h_df_anchor_pos = nullptr;    // pinned [2]
    half* d_df_target_h = nullptr;     // [3072]
    int* d_df_block_ids = nullptr;     // [7]
    int* d_df_verify_ids = nullptr;    // [8]: [bonus, draft_0..6]
    int* h_df_verify_ids = nullptr;    // pinned [8]
    half* d_df_h = nullptr;            // [7 * 3072]
    half* d_df_kv = nullptr;           // [7 * 576]
    half* d_df_mlp_g = nullptr;        // [7 * 9216]
    half* d_df_mlp_u = nullptr;        // [7 * 9216]
    half* d_df_cat = nullptr;          // [6144]
    half* d_df_fused = nullptr;        // [3072]
    half* d_df_prev_emb = nullptr;     // [3072]
    half* d_df_lc_g = nullptr;         // [3072]
    half* d_df_lc_u = nullptr;         // [3072]
    half* d_df_lc_low = nullptr;       // [128]
    int2* d_df_lc_low_i8 = nullptr;    // [16] (= 8 int4)
    float* d_df_lc_low_sc = nullptr;   // [1]
    float* d_df_base_logits = nullptr; // [7 * vocab_size]

    // MLA KV Caches: SWA layers hold 1024-slot ring buffer; Full layers hold max_ctx slots
    half* kv_caches[HY_LAYERS] = {};
    size_t kv_total_bytes = 0;

    void init(int ctx_len, uint32_t vocab_size, bool alloc_dfly) {
        max_ctx = ctx_len;
        auto alloc = [](auto** p, size_t n) { CUDA_CHECK(cudaMalloc(p, n * sizeof(**p))); };
        alloc(&d_hc, (size_t)HY_B_MAX * HY_HCH);
        alloc(&d_cur, (size_t)HY_B_MAX * HY_H);
        alloc(&d_norm, (size_t)HY_B_MAX * HY_H);
        alloc(&d_post, (size_t)HY_B_MAX * HY_HC);
        alloc(&d_x_i8, (size_t)HY_B_MAX * (HY_NH_MAX * HY_V_DIM) / 8);
        alloc(&d_x_sc, (size_t)HY_B_MAX * (HY_NH_MAX * HY_V_DIM) / 256);

        alloc(&d_qr, (size_t)HY_B_MAX * HY_Q_RANK);
        alloc(&d_q, (size_t)HY_B_MAX * HY_NH_MAX * HY_QK_DIM);
        alloc(&d_kv_a, (size_t)HY_B_MAX * HY_KV_STRIDE);
        alloc(&d_q_abs, (size_t)HY_B_MAX * HY_NH_MAX * HY_KV_RANK);
        alloc(&d_o_lat, (size_t)HY_B_MAX * HY_NH_MAX * HY_KV_RANK);
        alloc(&d_attn_gate, (size_t)HY_B_MAX * HY_NH_MAX * HY_V_DIM);
        alloc(&d_attn_out, (size_t)HY_B_MAX * HY_NH_MAX * HY_V_DIM);
        alloc(&d_block_out, (size_t)HY_B_MAX * HY_H);

        alloc(&d_dense_g, (size_t)HY_B_MAX * HY_DENSE_FF);
        alloc(&d_dense_u, (size_t)HY_B_MAX * HY_DENSE_FF);
        alloc(&d_router_logits, (size_t)HY_B_MAX * HY_EXPERTS);
        alloc(&d_topk_ids, (size_t)HY_B_MAX * HY_TOPK);
        alloc(&d_topk_w, (size_t)HY_B_MAX * HY_TOPK);
        alloc(&d_uniq_exp, (size_t)HY_B_MAX * HY_TOPK);
        alloc(&d_uniq_cnt, (size_t)HY_B_MAX * HY_TOPK);
        alloc(&d_uniq_slots, (size_t)HY_B_MAX * HY_TOPK * HY_B_MAX);
        alloc(&d_n_uniq, 1);
        alloc(&d_uniq_sum, 1);
        CUDA_CHECK(cudaMemset(d_uniq_sum, 0, sizeof(int)));
        alloc(&d_routed_in, (size_t)HY_B_MAX * HY_MOE_LAT);
        alloc(&d_moe_gu, (size_t)HY_B_MAX * HY_TOPK * 2 * HY_MOE_I);
        alloc(&d_moe_mid_i8, (size_t)HY_B_MAX * HY_TOPK * (HY_MOE_I / 8));
        alloc(&d_moe_mid_sc, (size_t)HY_B_MAX * HY_TOPK * (HY_MOE_I / 256));
        alloc(&d_moe_dn, (size_t)HY_B_MAX * HY_TOPK * HY_MOE_LAT);
        alloc(&d_moe_lat, (size_t)HY_B_MAX * HY_MOE_LAT);
        alloc(&d_moe_out, (size_t)HY_B_MAX * HY_H);
        alloc(&d_sh_g, (size_t)HY_B_MAX * HY_MOE_I);
        alloc(&d_sh_u, (size_t)HY_B_MAX * HY_MOE_I);
        alloc(&d_sh_out, (size_t)HY_B_MAX * HY_H);

        alloc(&d_logits, (size_t)HY_B_MAX * vocab_size);
        h_logits.resize(vocab_size);

        alloc(&d_batch_ids, HY_B_MAX);
        alloc(&d_base_pos, 1);
        CUDA_CHECK(cudaHostAlloc(&h_batch_ids, HY_B_MAX * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_base_pos, sizeof(int), cudaHostAllocDefault));
        memset(h_batch_ids, 0, HY_B_MAX * sizeof(int));
        h_base_pos[0] = 0;
        CUDA_CHECK(cudaMemcpy(d_batch_ids, h_batch_ids, HY_B_MAX * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_base_pos, h_base_pos, sizeof(int), cudaMemcpyHostToDevice));

        alloc(&d_arg_val, HY_B_MAX * 256);
        alloc(&d_arg_idx, HY_B_MAX * 256);
        alloc(&d_batch_argmax, HY_B_MAX);
        CUDA_CHECK(cudaHostAlloc(&h_batch_argmax, HY_B_MAX * sizeof(int), cudaHostAllocDefault));

        if (alloc_dfly) {
            alloc(&d_df_anchor_pos, 2);
            CUDA_CHECK(cudaHostAlloc(&h_df_anchor_pos, 2 * sizeof(int), cudaHostAllocDefault));
            h_df_anchor_pos[0] = 0; h_df_anchor_pos[1] = 0;
            CUDA_CHECK(cudaMemcpy(d_df_anchor_pos, h_df_anchor_pos, 2 * sizeof(int), cudaMemcpyHostToDevice));
            alloc(&d_df_target_h, HY_H);
            alloc(&d_df_block_ids, DFLY_QWIDTH);
            alloc(&d_df_verify_ids, DFLY_VWIDTH);
            CUDA_CHECK(cudaHostAlloc(&h_df_verify_ids, DFLY_VWIDTH * sizeof(int), cudaHostAllocDefault));
            alloc(&d_df_h, DFLY_QWIDTH * HY_H);
            alloc(&d_df_kv, DFLY_QWIDTH * HY_KV_STRIDE);
            alloc(&d_df_mlp_g, DFLY_QWIDTH * DFLY_INTER);
            alloc(&d_df_mlp_u, DFLY_QWIDTH * DFLY_INTER);
            alloc(&d_df_cat, 2 * HY_H);
            alloc(&d_df_fused, HY_H);
            alloc(&d_df_prev_emb, HY_H);
            alloc(&d_df_lc_g, DFLY_LC_INTER);
            alloc(&d_df_lc_u, DFLY_LC_INTER);
            alloc(&d_df_lc_low, DFLY_LC_RANK);
            alloc(&d_df_lc_low_i8, DFLY_LC_RANK / 8);
            alloc(&d_df_lc_low_sc, 1);
            alloc(&d_df_base_logits, (size_t)DFLY_QWIDTH * vocab_size);
        }

        for (int li = 0; li < HY_LAYERS; ++li) {
            int cap = HY_IS_SWA[li] ? HY_SWA_CAP : max_ctx;
            size_t bytes = (size_t)cap * HY_KV_STRIDE * sizeof(half);
            CUDA_CHECK(cudaMalloc(&kv_caches[li], bytes));
            CUDA_CHECK(cudaMemset(kv_caches[li], 0, bytes));
            kv_total_bytes += bytes;
        }
        fprintf(stderr, "[hy41] KV cache allocated for ctx=%d -> %.1f MiB (30 SWA@%d + 12 Full@%d)\n",
                max_ctx, kv_total_bytes / (1024.0 * 1024.0), HY_SWA_CAP, max_ctx);
    }

    ~Hy41State() {
        cudaFree(d_hc); cudaFree(d_cur); cudaFree(d_norm); cudaFree(d_post);
        cudaFree(d_x_i8); cudaFree(d_x_sc);
        cudaFree(d_qr); cudaFree(d_q); cudaFree(d_kv_a); cudaFree(d_q_abs);
        cudaFree(d_o_lat); cudaFree(d_attn_gate); cudaFree(d_attn_out); cudaFree(d_block_out);
        cudaFree(d_dense_g); cudaFree(d_dense_u);
        cudaFree(d_router_logits); cudaFree(d_topk_ids); cudaFree(d_topk_w);
        cudaFree(d_uniq_exp); cudaFree(d_uniq_cnt); cudaFree(d_uniq_slots); cudaFree(d_n_uniq); cudaFree(d_uniq_sum);
        cudaFree(d_routed_in); cudaFree(d_moe_gu); cudaFree(d_moe_mid_i8); cudaFree(d_moe_mid_sc);
        cudaFree(d_moe_dn); cudaFree(d_moe_lat); cudaFree(d_moe_out);
        cudaFree(d_sh_g); cudaFree(d_sh_u); cudaFree(d_sh_out);
        cudaFree(d_logits);
        cudaFree(d_batch_ids); cudaFree(d_base_pos); cudaFreeHost(h_batch_ids); cudaFreeHost(h_base_pos);
        cudaFree(d_arg_val); cudaFree(d_arg_idx); cudaFree(d_batch_argmax); cudaFreeHost(h_batch_argmax);
        if (d_df_anchor_pos) {
            cudaFree(d_df_anchor_pos); cudaFreeHost(h_df_anchor_pos);
            cudaFree(d_df_target_h); cudaFree(d_df_block_ids);
            cudaFree(d_df_verify_ids); cudaFreeHost(h_df_verify_ids);
            cudaFree(d_df_h); cudaFree(d_df_kv); cudaFree(d_df_mlp_g); cudaFree(d_df_mlp_u);
            cudaFree(d_df_cat); cudaFree(d_df_fused); cudaFree(d_df_prev_emb);
            cudaFree(d_df_lc_g); cudaFree(d_df_lc_u); cudaFree(d_df_lc_low);
            cudaFree(d_df_lc_low_i8); cudaFree(d_df_lc_low_sc); cudaFree(d_df_base_logits);
        }
        for (int li = 0; li < HY_LAYERS; ++li) if (kv_caches[li]) cudaFree(kv_caches[li]);
    }
};

template <int NB>
static inline void launch_q8_batch(const Q8Mat& w, const int2* x_i8, const float* x_sc, half* out, cudaStream_t s) {
    int blocks = (w.M + 15) / 16;
    if (w.prog_bits == 3) {
        vxq_prog::prog_q3_dp4a_gemm_kernel<half, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.prog_symm, w.s0, w.p0, (const int4*)x_i8, x_sc, out);
    } else if (w.prog_bits == 4) {
        vxq_prog::prog_q4_dp4a_gemm_kernel<half, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.prog_symm, w.s0, w.q4, (const int4*)x_i8, x_sc, out);
    } else if (w.prog_bits == 6) {
        vxq_prog::prog_q6_dp4a_gemm_kernel<half, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.prog_symm, w.s0, w.q4, w.p2, (const int4*)x_i8, x_sc, out);
    } else if (w.prog_bits == 8) {
        vxq_prog::prog_q8_dp4a_gemm_kernel<half, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.prog_symm, w.s0, w.q, (const int4*)x_i8, x_sc, out);
    } else if (w.is_q4) {
        q4_dp4a_gemm_kernel<half, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.s0, w.q4, (const int4*)x_i8, x_sc, out);
    } else {
        q8_dp4a_gemm_kernel<half, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.s0, w.q, (const int4*)x_i8, x_sc, out);
    }
}

template <int NB>
static inline void launch_q8_batch_f32(const Q8Mat& w, const int2* x_i8, const float* x_sc, float* out, cudaStream_t s) {
    int blocks = (w.M + 15) / 16;
    if (w.prog_bits == 3) {
        vxq_prog::prog_q3_dp4a_gemm_kernel<float, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.prog_symm, w.s0, w.p0, (const int4*)x_i8, x_sc, out);
    } else if (w.prog_bits == 4) {
        vxq_prog::prog_q4_dp4a_gemm_kernel<float, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.prog_symm, w.s0, w.q4, (const int4*)x_i8, x_sc, out);
    } else if (w.prog_bits == 6) {
        vxq_prog::prog_q6_dp4a_gemm_kernel<float, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.prog_symm, w.s0, w.q4, w.p2, (const int4*)x_i8, x_sc, out);
    } else if (w.prog_bits == 8) {
        vxq_prog::prog_q8_dp4a_gemm_kernel<float, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.prog_symm, w.s0, w.q, (const int4*)x_i8, x_sc, out);
    } else if (w.is_q4) {
        q4_dp4a_gemm_kernel<float, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.s0, w.q4, (const int4*)x_i8, x_sc, out);
    } else {
        q8_dp4a_gemm_kernel<float, NB><<<blocks, 256, 0, s>>>(w.M, w.K, w.s0, w.q, (const int4*)x_i8, x_sc, out);
    }
}

// Batched 220B Target Forward Pass (NB = 1 for tail/single decode, NB = 5/6/8 for prefill & DFly2.1 verification!)
template <int NB>
static void hy41_emit_forward_batch(
    const Hy41Model& M, Hy41State& S, const int* d_token_ids, const int* d_base_pos,
    bool compute_logits, bool greedy_argmax, cudaStream_t s, bool track_uniq = false) {
    // 1. Embed NB tokens -> 4 parallel iHC streams each
    if (M.embed_qtype == TYPE_Q8) {
        embed_q8_hc4_batch_kernel<<<dim3(HY_H / 256, NB), 32, 0, s>>>(d_token_ids, M.embed_s0, M.embed_q, M.d_signs, S.d_hc);
    } else {
        embed_bf16_hc4_batch_kernel<<<dim3((HY_H + 255) / 256, NB), 256, 0, s>>>(d_token_ids, M.embed_bf16, S.d_hc);
    }

    // 2. 42 Transformer layers
    for (int li = 0; li < HY_LAYERS; ++li) {
        const LayerWeights& L = M.layers[li];
        const int nh = L.n_head;
        const float rope_theta = L.is_swa ? HY_ROPE_SWA : HY_ROPE_FULL;

        // --- Attention Block ---
        ihc_pre_batch_kernel<<<NB, 256, 0, s>>>(S.d_hc, L.hc_attn_fn, L.hc_attn_base, L.hc_attn_scale, S.d_cur, S.d_post);
        rmsnorm_batch_kernel<<<NB, 256, 0, s>>>(S.d_cur, L.attn_norm, HY_H, HY_RMS_EPS, S.d_norm);
        rht256_i8_batch_kernel<<<dim3(HY_H / 256, NB), 32, 0, s>>>(HY_H, S.d_norm, M.d_signs, S.d_x_i8, S.d_x_sc);

        launch_q8_batch<NB>(L.wq_a, S.d_x_i8, S.d_x_sc, S.d_qr, s);
        launch_q8_batch<NB>(L.wkv_a, S.d_x_i8, S.d_x_sc, S.d_kv_a, s);
        if (L.linear_gate_q8.valid()) {
            launch_q8_batch<NB>(L.linear_gate_q8, S.d_x_i8, S.d_x_sc, S.d_attn_gate, s);
        } else {
            fp16_gemm_kernel<half, NB><<<(L.linear_gate.M + 15) / 16, 256, 0, s>>>(
                L.linear_gate.M, L.linear_gate.K, (const int4*)L.linear_gate.w, (const int4*)S.d_norm, S.d_attn_gate);
        }

        rmsnorm_batch_kernel<<<NB, 256, 0, s>>>(S.d_qr, L.q_a_norm, HY_Q_RANK, HY_RMS_EPS, S.d_qr);
        rht256_i8_batch_kernel<<<dim3(HY_Q_RANK / 256, NB), 32, 0, s>>>(HY_Q_RANK, S.d_qr, M.d_signs, S.d_x_i8, S.d_x_sc);
        launch_q8_batch<NB>(L.wq_b, S.d_x_i8, S.d_x_sc, S.d_q, s);

        hy_interleaved_rope_q_batch_kernel<<<dim3(nh, NB), 32, 0, s>>>(S.d_q, nh, d_base_pos, rope_theta);
        hy_kv_norm_rot_store_batch_kernel<<<NB, 256, 0, s>>>(
            S.d_kv_a, L.kv_a_norm, M.d_signs, d_base_pos, L.is_swa ? 1 : 0, 0, rope_theta, S.kv_caches[li]);

        mla_q_absorb_q8_batch_kernel<NB><<<nh, 128, 0, s>>>(nh, S.d_q, L.wkv_b.s0, (const uint32_t*)L.wkv_b.q, S.d_q_abs);
        mla_attn_sink_batch_kernel<<<dim3(nh, NB), 256, 0, s>>>(
            nh, S.d_q_abs, S.d_q, S.kv_caches[li], L.attn_sinks, d_base_pos, L.is_swa ? 1 : 0, S.d_o_lat);
        mla_v_proj_gate_q8_batch_kernel<NB><<<dim3(nh, 4), 256, 0, s>>>(
            nh, S.d_o_lat, L.wkv_b.s0, L.wkv_b.q, S.d_attn_gate, S.d_attn_out);

        rht256_i8_batch_kernel<<<dim3((nh * HY_V_DIM) / 256, NB), 32, 0, s>>>(nh * HY_V_DIM, S.d_attn_out, M.d_signs, S.d_x_i8, S.d_x_sc);
        launch_q8_batch<NB>(L.wo, S.d_x_i8, S.d_x_sc, S.d_block_out, s);
        rmsnorm_batch_kernel<<<NB, 256, 0, s>>>(S.d_block_out, L.attn_post_norm, HY_H, HY_RMS_EPS, S.d_block_out);
        ihc_post_batch_kernel<<<dim3(HY_H / 256, NB), 256, 0, s>>>(S.d_hc, S.d_block_out, S.d_post);

        // --- FFN / Latent MoE Block ---
        ihc_pre_batch_kernel<<<NB, 256, 0, s>>>(S.d_hc, L.hc_mlp_fn, L.hc_mlp_base, L.hc_mlp_scale, S.d_cur, S.d_post);
        rmsnorm_batch_kernel<<<NB, 256, 0, s>>>(S.d_cur, L.ffn_norm, HY_H, HY_RMS_EPS, S.d_norm);
        rht256_i8_batch_kernel<<<dim3(HY_H / 256, NB), 32, 0, s>>>(HY_H, S.d_norm, M.d_signs, S.d_x_i8, S.d_x_sc);

        if (L.is_dense) {
            launch_q8_batch<NB>(L.dense_gate, S.d_x_i8, S.d_x_sc, S.d_dense_g, s);
            launch_q8_batch<NB>(L.dense_up,   S.d_x_i8, S.d_x_sc, S.d_dense_u, s);
            swiglu_rht256_i8_batch_kernel<<<dim3(HY_DENSE_FF / 256, NB), 32, 0, s>>>(
                HY_DENSE_FF, S.d_dense_g, S.d_dense_u, M.d_signs, S.d_x_i8, S.d_x_sc);
            launch_q8_batch<NB>(L.dense_down, S.d_x_i8, S.d_x_sc, S.d_block_out, s);
        } else {
            fp16_gemm_kernel<float, NB><<<(HY_EXPERTS + 15) / 16, 256, 0, s>>>(
                HY_EXPERTS, HY_H, (const int4*)L.moe_gate.w, (const int4*)S.d_norm, S.d_router_logits);
            hy_router_top16_batch_kernel<<<NB, 256, 0, s>>>(S.d_router_logits, L.moe_bias, S.d_topk_ids, S.d_topk_w);
            moe_group_unique_kernel<<<1, 256, 0, s>>>(
                NB * HY_TOPK, S.d_topk_ids, S.d_uniq_exp, S.d_uniq_cnt, S.d_uniq_slots, S.d_n_uniq,
                track_uniq ? S.d_uniq_sum : nullptr);

            launch_q8_batch<NB>(L.sh_gate, S.d_x_i8, S.d_x_sc, S.d_sh_g, s);
            launch_q8_batch<NB>(L.sh_up,   S.d_x_i8, S.d_x_sc, S.d_sh_u, s);
            launch_q8_batch<NB>(L.routed_down, S.d_x_i8, S.d_x_sc, S.d_routed_in, s);

            swiglu_rht256_i8_batch_kernel<<<dim3(HY_MOE_I / 256, NB), 32, 0, s>>>(
                HY_MOE_I, S.d_sh_g, S.d_sh_u, M.d_signs, S.d_x_i8, S.d_x_sc);
            launch_q8_batch<NB>(L.sh_down, S.d_x_i8, S.d_x_sc, S.d_sh_out, s);

            // Deduplicated half-warp MoE: loads each unique active expert ONCE across all NB tokens!
            // Chunked C_TILE = (NB == 1 ? 1 : 2) keeps register usage <= 64 for 2x SM occupancy on GB10!
            constexpr int MOE_CT = (NB == 1) ? 1 : 2;
            rht256_i8_batch_kernel<<<dim3(HY_MOE_LAT / 256, NB), 32, 0, s>>>(HY_MOE_LAT, S.d_routed_in, M.d_signs, S.d_x_i8, S.d_x_sc);
            moe_mixed_grouped_dp4a_kernel<MOE_CT><<<dim3((2 * HY_MOE_I + 31) / 32, NB * HY_TOPK), 256, 0, s>>>(
                2 * HY_MOE_I, HY_MOE_LAT, false,
                S.d_uniq_exp, S.d_uniq_cnt, S.d_uniq_slots, S.d_n_uniq, L.moe_gu,
                M.d_cb4_i1, M.cb4_scale, M.d_cb8_i2, M.cb8_scale,
                (const int4*)S.d_x_i8, S.d_x_sc, S.d_moe_gu);
            moe_clamped_swiglu_rht256_i8_kernel<<<dim3(HY_MOE_I / 256, NB * HY_TOPK), 32, 0, s>>>(
                S.d_moe_gu, M.d_signs, S.d_moe_mid_i8, S.d_moe_mid_sc);
            moe_mixed_grouped_dp4a_kernel<MOE_CT><<<dim3((HY_MOE_LAT + 31) / 32, NB * HY_TOPK), 256, 0, s>>>(
                HY_MOE_LAT, HY_MOE_I, true,
                S.d_uniq_exp, S.d_uniq_cnt, S.d_uniq_slots, S.d_n_uniq, L.moe_dn,
                M.d_cb4_i1, M.cb4_scale, M.d_cb8_i2, M.cb8_scale,
                (const int4*)S.d_moe_mid_i8, S.d_moe_mid_sc, S.d_moe_dn);

            moe_weighted_sum_batch_kernel<<<dim3(HY_MOE_LAT / 256, NB), 256, 0, s>>>(S.d_moe_dn, S.d_topk_w, S.d_moe_lat);
            rht256_i8_batch_kernel<<<dim3(HY_MOE_LAT / 256, NB), 32, 0, s>>>(HY_MOE_LAT, S.d_moe_lat, M.d_signs, S.d_x_i8, S.d_x_sc);
            launch_q8_batch<NB>(L.routed_up, S.d_x_i8, S.d_x_sc, S.d_moe_out, s);
            add_vec_batch_kernel<<<(NB * HY_H + 255) / 256, 256, 0, s>>>(S.d_moe_out, S.d_sh_out, NB * HY_H, S.d_block_out);
        }

        rmsnorm_batch_kernel<<<NB, 256, 0, s>>>(S.d_block_out, L.ffn_post_norm, HY_H, HY_RMS_EPS, S.d_block_out);
        ihc_post_batch_kernel<<<dim3(HY_H / 256, NB), 256, 0, s>>>(S.d_hc, S.d_block_out, S.d_post);
    }

    if (!compute_logits) return;

    // 3. iHC Head -> final_norm (S.d_norm holds post-final_norm hidden state for DFly2.1!) -> lm_head
    ihc_head_batch_kernel<<<NB, 256, 0, s>>>(S.d_hc, M.hc_head_fn, M.hc_head_base, M.hc_head_scale, S.d_cur);
    rmsnorm_batch_kernel<<<NB, 256, 0, s>>>(S.d_cur, M.final_norm, HY_H, HY_RMS_EPS, S.d_norm);
    rht256_i8_batch_kernel<<<dim3(HY_H / 256, NB), 32, 0, s>>>(HY_H, S.d_norm, M.d_signs, S.d_x_i8, S.d_x_sc);
    launch_q8_batch_f32<NB>(M.lm_head, S.d_x_i8, S.d_x_sc, S.d_logits, s);

    if (greedy_argmax) {
        argmax_batch_stage1_kernel<<<dim3(256, NB), 256, 0, s>>>(S.d_logits, (int)M.hdr.vocab_size, S.d_arg_val, S.d_arg_idx);
        argmax_batch_stage2_kernel<<<NB, 256, 0, s>>>(S.d_arg_val, S.d_arg_idx, S.d_batch_argmax);
    }
}

// DFly2.1 Parallel Block-Diffusion Speculative Drafter (NB = 7, 100% On-GPU, Graph-Safe!)
// Reads S.d_df_anchor_pos[0..1] ({bonus_tok, pos}) and S.d_df_target_h (post-final_norm at pos-1).
// Writes S.d_df_verify_ids[0..7] = [bonus_tok, draft_0..6] directly on GPU!
static void hy41_emit_dfly_draft(const Hy41Model& M, Hy41State& S, cudaStream_t s, int draft_k = DFLY_QWIDTH) {
    const DFlyWeights& D = M.dfly;
    const int* d_anchor = S.d_df_anchor_pos + 0;
    const int* d_pos    = S.d_df_anchor_pos + 1;

    // 1. Build [bonus_tok, MASK x 6] and embed -> S.d_df_h[7, 3072]
    dfly_init_block_ids_kernel<<<1, 32, 0, s>>>(d_anchor, S.d_df_block_ids, S.d_df_verify_ids);
    if (M.embed_qtype == TYPE_Q8) {
        embed_q8_flat_batch_kernel<<<dim3(HY_H / 256, DFLY_QWIDTH), 32, 0, s>>>(
            S.d_df_block_ids, M.embed_s0, M.embed_q, M.d_signs, S.d_df_h);
    } else {
        embed_bf16_flat_batch_kernel<<<dim3((HY_H + 255) / 256, DFLY_QWIDTH), 256, 0, s>>>(
            S.d_df_block_ids, M.embed_bf16, S.d_df_h);
    }

    // 2. MTPFusion (fuse012): cat([enorm(anchor_emb), hnorm(target_hidden)]) -> eh_proj -> add to slots 0, 1, 2
    rmsnorm_concat2_kernel<<<2, 256, 0, s>>>(S.d_df_h, D.enorm, S.d_df_target_h, D.hnorm, S.d_df_cat);
    rht256_i8_batch_kernel<<<dim3((2 * HY_H) / 256, 1), 32, 0, s>>>(2 * HY_H, S.d_df_cat, M.d_signs, S.d_x_i8, S.d_x_sc);
    launch_q8_batch<1>(D.eh_proj, S.d_x_i8, S.d_x_sc, S.d_df_fused, s);
    dfly_fuse012_add_kernel<<<HY_H / 256, 256, 0, s>>>(S.d_df_h, S.d_df_fused, D.fuse_g0, D.fuse_g1, D.fuse_g2);

    // 3. 5 Dense Gated-MLA Layers sharing Target KV Caches [25, 29, 33, 37, 41]
    for (int di = 0; di < DFLY_LAYERS; ++di) {
        const DFlyLayerWeights& DL = D.layers[di];
        int tl = DFLY_TARGET_KV[di];

        // Attention (pre-norm residual, causal dual-source KV, post_proj_norm)
        rmsnorm_batch_kernel<<<DFLY_QWIDTH, 256, 0, s>>>(S.d_df_h, DL.attn_norm, HY_H, HY_RMS_EPS, S.d_norm);
        rht256_i8_batch_kernel<<<dim3(HY_H / 256, DFLY_QWIDTH), 32, 0, s>>>(HY_H, S.d_norm, M.d_signs, S.d_x_i8, S.d_x_sc);

        launch_q8_batch<DFLY_QWIDTH>(DL.wq_a, S.d_x_i8, S.d_x_sc, S.d_qr, s);
        launch_q8_batch<DFLY_QWIDTH>(DL.wkv_a, S.d_x_i8, S.d_x_sc, S.d_kv_a, s);
        if (DL.linear_gate_q8.valid()) {
            launch_q8_batch<DFLY_QWIDTH>(DL.linear_gate_q8, S.d_x_i8, S.d_x_sc, S.d_attn_gate, s);
        } else {
            fp16_gemm_kernel<half, DFLY_QWIDTH><<<(DL.linear_gate.M + 15) / 16, 256, 0, s>>>(
                DL.linear_gate.M, DL.linear_gate.K, (const int4*)DL.linear_gate.w, (const int4*)S.d_norm, S.d_attn_gate);
        }

        rmsnorm_batch_kernel<<<DFLY_QWIDTH, 256, 0, s>>>(S.d_qr, DL.q_a_norm, HY_Q_RANK, HY_RMS_EPS, S.d_qr);
        rht256_i8_batch_kernel<<<dim3(HY_Q_RANK / 256, DFLY_QWIDTH), 32, 0, s>>>(HY_Q_RANK, S.d_qr, M.d_signs, S.d_x_i8, S.d_x_sc);
        launch_q8_batch<DFLY_QWIDTH>(DL.wq_b, S.d_x_i8, S.d_x_sc, S.d_q, s);

        hy_interleaved_rope_q_batch_kernel<<<dim3(DFLY_NH, DFLY_QWIDTH), 32, 0, s>>>(S.d_q, DFLY_NH, d_pos, HY_ROPE_FULL);
        hy_kv_norm_rot_store_batch_kernel<<<DFLY_QWIDTH, 256, 0, s>>>(
            S.d_kv_a, DL.kv_a_norm, M.d_signs, d_pos, 0, 1, HY_ROPE_FULL, S.d_df_kv);

        mla_q_absorb_q8_batch_kernel<DFLY_QWIDTH><<<DFLY_NH, 128, 0, s>>>(
            DFLY_NH, S.d_q, DL.wkv_b.s0, (const uint32_t*)DL.wkv_b.q, S.d_q_abs);
        dfly_mla_attn_sink_kernel<<<dim3(DFLY_NH, DFLY_QWIDTH), 256, 0, s>>>(
            S.d_q_abs, S.d_q, S.kv_caches[tl], S.d_df_kv, DL.attn_sinks, d_pos, S.d_o_lat);
        mla_v_proj_gate_q8_batch_kernel<DFLY_QWIDTH><<<dim3(DFLY_NH, 4), 256, 0, s>>>(
            DFLY_NH, S.d_o_lat, DL.wkv_b.s0, DL.wkv_b.q, S.d_attn_gate, S.d_attn_out);

        rht256_i8_batch_kernel<<<dim3((DFLY_NH * HY_V_DIM) / 256, DFLY_QWIDTH), 32, 0, s>>>(
            DFLY_NH * HY_V_DIM, S.d_attn_out, M.d_signs, S.d_x_i8, S.d_x_sc);
        launch_q8_batch<DFLY_QWIDTH>(DL.wo, S.d_x_i8, S.d_x_sc, S.d_block_out, s);
        rmsnorm_batch_kernel<<<DFLY_QWIDTH, 256, 0, s>>>(S.d_block_out, DL.attn_post_norm, HY_H, HY_RMS_EPS, S.d_block_out);
        add_vec_batch_kernel<<<(DFLY_QWIDTH * HY_H + 255) / 256, 256, 0, s>>>(S.d_df_h, S.d_block_out, DFLY_QWIDTH * HY_H, S.d_df_h);

        // Dense SwiGLU MLP (9216, pre-norm residual, no post-MLP norm)
        rmsnorm_batch_kernel<<<DFLY_QWIDTH, 256, 0, s>>>(S.d_df_h, DL.ffn_norm, HY_H, HY_RMS_EPS, S.d_norm);
        rht256_i8_batch_kernel<<<dim3(HY_H / 256, DFLY_QWIDTH), 32, 0, s>>>(HY_H, S.d_norm, M.d_signs, S.d_x_i8, S.d_x_sc);
        launch_q8_batch<DFLY_QWIDTH>(DL.mlp_gate, S.d_x_i8, S.d_x_sc, S.d_df_mlp_g, s);
        launch_q8_batch<DFLY_QWIDTH>(DL.mlp_up,   S.d_x_i8, S.d_x_sc, S.d_df_mlp_u, s);
        swiglu_rht256_i8_batch_kernel<<<dim3(DFLY_INTER / 256, DFLY_QWIDTH), 32, 0, s>>>(
            DFLY_INTER, S.d_df_mlp_g, S.d_df_mlp_u, M.d_signs, S.d_x_i8, S.d_x_sc);
        launch_q8_batch<DFLY_QWIDTH>(DL.mlp_down, S.d_x_i8, S.d_x_sc, S.d_block_out, s);
        add_vec_batch_kernel<<<(DFLY_QWIDTH * HY_H + 255) / 256, 256, 0, s>>>(S.d_df_h, S.d_block_out, DFLY_QWIDTH * HY_H, S.d_df_h);
    }

    // 4. Final Norm + Batched LM Head (reads target lm_head ONCE for all 7 draft slots!)
    rmsnorm_batch_kernel<<<DFLY_QWIDTH, 256, 0, s>>>(S.d_df_h, D.final_norm, HY_H, HY_RMS_EPS, S.d_df_h);
    rht256_i8_batch_kernel<<<dim3(HY_H / 256, DFLY_QWIDTH), 32, 0, s>>>(HY_H, S.d_df_h, M.d_signs, S.d_x_i8, S.d_x_sc);
    launch_q8_batch_f32<DFLY_QWIDTH>(M.lm_head, S.d_x_i8, S.d_x_sc, S.d_df_base_logits, s);

    // 5. Unrolled draft_k-Step Low-Rank LogitCorrection + Fused Argmax -> S.d_df_verify_ids[1..draft_k]
    for (int step = 0; step < draft_k; ++step) {
        const int* prev_tok_ptr = S.d_df_verify_ids + step;  // step 0 reads bonus_tok at [0], writes draft_0 at [1], etc.!
        if (M.embed_qtype == TYPE_Q8) {
            embed_q8_flat_batch_kernel<<<dim3(HY_H / 256, 1), 32, 0, s>>>(
                prev_tok_ptr, M.embed_s0, M.embed_q, M.d_signs, S.d_df_prev_emb);
        } else {
            embed_bf16_flat_batch_kernel<<<dim3((HY_H + 255) / 256, 1), 256, 0, s>>>(
                prev_tok_ptr, M.embed_bf16, S.d_df_prev_emb);
        }
        // LogitCorrection input order: cat([hidden_norm(df_h[step]), embed_norm(prev_emb)])!
        rmsnorm_concat2_kernel<<<2, 256, 0, s>>>(
            S.d_df_h + (size_t)step * HY_H, D.lc_hnorm, S.d_df_prev_emb, D.lc_enorm, S.d_df_cat);
        rht256_i8_batch_kernel<<<dim3((2 * HY_H) / 256, 1), 32, 0, s>>>(2 * HY_H, S.d_df_cat, M.d_signs, S.d_x_i8, S.d_x_sc);
        launch_q8_batch<1>(D.lc_gate, S.d_x_i8, S.d_x_sc, S.d_df_lc_g, s);
        launch_q8_batch<1>(D.lc_up,   S.d_x_i8, S.d_x_sc, S.d_df_lc_u, s);
        swiglu_rht256_i8_batch_kernel<<<dim3(DFLY_LC_INTER / 256, 1), 32, 0, s>>>(
            DFLY_LC_INTER, S.d_df_lc_g, S.d_df_lc_u, M.d_signs, S.d_x_i8, S.d_x_sc);
        launch_q8_batch<1>(D.lc_down, S.d_x_i8, S.d_x_sc, S.d_df_lc_low, s);
        dfly_lc_low_quant_kernel<<<1, 16, 0, s>>>(S.d_df_lc_low, D.lc_slot_scale, step, S.d_df_lc_low_i8, S.d_df_lc_low_sc);
        dfly_lc_add_argmax_stage1_kernel<<<256, 256, 0, s>>>(
            (int)M.hdr.vocab_size, S.d_df_base_logits + (size_t)step * M.hdr.vocab_size,
            D.lc_out_q8.s0, D.lc_out_q8.q, (const int4*)S.d_df_lc_low_i8, S.d_df_lc_low_sc,
            S.d_arg_val, S.d_arg_idx);
        argmax_stage2_kernel<<<1, 256, 0, s>>>(S.d_arg_val, S.d_arg_idx, 256, S.d_df_verify_ids + step + 1);
    }
}

static int sample_token(const std::vector<float>& logits, float temp, float top_p, std::mt19937& rng) {
    if (temp <= 1e-5f) {
        return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    int n = (int)logits.size();
    float mx = *std::max_element(logits.begin(), logits.end());
    std::vector<std::pair<float, int>> probs;
    probs.reserve(256);
    float inv_t = 1.0f / temp;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e = std::exp((logits[i] - mx) * inv_t);
        sum += e;
        if (e > 1e-6f) probs.emplace_back(e, i);
    }
    std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float cum = 0.0f, kept = 0.0f;
    size_t cut = probs.size();
    for (size_t i = 0; i < probs.size(); ++i) {
        cum += probs[i].first / sum;
        kept += probs[i].first;
        if (cum >= top_p) { cut = i + 1; break; }
    }
    std::uniform_real_distribution<float> dist(0.0f, kept);
    float r = dist(rng), acc = 0.0f;
    for (size_t i = 0; i < cut; ++i) {
        acc += probs[i].first;
        if (acc >= r) return probs[i].second;
    }
    return probs[0].second;
}

int main(int argc, char** argv) {
    bool want_help = (argc >= 2 && (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0));
    if (argc < 2 || want_help) {
        fprintf(stderr,
                "Usage: %s <shard-01.vxq or models_dir> [options]\n"
                "Options:\n"
                "  -p <prompt>     Prompt text\n"
                "  --chat          Wrap prompt in Hy4.1-flash chat template\n"
                "  --no-think      Disable thinking block in --chat mode\n"
                "  -n <tokens>     Max tokens to generate (default: 256)\n"
                "  -c <ctx>        Max context length for Full MLA layers (default: 8192)\n"
                "  -t <temp>       Sampling temperature (default: 0.0 = greedy)\n"
                "  --top-p <p>     Top-p nucleus sampling (default: 0.95)\n"
                "  --seed <n>      RNG seed (default: 42)\n"
                "  --fp16-gate     Keep linear_gate in FP16 instead of on-the-fly Q8\n"
                "  --q4-dense      Convert dense linear layers on-the-fly to Q4 (saves ~3 GiB RAM, slight quality loss)\n"
                "  --q8-dense      Keep dense linear layers in full Q8 (default)\n"
                "  --bits <3|4|6|8>          Progressive bit-sliced target precision (auto = highest plane on disk)\n"
                "  --dense-bits <3|4|6|8>    Override progressive bits for dense attention/FFN layers\n"
                "  --lm-head-bits <3|4|6|8>  Override progressive bits for lm_head\n"
                "  --moe-hot-bits <3|4|6|8>  Progressive bits for hot MoE experts\n"
                "  --moe-cold-bits <3|4|6|8> Progressive bits for cold MoE experts\n"
                "  --moe-hot-frac <f>        Fraction of MoE experts treated as hot (default: 0.25)\n"
                "  --vram-budget-gb <GB>     Dynamic VRAM budget solver (e.g. Q8 dense + Q4 hot + Q3 cold experts)\n"
                "  --draft-k <k>   DFly2.1 drafts to verify per step: 4, 5, or 7 (default: 7)\n"
                "  --profile       Print per-step DFly vs Target Verify GPU ms and MoE unique count\n"
                "  --no-spec       Disable DFly2.1 parallel speculative decoding\n"
                "  --no-graph      Disable CUDA Graph capture\n",
                argv[0]);
        return want_help ? 0 : 1;
    }

    std::string model_path = argv[1];
    std::string prompt = "Write a clean Python implementation of binary_search.";
    bool use_chat = false, no_think = false, fp16_gate = false, q8_dense = true, no_spec = false, no_graph = false, profile = false;
    int max_gen = 256, max_ctx = 8192, draft_k = DFLY_QWIDTH;
    float temp = 0.0f, top_p = 0.95f;
    uint32_t seed = 42;
    vxq_prog::ProgressiveConfig prog_cfg{};

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-p" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--chat") use_chat = true;
        else if (a == "--no-think") no_think = true;
        else if (a == "-n" && i + 1 < argc) max_gen = std::atoi(argv[++i]);
        else if (a == "-c" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "-t" && i + 1 < argc) temp = (float)std::atof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = (float)std::atof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (a == "--fp16-gate") fp16_gate = true;
        else if (a == "--q4-dense") q8_dense = false;
        else if (a == "--q8-dense") q8_dense = true;
        else if (a == "--bits" && i + 1 < argc) prog_cfg.default_bits = std::atoi(argv[++i]);
        else if (a == "--dense-bits" && i + 1 < argc) prog_cfg.dense_bits = std::atoi(argv[++i]);
        else if (a == "--lm-head-bits" && i + 1 < argc) prog_cfg.lm_head_bits = std::atoi(argv[++i]);
        else if (a == "--moe-hot-bits" && i + 1 < argc) prog_cfg.moe_hot_bits = std::atoi(argv[++i]);
        else if (a == "--moe-cold-bits" && i + 1 < argc) prog_cfg.moe_cold_bits = std::atoi(argv[++i]);
        else if (a == "--moe-hot-frac" && i + 1 < argc) prog_cfg.moe_hot_frac = (float)std::atof(argv[++i]);
        else if (a == "--vram-budget-gb" && i + 1 < argc) prog_cfg.vram_budget_gb = std::atof(argv[++i]);
        else if (a == "--draft-k" && i + 1 < argc) draft_k = std::atoi(argv[++i]);
        else if (a == "--profile") profile = true;
        else if (a == "--no-spec") no_spec = true;
        else if (a == "--no-graph") no_graph = true;
    }
    if (draft_k != 4 && draft_k != 5 && draft_k != 7) {
        fprintf(stderr, "Unsupported --draft-k %d (use 4, 5, or 7); clamping to 7\n", draft_k);
        draft_k = 7;
    }
    const int verify_w = draft_k + 1;

    bool greedy = (temp <= 1e-5f);
    bool want_dfly = !no_spec && greedy;

    auto shards = Hy41Model::discover_shards(model_path);
    fprintf(stderr, "[hy41] Discovered %zu shard(s)\n", shards.size());

    Hy41Model model;
    model.load(shards, !fp16_gate, want_dfly, !q8_dense, prog_cfg);
    bool use_spec = want_dfly && model.dfly.has_dfly;

    Hy41State state;
    state.init(max_ctx, model.hdr.vocab_size, use_spec);

    std::string full_prompt = prompt;
    if (use_chat) {
        full_prompt = "<\xEF\xBD\x9Chy_start:opensource\xEF\xBD\x9C>system<\xEF\xBD\x9Chy_middle:opensource\xEF\xBD\x9C><\xEF\xBD\x9Chy_end:opensource\xEF\xBD\x9C>"
                      "<\xEF\xBD\x9Chy_start:opensource\xEF\xBD\x9C>user<\xEF\xBD\x9Chy_middle:opensource\xEF\xBD\x9C>" + prompt +
                      "<\xEF\xBD\x9Chy_end:opensource\xEF\xBD\x9C>"
                      "<\xEF\xBD\x9Chy_start:opensource\xEF\xBD\x9C>assistant<\xEF\xBD\x9Chy_middle:opensource\xEF\xBD\x9C><think:opensource>";
        if (no_think) full_prompt += "</think:opensource>";
    }

    std::vector<int> prompt_ids = model.tok.encode(full_prompt);
    if (prompt_ids.empty()) prompt_ids.push_back((int)model.hdr.bos_token_id);
    if ((int)prompt_ids.size() >= max_ctx) {
        fprintf(stderr, "Prompt (%zu tokens) exceeds -c %d\n", prompt_ids.size(), max_ctx);
        return 1;
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    auto emit_verify = [&](bool track_uniq) {
        if (verify_w == 5) {
            hy41_emit_forward_batch<5>(model, state, state.d_df_verify_ids, state.d_df_anchor_pos + 1, true, true, stream, track_uniq);
        } else if (verify_w == 6) {
            hy41_emit_forward_batch<6>(model, state, state.d_df_verify_ids, state.d_df_anchor_pos + 1, true, true, stream, track_uniq);
        } else {
            hy41_emit_forward_batch<8>(model, state, state.d_df_verify_ids, state.d_df_anchor_pos + 1, true, true, stream, track_uniq);
        }
    };

    cudaGraph_t g_pf8 = nullptr, g_pf1 = nullptr, g_dec1 = nullptr, g_spec = nullptr, g_dfly = nullptr, g_ver = nullptr;
    cudaGraphExec_t exec_pf8 = nullptr, exec_pf1 = nullptr, exec_dec1 = nullptr, exec_spec = nullptr, exec_dfly = nullptr, exec_ver = nullptr;
    if (!no_graph) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        hy41_emit_forward_batch<8>(model, state, state.d_batch_ids, state.d_base_pos, false, false, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g_pf8));
        CUDA_CHECK(cudaGraphInstantiate(&exec_pf8, g_pf8, 0));

        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        hy41_emit_forward_batch<1>(model, state, state.d_batch_ids, state.d_base_pos, false, false, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g_pf1));
        CUDA_CHECK(cudaGraphInstantiate(&exec_pf1, g_pf1, 0));

        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        hy41_emit_forward_batch<1>(model, state, state.d_batch_ids, state.d_base_pos, true, greedy, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g_dec1));
        CUDA_CHECK(cudaGraphInstantiate(&exec_dec1, g_dec1, 0));

        if (use_spec) {
            if (profile) {
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                hy41_emit_dfly_draft(model, state, stream, draft_k);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g_dfly));
                CUDA_CHECK(cudaGraphInstantiate(&exec_dfly, g_dfly, 0));

                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                emit_verify(true);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g_ver));
                CUDA_CHECK(cudaGraphInstantiate(&exec_ver, g_ver, 0));
            } else {
                // Single Mega-Graph: DFly2.1 Draft -> Target Verify with ZERO intermediate CPU sync!
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                hy41_emit_dfly_draft(model, state, stream, draft_k);
                emit_verify(false);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g_spec));
                CUDA_CHECK(cudaGraphInstantiate(&exec_spec, g_spec, 0));
            }
        }
    }

    auto run_single = [&](int tok_id, int p, bool with_logits) {
        state.h_batch_ids[0] = tok_id;
        state.h_base_pos[0] = p;
        CUDA_CHECK(cudaMemcpyAsync(state.d_batch_ids, state.h_batch_ids, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(state.d_base_pos, state.h_base_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (!no_graph) {
            CUDA_CHECK(cudaGraphLaunch(with_logits ? exec_dec1 : exec_pf1, stream));
        } else {
            hy41_emit_forward_batch<1>(model, state, state.d_batch_ids, state.d_base_pos, with_logits, with_logits && greedy, stream);
        }
    };

    std::mt19937 rng(seed);
    auto fetch_single_tok = [&]() -> int {
        if (greedy) {
            CUDA_CHECK(cudaMemcpyAsync(state.h_batch_argmax, state.d_batch_argmax, sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return state.h_batch_argmax[0];
        } else {
            CUDA_CHECK(cudaMemcpyAsync(state.h_logits.data(), state.d_logits,
                                       model.hdr.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return sample_token(state.h_logits, temp, top_p, rng);
        }
    };

    // Batched Prompt Prefill: chunks of B=8 via exec_pf8, tail via exec_pf1, final token via exec_dec1
    auto t_pf0 = std::chrono::steady_clock::now();
    size_t pf_n = prompt_ids.size();
    size_t pf_done = 0;
    if (pf_n > 1) {
        size_t bulk = pf_n - 1;
        size_t n_chunks = bulk / 8;
        if (n_chunks > 0) {
            int* h_pf_ids = nullptr;
            int* h_pf_pos = nullptr;
            CUDA_CHECK(cudaHostAlloc(&h_pf_ids, n_chunks * 8 * sizeof(int), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_pf_pos, n_chunks * sizeof(int), cudaHostAllocDefault));
            for (size_t c = 0; c < n_chunks; ++c) {
                h_pf_pos[c] = (int)(c * 8);
                for (int j = 0; j < 8; ++j) h_pf_ids[c * 8 + j] = prompt_ids[c * 8 + j];
                CUDA_CHECK(cudaMemcpyAsync(state.d_batch_ids, h_pf_ids + c * 8, 8 * sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(state.d_base_pos, h_pf_pos + c, sizeof(int), cudaMemcpyHostToDevice, stream));
                if (!no_graph) CUDA_CHECK(cudaGraphLaunch(exec_pf8, stream));
                else hy41_emit_forward_batch<8>(model, state, state.d_batch_ids, state.d_base_pos, false, false, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFreeHost(h_pf_ids));
            CUDA_CHECK(cudaFreeHost(h_pf_pos));
            pf_done = n_chunks * 8;
        }
        if (pf_done < bulk) {
            size_t tail = bulk - pf_done;
            int* h_t_ids = nullptr;
            int* h_t_pos = nullptr;
            CUDA_CHECK(cudaHostAlloc(&h_t_ids, tail * sizeof(int), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_t_pos, tail * sizeof(int), cudaHostAllocDefault));
            for (size_t i = 0; i < tail; ++i) {
                h_t_ids[i] = prompt_ids[pf_done + i];
                h_t_pos[i] = (int)(pf_done + i);
                CUDA_CHECK(cudaMemcpyAsync(state.d_batch_ids, h_t_ids + i, sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(state.d_base_pos, h_t_pos + i, sizeof(int), cudaMemcpyHostToDevice, stream));
                if (!no_graph) CUDA_CHECK(cudaGraphLaunch(exec_pf1, stream));
                else hy41_emit_forward_batch<1>(model, state, state.d_batch_ids, state.d_base_pos, false, false, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFreeHost(h_t_ids));
            CUDA_CHECK(cudaFreeHost(h_t_pos));
        }
    }
    // Last prompt token -> computes logits + S.d_norm[0..HY_H-1] (predecessor hidden state for DFly2.1!)
    run_single(prompt_ids[pf_n - 1], (int)(pf_n - 1), true);
    if (use_spec) {
        CUDA_CHECK(cudaMemcpyAsync(state.d_df_target_h, state.d_norm, HY_H * sizeof(half), cudaMemcpyDeviceToDevice, stream));
    }
    int next_tok = fetch_single_tok();
    double dt_pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();

    int eos_id = (int)model.hdr.eos_token_id;
    int pos = (int)pf_n;
    auto emit_tok = [&](int tid) -> bool {
        if (tid == eos_id) return false;
        std::string piece = model.tok.decode_token(tid);
        fwrite(piece.data(), 1, piece.size(), stdout);
        fflush(stdout);
        return true;
    };

    auto t_dec0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;
    int spec_steps = 0, spec_accepted_total = 0;
    int slot_accepts[DFLY_QWIDTH] = {};
    int slot_matches[DFLY_QWIDTH] = {};
    double prof_dfly_ms = 0.0, prof_ver_ms = 0.0;
    cudaEvent_t ev_p0 = nullptr, ev_p1 = nullptr, ev_p2 = nullptr;
    if (profile) {
        CUDA_CHECK(cudaEventCreate(&ev_p0));
        CUDA_CHECK(cudaEventCreate(&ev_p1));
        CUDA_CHECK(cudaEventCreate(&ev_p2));
        CUDA_CHECK(cudaMemsetAsync(state.d_uniq_sum, 0, sizeof(int), stream));
    }

    if (use_spec) {
        // Emit the first token produced by prefill (bonus_tok for position pos)
        bool alive = (max_gen > 0 && pos < max_ctx && emit_tok(next_tok));
        if (alive) gen_cnt++;

        while (alive && gen_cnt < max_gen && pos + verify_w <= max_ctx) {
            state.h_df_anchor_pos[0] = next_tok;
            state.h_df_anchor_pos[1] = pos;
            CUDA_CHECK(cudaMemcpyAsync(state.d_df_anchor_pos, state.h_df_anchor_pos, 2 * sizeof(int), cudaMemcpyHostToDevice, stream));
            if (profile) {
                CUDA_CHECK(cudaEventRecord(ev_p0, stream));
                if (!no_graph) CUDA_CHECK(cudaGraphLaunch(exec_dfly, stream));
                else hy41_emit_dfly_draft(model, state, stream, draft_k);
                CUDA_CHECK(cudaEventRecord(ev_p1, stream));
                if (!no_graph) CUDA_CHECK(cudaGraphLaunch(exec_ver, stream));
                else emit_verify(true);
                CUDA_CHECK(cudaEventRecord(ev_p2, stream));
            } else if (!no_graph) {
                CUDA_CHECK(cudaGraphLaunch(exec_spec, stream));
            } else {
                hy41_emit_dfly_draft(model, state, stream, draft_k);
                emit_verify(false);
            }
            CUDA_CHECK(cudaMemcpyAsync(state.h_df_verify_ids, state.d_df_verify_ids, verify_w * sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(state.h_batch_argmax, state.d_batch_argmax, verify_w * sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (profile) {
                float ms1 = 0.0f, ms2 = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms1, ev_p0, ev_p1));
                CUDA_CHECK(cudaEventElapsedTime(&ms2, ev_p1, ev_p2));
                prof_dfly_ms += ms1;
                prof_ver_ms += ms2;
            }

            int k = 0;
            while (k < draft_k && state.h_batch_argmax[k] == state.h_df_verify_ids[k + 1]) k++;
            for (int j = 0; j < draft_k; ++j) {
                if (j < k) slot_accepts[j]++;
                if (state.h_batch_argmax[j] == state.h_df_verify_ids[j + 1]) slot_matches[j]++;
            }
            spec_steps++;
            spec_accepted_total += (k + 1);

            // Emit accepted drafts [0 .. k-1] and exact target next_bonus = h_batch_argmax[k]
            for (int j = 0; j < k && alive && gen_cnt < max_gen; ++j) {
                alive = emit_tok(state.h_df_verify_ids[j + 1]);
                if (alive) gen_cnt++;
            }
            next_tok = state.h_batch_argmax[k];
            if (alive && gen_cnt < max_gen) {
                alive = emit_tok(next_tok);
                if (alive) gen_cnt++;
            }
            pos += (k + 1);
            if (alive && gen_cnt < max_gen) {
                // Save post-final_norm hidden state at slot k (position pos - 1) for the next DFly2.1 draft!
                CUDA_CHECK(cudaMemcpyAsync(state.d_df_target_h, state.d_norm + (size_t)k * HY_H,
                                           HY_H * sizeof(half), cudaMemcpyDeviceToDevice, stream));
            }
        }
        // Tail fallback if near max_ctx
        while (alive && gen_cnt < max_gen && pos < max_ctx) {
            run_single(next_tok, pos, true);
            next_tok = fetch_single_tok();
            pos++;
            alive = emit_tok(next_tok);
            if (alive) gen_cnt++;
        }
    } else {
        for (int step = 0; step < max_gen && pos < max_ctx; ++step) {
            if (!emit_tok(next_tok)) break;
            gen_cnt++;
            if (step + 1 >= max_gen || pos + 1 >= max_ctx) break;
            run_single(next_tok, pos, true);
            next_tok = fetch_single_tok();
            pos++;
        }
    }
    double dt_dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    printf("\n");
    const char* dense_str = q8_dense ? "q8" : "q4";
    const char* gate_str = fp16_gate ? "fp16" : (q8_dense ? "q8" : "q4");
    if (spec_steps > 0) {
        fprintf(stderr, "\n[hy41] Prefill: %zu tok in %.2fs (%.1f tok/s) | Decode: %d tok in %.2fs (%.2f tok/s) [DFly2.1 k=%d avg=%.2f tok/step, %s, dense=%s, gate=%s]\n",
                pf_n, dt_pf, pf_n / std::max(dt_pf, 1e-6),
                gen_cnt, dt_dec, gen_cnt / std::max(dt_dec, 1e-6),
                draft_k, (double)spec_accepted_total / spec_steps,
                no_graph ? "eager" : "graph", dense_str, gate_str);
        if (profile) {
            int h_uniq_sum = 0;
            CUDA_CHECK(cudaMemcpy(&h_uniq_sum, state.d_uniq_sum, sizeof(int), cudaMemcpyDeviceToHost));
            double avg_dfly = prof_dfly_ms / spec_steps;
            double avg_ver  = prof_ver_ms / spec_steps;
            double avg_uniq = (double)h_uniq_sum / ((double)spec_steps * (HY_LAYERS - 1));
            fprintf(stderr, "[profile] dfly=%.2fms | verify(B=%d)=%.2fms | step=%.2fms | avg_uniq_experts=%.1f / %d\n",
                    avg_dfly, verify_w, avg_ver, avg_dfly + avg_ver, avg_uniq, verify_w * HY_TOPK);
            fprintf(stderr, "[profile] slot_prefix_acc:");
            for (int j = 0; j < draft_k; ++j) fprintf(stderr, " s%d=%.0f%%", j, 100.0 * slot_accepts[j] / spec_steps);
            fprintf(stderr, " | slot_exact_match:");
            for (int j = 0; j < draft_k; ++j) fprintf(stderr, " s%d=%.0f%%", j, 100.0 * slot_matches[j] / spec_steps);
            fprintf(stderr, "\n");
        }
    } else {
        fprintf(stderr, "\n[hy41] Prefill: %zu tok in %.2fs (%.1f tok/s) | Decode: %d tok in %.2fs (%.2f tok/s) [%s, dense=%s, gate=%s]\n",
                pf_n, dt_pf, pf_n / std::max(dt_pf, 1e-6),
                gen_cnt, dt_dec, gen_cnt / std::max(dt_dec, 1e-6),
                no_graph ? "eager" : "graph", dense_str, gate_str);
    }

    if (ev_p0) cudaEventDestroy(ev_p0);
    if (ev_p1) cudaEventDestroy(ev_p1);
    if (ev_p2) cudaEventDestroy(ev_p2);
    if (exec_pf8) cudaGraphExecDestroy(exec_pf8);
    if (exec_pf1) cudaGraphExecDestroy(exec_pf1);
    if (exec_dec1) cudaGraphExecDestroy(exec_dec1);
    if (exec_spec) cudaGraphExecDestroy(exec_spec);
    if (exec_dfly) cudaGraphExecDestroy(exec_dfly);
    if (exec_ver) cudaGraphExecDestroy(exec_ver);
    if (g_pf8) cudaGraphDestroy(g_pf8);
    if (g_pf1) cudaGraphDestroy(g_pf1);
    if (g_dec1) cudaGraphDestroy(g_dec1);
    if (g_spec) cudaGraphDestroy(g_spec);
    if (g_dfly) cudaGraphDestroy(g_dfly);
    if (g_ver) cudaGraphDestroy(g_ver);
    cudaStreamDestroy(stream);
    return 0;
}
