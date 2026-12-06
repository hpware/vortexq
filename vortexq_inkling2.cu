// VortexQ v3 — 100% From-Scratch Standalone C++17 + CUDA Engine for Inkling-2-Mini (26.4B Looped MoE)
// Architecture: 24 physical layers (48 logical visits via 3-pass looped core L6..17),
//               20 SWA-1024 + 4 Global Attn w/ Relative Position Bias + Attention Sink + Dynamic Conv4,
//               Block Attention Residuals + Cross-Pass Message Gates,
//               128-Expert Top-8 MoE (VQ2 gate_up RHT-256 + VQ4 down_proj RHT-128 @ 19.74 dB SNR).
// Zero external dependencies (no PyTorch, no vLLM, no llama.cpp, no cuBLAS).
// Compile: /usr/local/cuda/bin/nvcc -O3 -use_fast_math -arch=sm_86 -std=c++17 vortexq_inkling2.cu -o vortexq_inkling2

#include <cuda_fp16.h>
#include <cuda_runtime.h>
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

// Inkling-2-Mini architectural constants
constexpr int IK_H = 2304;
constexpr int IK_MOE_I = 1152;
constexpr int IK_NQ = 24;
constexpr int IK_NKV = 8;
constexpr int IK_HD = 128;
constexpr int IK_QDIM = IK_NQ * IK_HD;    // 3072
constexpr int IK_KVDIM = IK_NKV * IK_HD;  // 1024
constexpr int IK_DREL = 16;
constexpr int IK_RELDIM = IK_NQ * IK_DREL; // 384
constexpr int IK_REL_EXT = 1024;
constexpr int IK_E = 128;
constexpr int IK_TOPK = 8;
constexpr int IK_L = 24;
constexpr int IK_LOOP_START = 6;
constexpr int IK_LOOP_END = 18;
constexpr int IK_LOOP_N = 12;
constexpr int IK_LOOP_PASSES = 3;
constexpr int IK_SLOTS = 48;
constexpr int IK_SWA_WIN = 1024;
constexpr int IK_BLOCK_LAYERS = 6;
constexpr int IK_GATE_RANK = 64;
constexpr float IK_EPS = 1e-6f;
constexpr float IK_QK_CLIP = 22.627416997969522f;
constexpr float IK_REL_CLIP = 8.0f;
constexpr float IK_LOG_ALPHA = 0.1f;
constexpr float IK_LOG_NFLOOR = 8192.0f;
constexpr float IK_GATE_CAP = 4.0f;
constexpr float IK_UP_CAP = 25.0f;
constexpr float IK_LOGIT_CAP = 30.0f;
constexpr float IK_ROUTE_SCALE = 8.0f;

__device__ __forceinline__ int dp4a(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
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
        memcpy(&vocab_size, ptr, 4); ptr += 4;
        memcpy(&num_merges, ptr, 4); ptr += 4;
        id_to_token.resize(vocab_size);
        for (uint32_t i = 0; i < vocab_size; ++i) {
            uint16_t len = 0;
            memcpy(&len, ptr, 2); ptr += 2;
            id_to_token[i].assign((const char*)ptr, len);
            ptr += len;
            token_to_id[id_to_token[i]] = (int)i;
        }
        for (uint32_t i = 0; i < num_merges; ++i) {
            uint32_t a, b, ab;
            memcpy(&a, ptr, 4); ptr += 4;
            memcpy(&b, ptr, 4); ptr += 4;
            memcpy(&ab, ptr, 4); ptr += 4;
            uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
            merges[key] = {(int)i, (int)ab};
        }
    }

    void encode_bpe_piece(const std::string& piece, std::vector<int>& out) const {
        std::vector<int> ids;
        ids.reserve(piece.size());
        for (unsigned char b : piece) {
            auto it = token_to_id.find(byte_to_utf8[b]);
            if (it != token_to_id.end()) ids.push_back(it->second);
        }
        while (ids.size() >= 2) {
            int best_rank = std::numeric_limits<int>::max(), best_idx = -1, best_ab = -1;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                uint64_t key = ((uint64_t)(uint32_t)ids[i] << 32) | (uint64_t)(uint32_t)ids[i + 1];
                auto it = merges.find(key);
                if (it != merges.end() && it->second.first < best_rank) {
                    best_rank = it->second.first;
                    best_ab = it->second.second;
                    best_idx = (int)i;
                }
            }
            if (best_idx < 0) break;
            ids[best_idx] = best_ab;
            ids.erase(ids.begin() + best_idx + 1);
        }
        out.insert(out.end(), ids.begin(), ids.end());
    }

    std::vector<int> encode_text(const std::string& text) const {
        std::vector<int> out;
        // Split on whitespace/word boundaries (simple GPT-2 style chunks)
        size_t i = 0, n = text.size();
        while (i < n) {
            // Check special token <|...|>
            if (text[i] == '<' && i + 1 < n && text[i + 1] == '|') {
                size_t end = text.find("|>", i + 2);
                if (end != std::string::npos) {
                    std::string sp = text.substr(i, end - i + 2);
                    auto it = token_to_id.find(sp);
                    if (it != token_to_id.end()) {
                        out.push_back(it->second);
                        i = end + 2;
                        continue;
                    }
                }
            }
            size_t start = i;
            if (text[i] == '\n' || text[i] == '\r') {
                i++;
            } else {
                if (text[i] == ' ' && i + 1 < n && text[i + 1] != ' ' && text[i + 1] != '\n') i++;
                while (i < n && text[i] != ' ' && text[i] != '\n' && text[i] != '\r' &&
                       !(text[i] == '<' && i + 1 < n && text[i + 1] == '|')) {
                    i++;
                }
                if (i == start) i++;
            }
            encode_bpe_piece(text.substr(start, i - start), out);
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
// Core VortexQ v3 Kernels: RHT-256, RHT-128, VQ4 & VQ2 dp4a GEMV + MoE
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

__device__ __forceinline__ void fwht128_warp(float v[4], int lane) {
    { float a = v[0], b = v[1]; v[0] = a+b; v[1] = a-b; }
    { float a = v[2], b = v[3]; v[2] = a+b; v[3] = a-b; }
    { float a = v[0], b = v[2]; v[0] = a+b; v[2] = a-b; }
    { float a = v[1], b = v[3]; v[1] = a+b; v[3] = a-b; }
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float o = __shfl_xor_sync(0xffffffffu, v[r], m);
            v[r] = (lane & m) ? (o - v[r]) : (v[r] + o);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] *= 0.0883883476f;  // 1/sqrt(128)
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

__global__ void rht256_f32_i8_kernel(
    const float* __restrict__ x, const float* __restrict__ signs,
    int2* __restrict__ out_i8, float* __restrict__ out_scale) {
    int blk = blockIdx.x, lane = threadIdx.x;
    int base_col = blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = x[base_col + r] * signs[lane * 8 + r];
    fwht256_warp(v, lane);
    quantize_block256_i8(v, lane, blk, out_i8, out_scale);
}

// Batched RHT-128 + INT8 quant for Top-K MoE activations [TOPK, IK_MOE_I=1152] (9 blocks of 128 per expert)
__global__ void moe_swiglu_rht128_i8_kernel(
    const float* __restrict__ gate_up,  // [TOPK, 2*IK_MOE_I]
    const float* __restrict__ signs,    // first 128 signs
    int* __restrict__ out_i8,           // [TOPK, 9 * 32] int32 (each int32 = 4 int8)
    float* __restrict__ out_scale) {    // [TOPK, 9]
    int slot = blockIdx.y;
    int blk = blockIdx.x;   // 0..8
    int lane = threadIdx.x; // 0..31
    const float* g_ptr = gate_up + (size_t)slot * (2 * IK_MOE_I) + blk * 128 + lane * 4;
    const float* u_ptr = g_ptr + IK_MOE_I;
    float v[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float g = g_ptr[r], u = u_ptr[r];
        float g_cap = tanhf(g / IK_GATE_CAP) * IK_GATE_CAP;
        float u_cap = tanhf(u / IK_UP_CAP) * IK_UP_CAP;
        float sig = 1.0f / (1.0f + __expf(-g));
        v[r] = (g_cap * sig * u_cap) * signs[lane * 4 + r];
    }
    fwht128_warp(v, lane);
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    float sc = fmaxf(mx / 127.0f, 1e-8f);
    float inv = 1.0f / sc;
    if (lane == 0) out_scale[slot * 9 + blk] = sc;
    uint32_t w = 0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int q = max(-127, min(127, __float2int_rn(v[r] * inv)));
        w |= ((uint32_t)(q & 0xFF)) << (r * 8);
    }
    out_i8[(slot * 9 + blk) * 32 + lane] = (int)w;
}

// Embed VQ4 lookup + inverse RHT-256 + embed_norm -> d_h [IK_H]
__global__ void embed_vq4_kernel(
    int token_id,
    const half* __restrict__ s0_all, const uint8_t* __restrict__ i0_all,
    const half* __restrict__ s1_all, const uint8_t* __restrict__ i1_all,
    const half2* __restrict__ cb4_h2, const float* __restrict__ signs,
    float* __restrict__ out) {
    int blk = blockIdx.x, lane = threadIdx.x;
    int n_groups = IK_H >> 7;
    int g = blk * 2 + (lane >> 4), v_in_g = (lane & 15) * 2;
    size_t s_off = (size_t)token_id * n_groups + g;
    float s0 = __half2float(s0_all[s_off]);
    float s1 = __half2float(s1_all[s_off]);
    size_t i_off = s_off * 32 + v_in_g;
    uint8_t ia0 = i0_all[i_off], ib0 = i0_all[i_off + 1];
    uint8_t ia1 = i1_all[i_off], ib1 = i1_all[i_off + 1];
    float2 a00 = __half22float2(cb4_h2[ia0*2]), a01 = __half22float2(cb4_h2[ia0*2+1]);
    float2 b00 = __half22float2(cb4_h2[ib0*2]), b01 = __half22float2(cb4_h2[ib0*2+1]);
    float2 a10 = __half22float2(cb4_h2[ia1*2]), a11 = __half22float2(cb4_h2[ia1*2+1]);
    float2 b10 = __half22float2(cb4_h2[ib1*2]), b11 = __half22float2(cb4_h2[ib1*2+1]);
    float v[8] = {
        s0*a00.x + s1*a10.x, s0*a00.y + s1*a10.y,
        s0*a01.x + s1*a11.x, s0*a01.y + s1*a11.y,
        s0*b00.x + s1*b10.x, s0*b00.y + s1*b10.y,
        s0*b01.x + s1*b11.x, s0*b01.y + s1*b11.y
    };
    fwht256_warp(v, lane);
    int base_col = blk * 256 + lane * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) out[base_col + r] = v[r] * signs[lane * 8 + r];
}

__global__ void rms_norm_f32_kernel(
    const float* __restrict__ x, const float* __restrict__ w, int dim, float eps, float* __restrict__ out) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) { float v = x[i]; sq += v * v; }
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
    for (int i = tid; i < dim; i += 256) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

// VQ4 dp4a GEMV (RHT-256 input): M rows, K cols (multiple of 256)
__global__ void vq4_gemv_dp4a_kernel(
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    const half* __restrict__ s0_all, const uint32_t* __restrict__ i0_u32,
    const half* __restrict__ s1_all, const uint32_t* __restrict__ i1_u32,
    const int* __restrict__ cb4_i8, float cb4_scale,
    int M, int K, float* __restrict__ out) {
    __shared__ int sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i8[tid];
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

        if (row0 + 1 < M) {
            uint32_t q0b = __ldg(ri0 + n_u32 + idx), q1b = __ldg(ri1 + n_u32 + idx);
            float sb0 = __half2float(__ldg(rs0 + n_groups + g)) * xsc, sb1 = __half2float(__ldg(rs1 + n_groups + g)) * xsc;
            int d0b = dp4a(sm_cb[q0b & 255], xv.x, dp4a(sm_cb[(q0b >> 8) & 255], xv.y,
                      dp4a(sm_cb[(q0b >> 16) & 255], xv.z, dp4a(sm_cb[q0b >> 24], xv.w, 0))));
            int d1b = dp4a(sm_cb[q1b & 255], xv.x, dp4a(sm_cb[(q1b >> 8) & 255], xv.y,
                      dp4a(sm_cb[(q1b >> 16) & 255], xv.z, dp4a(sm_cb[q1b >> 24], xv.w, 0))));
            acc1 = fmaf(sb0, (float)d0b, fmaf(sb1, (float)d1b, acc1));
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        out[row0] = acc0 * cb4_scale;
        if (row0 + 1 < M) out[row0 + 1] = acc1 * cb4_scale;
    }
}

// MoE VQ2 dp4a GEMV for gate_up (RHT-256 input, K=2304, M=2304 per expert, grid = (M/16, TOPK))
__global__ void moe_vq2_gu_dp4a_kernel(
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    const int* __restrict__ topk_ids,
    const half* __restrict__ s0_all, const uint32_t* __restrict__ i0_u32,
    const int* __restrict__ cb4_i8, float cb4_scale,
    float* __restrict__ out) {
    __shared__ int sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i8[tid];
    __syncthreads();
    int slot = blockIdx.y;
    int eid = topk_ids[slot];
    int warp = tid >> 5, lane = tid & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    const int M = 2 * IK_MOE_I;  // 2304
    const int K = IK_H;          // 2304
    if (row0 >= M) return;
    int n_u32 = K >> 4, n_groups = K >> 7;
    size_t e_row = (size_t)eid * M + row0;
    const half* rs0 = s0_all + e_row * n_groups;
    const uint32_t* ri0 = i0_u32 + e_row * n_u32;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < n_u32; idx += 32) {
        int4 xv = __ldg(x_i8_4 + idx);
        float xsc = __ldg(x_scales + (idx >> 4));
        int g = idx >> 3;
        uint32_t q0a = __ldg(ri0 + idx);
        int d0a = dp4a(sm_cb[q0a & 255], xv.x, dp4a(sm_cb[(q0a >> 8) & 255], xv.y,
                  dp4a(sm_cb[(q0a >> 16) & 255], xv.z, dp4a(sm_cb[q0a >> 24], xv.w, 0))));
        acc0 = fmaf(__half2float(__ldg(rs0 + g)) * xsc, (float)d0a, acc0);

        uint32_t q0b = __ldg(ri0 + n_u32 + idx);
        int d0b = dp4a(sm_cb[q0b & 255], xv.x, dp4a(sm_cb[(q0b >> 8) & 255], xv.y,
                  dp4a(sm_cb[(q0b >> 16) & 255], xv.z, dp4a(sm_cb[q0b >> 24], xv.w, 0))));
        acc1 = fmaf(__half2float(__ldg(rs0 + n_groups + g)) * xsc, (float)d0b, acc1);
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        out[(size_t)slot * M + row0] = acc0 * cb4_scale;
        out[(size_t)slot * M + row0 + 1] = acc1 * cb4_scale;
    }
}

// MoE VQ4 dp4a GEMV for down_proj (RHT-128 input! K=1152=9*128, M=2304, fused weighted sum over TOPK!)
// grid = (M/16, 1), block = (256)
__global__ void moe_vq4_dn_dp4a_kernel(
    const int4* __restrict__ x_i8_4,    // [TOPK, 9 * 8] int4 (each int4 = 16 int8)
    const float* __restrict__ x_scales, // [TOPK, 9] (1 scale per 128-group!)
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const half* __restrict__ s0_all, const uint32_t* __restrict__ i0_u32,
    const half* __restrict__ s1_all, const uint32_t* __restrict__ i1_u32,
    const int* __restrict__ cb4_i8, float cb4_scale,
    float* __restrict__ out) {
    __shared__ int sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i8[tid];
    __syncthreads();
    int warp = tid >> 5, lane = tid & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    const int M = IK_H;      // 2304
    const int K = IK_MOE_I;  // 1152
    if (row0 >= M) return;
    int n_u32 = K >> 4;      // 72
    int n_groups = K >> 7;   // 9
    float tot0 = 0.0f, tot1 = 0.0f;
    for (int slot = 0; slot < IK_TOPK; ++slot) {
        int eid = topk_ids[slot];
        float ew = topk_w[slot] * cb4_scale;
        const int4* xs = x_i8_4 + (size_t)slot * n_u32;
        const float* xsc_p = x_scales + (size_t)slot * n_groups;
        size_t e_row = (size_t)eid * M + row0;
        const half* rs0 = s0_all + e_row * n_groups;
        const half* rs1 = s1_all + e_row * n_groups;
        const uint32_t* ri0 = i0_u32 + e_row * n_u32;
        const uint32_t* ri1 = i1_u32 + e_row * n_u32;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(xs + idx);
            int g = idx >> 3;  // 128-group index 0..8
            float xsc = __ldg(xsc_p + g);  // RHT-128: 1 scale per 128-group!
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
        tot0 = fmaf(acc0, ew, tot0);
        tot1 = fmaf(acc1, ew, tot1);
    }
    for (int m = 16; m > 0; m >>= 1) {
        tot0 += __shfl_xor_sync(0xffffffffu, tot0, m);
        tot1 += __shfl_xor_sync(0xffffffffu, tot1, m);
    }
    if (lane == 0) {
        out[row0] = tot0;
        out[row0 + 1] = tot1;
    }
}

// ============================================================================
// Inkling-2-Mini Architecture Kernels
// ============================================================================

// Block Attention Residuals: queries [Q, H], states [S, H] (S <= 8) -> out [Q, H]
// Each state is unweighted-RMSNorm'd first; optionally RMSNorm each output with ln_w[q]
// grid = (Q), block = (256)
__global__ void block_attn_res_kernel(
    const float* __restrict__ queries,   // [Q, IK_H]
    const float* __restrict__ states,    // [S, IK_H] (blocks[0..S-2], partial at S-1)
    int S,
    const float* __restrict__ ln_w,      // optional [Q, IK_H] or [1, IK_H] (broadcast if ln_broadcast)
    int ln_broadcast,
    float* __restrict__ out) {           // [Q, IK_H]
    __shared__ float sm_red[8];
    __shared__ float sm_inv[8];
    __shared__ float sm_w[8];
    int q = blockIdx.x, tid = threadIdx.x;
    const float* qv = queries + (size_t)q * IK_H;

    // 1. Compute inverse RMS of each state s=0..S-1 and dot(st[s], qv)
    for (int s = 0; s < S; ++s) {
        const float* sv = states + (size_t)s * IK_H;
        float sq = 0.0f;
        for (int i = tid; i < IK_H; i += 256) { float v = sv[i]; sq += v * v; }
        for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
        if ((tid & 31) == 0) sm_red[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int k = 0; k < 8; ++k) tot += sm_red[k];
            sm_inv[s] = rsqrtf(tot / (float)IK_H + IK_EPS);
        }
        __syncthreads();
        float inv_s = sm_inv[s];
        float dot = 0.0f;
        for (int i = tid; i < IK_H; i += 256) dot = fmaf(sv[i] * inv_s, qv[i], dot);
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if ((tid & 31) == 0) sm_red[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int k = 0; k < 8; ++k) tot += sm_red[k];
            sm_w[s] = tot * (1.0f / 48.0f);  // H^-0.5 = 1/sqrt(2304) = 1/48
        }
        __syncthreads();
    }

    // 2. Softmax over S
    if (tid == 0) {
        float mx = sm_w[0];
        for (int s = 1; s < S; ++s) mx = fmaxf(mx, sm_w[s]);
        float sum = 0.0f;
        for (int s = 0; s < S; ++s) { sm_w[s] = expf(sm_w[s] - mx); sum += sm_w[s]; }
        float inv = 1.0f / sum;
        for (int s = 0; s < S; ++s) sm_w[s] *= inv;
    }
    __syncthreads();

    // 3. Weighted sum + optional RMSNorm
    float* ov = out + (size_t)q * IK_H;
    float sq = 0.0f;
    for (int i = tid; i < IK_H; i += 256) {
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {
            acc = fmaf(sm_w[s] * sm_inv[s], states[(size_t)s * IK_H + i], acc);
        }
        ov[i] = acc;
        sq += acc * acc;
    }
    if (ln_w != nullptr) {
        for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
        if ((tid & 31) == 0) sm_red[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int k = 0; k < 8; ++k) tot += sm_red[k];
            sm_red[0] = rsqrtf(tot / (float)IK_H + IK_EPS);
        }
        __syncthreads();
        float inv = sm_red[0];
        const float* lw = ln_broadcast ? ln_w : (ln_w + (size_t)q * IK_H);
        for (int i = tid; i < IK_H; i += 256) ov[i] = ov[i] * inv * lw[i];
    }
}

// Cross-Pass Message Gate: g = [rms(h), rms(msg)] @ dw^T ([64]), out = (1-tanh(g@fw^T))*h + tanh(g@mw^T)*msg
// Optional trailing RMSNorm with ln_w!
// grid = (1), block = (256)
__global__ void message_gate_kernel(
    const float* __restrict__ h, const float* __restrict__ msg,
    const half* __restrict__ dw,   // [64, 4608]
    const half* __restrict__ fw,   // [2304, 64]
    const half* __restrict__ mw,   // [2304, 64]
    const float* __restrict__ ln_w,
    float* __restrict__ out) {
    __shared__ float sm_red[8];
    __shared__ float sm_g[IK_GATE_RANK];
    int tid = threadIdx.x;

    // 1. inv_rms(h) and inv_rms(msg)
    float sq_h = 0.0f, sq_m = 0.0f;
    for (int i = tid; i < IK_H; i += 256) {
        float vh = h[i], vm = msg[i];
        sq_h += vh * vh;
        sq_m += vm * vm;
    }
    for (int m = 16; m > 0; m >>= 1) {
        sq_h += __shfl_xor_sync(0xffffffffu, sq_h, m);
        sq_m += __shfl_xor_sync(0xffffffffu, sq_m, m);
    }
    if ((tid & 31) == 0) sm_red[tid >> 5] = sq_h;
    __syncthreads();
    float inv_h = 0.0f;
    if (tid == 0) {
        float t = 0.0f; for (int k = 0; k < 8; ++k) t += sm_red[k];
        sm_red[0] = rsqrtf(t / (float)IK_H + IK_EPS);
    }
    __syncthreads();
    inv_h = sm_red[0];
    __syncthreads();
    if ((tid & 31) == 0) sm_red[tid >> 5] = sq_m;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f; for (int k = 0; k < 8; ++k) t += sm_red[k];
        sm_red[0] = rsqrtf(t / (float)IK_H + IK_EPS);
    }
    __syncthreads();
    float inv_m = sm_red[0];

    // 2. g[r] = dot([h*inv_h, msg*inv_m], dw[r]) — 8 warps compute 64 rows (8 rows/warp)
    int warp = tid >> 5, lane = tid & 31;
    for (int r = warp; r < IK_GATE_RANK; r += 8) {
        const half* dr = dw + (size_t)r * (2 * IK_H);
        float acc = 0.0f;
        for (int i = lane; i < IK_H; i += 32) {
            acc = fmaf(h[i] * inv_h, __half2float(dr[i]), acc);
            acc = fmaf(msg[i] * inv_m, __half2float(dr[IK_H + i]), acc);
        }
        for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
        if (lane == 0) sm_g[r] = acc;
    }
    __syncthreads();

    // 3. out[i] = (1 - tanh(g @ fw[i])) * h[i] + tanh(g @ mw[i]) * msg[i]
    float sq_o = 0.0f;
    for (int i = tid; i < IK_H; i += 256) {
        const half* fr = fw + (size_t)i * IK_GATE_RANK;
        const half* mr = mw + (size_t)i * IK_GATE_RANK;
        float df = 0.0f, dm = 0.0f;
        for (int r = 0; r < IK_GATE_RANK; ++r) {
            df = fmaf(sm_g[r], __half2float(fr[r]), df);
            dm = fmaf(sm_g[r], __half2float(mr[r]), dm);
        }
        float v = (1.0f - tanhf(df)) * h[i] + tanhf(dm) * msg[i];
        out[i] = v;
        sq_o += v * v;
    }
    if (ln_w != nullptr) {
        for (int m = 16; m > 0; m >>= 1) sq_o += __shfl_xor_sync(0xffffffffu, sq_o, m);
        if ((tid & 31) == 0) sm_red[tid >> 5] = sq_o;
        __syncthreads();
        if (tid == 0) {
            float t = 0.0f; for (int k = 0; k < 8; ++k) t += sm_red[k];
            sm_red[0] = rsqrtf(t / (float)IK_H + IK_EPS);
        }
        __syncthreads();
        float inv_o = sm_red[0];
        for (int i = tid; i < IK_H; i += 256) out[i] = out[i] * inv_o * ln_w[i];
    }
}

// Static causal 4-tap conv1d: w is [C, 4] (w[c*4 + 0]=t-3, +1=t-2, +2=t-1, +3=t)
__global__ void conv4_step_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ state, int C, float* __restrict__ out) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = state[0 * C + c], s1 = state[1 * C + c], s2 = state[2 * C + c];
    float xv = x[c];
    const float* wc = w + c * 4;
    float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + xv * wc[3];
    state[0 * C + c] = s1;
    state[1 * C + c] = s2;
    state[2 * C + c] = xv;
    out[c] = (y + xv) * 0.4472135955f;  // 1/sqrt(5)
}

// Dynamic causal 4-tap conv1d for global K/V:
// static_w: [4, 1024] (tap 0 = current t, tap 1 = t-1, tap 2 = t-2, tap 3 = t-3)
// weight_proj: [32, 2304] -> 8 kv heads x 4 taps
__global__ void dyn_conv4_step_kernel(
    const float* __restrict__ x,        // [1024]
    const float* __restrict__ dyn_in,   // [2304]
    const float* __restrict__ static_w, // [4, 1024]
    const float* __restrict__ proj_w,   // [32, 2304]
    float* __restrict__ state,          // [3, 1024]
    float* __restrict__ out) {          // [1024]
    __shared__ float sm_dyn[32];
    int tid = threadIdx.x;
    // Compute 32 dot products with 8 warps (4 rows/warp) — blockDim=256, grid=4 -> compute in each block
    int warp = tid >> 5, lane = tid & 31;
    for (int r = warp; r < 32; r += 8) {
        const float* pr = proj_w + (size_t)r * IK_H;
        float acc = 0.0f;
        for (int i = lane; i < IK_H; i += 32) acc = fmaf(dyn_in[i], pr[i], acc);
        for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
        if (lane == 0) sm_dyn[r] = acc;
    }
    __syncthreads();
    int c = blockIdx.x * blockDim.x + tid;
    if (c >= IK_KVDIM) return;
    int h = c >> 7;  // 0..7
    float s0 = state[0 * IK_KVDIM + c], s1 = state[1 * IK_KVDIM + c], s2 = state[2 * IK_KVDIM + c];
    float xv = x[c];
    float w0 = static_w[0 * IK_KVDIM + c] + sm_dyn[h * 4 + 0];
    float w1 = static_w[1 * IK_KVDIM + c] + sm_dyn[h * 4 + 1];
    float w2 = static_w[2 * IK_KVDIM + c] + sm_dyn[h * 4 + 2];
    float w3 = static_w[3 * IK_KVDIM + c] + sm_dyn[h * 4 + 3];
    float y = xv * w0 + s2 * w1 + s1 * w2 + s0 * w3;
    state[0 * IK_KVDIM + c] = s1;
    state[1 * IK_KVDIM + c] = s2;
    state[2 * IK_KVDIM + c] = xv;
    out[c] = (y + xv) * (1.0f / 3.0f);  // 1/sqrt(9)
}

// Q post: scale + l2_clip(22.6274) + optional log_scale (global). grid=(24), block=(128)
__global__ void q_post_kernel(
    float* __restrict__ q, const float* __restrict__ scale, int pos, int is_full) {
    __shared__ float sm[4];
    int h = blockIdx.x, d = threadIdx.x;
    float v = q[h * IK_HD + d] * scale[h * IK_HD + d];
    float sq = v * v;
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if ((d & 31) == 0) sm[d >> 5] = sq;
    __syncthreads();
    float norm = sqrtf(sm[0] + sm[1] + sm[2] + sm[3]);
    float mult = fminf(IK_QK_CLIP / (norm + 1e-6f), 1.0f);
    if (is_full) {
        float ratio = fmaxf(((float)pos + 1.0f) / IK_LOG_NFLOOR, 1.0f);
        mult *= (1.0f + IK_LOG_ALPHA * logf(ratio));
    }
    q[h * IK_HD + d] = v * mult;
}

// KV post + write FP16 to cache: K l2_clip(22.6274), V rms_norm(eps). grid=(8), block=(128)
__global__ void kv_post_write_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    half* __restrict__ k_cache, half* __restrict__ v_cache,
    int cache_pos, int kv_cap) {
    __shared__ float smk[4], smv[4];
    int h = blockIdx.x, d = threadIdx.x;
    float kv = k_in[h * IK_HD + d], vv = v_in[h * IK_HD + d];
    float k2 = kv * kv, v2 = vv * vv;
    for (int m = 16; m > 0; m >>= 1) {
        k2 += __shfl_xor_sync(0xffffffffu, k2, m);
        v2 += __shfl_xor_sync(0xffffffffu, v2, m);
    }
    if ((d & 31) == 0) { smk[d >> 5] = k2; smv[d >> 5] = v2; }
    __syncthreads();
    float kn = sqrtf(smk[0] + smk[1] + smk[2] + smk[3]);
    float k_mult = fminf(IK_QK_CLIP / (kn + 1e-6f), 1.0f);
    float v_inv = rsqrtf((smv[0] + smv[1] + smv[2] + smv[3]) / (float)IK_HD + IK_EPS);
    size_t off = ((size_t)h * kv_cap + cache_pos) * IK_HD + d;
    k_cache[off] = __float2half(kv * k_mult);
    v_cache[off] = __float2half(vv * v_inv);
}

// Rel post (scale + l2_clip(8.0) + optional log_scale) + Sink dot(q_in, sink_w[h]). grid=(24), block=(256)
__global__ void rel_sink_kernel(
    float* __restrict__ rel, const float* __restrict__ rel_scale,
    const float* __restrict__ q_in, const float* __restrict__ sink_w,
    int pos, int is_full, float* __restrict__ sinks_out) {
    __shared__ float sm[8];
    int h = blockIdx.x, tid = threadIdx.x;
    // Sink dot product
    const float* sw = sink_w + (size_t)h * IK_H;
    float acc = 0.0f;
    for (int i = tid; i < IK_H; i += 256) acc = fmaf(q_in[i], sw[i], acc);
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if ((tid & 31) == 0) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int k = 0; k < 8; ++k) tot += sm[k];
        sinks_out[h] = tot;
    }
    // Rel clip (first 16 threads)
    if (tid < IK_DREL) {
        float v = rel[h * IK_DREL + tid] * rel_scale[h * IK_DREL + tid];
        float sq = v * v;
        for (int m = 8; m > 0; m >>= 1) sq += __shfl_xor_sync(0x0000ffffu, sq, m);
        float mult = fminf(IK_REL_CLIP / (sqrtf(sq) + 1e-6f), 1.0f);
        if (is_full) {
            float ratio = fmaxf(((float)pos + 1.0f) / IK_LOG_NFLOOR, 1.0f);
            mult *= (1.0f + IK_LOG_ALPHA * logf(ratio));
        }
        rel[h * IK_DREL + tid] = v * mult;
    }
}

// Inkling-2-Mini GQA Attention Decode (24 Q heads, 8 KV heads) w/ Relative Bias + Sink + Output Gate
// grid = (24), block = (128)
__global__ void inkling_attn_decode_kernel(
    const float* __restrict__ q,          // [24, 128]
    const half* __restrict__ k_cache,     // [8, kv_cap, 128]
    const half* __restrict__ v_cache,     // [8, kv_cap, 128]
    const float* __restrict__ rel,        // [24, 16]
    const float* __restrict__ rel_proj,   // [16, 1024]
    const float* __restrict__ sinks,      // [24]
    const float* __restrict__ gate_raw,   // [24, 128]
    int pos, int window, int kv_cap, int is_ring,
    float* __restrict__ out) {            // [24, 128]
    __shared__ float sm_q[IK_HD];
    __shared__ float sm_rel[IK_DREL];
    __shared__ float sm_red[4];
    int h = blockIdx.x, d = threadIdx.x;
    int kvh = h / 3;  // 24 / 8 = 3
    sm_q[d] = q[h * IK_HD + d];
    if (d < IK_DREL) sm_rel[d] = rel[h * IK_DREL + d];
    __syncthreads();

    int t_start = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
    float max_s = sinks[h];
    float sum_e = 1.0f;  // exp(sink - sink) = 1.0!
    float acc_v = 0.0f;

    const half* kc_h = k_cache + (size_t)kvh * kv_cap * IK_HD;
    const half* vc_h = v_cache + (size_t)kvh * kv_cap * IK_HD;
    int warp = d >> 5, lane = d & 31;

    for (int t = t_start; t <= pos; ++t) {
        int slot_t = is_ring ? (t % kv_cap) : t;
        float kv = __half2float(kc_h[(size_t)slot_t * IK_HD + d]);
        float dot = sm_q[d] * kv;
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if (lane == 0) sm_red[warp] = dot;
        __syncthreads();
        float score = (sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * 0.0883883476f;
        int dist = pos - t;
        if (dist < IK_REL_EXT) {
            float rb = 0.0f;
            #pragma unroll
            for (int r = 0; r < IK_DREL; ++r) rb = fmaf(sm_rel[r], rel_proj[r * IK_REL_EXT + dist], rb);
            score += rb;
        }
        float vv = __half2float(vc_h[(size_t)slot_t * IK_HD + d]);
        if (score > max_s) {
            float scale = __expf(max_s - score);
            sum_e = sum_e * scale + 1.0f;
            acc_v = acc_v * scale + vv;
            max_s = score;
        } else {
            float w = __expf(score - max_s);
            sum_e += w;
            acc_v = fmaf(w, vv, acc_v);
        }
        __syncthreads();
    }
    float g = gate_raw[h * IK_HD + d];
    float sig = 1.0f / (1.0f + __expf(-g));
    out[h * IK_HD + d] = (acc_v / sum_e) * sig;
}

// MoE Top-8 Router: sigmoid(h @ W^T), top-8 by score + bias, normalized * 8.0
// grid = (1), block = (128) (1 thread per expert? No, 128 experts -> 128 warps? 4 blocks or 1 block 128 threads!)
__global__ void route_top8_kernel(
    const float* __restrict__ h,
    const half* __restrict__ gate_w,      // [128, 2304]
    const float* __restrict__ gate_bias,  // [128]
    int* __restrict__ topk_ids,
    float* __restrict__ topk_w) {
    __shared__ float sm_scores[IK_E];
    __shared__ float sm_sel[IK_E];
    int tid = threadIdx.x;  // 0..255 (8 warps -> 16 experts per warp)
    int warp = tid >> 5, lane = tid & 31;
    for (int e = warp; e < IK_E; e += 8) {
        const half* wr = gate_w + (size_t)e * IK_H;
        float acc = 0.0f;
        for (int i = lane; i < IK_H; i += 32) acc = fmaf(h[i], __half2float(wr[i]), acc);
        for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
        if (lane == 0) {
            float s = 1.0f / (1.0f + __expf(-acc));
            sm_scores[e] = s;
            sm_sel[e] = s + gate_bias[e];
        }
    }
    __syncthreads();
    if (tid == 0) {
        float sum_w = 0.0f;
        for (int k = 0; k < IK_TOPK; ++k) {
            int best_e = 0;
            float best_v = -1e30f;
            for (int e = 0; e < IK_E; ++e) {
                if (sm_sel[e] > best_v) { best_v = sm_sel[e]; best_e = e; }
            }
            topk_ids[k] = best_e;
            topk_w[k] = sm_scores[best_e];
            sum_w += sm_scores[best_e];
            sm_sel[best_e] = -1e30f;
        }
        float inv = IK_ROUTE_SCALE / (sum_w + 1e-20f);
        for (int k = 0; k < IK_TOPK; ++k) topk_w[k] *= inv;
    }
}

__global__ void vec_add_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, int n, float* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void softcap_argmax_kernel(const float* __restrict__ logits, int V, int* __restrict__ out_id) {
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < V; i += 256) {
        float v = tanhf(logits[i] / IK_LOGIT_CAP) * IK_LOGIT_CAP;
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31) == 0) { sm_v[tid >> 5] = best_v; sm_i[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = sm_v[0]; int bi = sm_i[0];
        for (int k = 1; k < 8; ++k) if (sm_v[k] > bv) { bv = sm_v[k]; bi = sm_i[k]; }
        *out_id = bi;
    }
}

// ============================================================================
// GPU Model Structures & Loader
// ============================================================================

struct QuantMatrix {
    int qtype = 0, rows = 0, cols = 0;
    half* s0 = nullptr;
    uint8_t* i0 = nullptr;
    half* s1 = nullptr;
    uint8_t* i1 = nullptr;
};

struct CtrlWeights {
    half* down = nullptr;   // [64, 4608]
    half* forget = nullptr; // [2304, 64]
    half* gain = nullptr;   // [2304, 64]
};

struct LayerWeights {
    bool is_local = true;
    bool is_loop = false;
    bool is_block_boundary = false;
    float* attn_in_q = nullptr; // [1 or 3, 2304] (null on layer 0)
    float* mlp_in_q = nullptr;  // [1, 2304]
    float* in_ln = nullptr;     // [2304] on SWA, [3, 2304] stacked on GLB
    float* mlp_ln = nullptr;    // [2304]
    float* attn_sconv = nullptr;// [2304, 4]
    float* mlp_sconv = nullptr; // [2304, 4]
    QuantMatrix wq, wk, wv, wo, wr, gate;
    float* sink = nullptr;      // [24, 2304]
    float* q_clip = nullptr;    // [24, 128]
    float* rel_clip = nullptr;  // [24, 16]
    float* rel_proj = nullptr;  // [16, 1024]
    float* k_sconv = nullptr;   // SWA: [1024, 4]
    float* v_sconv = nullptr;
    float* k_static = nullptr;  // GLB: [4, 1024]
    float* k_proj = nullptr;    // GLB: [32, 2304]
    float* v_static = nullptr;
    float* v_proj = nullptr;
    CtrlWeights ctrl[4];        // 0=attn(q), 1=k, 2=v, 3=mlp
    half* moe_gate = nullptr;   // [128, 2304]
    float* moe_bias = nullptr;  // [128]
    QuantMatrix moe_gu, moe_dn;
};

static void* upload_raw(const uint8_t* mapped, const TensorMeta& m) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, m.nbytes));
    CUDA_CHECK(cudaMemcpy(p, mapped + m.offset, m.nbytes, cudaMemcpyHostToDevice));
    return p;
}

static QuantMatrix upload_qmat(const uint8_t* mapped, const TensorMeta& m) {
    QuantMatrix q{};
    q.qtype = m.qtype; q.rows = m.rows; q.cols = m.cols;
    size_t n_groups = (size_t)m.cols / GROUP_SIZE;
    size_t sc_bytes = (size_t)m.rows * n_groups * 2;
    size_t idx_bytes = (size_t)m.rows * n_groups * 32;
    const uint8_t* src = mapped + m.offset;
    CUDA_CHECK(cudaMalloc(&q.s0, sc_bytes));
    CUDA_CHECK(cudaMalloc(&q.i0, idx_bytes));
    if (m.qtype == TYPE_VQ4) {
        CUDA_CHECK(cudaMalloc(&q.s1, sc_bytes));
        CUDA_CHECK(cudaMalloc(&q.i1, idx_bytes));
        CUDA_CHECK(cudaMemcpy(q.s0, src, sc_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(q.s1, src + sc_bytes, sc_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(q.i0, src + 2 * sc_bytes, idx_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(q.i1, src + 2 * sc_bytes + idx_bytes, idx_bytes, cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMemcpy(q.s0, src, sc_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(q.i0, src + sc_bytes, idx_bytes, cudaMemcpyHostToDevice));
    }
    return q;
}

struct InklingEngine {
    VXQHeader hdr{};
    BPETokenizer tok;
    int max_ctx = 16384;
    half2* d_cb4_h2 = nullptr;
    int* d_cb4_i8 = nullptr;
    float cb4_scale = 0.0f;
    float* d_signs = nullptr;

    QuantMatrix embed, unembed;
    float* d_embed_norm = nullptr;
    float* d_final_norm = nullptr;
    float* d_out_q = nullptr;
    float* d_msg_q = nullptr; // [12, 4, IK_H] merged (q, k, v, mlp)
    LayerWeights layers[IK_L];

    // 48-slot KV & Conv4 caches
    half* d_k_cache[IK_SLOTS] = {};
    half* d_v_cache[IK_SLOTS] = {};
    int slot_kv_cap[IK_SLOTS] = {};
    bool slot_is_ring[IK_SLOTS] = {};
    float* d_k_conv[IK_SLOTS] = {};
    float* d_v_conv[IK_SLOTS] = {};
    float* d_a_conv[IK_SLOTS] = {};
    float* d_m_conv[IK_SLOTS] = {};

    // Scratch buffers
    float* d_h = nullptr;
    float* d_pre_h = nullptr;
    float* d_prev_h = nullptr;
    float* d_blocks = nullptr;      // [8, IK_H]
    float* d_pre_blocks = nullptr;  // [8, IK_H]
    float* d_prev_states = nullptr; // [8, IK_H]
    float* d_local_states = nullptr;// [8, IK_H]
    float* d_msgs = nullptr;        // [4, IK_H]
    float* d_qkv_in = nullptr;      // [3, IK_H]
    float* d_q_raw = nullptr;       // [3072]
    float* d_k_raw = nullptr;       // [1024]
    float* d_v_raw = nullptr;       // [1024]
    float* d_k_cv = nullptr;        // [1024]
    float* d_v_cv = nullptr;        // [1024]
    float* d_rel_raw = nullptr;     // [384]
    float* d_gate_raw = nullptr;    // [3072]
    float* d_sinks = nullptr;       // [24]
    float* d_attn_out = nullptr;    // [3072]
    float* d_o_proj = nullptr;      // [2304]
    float* d_a_out = nullptr;       // [2304]
    float* d_residual = nullptr;    // [2304]
    float* d_h_mlp = nullptr;       // [2304]
    float* d_moe_gu = nullptr;      // [8, 2304]
    float* d_moe_out = nullptr;     // [2304]
    float* d_m_out = nullptr;       // [2304]
    float* d_logits = nullptr;      // [V]
    int2* d_x_i8 = nullptr;         // [12 * 32] (enough for K=3072)
    float* d_x_sc = nullptr;        // [12]
    int* d_moe_i8 = nullptr;        // [8 * 9 * 32]
    float* d_moe_sc = nullptr;      // [8 * 9]
    int* d_topk_ids = nullptr;      // [8]
    float* d_topk_w = nullptr;      // [8]
    int* d_next_tok = nullptr;      // [1]

    void load(const std::string& path, int ctx_len) {
        max_ctx = ctx_len;
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { perror("open vxq"); exit(1); }
        struct stat st{}; fstat(fd, &st);
        const uint8_t* mapped = (const uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) { perror("mmap"); exit(1); }
        memcpy(&hdr, mapped, sizeof(hdr));
        if (memcmp(hdr.magic, "VXQ2", 4) != 0) { fprintf(stderr, "Bad VXQ magic\n"); exit(1); }

        tok.load(mapped + hdr.tokenizer_offset);

        // Codebook & signs
        const half* cb4_host = (const half*)(mapped + hdr.codebook_offset);
        CUDA_CHECK(cudaMalloc(&d_cb4_h2, 256 * 4 * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_cb4_h2, cb4_host, 256 * 4 * sizeof(half), cudaMemcpyHostToDevice));
        float cb_max = 0.0f;
        for (int i = 0; i < 256 * 4; ++i) cb_max = std::max(cb_max, std::fabs(__half2float(cb4_host[i])));
        cb4_scale = cb_max / 127.0f;
        std::vector<int> cb4_i8_h(256, 0);
        for (int c = 0; c < 256; ++c) {
            uint32_t w = 0;
            for (int r = 0; r < 4; ++r) {
                int q = std::max(-127, std::min(127, (int)lrintf(__half2float(cb4_host[c * 4 + r]) / cb4_scale)));
                w |= ((uint32_t)(q & 0xFF)) << (r * 8);
            }
            cb4_i8_h[c] = (int)w;
        }
        CUDA_CHECK(cudaMalloc(&d_cb4_i8, 256 * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_cb4_i8, cb4_i8_h.data(), 256 * sizeof(int), cudaMemcpyHostToDevice));

        const float* signs_host = (const float*)(mapped + hdr.codebook_offset + 256 * 4 * 2);
        CUDA_CHECK(cudaMalloc(&d_signs, 256 * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_signs, signs_host, 256 * sizeof(float), cudaMemcpyHostToDevice));

        auto dir = parse_tensor_dir((const char*)(mapped + hdr.dir_offset), st.st_size - hdr.dir_offset);
        std::unordered_map<std::string, TensorMeta> tmap;
        for (auto& m : dir) tmap[m.name] = m;

        embed = upload_qmat(mapped, tmap.at("embed"));
        unembed = upload_qmat(mapped, tmap.at("unembed"));
        d_embed_norm = (float*)upload_raw(mapped, tmap.at("embed_norm"));
        d_final_norm = (float*)upload_raw(mapped, tmap.at("final_norm"));
        d_out_q = (float*)upload_raw(mapped, tmap.at("attn_res.out_q"));

        // Merge cross_pass_q [12, 2, H] (q, mlp) and cross_pass_kv_q [12, 2, H] (k, v) -> [12, 4, H] (q, k, v, mlp)
        const float* cpq = (const float*)(mapped + tmap.at("cross_pass_q").offset);
        const float* cpkv = (const float*)(mapped + tmap.at("cross_pass_kv_q").offset);
        std::vector<float> msg_q_h(IK_LOOP_N * 4 * IK_H);
        for (int j = 0; j < IK_LOOP_N; ++j) {
            memcpy(&msg_q_h[(j * 4 + 0) * IK_H], &cpq[(j * 2 + 0) * IK_H], IK_H * sizeof(float));
            memcpy(&msg_q_h[(j * 4 + 1) * IK_H], &cpkv[(j * 2 + 0) * IK_H], IK_H * sizeof(float));
            memcpy(&msg_q_h[(j * 4 + 2) * IK_H], &cpkv[(j * 2 + 1) * IK_H], IK_H * sizeof(float));
            memcpy(&msg_q_h[(j * 4 + 3) * IK_H], &cpq[(j * 2 + 1) * IK_H], IK_H * sizeof(float));
        }
        CUDA_CHECK(cudaMalloc(&d_msg_q, msg_q_h.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_msg_q, msg_q_h.data(), msg_q_h.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (int li = 0; li < IK_L; ++li) {
            LayerWeights& lw = layers[li];
            std::string p = "L" + std::to_string(li) + ".";
            lw.is_local = (li % 6 != 5);
            lw.is_loop = (li >= IK_LOOP_START && li < IK_LOOP_END);
            lw.is_block_boundary = (li % IK_BLOCK_LAYERS == 0);
            if (li > 0) lw.attn_in_q = (float*)upload_raw(mapped, tmap.at("attn_res.attn_q." + std::to_string(li - 1)));
            lw.mlp_in_q = (float*)upload_raw(mapped, tmap.at("attn_res.mlp_q." + std::to_string(li)));
            if (lw.is_local) {
                lw.in_ln = (float*)upload_raw(mapped, tmap.at(p + "attn_norm"));
                lw.k_sconv = (float*)upload_raw(mapped, tmap.at(p + "attn.k_sconv"));
                lw.v_sconv = (float*)upload_raw(mapped, tmap.at(p + "attn.v_sconv"));
            } else {
                // Stack q/k/v input norms into [3, IK_H]
                CUDA_CHECK(cudaMalloc(&lw.in_ln, 3 * IK_H * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(lw.in_ln + 0 * IK_H, mapped + tmap.at(p + "q_input_norm").offset, IK_H * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(lw.in_ln + 1 * IK_H, mapped + tmap.at(p + "k_input_norm").offset, IK_H * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(lw.in_ln + 2 * IK_H, mapped + tmap.at(p + "v_input_norm").offset, IK_H * 4, cudaMemcpyHostToDevice));
                lw.k_static = (float*)upload_raw(mapped, tmap.at(p + "attn.k_sconv_static"));
                lw.k_proj = (float*)upload_raw(mapped, tmap.at(p + "attn.k_sconv_proj"));
                lw.v_static = (float*)upload_raw(mapped, tmap.at(p + "attn.v_sconv_static"));
                lw.v_proj = (float*)upload_raw(mapped, tmap.at(p + "attn.v_sconv_proj"));
            }
            lw.mlp_ln = (float*)upload_raw(mapped, tmap.at(p + "mlp_norm"));
            lw.attn_sconv = (float*)upload_raw(mapped, tmap.at(p + "attn_sconv"));
            lw.mlp_sconv = (float*)upload_raw(mapped, tmap.at(p + "mlp_sconv"));
            lw.wq = upload_qmat(mapped, tmap.at(p + "attn.wq"));
            lw.wk = upload_qmat(mapped, tmap.at(p + "attn.wk"));
            lw.wv = upload_qmat(mapped, tmap.at(p + "attn.wv"));
            lw.wo = upload_qmat(mapped, tmap.at(p + "attn.wo"));
            lw.wr = upload_qmat(mapped, tmap.at(p + "attn.wr"));
            lw.gate = upload_qmat(mapped, tmap.at(p + "attn.gate"));
            lw.sink = (float*)upload_raw(mapped, tmap.at(p + "attn.sink"));
            lw.q_clip = (float*)upload_raw(mapped, tmap.at(p + "attn.q_clip"));
            lw.rel_clip = (float*)upload_raw(mapped, tmap.at(p + "attn.rel_clip"));
            lw.rel_proj = (float*)upload_raw(mapped, tmap.at(p + "attn.rel_proj"));
            if (lw.is_loop) {
                const char* ctags[4] = {"attn", "k", "v", "mlp"};
                for (int c = 0; c < 4; ++c) {
                    std::string cp = p + "ctrl." + ctags[c] + ".";
                    lw.ctrl[c].down = (half*)upload_raw(mapped, tmap.at(cp + "down"));
                    lw.ctrl[c].forget = (half*)upload_raw(mapped, tmap.at(cp + "forget"));
                    lw.ctrl[c].gain = (half*)upload_raw(mapped, tmap.at(cp + "gain"));
                }
            }
            lw.moe_gate = (half*)upload_raw(mapped, tmap.at(p + "moe.gate"));
            lw.moe_bias = (float*)upload_raw(mapped, tmap.at(p + "moe.gate_bias"));
            lw.moe_gu = upload_qmat(mapped, tmap.at(p + "moe.gu"));
            lw.moe_dn = upload_qmat(mapped, tmap.at(p + "moe.dn"));
        }

        // Allocate 48-slot KV & Conv caches
        for (int s = 0; s < IK_SLOTS; ++s) {
            int phys = (s < IK_L) ? s : (IK_LOOP_START + (s - IK_L) % IK_LOOP_N);
            bool is_swa = (phys % 6 != 5);
            slot_is_ring[s] = is_swa;
            slot_kv_cap[s] = is_swa ? IK_SWA_WIN : max_ctx;
            size_t kv_bytes = (size_t)IK_NKV * slot_kv_cap[s] * IK_HD * sizeof(half);
            CUDA_CHECK(cudaMalloc(&d_k_cache[s], kv_bytes));
            CUDA_CHECK(cudaMalloc(&d_v_cache[s], kv_bytes));
            CUDA_CHECK(cudaMalloc(&d_k_conv[s], 3 * IK_KVDIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_v_conv[s], 3 * IK_KVDIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_a_conv[s], 3 * IK_H * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_m_conv[s], 3 * IK_H * sizeof(float)));
        }

        // Scratch allocations
        auto alloc_f = [](float** p, size_t n) { CUDA_CHECK(cudaMalloc(p, n * sizeof(float))); };
        alloc_f(&d_h, IK_H); alloc_f(&d_pre_h, IK_H); alloc_f(&d_prev_h, IK_H);
        alloc_f(&d_blocks, 8 * IK_H); alloc_f(&d_pre_blocks, 8 * IK_H);
        alloc_f(&d_prev_states, 8 * IK_H); alloc_f(&d_local_states, 8 * IK_H);
        alloc_f(&d_msgs, 4 * IK_H); alloc_f(&d_qkv_in, 3 * IK_H);
        alloc_f(&d_q_raw, IK_QDIM); alloc_f(&d_k_raw, IK_KVDIM); alloc_f(&d_v_raw, IK_KVDIM);
        alloc_f(&d_k_cv, IK_KVDIM); alloc_f(&d_v_cv, IK_KVDIM);
        alloc_f(&d_rel_raw, IK_RELDIM); alloc_f(&d_gate_raw, IK_QDIM);
        alloc_f(&d_sinks, IK_NQ); alloc_f(&d_attn_out, IK_QDIM);
        alloc_f(&d_o_proj, IK_H); alloc_f(&d_a_out, IK_H);
        alloc_f(&d_residual, IK_H); alloc_f(&d_h_mlp, IK_H);
        alloc_f(&d_moe_gu, IK_TOPK * 2 * IK_MOE_I);
        alloc_f(&d_moe_out, IK_H); alloc_f(&d_m_out, IK_H);
        alloc_f(&d_logits, hdr.vocab_size);
        CUDA_CHECK(cudaMalloc(&d_x_i8, 12 * 32 * sizeof(int2)));
        CUDA_CHECK(cudaMalloc(&d_x_sc, 12 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_moe_i8, IK_TOPK * 9 * 32 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_moe_sc, IK_TOPK * 9 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_topk_ids, IK_TOPK * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_topk_w, IK_TOPK * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_next_tok, sizeof(int)));

        reset_state();
        munmap((void*)mapped, st.st_size);
        close(fd);
    }

    void reset_state() {
        for (int s = 0; s < IK_SLOTS; ++s) {
            CUDA_CHECK(cudaMemset(d_k_conv[s], 0, 3 * IK_KVDIM * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_v_conv[s], 0, 3 * IK_KVDIM * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_a_conv[s], 0, 3 * IK_H * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_m_conv[s], 0, 3 * IK_H * sizeof(float)));
        }
    }

    void run_vq4(const float* x, const QuantMatrix& W, float* out) {
        rht256_f32_i8_kernel<<<W.cols / 256, 32>>>(x, d_signs, d_x_i8, d_x_sc);
        vq4_gemv_dp4a_kernel<<<(W.rows + 15) / 16, 256>>>(
            (const int4*)d_x_i8, d_x_sc, W.s0, (const uint32_t*)W.i0,
            W.s1, (const uint32_t*)W.i1, d_cb4_i8, cb4_scale, W.rows, W.cols, out);
    }

    void run_layer(int li, int slot, int pos, int& n_blocks, bool has_msgs) {
        const LayerWeights& lw = layers[li];
        // Build states = blocks[0..n_blocks-1] + [d_h] in d_local_states
        if (n_blocks > 0)
            CUDA_CHECK(cudaMemcpyAsync(d_local_states, d_blocks, (size_t)n_blocks * IK_H * 4, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpyAsync(d_local_states + (size_t)n_blocks * IK_H, d_h, IK_H * 4, cudaMemcpyDeviceToDevice));
        int S = n_blocks + 1;

        float *q_in = d_qkv_in, *k_in = d_qkv_in, *v_in = d_qkv_in;
        if (lw.is_local) {
            if (lw.attn_in_q == nullptr) {
                rms_norm_f32_kernel<<<1, 256>>>(d_h, lw.in_ln, IK_H, IK_EPS, d_qkv_in);
            } else if (!has_msgs) {
                block_attn_res_kernel<<<1, 256>>>(lw.attn_in_q, d_local_states, S, lw.in_ln, 1, d_qkv_in);
            } else {
                block_attn_res_kernel<<<1, 256>>>(lw.attn_in_q, d_local_states, S, nullptr, 0, d_o_proj);
                k_in = d_qkv_in + IK_H; v_in = d_qkv_in + 2 * IK_H;
                message_gate_kernel<<<1, 256>>>(d_o_proj, d_msgs + 0 * IK_H, lw.ctrl[0].down, lw.ctrl[0].forget, lw.ctrl[0].gain, lw.in_ln, q_in);
                message_gate_kernel<<<1, 256>>>(d_o_proj, d_msgs + 1 * IK_H, lw.ctrl[1].down, lw.ctrl[1].forget, lw.ctrl[1].gain, lw.in_ln, k_in);
                message_gate_kernel<<<1, 256>>>(d_o_proj, d_msgs + 2 * IK_H, lw.ctrl[2].down, lw.ctrl[2].forget, lw.ctrl[2].gain, lw.in_ln, v_in);
            }
        } else {
            k_in = d_qkv_in + IK_H; v_in = d_qkv_in + 2 * IK_H;
            if (!has_msgs) {
                block_attn_res_kernel<<<3, 256>>>(lw.attn_in_q, d_local_states, S, lw.in_ln, 0, d_qkv_in);
            } else {
                block_attn_res_kernel<<<3, 256>>>(lw.attn_in_q, d_local_states, S, nullptr, 0, d_qkv_in);
                // Gate in-place via d_o_proj scratch? Copy q/k/v or use d_a_out, d_m_out, d_o_proj!
                message_gate_kernel<<<1, 256>>>(q_in, d_msgs + 0 * IK_H, lw.ctrl[0].down, lw.ctrl[0].forget, lw.ctrl[0].gain, lw.in_ln + 0 * IK_H, d_o_proj);
                message_gate_kernel<<<1, 256>>>(k_in, d_msgs + 1 * IK_H, lw.ctrl[1].down, lw.ctrl[1].forget, lw.ctrl[1].gain, lw.in_ln + 1 * IK_H, d_a_out);
                message_gate_kernel<<<1, 256>>>(v_in, d_msgs + 2 * IK_H, lw.ctrl[2].down, lw.ctrl[2].forget, lw.ctrl[2].gain, lw.in_ln + 2 * IK_H, d_m_out);
                CUDA_CHECK(cudaMemcpyAsync(q_in, d_o_proj, IK_H * 4, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpyAsync(k_in, d_a_out, IK_H * 4, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpyAsync(v_in, d_m_out, IK_H * 4, cudaMemcpyDeviceToDevice));
            }
        }

        // Q, rel, gate share q_in -> single RHT-256!
        rht256_f32_i8_kernel<<<IK_H / 256, 32>>>(q_in, d_signs, d_x_i8, d_x_sc);
        vq4_gemv_dp4a_kernel<<<(IK_QDIM + 15) / 16, 256>>>((const int4*)d_x_i8, d_x_sc, lw.wq.s0, (const uint32_t*)lw.wq.i0, lw.wq.s1, (const uint32_t*)lw.wq.i1, d_cb4_i8, cb4_scale, IK_QDIM, IK_H, d_q_raw);
        vq4_gemv_dp4a_kernel<<<(IK_RELDIM + 15) / 16, 256>>>((const int4*)d_x_i8, d_x_sc, lw.wr.s0, (const uint32_t*)lw.wr.i0, lw.wr.s1, (const uint32_t*)lw.wr.i1, d_cb4_i8, cb4_scale, IK_RELDIM, IK_H, d_rel_raw);
        vq4_gemv_dp4a_kernel<<<(IK_QDIM + 15) / 16, 256>>>((const int4*)d_x_i8, d_x_sc, lw.gate.s0, (const uint32_t*)lw.gate.i0, lw.gate.s1, (const uint32_t*)lw.gate.i1, d_cb4_i8, cb4_scale, IK_QDIM, IK_H, d_gate_raw);
        if (k_in == q_in) {
            vq4_gemv_dp4a_kernel<<<(IK_KVDIM + 15) / 16, 256>>>((const int4*)d_x_i8, d_x_sc, lw.wk.s0, (const uint32_t*)lw.wk.i0, lw.wk.s1, (const uint32_t*)lw.wk.i1, d_cb4_i8, cb4_scale, IK_KVDIM, IK_H, d_k_raw);
            vq4_gemv_dp4a_kernel<<<(IK_KVDIM + 15) / 16, 256>>>((const int4*)d_x_i8, d_x_sc, lw.wv.s0, (const uint32_t*)lw.wv.i0, lw.wv.s1, (const uint32_t*)lw.wv.i1, d_cb4_i8, cb4_scale, IK_KVDIM, IK_H, d_v_raw);
        } else {
            run_vq4(k_in, lw.wk, d_k_raw);
            run_vq4(v_in, lw.wv, d_v_raw);
        }

        int is_full = lw.is_local ? 0 : 1;
        q_post_kernel<<<IK_NQ, IK_HD>>>(d_q_raw, lw.q_clip, pos, is_full);
        if (lw.is_local) {
            conv4_step_kernel<<<IK_KVDIM / 256, 256>>>(d_k_raw, lw.k_sconv, d_k_conv[slot], IK_KVDIM, d_k_cv);
            conv4_step_kernel<<<IK_KVDIM / 256, 256>>>(d_v_raw, lw.v_sconv, d_v_conv[slot], IK_KVDIM, d_v_cv);
        } else {
            dyn_conv4_step_kernel<<<IK_KVDIM / 256, 256>>>(d_k_raw, k_in, lw.k_static, lw.k_proj, d_k_conv[slot], d_k_cv);
            dyn_conv4_step_kernel<<<IK_KVDIM / 256, 256>>>(d_v_raw, v_in, lw.v_static, lw.v_proj, d_v_conv[slot], d_v_cv);
        }
        int cache_pos = slot_is_ring[slot] ? (pos % slot_kv_cap[slot]) : pos;
        kv_post_write_kernel<<<IK_NKV, IK_HD>>>(d_k_cv, d_v_cv, d_k_cache[slot], d_v_cache[slot], cache_pos, slot_kv_cap[slot]);
        rel_sink_kernel<<<IK_NQ, 256>>>(d_rel_raw, lw.rel_clip, q_in, lw.sink, pos, is_full, d_sinks);
        inkling_attn_decode_kernel<<<IK_NQ, IK_HD>>>(
            d_q_raw, d_k_cache[slot], d_v_cache[slot], d_rel_raw, lw.rel_proj, d_sinks, d_gate_raw,
            pos, lw.is_local ? IK_SWA_WIN : 0, slot_kv_cap[slot], slot_is_ring[slot] ? 1 : 0, d_attn_out);

        run_vq4(d_attn_out, lw.wo, d_o_proj);
        conv4_step_kernel<<<(IK_H + 255) / 256, 256>>>(d_o_proj, lw.attn_sconv, d_a_conv[slot], IK_H, d_a_out);

        // Residual + block boundary update
        int S_mlp = n_blocks + 1;
        if (lw.is_block_boundary) {
            // local_blocks = blocks + [d_h], residual = h_post = d_a_out
            CUDA_CHECK(cudaMemcpyAsync(d_blocks + (size_t)n_blocks * IK_H, d_h, IK_H * 4, cudaMemcpyDeviceToDevice));
            n_blocks++;
            CUDA_CHECK(cudaMemcpyAsync(d_residual, d_a_out, IK_H * 4, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpyAsync(d_local_states, d_blocks, (size_t)n_blocks * IK_H * 4, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpyAsync(d_local_states + (size_t)n_blocks * IK_H, d_a_out, IK_H * 4, cudaMemcpyDeviceToDevice));
            S_mlp = n_blocks + 1;
        } else {
            vec_add_f32_kernel<<<(IK_H + 255) / 256, 256>>>(d_h, d_a_out, IK_H, d_residual);
            if (n_blocks > 0)
                CUDA_CHECK(cudaMemcpyAsync(d_local_states, d_blocks, (size_t)n_blocks * IK_H * 4, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpyAsync(d_local_states + (size_t)n_blocks * IK_H, d_residual, IK_H * 4, cudaMemcpyDeviceToDevice));
            S_mlp = n_blocks + 1;
        }

        if (!has_msgs) {
            block_attn_res_kernel<<<1, 256>>>(lw.mlp_in_q, d_local_states, S_mlp, lw.mlp_ln, 1, d_h_mlp);
        } else {
            block_attn_res_kernel<<<1, 256>>>(lw.mlp_in_q, d_local_states, S_mlp, nullptr, 0, d_o_proj);
            message_gate_kernel<<<1, 256>>>(d_o_proj, d_msgs + 3 * IK_H, lw.ctrl[3].down, lw.ctrl[3].forget, lw.ctrl[3].gain, lw.mlp_ln, d_h_mlp);
        }

        // 128-Expert Top-8 MoE (VQ2 gate_up + Softcapped SwiGLU + RHT-128 + VQ4 down_proj)
        route_top8_kernel<<<1, 256>>>(d_h_mlp, lw.moe_gate, lw.moe_bias, d_topk_ids, d_topk_w);
        rht256_f32_i8_kernel<<<IK_H / 256, 32>>>(d_h_mlp, d_signs, d_x_i8, d_x_sc);
        moe_vq2_gu_dp4a_kernel<<<dim3((2 * IK_MOE_I) / 16, IK_TOPK), 256>>>(
            (const int4*)d_x_i8, d_x_sc, d_topk_ids, lw.moe_gu.s0, (const uint32_t*)lw.moe_gu.i0,
            d_cb4_i8, cb4_scale, d_moe_gu);
        moe_swiglu_rht128_i8_kernel<<<dim3(9, IK_TOPK), 32>>>(d_moe_gu, d_signs, d_moe_i8, d_moe_sc);
        moe_vq4_dn_dp4a_kernel<<<IK_H / 16, 256>>>(
            (const int4*)d_moe_i8, d_moe_sc, d_topk_ids, d_topk_w,
            lw.moe_dn.s0, (const uint32_t*)lw.moe_dn.i0,
            lw.moe_dn.s1, (const uint32_t*)lw.moe_dn.i1,
            d_cb4_i8, cb4_scale, d_moe_out);
        conv4_step_kernel<<<(IK_H + 255) / 256, 256>>>(d_moe_out, lw.mlp_sconv, d_m_conv[slot], IK_H, d_m_out);
        vec_add_f32_kernel<<<(IK_H + 255) / 256, 256>>>(d_residual, d_m_out, IK_H, d_h);
    }

    int forward_token(int token_id, int pos, bool need_logits) {
        embed_vq4_kernel<<<IK_H / 256, 32>>>(token_id, embed.s0, embed.i0, embed.s1, embed.i1, d_cb4_h2, d_signs, d_o_proj);
        rms_norm_f32_kernel<<<1, 256>>>(d_o_proj, d_embed_norm, IK_H, IK_EPS, d_h);

        int n_blocks = 0;
        // Pre-loop layers 0..5
        for (int i = 0; i < IK_LOOP_START; ++i) run_layer(i, i, pos, n_blocks, false);

        // Save pre-loop state
        int n_pre = n_blocks;
        CUDA_CHECK(cudaMemcpyAsync(d_pre_h, d_h, IK_H * 4, cudaMemcpyDeviceToDevice));
        if (n_pre > 0) CUDA_CHECK(cudaMemcpyAsync(d_pre_blocks, d_blocks, (size_t)n_pre * IK_H * 4, cudaMemcpyDeviceToDevice));

        // Loop pass 0: layers 6..17 on slots 6..17
        for (int i = IK_LOOP_START; i < IK_LOOP_END; ++i) run_layer(i, i, pos, n_blocks, false);

        // Loop passes 1..2: restart from pre-loop state + cross-pass messages
        for (int p = 1; p < IK_LOOP_PASSES; ++p) {
            int n_prev_b = n_blocks - (n_pre + 1);
            if (n_prev_b > 0)
                CUDA_CHECK(cudaMemcpyAsync(d_prev_states, d_blocks + (size_t)(n_pre + 1) * IK_H, (size_t)n_prev_b * IK_H * 4, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpyAsync(d_prev_states + (size_t)n_prev_b * IK_H, d_h, IK_H * 4, cudaMemcpyDeviceToDevice));
            int S_prev = n_prev_b + 1;

            // Restore pre-loop h & blocks
            n_blocks = n_pre;
            CUDA_CHECK(cudaMemcpyAsync(d_h, d_pre_h, IK_H * 4, cudaMemcpyDeviceToDevice));
            if (n_pre > 0) CUDA_CHECK(cudaMemcpyAsync(d_blocks, d_pre_blocks, (size_t)n_pre * IK_H * 4, cudaMemcpyDeviceToDevice));

            int slot_base = IK_L + (p - 1) * IK_LOOP_N;
            for (int j = 0; j < IK_LOOP_N; ++j) {
                block_attn_res_kernel<<<4, 256>>>(d_msg_q + (size_t)j * 4 * IK_H, d_prev_states, S_prev, nullptr, 0, d_msgs);
                run_layer(IK_LOOP_START + j, slot_base + j, pos, n_blocks, true);
            }
        }

        // Tail layers 18..23
        for (int i = IK_LOOP_END; i < IK_L; ++i) run_layer(i, i, pos, n_blocks, false);

        if (!need_logits) return 0;
        if (n_blocks > 0)
            CUDA_CHECK(cudaMemcpyAsync(d_local_states, d_blocks, (size_t)n_blocks * IK_H * 4, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpyAsync(d_local_states + (size_t)n_blocks * IK_H, d_h, IK_H * 4, cudaMemcpyDeviceToDevice));
        block_attn_res_kernel<<<1, 256>>>(d_out_q, d_local_states, n_blocks + 1, d_final_norm, 1, d_o_proj);
        run_vq4(d_o_proj, unembed, d_logits);
        softcap_argmax_kernel<<<1, 256>>>(d_logits, 200058, d_next_tok);
        int next_id = 0;
        CUDA_CHECK(cudaMemcpy(&next_id, d_next_tok, sizeof(int), cudaMemcpyDeviceToHost));
        return next_id;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.vxq> [-p prompt] [-n max_tokens] [-c max_ctx] [--effort 0.2]\n", argv[0]);
        return 1;
    }
    std::string model_path = argv[1];
    std::string prompt = "What is 17 times 23? Show the steps.";
    std::string effort = "0.2";
    int max_tokens = 256, max_ctx = 16384;
    bool batch_stdin = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-p" && i + 1 < argc) prompt = argv[++i];
        else if (a == "-n" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "-c" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--effort" && i + 1 < argc) effort = argv[++i];
        else if (a == "--batch") batch_stdin = true;
    }

    auto t0 = std::chrono::steady_clock::now();
    InklingEngine eng;
    eng.load(model_path, max_ctx);
    CUDA_CHECK(cudaDeviceSynchronize());
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t free_b = 0, tot_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
    fprintf(stderr, "[VortexQ Inkling-2-Mini] Loaded in %.2fs | VRAM: %.2f / %.2f GiB | ctx=%d\n",
            load_s, (tot_b - free_b) / 1073741824.0, tot_b / 1073741824.0, max_ctx);

    auto run_one = [&](const std::string& p_text, bool stream_out) {
        eng.reset_state();
        std::string full_prompt =
            "<|message_system|><|content_text|>Thinking effort level: " + effort +
            "<|end_message|><|message_user|><|content_text|>" + p_text +
            "<|end_message|><|message_model|>";
        auto ids = eng.tok.encode_text(full_prompt);
        auto tp0 = std::chrono::steady_clock::now();
        int next_tok = 0;
        for (size_t i = 0; i < ids.size(); ++i)
            next_tok = eng.forward_token(ids[i], (int)i, i + 1 == ids.size());
        CUDA_CHECK(cudaDeviceSynchronize());
        double pref_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

        auto td0 = std::chrono::steady_clock::now();
        int pos = (int)ids.size(), gen = 0;
        std::string out_text;
        for (int step = 0; step < max_tokens; ++step) {
            if (next_tok == 200006 || next_tok == 199999) break;
            std::string piece = eng.tok.decode_token(next_tok);
            if (stream_out) { fwrite(piece.data(), 1, piece.size(), stdout); fflush(stdout); }
            else out_text.append(piece);
            gen++;
            if (pos >= max_ctx - 1) break;
            next_tok = eng.forward_token(next_tok, pos++, true);
        }
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        if (stream_out) {
            printf("\n");
            fprintf(stderr, "[Stats] Prefill: %.1f tok/s (%zu tok, %.2fs) | Decode: %.2f tok/s (%d tok, %.2fs)\n",
                    ids.size() / std::max(pref_s, 1e-6), ids.size(), pref_s,
                    gen / std::max(dec_s, 1e-6), gen, dec_s);
        } else {
            // Emit single-line JSON-escaped output
            printf("{\"tok\":%d,\"s\":%.3f,\"tps\":%.2f,\"text\":\"", gen, pref_s + dec_s, gen / std::max(dec_s, 1e-6));
            for (unsigned char c : out_text) {
                if (c == '"') printf("\\\"");
                else if (c == '\\') printf("\\\\");
                else if (c == '\n') printf("\\n");
                else if (c == '\r') printf("\\r");
                else if (c == '\t') printf("\\t");
                else if (c < 0x20) printf("\\u%04x", c);
                else putchar(c);
            }
            printf("\"}\n");
            fflush(stdout);
        }
    };

    if (batch_stdin) {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            run_one(line, false);
        }
    } else {
        run_one(prompt, true);
    }
    return 0;
}
