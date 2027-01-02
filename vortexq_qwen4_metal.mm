// VortexQ v2 Turbo — Standalone macOS Apple Silicon Metal Engine for Qwen4-35B-A3B
// Zero external dependencies (Apple Metal + Foundation + bundled stb_image.h).
// Supports zero-copy Unified Memory mmap, Vision Encoder (.vxv), and 2x64K INT4 KV cache!
//
// Build on macOS:
//   clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     vortexq_qwen4_metal.mm -o vortexq_qwen4_metal

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <fcntl.h>
#include <mach-o/dyld.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include "vortexq_progressive.cuh"

static constexpr uint32_t TYPE_FP32 = 0;
static constexpr uint32_t TYPE_FP16 = 1;
static constexpr uint32_t TYPE_VQ2 = 2;
static constexpr uint32_t TYPE_VQ4 = 4;
static constexpr uint32_t TYPE_VQ6 = 6;
static constexpr uint32_t TYPE_Q8 = 7;
static constexpr uint32_t TYPE_BF16 = 8;
static constexpr uint32_t TYPE_VQ15 = 15;
static constexpr uint32_t TYPE_MOE_MIXED = 20;
static constexpr uint32_t TYPE_PROG_Q3 = 21;
static constexpr uint32_t TYPE_PROG_Q4 = 22;
static constexpr uint32_t TYPE_PROG_Q6 = 23;
static constexpr uint32_t TYPE_PROG_Q8 = 24;
static constexpr uint32_t TYPE_MOE_PROG = 25;
static constexpr uint32_t TYPE_U8_BIT = 64;
static constexpr uint32_t TYPE_PROG_SYMM_BIT = 128;

static constexpr int Q4_H = 2048;
static constexpr int Q4_HC = 4;
static constexpr int Q4_HCH = 8192;
static constexpr int Q4_HC_LR = 256;
static constexpr int Q4_LA_QKV = 8192;
static constexpr int Q4_LA_V = 4096;
static constexpr int Q4_LA_VH = 32;
static constexpr int Q4_SA_NH = 16;
static constexpr int Q4_SA_NKV = 2;
static constexpr int Q4_SA_D = 256;
static constexpr int Q4_E = 256;
static constexpr int Q4_TOPK = 8;
static constexpr int Q4_MOE_I = 512;
static constexpr int Q4_PF_MAX_B = 32;
static constexpr int Q4_FLASH_SPLITS = 8;
static constexpr int Q4_ARGMAX_TGS = 64;
static constexpr int Q4_LM_TGS = 512;

// ============================================================================
// Portable FP16 <-> FP32 helpers (host side)
// ============================================================================
static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t f32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

// ============================================================================
// Binary Format Headers (.vxq v2 & .vxv v1)
// ============================================================================
#pragma pack(push, 1)
struct VXQHeader {
    char magic[4];
    uint32_t version;
    uint32_t vocab_size, hidden_size, intermediate_size, num_layers;
    uint32_t num_q_heads, num_kv_heads, head_dim, max_position_embeddings;
    uint32_t bos_token_id, eos_token_id;
    float rms_norm_eps, rope_theta;
    uint32_t has_qkv_bias, tie_word_embeddings, num_tensors;
    uint64_t codebook_offset, tokenizer_offset, dir_offset;
};

struct VxvHeader {
    char magic[4];
    uint32_t version, depth, hidden, inter, num_heads, patch_size, merge_size;
    uint32_t num_pos, out_hidden;
    float rope_theta;
    uint32_t num_tensors;
    uint64_t dir_offset, dir_bytes;
};
#pragma pack(pop)

struct TensorMeta {
    std::string name;
    uint32_t qtype, rows, cols;
    uint64_t offset, nbytes;
};

static std::vector<TensorMeta> parse_tensor_dir(const char* p, size_t len) {
    std::vector<TensorMeta> out;
    const char* end = p + len;
    while (p < end) {
        uint16_t nlen; memcpy(&nlen, p, 2); p += 2;
        TensorMeta m;
        m.name.assign(p, nlen); p += nlen;
        memcpy(&m.qtype, p, 4); p += 4;
        memcpy(&m.rows, p, 4); p += 4;
        memcpy(&m.cols, p, 4); p += 4;
        memcpy(&m.offset, p, 8); p += 8;
        memcpy(&m.nbytes, p, 8); p += 8;
        out.push_back(std::move(m));
    }
    return out;
}

static std::vector<TensorMeta> parse_tensor_dir_json(const char* data, size_t len) {
    std::string s(data, len);
    std::vector<TensorMeta> out;
    size_t i = 0;
    auto skip_ws = [&]() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t' || s[i] == ',')) i++;
    };
    auto parse_str = [&]() -> std::string {
        skip_ws();
        if (i >= s.size() || s[i] != '"') return "";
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
                else if (k == "qtype") m.qtype = (uint32_t)parse_u64();
                else if (k == "rows") m.rows = (uint32_t)parse_u64();
                else if (k == "cols") m.cols = (uint32_t)parse_u64();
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
// Minimal Byte-Level BPE Tokenizer (embedded in .vxq)
// ============================================================================
struct BPETokenizer {
    std::vector<std::string> id_to_tok;
    std::unordered_map<std::string, int> tok_to_id;
    std::vector<std::pair<std::string, int>> special_tokens;
    std::unordered_map<uint64_t, std::pair<int, int>> merge_rank;
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) s.push_back((char)cp);
        else if (cp < 0x800) { s.push_back((char)(0xC0 | (cp >> 6))); s.push_back((char)(0x80 | (cp & 0x3F))); }
        else { s.push_back((char)(0xE0 | (cp >> 12))); s.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); s.push_back((char)(0x80 | (cp & 0x3F))); }
        return s;
    }

    void init_byte_tables() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(256 + extra++);
            std::string u = cp_to_utf8(cp);
            byte_to_utf8[b] = u;
            utf8_to_byte[u] = (uint8_t)b;
        }
    }

    void load(const uint8_t* ptr) {
        init_byte_tables();
        uint32_t vsz = 0, nmerges = 0;
        memcpy(&vsz, ptr, 4); ptr += 4;
        memcpy(&nmerges, ptr, 4); ptr += 4;
        id_to_tok.resize(vsz);
        for (uint32_t i = 0; i < vsz; ++i) {
            uint16_t slen = 0; memcpy(&slen, ptr, 2); ptr += 2;
            id_to_tok[i].assign((const char*)ptr, slen); ptr += slen;
            tok_to_id[id_to_tok[i]] = (int)i;
        }
        for (uint32_t r = 0; r < nmerges; ++r) {
            uint32_t a, b, ab;
            memcpy(&a, ptr, 4); memcpy(&b, ptr + 4, 4); memcpy(&ab, ptr + 8, 4);
            ptr += 12;
            uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
            merge_rank[key] = {(int)r, (int)ab};
        }
        static const char* kSpecials[] = {
            "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
            "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<tool_response>", "</tool_response>"
        };
        special_tokens.clear();
        for (const char* s : kSpecials) {
            auto it = tok_to_id.find(s);
            if (it != tok_to_id.end()) special_tokens.emplace_back(s, it->second);
        }
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }

    int special_id(const std::string& s) const {
        auto it = tok_to_id.find(s);
        return (it == tok_to_id.end()) ? -1 : it->second;
    }

    std::vector<int> encode_piece(const std::string& piece) const {
        std::vector<int> ids;
        ids.reserve(piece.size());
        for (unsigned char b : piece) {
            auto it = tok_to_id.find(byte_to_utf8[b]);
            if (it != tok_to_id.end()) ids.push_back(it->second);
        }
        while (ids.size() >= 2) {
            int best_rank = 0x7fffffff, best_pos = -1, best_ab = -1;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                uint64_t key = ((uint64_t)(uint32_t)ids[i] << 32) | (uint64_t)(uint32_t)ids[i + 1];
                auto it = merge_rank.find(key);
                if (it != merge_rank.end() && it->second.first < best_rank) {
                    best_rank = it->second.first;
                    best_pos = (int)i;
                    best_ab = it->second.second;
                }
            }
            if (best_pos < 0) break;
            ids[best_pos] = best_ab;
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
                        auto sub = encode_piece(text.substr(i, j - i));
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
            auto sub = encode_piece(text.substr(i, j - i));
            out.insert(out.end(), sub.begin(), sub.end());
            i = j;
        }
        return out;
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= (int)id_to_tok.size()) return "";
        const std::string& s = id_to_tok[id];
        if (s.size() >= 4 && s[0] == '<' && s[1] == '|') return s;
        std::string out;
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = (unsigned char)s[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > s.size()) break;
            std::string ch = s.substr(i, len);
            auto it = utf8_to_byte.find(ch);
            if (it != utf8_to_byte.end()) out.push_back((char)it->second);
            else out += ch;
            i += len;
        }
        return out;
    }
};

// ============================================================================
// Metal Buffer Slice (Zero-Copy offset into 1+ mmap'd MTLBuffer shards!)
// Supports files > dev.maxBufferLength (e.g. 14.85 GiB v6 on 13.32 GiB M4 Pro)
// ============================================================================
struct VxqRef {
    id<MTLBuffer> buf = nil;
    uint64_t off = 0;
};

struct VxqShards {
    struct Shard { id<MTLBuffer> buf = nil; uint64_t start = 0, end = 0; };
    std::vector<Shard> shards;

    void init(id<MTLDevice> dev, const uint8_t* mapped, size_t file_size,
              uint64_t cb_off, const std::vector<TensorMeta>& metas) {
        size_t ps = (size_t)getpagesize();
        size_t aligned = (file_size + ps - 1) & ~(ps - 1);
        size_t max_buf = (size_t)dev.maxBufferLength & ~(ps - 1);
        shards.clear();
        if (aligned <= max_buf) {
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void*)mapped length:aligned
                                                    options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) {
                fprintf(stderr, "Warning: zero-copy buffer failed, falling back to copy\n");
                b = [dev newBufferWithBytes:mapped length:file_size options:MTLResourceStorageModeShared];
            }
            shards.push_back({b, 0, aligned});
            return;
        }
        // Multi-shard zero-copy mmap: pack consecutive tensors into page-aligned <= 8 GiB shards
        // so NO tensor crosses a shard boundary and overlap is at most 1 page (16 KB)!
        size_t max_shard = std::min(max_buf, (size_t)8ULL << 30);
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        ranges.reserve(metas.size() + 1);
        ranges.push_back({cb_off, cb_off + 16384});
        for (const auto& m : metas) ranges.push_back({m.offset, m.offset + m.nbytes});
        std::sort(ranges.begin(), ranges.end());

        uint64_t cur_start = 0, cur_end = 0;
        auto flush = [&]() {
            if (cur_end <= cur_start) return;
            uint64_t s0 = cur_start & ~((uint64_t)ps - 1);
            uint64_t s1 = std::min((uint64_t)aligned, (cur_end + ps - 1) & ~((uint64_t)ps - 1));
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void*)(mapped + s0) length:(size_t)(s1 - s0)
                                                    options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) {
                fprintf(stderr, "Fatal: failed to map Metal shard [%.2f..%.2f GiB]\n",
                        (double)s0 / (1024.0*1024.0*1024.0), (double)s1 / (1024.0*1024.0*1024.0));
                exit(1);
            }
            shards.push_back({b, s0, s1});
        };
        for (const auto& r : ranges) {
            uint64_t s0 = cur_start & ~((uint64_t)ps - 1);
            uint64_t cand_end = (std::max(cur_end, r.second) + ps - 1) & ~((uint64_t)ps - 1);
            if (cur_end > cur_start && cand_end - s0 > max_shard) {
                flush();
                cur_start = r.first;
                cur_end = r.second;
            } else {
                if (cur_end == cur_start) cur_start = r.first;
                cur_end = std::max(cur_end, r.second);
            }
        }
        flush();
    }

    VxqRef ref(uint64_t off, uint64_t nbytes = 1) const {
        for (const auto& s : shards) {
            if (off >= s.start && off + nbytes <= s.end) {
                return {s.buf, off - s.start};
            }
        }
        fprintf(stderr, "Fatal: tensor range [%llu..%llu] outside all Metal shards\n",
                (unsigned long long)off, (unsigned long long)(off + nbytes));
        exit(1);
    }

    VxqRef ref(const TensorMeta& m) const { return ref(m.offset, m.nbytes); }
};

struct QMatSlice {
    id<MTLBuffer> buf = nil;
    uint32_t qtype = 0;
    int rows = 0, cols = 0;
    uint64_t s0_off = 0, s1_off = 0, s2_off = 0;
    uint64_t s0_u8_off = 0, s1_u8_off = 0, s2_u8_off = 0;
    uint64_t i0_off = 0, i1_off = 0, i2_off = 0;
};

static QMatSlice make_qmat_slice_ref(const TensorMeta& m, VxqRef r) {
    QMatSlice q;
    q.buf = r.buf;
    q.qtype = m.qtype;
    q.rows = (int)m.rows;
    q.cols = (int)m.cols;
    bool is_u8 = (m.qtype & TYPE_U8_BIT) != 0;
    uint32_t base_qt = m.qtype & ~TYPE_U8_BIT;
    size_t n_groups = (size_t)q.cols / 128;
    size_t s_bytes = (size_t)q.rows * n_groups * 2;
    size_t bmax_bytes = ((size_t)q.rows / 16) * 2;
    size_t su8_bytes = (size_t)q.rows * n_groups;
    if (base_qt == TYPE_VQ2) {
        if (is_u8) {
            q.s0_off = r.off;
            q.s0_u8_off = q.s0_off + bmax_bytes;
            q.i0_off = q.s0_u8_off + su8_bytes;
        } else {
            q.s0_off = r.off;
            q.i0_off = r.off + s_bytes;
        }
    } else if (base_qt == TYPE_VQ4) {
        size_t i_bytes = (size_t)q.rows * (q.cols / 4);
        if (is_u8) {
            q.s0_off = r.off;
            q.s0_u8_off = q.s0_off + bmax_bytes;
            q.s1_off = q.s0_u8_off + su8_bytes;
            q.s1_u8_off = q.s1_off + bmax_bytes;
            q.i0_off = q.s1_u8_off + su8_bytes;
            q.i1_off = q.i0_off + i_bytes;
        } else {
            q.s0_off = r.off;
            q.s1_off = q.s0_off + s_bytes;
            q.i0_off = q.s1_off + s_bytes;
            q.i1_off = q.i0_off + i_bytes;
        }
    } else if (base_qt == TYPE_VQ6) {
        size_t i_bytes = (size_t)q.rows * (q.cols / 4);
        if (is_u8) {
            q.s0_off = r.off;
            q.s0_u8_off = q.s0_off + bmax_bytes;
            q.s1_off = q.s0_u8_off + su8_bytes;
            q.s1_u8_off = q.s1_off + bmax_bytes;
            q.s2_off = q.s1_u8_off + su8_bytes;
            q.s2_u8_off = q.s2_off + bmax_bytes;
            q.i0_off = q.s2_u8_off + su8_bytes;
            q.i1_off = q.i0_off + i_bytes;
            q.i2_off = q.i1_off + i_bytes;
        } else {
            q.s0_off = r.off;
            q.s1_off = q.s0_off + s_bytes;
            q.s2_off = q.s1_off + s_bytes;
            q.i0_off = q.s2_off + s_bytes;
            q.i1_off = q.i0_off + i_bytes;
            q.i2_off = q.i1_off + i_bytes;
        }
    } else if (base_qt == TYPE_Q8) {
        q.s0_off = r.off;
        q.i0_off = r.off + s_bytes;
    } else if (base_qt == TYPE_BF16) {
        q.s0_off = r.off;
    } else if (base_qt == TYPE_MOE_MIXED) {
        q.s0_off = r.off;
    } else if (base_qt == TYPE_PROG_Q3) {
        q.s0_off = r.off;
        q.i0_off = r.off + s_bytes;
    } else if (base_qt == TYPE_PROG_Q4) {
        q.s0_off = r.off;
        q.i0_off = r.off + s_bytes;
    } else if (base_qt == TYPE_PROG_Q6) {
        q.s0_off = r.off;
        q.i0_off = r.off + s_bytes;
        q.i1_off = q.i0_off + (size_t)q.rows * (q.cols / 2);
    } else if (base_qt == TYPE_PROG_Q8) {
        q.s0_off = r.off;
        q.i0_off = r.off + s_bytes;
    } else if (base_qt == TYPE_VQ15) {
        size_t b_bytes = (size_t)q.rows * (q.cols / 8);
        if (is_u8) {
            q.s0_off = r.off;
            q.s0_u8_off = q.s0_off + bmax_bytes;
            q.i0_off = q.s0_u8_off + su8_bytes;
            q.i1_off = q.i0_off + b_bytes;
        } else {
            q.s0_off = r.off;
            q.i0_off = r.off + s_bytes;
            q.i1_off = q.i0_off + b_bytes;
        }
    }
    return q;
}

static QMatSlice make_qmat_slice(const TensorMeta& m, const VxqShards& shards) {
    return make_qmat_slice_ref(m, shards.ref(m));
}

// ============================================================================
// Hard-Capped Metal SSD Streaming (NVMe pread(F_NOCACHE) + Per-Layer LRU Cache)
// Keeps total wired Metal GPU memory strictly <= ram_cap_gb so 24 GB Macs can
// run full 33.6 GiB 100% Q8 models with ZERO memory pressure / ZERO crash!
// ============================================================================
static void ssd_pread_exact(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            perror("ssd_pread_exact");
            exit(1);
        }
        if (r == 0) {
            fprintf(stderr, "Fatal: unexpected EOF in pread at offset %llu (needed %zu, got %zu)\n",
                    (unsigned long long)off, n, done);
            exit(1);
        }
        done += (size_t)r;
    }
}

struct HostExpMeta {
    uint64_t byte_off;
    uint32_t qtype;
    uint32_t pad;
};
static_assert(sizeof(HostExpMeta) == 16, "HostExpMeta must match Metal ExpMeta (16 bytes)");

struct FixedMetalArenas {
    std::vector<id<MTLBuffer>> arenas;
    std::unordered_map<std::string, VxqRef> refs;
    VxqRef cb_ref;
    size_t total_bytes = 0;

    static size_t align64(size_t x) { return (x + 63ULL) & ~63ULL; }

    void load(id<MTLDevice> dev, int fd, uint64_t cb_off,
              const std::vector<TensorMeta>& metas, bool stream_embed) {
        struct Item { std::string key; uint64_t file_off; size_t nbytes; };
        std::vector<Item> items;
        items.reserve(metas.size() + 1);
        items.push_back({"__codebooks__", cb_off, 16384});
        for (const auto& m : metas) {
            if (m.name == "ple.multipliers" || m.name == "ple.vocab_sizes" || m.name == "ple.vocab_offsets") continue;
            if (stream_embed && m.name == "embed_tokens") continue;
            // Skip TYPE_MOE_MIXED MoE expert tables (served by MetalMoeSsdCache)
            if ((m.qtype & ~TYPE_U8_BIT) == TYPE_MOE_MIXED &&
                (m.name.size() >= 7 && (m.name.compare(m.name.size() - 7, 7, ".moe.gu") == 0 ||
                                        m.name.compare(m.name.size() - 7, 7, ".moe.dn") == 0))) {
                continue;
            }
            items.push_back({m.name, m.offset, (size_t)m.nbytes});
        }
        // Pack into <= 512 MiB MTLResourceStorageModeShared arenas
        constexpr size_t kMaxArena = 512ULL << 20;
        size_t i = 0;
        while (i < items.size()) {
            size_t j = i;
            size_t cur = 0;
            while (j < items.size()) {
                size_t sz = align64(items[j].nbytes);
                if (j > i && cur + sz > kMaxArena) break;
                cur += sz;
                j++;
            }
            id<MTLBuffer> buf = [dev newBufferWithLength:cur options:MTLResourceStorageModeShared];
            if (!buf) {
                fprintf(stderr, "Fatal: failed to allocate %.1f MiB fixed Metal arena\n", (double)cur / (1024.0 * 1024.0));
                exit(1);
            }
            uint8_t* base = (uint8_t*)[buf contents];
            size_t off = 0;
            for (size_t k = i; k < j; ++k) {
                ssd_pread_exact(fd, base + off, items[k].nbytes, items[k].file_off);
                VxqRef r{buf, (uint64_t)off};
                if (items[k].key == "__codebooks__") cb_ref = r;
                else refs[items[k].key] = r;
                off += align64(items[k].nbytes);
            }
            arenas.push_back(buf);
            total_bytes += cur;
            i = j;
        }
    }

    VxqRef ref(const std::string& name) const {
        auto it = refs.find(name);
        if (it == refs.end()) {
            fprintf(stderr, "Fatal: missing fixed tensor '%s' in FixedMetalArenas\n", name.c_str());
            exit(1);
        }
        return it->second;
    }
};

struct MetalEmbedStreamer {
    bool enabled = false;
    int fd = -1;
    uint32_t base_qtype = 0;
    uint64_t file_off = 0;
    int vocab_size = 0;
    id<MTLBuffer> buf = nil;
    id<MTLBuffer> tok_zero = nil;
    id<MTLBuffer> tok_seq = nil;
    QMatSlice slice;

    void init(id<MTLDevice> dev, int vxq_fd, const TensorMeta& m) {
        enabled = true;
        fd = vxq_fd;
        base_qtype = m.qtype & ~TYPE_U8_BIT;
        file_off = m.offset;
        vocab_size = (int)m.rows;
        size_t s_row_bytes = (size_t)(Q4_H / 128) * 2; // 32 bytes
        size_t i0_off = (base_qtype == TYPE_Q8) ? ((size_t)Q4_PF_MAX_B * s_row_bytes + 63ULL) & ~63ULL : 0;
        size_t tot = (base_qtype == TYPE_BF16)
            ? (size_t)Q4_PF_MAX_B * Q4_H * 2
            : i0_off + (size_t)Q4_PF_MAX_B * Q4_H;
        buf = [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
        tok_zero = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        *(int*)tok_zero.contents = 0;
        tok_seq = [dev newBufferWithLength:(size_t)Q4_PF_MAX_B * 4 options:MTLResourceStorageModeShared];
        int* sp = (int*)tok_seq.contents;
        for (int b = 0; b < Q4_PF_MAX_B; ++b) sp[b] = b;

        slice.buf = buf;
        slice.qtype = m.qtype;
        slice.rows = (int)m.rows;
        slice.cols = (int)m.cols;
        slice.s0_off = 0;
        slice.i0_off = i0_off;
    }

    void fetch_row(int slot_idx, int tid) const {
        if (!enabled || tid < 0 || tid >= vocab_size) return;
        uint8_t* base = (uint8_t*)buf.contents;
        if (base_qtype == TYPE_BF16) {
            size_t row_bytes = (size_t)Q4_H * 2;
            ssd_pread_exact(fd, base + (size_t)slot_idx * row_bytes, row_bytes,
                            file_off + (uint64_t)tid * row_bytes);
        } else if (base_qtype == TYPE_Q8) {
            size_t s_row = (size_t)(Q4_H / 128) * 2;
            uint64_t q_base = file_off + (uint64_t)vocab_size * s_row;
            ssd_pread_exact(fd, base + (size_t)slot_idx * s_row, s_row,
                            file_off + (uint64_t)tid * s_row);
            ssd_pread_exact(fd, base + slice.i0_off + (size_t)slot_idx * Q4_H, Q4_H,
                            q_base + (uint64_t)tid * Q4_H);
        }
    }

    void fetch_batch(const int* tids, const int* vmap, int B) const {
        if (!enabled) return;
        dispatch_apply((size_t)B, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            if (vmap && vmap[b] >= 0) return;
            fetch_row((int)b, tids[b]);
        });
    }
};

struct MetalMoeSsdCache {
    struct ExpLoc {
        uint64_t file_off = 0;
        size_t nbytes = 0;
        uint32_t qtype = 0;
    };
    struct LayerCache {
        ExpLoc gu[Q4_E], dn[Q4_E];
        size_t gu_stride = 0, dn_stride = 0;
        id<MTLBuffer> gu_buf = nil, dn_buf = nil;
        int slot_of[Q4_E];
        std::vector<int> exp_in_slot;
        std::vector<uint64_t> last_used;
        uint64_t tick = 0;
    };

    bool enabled = false;
    int fd = -1;
    int slots = 0;
    size_t total_metal_bytes = 0;
    std::vector<LayerCache> layers;

    // Runtime stats
    uint64_t stat_lookups = 0, stat_hits = 0, stat_misses = 0, stat_bytes_read = 0;
    double stat_io_s = 0.0;

    static size_t align64(size_t x) { return (x + 63ULL) & ~63ULL; }

    static void parse_mixed_table(int vxq_fd, const TensorMeta& tm, ExpLoc out[Q4_E], size_t* out_max_bytes) {
        HostExpMeta hm[Q4_E];
        ssd_pread_exact(vxq_fd, hm, sizeof(hm), tm.offset);
        std::vector<uint64_t> offs;
        offs.reserve(Q4_E + 1);
        for (int e = 0; e < Q4_E; ++e) offs.push_back(hm[e].byte_off);
        offs.push_back(tm.nbytes);
        std::sort(offs.begin(), offs.end());
        offs.erase(std::unique(offs.begin(), offs.end()), offs.end());
        size_t max_b = 0;
        for (int e = 0; e < Q4_E; ++e) {
            auto it = std::upper_bound(offs.begin(), offs.end(), hm[e].byte_off);
            uint64_t next_off = (it != offs.end()) ? *it : tm.nbytes;
            size_t nb = (next_off > hm[e].byte_off) ? (size_t)(next_off - hm[e].byte_off) : 0;
            out[e].file_off = tm.offset + hm[e].byte_off;
            out[e].nbytes = nb;
            out[e].qtype = hm[e].qtype;
            if (nb > max_b) max_b = nb;
        }
        *out_max_bytes = align64(max_b);
    }

    void init(id<MTLDevice> dev, int vxq_fd, uint32_t num_layers,
              const std::unordered_map<std::string, TensorMeta>& tmap,
              size_t cache_budget_bytes,
              std::vector<Qwen4LayerSlices>& layer_slices) {
        enabled = true;
        fd = vxq_fd;
        layers.resize(num_layers);
        size_t per_slot_all_layers = 0;
        for (uint32_t l = 0; l < num_layers; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            parse_mixed_table(fd, tmap.at(p + "moe.gu"), layers[l].gu, &layers[l].gu_stride);
            parse_mixed_table(fd, tmap.at(p + "moe.dn"), layers[l].dn, &layers[l].dn_stride);
            per_slot_all_layers += layers[l].gu_stride + layers[l].dn_stride;
        }
        size_t meta_overhead = (size_t)num_layers * 2 * 4096;
        size_t avail = (cache_budget_bytes > meta_overhead) ? (cache_budget_bytes - meta_overhead) : 0;
        int calc_slots = (per_slot_all_layers > 0) ? (int)(avail / per_slot_all_layers) : Q4_TOPK;
        slots = std::max(Q4_TOPK, std::min(Q4_E, calc_slots));
        total_metal_bytes = 0;

        for (uint32_t l = 0; l < num_layers; ++l) {
            auto& lc = layers[l];
            std::fill_n(lc.slot_of, Q4_E, -1);
            lc.exp_in_slot.assign(slots, -1);
            lc.last_used.assign(slots, 0);
            lc.tick = 0;

            size_t gu_sz = 4096 + (size_t)slots * lc.gu_stride;
            size_t dn_sz = 4096 + (size_t)slots * lc.dn_stride;
            lc.gu_buf = [dev newBufferWithLength:gu_sz options:MTLResourceStorageModeShared];
            lc.dn_buf = [dev newBufferWithLength:dn_sz options:MTLResourceStorageModeShared];
            if (!lc.gu_buf || !lc.dn_buf) {
                fprintf(stderr, "Fatal: failed to allocate Metal MoE LRU cache for layer %u\n", l);
                exit(1);
            }
            memset(lc.gu_buf.contents, 0, 4096);
            memset(lc.dn_buf.contents, 0, 4096);
            total_metal_bytes += gu_sz + dn_sz;

            std::string p = "L" + std::to_string(l) + ".";
            const auto& tm_gu = tmap.at(p + "moe.gu");
            const auto& tm_dn = tmap.at(p + "moe.dn");
            layer_slices[l].moe_gu = make_qmat_slice_ref(tm_gu, VxqRef{lc.gu_buf, 0});
            layer_slices[l].moe_dn = make_qmat_slice_ref(tm_dn, VxqRef{lc.dn_buf, 0});
        }
    }

    void ensure_experts(int l, const int* exp_ids, int n) {
        if (!enabled || n <= 0) return;
        auto& lc = layers[l];
        uint64_t now = ++lc.tick;

        // Deduplicate requested experts and pin any hits
        int uniq[Q4_E];
        int n_uniq = 0;
        bool seen[Q4_E] = {};
        int misses[Q4_E];
        int n_miss = 0;
        for (int i = 0; i < n; ++i) {
            int e = exp_ids[i];
            if (e < 0 || e >= Q4_E || seen[e]) continue;
            seen[e] = true;
            uniq[n_uniq++] = e;
            int s = lc.slot_of[e];
            if (s >= 0) {
                lc.last_used[s] = now;
                stat_hits++;
            } else {
                misses[n_miss++] = e;
                stat_misses++;
            }
        }
        stat_lookups += (uint64_t)n_uniq;
        if (n_miss == 0) return;
        if (n_uniq > slots) {
            fprintf(stderr, "Fatal: layer %d requested %d unique experts > cache slots %d\n", l, n_uniq, slots);
            exit(1);
        }

        // Assign LRU slots (guaranteed not to evict any expert touched at `now`)
        struct Job { int exp; int slot; };
        Job jobs[Q4_E];
        HostExpMeta* gu_meta = (HostExpMeta*)lc.gu_buf.contents;
        HostExpMeta* dn_meta = (HostExpMeta*)lc.dn_buf.contents;
        uint64_t bytes_this_call = 0;
        for (int m = 0; m < n_miss; ++m) {
            int e = misses[m];
            int best_s = -1;
            uint64_t best_lu = UINT64_MAX;
            for (int s = 0; s < slots; ++s) {
                if (lc.exp_in_slot[s] < 0) { best_s = s; break; }
                if (lc.last_used[s] < best_lu) {
                    best_lu = lc.last_used[s];
                    best_s = s;
                }
            }
            assert(best_s >= 0 && lc.last_used[best_s] < now);
            int old_e = lc.exp_in_slot[best_s];
            if (old_e >= 0) lc.slot_of[old_e] = -1;
            lc.exp_in_slot[best_s] = e;
            lc.slot_of[e] = best_s;
            lc.last_used[best_s] = now;

            gu_meta[e].byte_off = 4096ULL + (uint64_t)best_s * lc.gu_stride;
            gu_meta[e].qtype = lc.gu[e].qtype;
            gu_meta[e].pad = 0;
            dn_meta[e].byte_off = 4096ULL + (uint64_t)best_s * lc.dn_stride;
            dn_meta[e].qtype = lc.dn[e].qtype;
            dn_meta[e].pad = 0;

            jobs[m] = {e, best_s};
            bytes_this_call += lc.gu[e].nbytes + lc.dn[e].nbytes;
        }

        // Parallel NVMe pread() across GCD threads to saturate Apple SSD queue depth!
        auto t0 = std::chrono::steady_clock::now();
        uint8_t* gu_base = (uint8_t*)lc.gu_buf.contents;
        uint8_t* dn_base = (uint8_t*)lc.dn_buf.contents;
        int local_fd = fd;
        const Job* jobs_ptr = jobs;
        const LayerCache* lc_ptr = &lc;
        dispatch_apply((size_t)(n_miss * 2), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
            int m = (int)(idx >> 1);
            int e = jobs_ptr[m].exp;
            int s = jobs_ptr[m].slot;
            if ((idx & 1u) == 0) {
                const auto& loc = lc_ptr->gu[e];
                ssd_pread_exact(local_fd, gu_base + 4096ULL + (size_t)s * lc_ptr->gu_stride, loc.nbytes, loc.file_off);
            } else {
                const auto& loc = lc_ptr->dn[e];
                ssd_pread_exact(local_fd, dn_base + 4096ULL + (size_t)s * lc_ptr->dn_stride, loc.nbytes, loc.file_off);
            }
        });
        stat_io_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        stat_bytes_read += bytes_this_call;
    }

    void print_stats() const {
        if (!enabled || stat_lookups == 0) return;
        double hit_pct = 100.0 * (double)stat_hits / (double)stat_lookups;
        double gib = (double)stat_bytes_read / (1024.0 * 1024.0 * 1024.0);
        double gbps = (stat_io_s > 1e-6) ? ((double)stat_bytes_read / (1e9 * stat_io_s)) : 0.0;
        fprintf(stderr,
                "[VortexQ Metal SSD-Cache] slots=%d/256 | lookups=%llu | hits=%llu (%.1f%%) | misses=%llu | NVMe=%.2f GiB in %.2fs (%.2f GB/s)\n",
                slots, (unsigned long long)stat_lookups, (unsigned long long)stat_hits, hit_pct,
                (unsigned long long)stat_misses, gib, stat_io_s, gbps);
    }
};

enum MetalLayerPhase {
    PHASE_FULL = 0,
    PHASE_PRE_MOE = 1,
    PHASE_POST_MOE = 2
};

static QMatSlice assemble_prog_qmat_metal(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib,
    const TensorMeta& m, const VxqShards& shards,
    const vxq_prog::ProgressivePlaneSet& pset, int target_bits) {
    VxqRef r = shards.ref(m);
    bool symm = vxq_prog::is_prog_symm((int)m.qtype);
    int tb = vxq_prog::clamp_prog_bits(target_bits, pset.max_avail_bits);
    size_t sb = vxq_prog::s0_nbytes((int)m.rows, (int)m.cols);
    size_t n32 = (size_t)m.rows * (size_t)(m.cols / 32);
    QMatSlice q;
    q.qtype = (uint32_t)vxq_prog::bits_to_prog_qtype(tb, symm);
    q.rows = (int)m.rows;
    q.cols = (int)m.cols;

    if (tb <= 3) {
        // Zero-copy! p0_q3.vxq is already in native GPU prog_q3_gemv_h layout!
        q.buf = r.buf;
        q.s0_off = r.off;
        q.i0_off = r.off + sb;
        return q;
    }

    size_t out_sz = vxq_prog::gpu_mat_nbytes((int)m.rows, (int)m.cols, tb);
    id<MTLBuffer> dst = [dev newBufferWithLength:out_sz options:MTLResourceStorageModeShared];
    memcpy([dst contents], (const uint8_t*)[r.buf contents] + r.off, sb);

    id<MTLBuffer> pbuf[4] = {nil, nil, nil, nil};
    int np = pset.planes_needed(tb);
    for (int pid = 1; pid < np; ++pid) {
        const auto& pe = pset.dirs[pid].at(m.name);
        size_t psz = vxq_prog::plane_payload_nbytes((int)m.rows, (int)m.cols, pid);
        pbuf[pid] = [dev newBufferWithLength:psz options:MTLResourceStorageModeShared];
        vxq_prog::pread_exact(pset.fds[pid], [pbuf[pid] contents], psz, (off_t)pe.offset);
    }

    NSError* err = nil;
    NSString* kname = (tb == 4) ? @"prog_merge_to_q4_metal" : (tb == 6) ? @"prog_merge_to_q6_metal" : @"prog_merge_to_q8_metal";
    id<MTLFunction> fn = [lib newFunctionWithName:kname];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    uint64_t n_blk32 = (uint64_t)n32;
    [enc setBuffer:r.buf offset:r.off + sb atIndex:0];
    [enc setBuffer:pbuf[1] offset:0 atIndex:1];
    if (tb == 4) {
        [enc setBuffer:dst offset:sb atIndex:2];
        [enc setBytes:&n_blk32 length:sizeof(n_blk32) atIndex:3];
    } else if (tb == 6) {
        [enc setBuffer:pbuf[2] offset:0 atIndex:2];
        [enc setBuffer:dst offset:sb atIndex:3];
        [enc setBuffer:dst offset:sb + (size_t)m.rows * (m.cols / 2) atIndex:4];
        [enc setBytes:&n_blk32 length:sizeof(n_blk32) atIndex:5];
    } else {
        [enc setBuffer:pbuf[2] offset:0 atIndex:2];
        [enc setBuffer:pbuf[3] offset:0 atIndex:3];
        [enc setBuffer:dst offset:sb atIndex:4];
        [enc setBytes:&n_blk32 length:sizeof(n_blk32) atIndex:5];
    }
    [enc dispatchThreads:MTLSizeMake(n32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    q.buf = dst;
    q.s0_off = 0;
    q.i0_off = sb;
    q.i1_off = (tb == 6) ? (sb + (size_t)m.rows * (m.cols / 2)) : 0;
    return q;
}

struct HCSlices { VxqRef norm_off, inj_off; QMatSlice down, up; };

struct Qwen4LayerSlices {
    bool is_full_attn = false;
    HCSlices ahc, mhc;
    VxqRef la_A_log, la_dt_bias, la_conv1d, la_norm, la_in_a, la_in_b;
    QMatSlice la_qkv, la_z, la_out;
    VxqRef sa_q_norm, sa_k_norm;
    QMatSlice sa_wq, sa_wk, sa_wv, sa_wo;
    VxqRef moe_gate, moe_sh_gate;
    QMatSlice moe_sh_g, moe_sh_u, moe_sh_d, moe_gu, moe_dn;
};

struct NormParams { int D; float eps; };
struct GemvParams { int M; int K; float cb_scale; int per_slot_x; };
struct VisLnParams { int N; int D; float eps; };
struct VisLinParams { int N; int M; int K; int act_mode; int add_res; };
struct VisPeParams { int N; int D; int K; };
struct VisAttnParams { int N; int H; int Dh; float scale; };

// Helper: load Metal shader library (precompiled .metallib or source .metal)
static id<MTLLibrary> load_metal_library(id<MTLDevice> dev) {
    char exe_buf[4096];
    uint32_t sz = sizeof(exe_buf);
    std::string exe_dir = ".";
    if (_NSGetExecutablePath(exe_buf, &sz) == 0) {
        std::string p(exe_buf);
        auto slash = p.find_last_of('/');
        if (slash != std::string::npos) exe_dir = p.substr(0, slash);
    }
    std::vector<std::string> lib_paths = {
        exe_dir + "/vortexq_qwen4.metallib",
        "vortexq_qwen4.metallib",
    };
    NSError* err = nil;
    for (const auto& lp : lib_paths) {
        if (access(lp.c_str(), R_OK) == 0) {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:lp.c_str()]];
            id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
            if (lib) return lib;
        }
    }
    std::vector<std::string> src_paths = {
        exe_dir + "/vortexq_qwen4.metal",
        "vortexq_qwen4.metal",
    };
    for (const auto& sp : src_paths) {
        if (access(sp.c_str(), R_OK) == 0) {
            NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:sp.c_str()]
                                                      encoding:NSUTF8StringEncoding error:&err];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
            }
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                fprintf(stderr, "Metal compile error: %s\n", [[err localizedDescription] UTF8String]);
                return nil;
            }
            return lib;
        }
    }
    fprintf(stderr, "Error: Could not find vortexq_qwen4.metallib or vortexq_qwen4.metal\n");
    return nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { fprintf(stderr, "Missing Metal function: %s\n", name); exit(1); }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "PSO error %s: %s\n", name, [[err localizedDescription] UTF8String]); exit(1); }
    return pso;
}

static id<MTLComputePipelineState> make_pso_u8(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name, bool u8) {
    MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
    [cv setConstantValue:&u8 type:MTLDataTypeBool atIndex:0];
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:cv error:&err];
    if (!fn) {
        fprintf(stderr, "Missing Metal function %s (u8=%d): %s\n", name, (int)u8,
                err ? [[err localizedDescription] UTF8String] : "unknown");
        exit(1);
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "PSO error %s (u8=%d): %s\n", name, (int)u8, [[err localizedDescription] UTF8String]); exit(1); }
    return pso;
}

static id<MTLBuffer> mmap_file_buffer(id<MTLDevice> dev, const std::string& path, const uint8_t** out_ptr, size_t* out_size) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { perror(path.c_str()); exit(1); }
    struct stat st{}; fstat(fd, &st);
    size_t fsz = (size_t)st.st_size;
    size_t ps = (size_t)getpagesize();
    size_t aligned = (fsz + ps - 1) & ~(ps - 1);
    void* ptr = mmap(nullptr, aligned, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) { perror("mmap"); exit(1); }
    *out_ptr = (const uint8_t*)ptr;
    *out_size = fsz;
    id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr length:aligned options:MTLResourceStorageModeShared deallocator:nil];
    if (!buf) {
        fprintf(stderr, "Warning: zero-copy buffer failed for %s, falling back to copy\n", path.c_str());
        buf = [dev newBufferWithBytes:ptr length:fsz options:MTLResourceStorageModeShared];
    }
    return buf;
}

// ============================================================================
// Vision Encoder Runner on Metal (Zero-Copy .vxv)
// ============================================================================
struct MetalVisionBlock {
    uint64_t n1_w, n1_b, n2_w, n2_b;
    uint64_t qkv_q, qkv_s, qkv_b, proj_q, proj_s, proj_b;
    uint64_t fc1_q, fc1_s, fc1_b, fc2_q, fc2_s, fc2_b;
};

struct MetalVision {
    VxvHeader hdr{};
    id<MTLBuffer> vxv_buf = nil;
    uint64_t pe_w = 0, pe_b = 0, pos_emb = 0;
    std::vector<MetalVisionBlock> blocks;
    uint64_t m_nw = 0, m_nb = 0, m_fc1_q = 0, m_fc1_s = 0, m_fc1_b = 0, m_fc2_q = 0, m_fc2_s = 0, m_fc2_b = 0;
    bool loaded = false;

    id<MTLComputePipelineState> pso_ln, pso_pe, pso_lin, pso_rope, pso_attn, pso_f16;

    bool load(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& path) {
        const uint8_t* base = nullptr; size_t fsz = 0;
        vxv_buf = mmap_file_buffer(dev, path, &base, &fsz);
        memcpy(&hdr, base, sizeof(hdr));
        if (memcmp(hdr.magic, "VXV1", 4) != 0) { fprintf(stderr, "Invalid VXV1 magic\n"); return false; }
        auto metas = parse_tensor_dir((const char*)(base + hdr.dir_offset), (size_t)hdr.dir_bytes);
        std::unordered_map<std::string, TensorMeta> tm;
        for (auto& m : metas) tm[m.name] = m;

        auto i8_s_off = [](const TensorMeta& m) { return m.offset + (uint64_t)m.rows * (uint64_t)m.cols; };
        pe_w = tm.at("patch_embed.weight").offset;
        pe_b = tm.at("patch_embed.bias").offset;
        pos_emb = tm.at("pos_embed.weight").offset;
        blocks.resize(hdr.depth);
        for (uint32_t b = 0; b < hdr.depth; ++b) {
            std::string pf = "B" + std::to_string(b) + ".";
            auto& bk = blocks[b];
            bk.n1_w = tm.at(pf + "n1.w").offset; bk.n1_b = tm.at(pf + "n1.b").offset;
            bk.n2_w = tm.at(pf + "n2.w").offset; bk.n2_b = tm.at(pf + "n2.b").offset;
            bk.qkv_q = tm.at(pf + "qkv.w").offset; bk.qkv_s = i8_s_off(tm.at(pf + "qkv.w")); bk.qkv_b = tm.at(pf + "qkv.b").offset;
            bk.proj_q = tm.at(pf + "proj.w").offset; bk.proj_s = i8_s_off(tm.at(pf + "proj.w")); bk.proj_b = tm.at(pf + "proj.b").offset;
            bk.fc1_q = tm.at(pf + "fc1.w").offset; bk.fc1_s = i8_s_off(tm.at(pf + "fc1.w")); bk.fc1_b = tm.at(pf + "fc1.b").offset;
            bk.fc2_q = tm.at(pf + "fc2.w").offset; bk.fc2_s = i8_s_off(tm.at(pf + "fc2.w")); bk.fc2_b = tm.at(pf + "fc2.b").offset;
        }
        m_nw = tm.at("merger.n.w").offset; m_nb = tm.at("merger.n.b").offset;
        m_fc1_q = tm.at("merger.fc1.w").offset; m_fc1_s = i8_s_off(tm.at("merger.fc1.w")); m_fc1_b = tm.at("merger.fc1.b").offset;
        m_fc2_q = tm.at("merger.fc2.w").offset; m_fc2_s = i8_s_off(tm.at("merger.fc2.w")); m_fc2_b = tm.at("merger.fc2.b").offset;

        pso_ln = make_pso(dev, lib, "vis_layernorm_kernel");
        pso_pe = make_pso(dev, lib, "vis_patch_pos_embed_kernel");
        pso_lin = make_pso(dev, lib, "vis_linear_i8_kernel");
        pso_rope = make_pso(dev, lib, "vis_rope_qkv_kernel");
        pso_attn = make_pso(dev, lib, "vis_bidir_attn_kernel");
        pso_f16 = make_pso(dev, lib, "vis_f32_to_f16_kernel");
        loaded = true;
        return true;
    }

    id<MTLBuffer> encode_image(id<MTLDevice> dev, id<MTLCommandQueue> queue, const std::string& img_path, int max_edge, int* out_num_tokens) {
        int orig_w = 0, orig_h = 0, ch = 0;
        unsigned char* rgb = stbi_load(img_path.c_str(), &orig_w, &orig_h, &ch, 3);
        if (!rgb) { fprintf(stderr, "Failed to decode image: %s\n", img_path.c_str()); return nil; }
        int factor = (int)(hdr.patch_size * hdr.merge_size);
        float sc = (std::max(orig_w, orig_h) > max_edge) ? ((float)max_edge / (float)std::max(orig_w, orig_h)) : 1.0f;
        int W = std::max(factor, ((int)std::round(orig_w * sc) / factor) * factor);
        int H = std::max(factor, ((int)std::round(orig_h * sc) / factor) * factor);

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
                    float v00 = rgb[(y0 * orig_w + x0) * 3 + c], v01 = rgb[(y0 * orig_w + x1) * 3 + c];
                    float v10 = rgb[(y1 * orig_w + x0) * 3 + c], v11 = rgb[(y1 * orig_w + x1) * 3 + c];
                    float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
                    img[(y * W + x) * 3 + c] = (v / 255.0f - 0.5f) / 0.5f;
                }
            }
        }
        stbi_image_free(rgb);

        int P = (int)hdr.patch_size, M = (int)hdr.merge_size;
        int gh = H / P, gw = W / P, N = gh * gw, N_merged = N / (M * M);
        int K_patch = 3 * P * P, D = (int)hdr.hidden, I = (int)hdr.inter, NH = (int)hdr.num_heads, Dh = D / NH;
        int G = (int)std::round(std::sqrt((double)hdr.num_pos));

        id<MTLBuffer> b_patches = [dev newBufferWithLength:(size_t)N * K_patch * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pidx = [dev newBufferWithLength:(size_t)N * 4 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pw = [dev newBufferWithLength:(size_t)N * 4 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cos = [dev newBufferWithLength:(size_t)N * Dh * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin = [dev newBufferWithLength:(size_t)N * Dh * 4 options:MTLResourceStorageModeShared];

        float* h_patches = (float*)b_patches.contents;
        int* h_pidx = (int*)b_pidx.contents;
        float* h_pw = (float*)b_pw.contents;
        float* h_cos = (float*)b_cos.contents;
        float* h_sin = (float*)b_sin.contents;

        int half_sp = Dh / 4;
        std::vector<float> inv_freq(half_sp);
        for (int i = 0; i < half_sp; ++i) inv_freq[i] = 1.0f / std::pow(hdr.rope_theta, (float)(2 * i) / (float)(Dh / 2));

        int tok = 0;
        for (int bh = 0; bh < gh / M; ++bh) {
            for (int bw = 0; bw < gw / M; ++bw) {
                for (int mh = 0; mh < M; ++mh) {
                    for (int mw = 0; mw < M; ++mw) {
                        int py = bh * M + mh, px = bw * M + mw;
                        float* dst = h_patches + (size_t)tok * K_patch;
                        for (int c = 0; c < 3; ++c)
                            for (int dy = 0; dy < P; ++dy)
                                for (int dx = 0; dx < P; ++dx)
                                    dst[(c * P + dy) * P + dx] = img[((py * P + dy) * W + (px * P + dx)) * 3 + c];
                        float gy = (gh > 1) ? ((float)py * (G - 1) / (gh - 1)) : 0.0f;
                        float gx = (gw > 1) ? ((float)px * (G - 1) / (gw - 1)) : 0.0f;
                        int y0 = std::min((int)gy, G - 1), y1 = std::min(y0 + 1, G - 1);
                        int x0 = std::min((int)gx, G - 1), x1 = std::min(x0 + 1, G - 1);
                        float wy = gy - y0, wx = gx - x0;
                        h_pidx[tok * 4 + 0] = y0 * G + x0; h_pw[tok * 4 + 0] = (1 - wy) * (1 - wx);
                        h_pidx[tok * 4 + 1] = y0 * G + x1; h_pw[tok * 4 + 1] = (1 - wy) * wx;
                        h_pidx[tok * 4 + 2] = y1 * G + x0; h_pw[tok * 4 + 2] = wy * (1 - wx);
                        h_pidx[tok * 4 + 3] = y1 * G + x1; h_pw[tok * 4 + 3] = wy * wx;
                        for (int i = 0; i < half_sp; ++i) {
                            float ah = (float)py * inv_freq[i], aw = (float)px * inv_freq[i];
                            float ch_v = std::cos(ah), sh_v = std::sin(ah), cw_v = std::cos(aw), sw_v = std::sin(aw);
                            h_cos[tok * Dh + i] = ch_v; h_sin[tok * Dh + i] = sh_v;
                            h_cos[tok * Dh + half_sp + i] = cw_v; h_sin[tok * Dh + half_sp + i] = sw_v;
                            h_cos[tok * Dh + 2 * half_sp + i] = ch_v; h_sin[tok * Dh + 2 * half_sp + i] = sh_v;
                            h_cos[tok * Dh + 3 * half_sp + i] = cw_v; h_sin[tok * Dh + 3 * half_sp + i] = sw_v;
                        }
                        ++tok;
                    }
                }
            }
        }

        id<MTLBuffer> b_h = [dev newBufferWithLength:(size_t)N * D * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_n = [dev newBufferWithLength:(size_t)N * D * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_qkv = [dev newBufferWithLength:(size_t)N * 3 * D * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_ao = [dev newBufferWithLength:(size_t)N * D * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_mlp = [dev newBufferWithLength:(size_t)N * I * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_m1 = [dev newBufferWithLength:(size_t)N_merged * (D * 4) * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_m2 = [dev newBufferWithLength:(size_t)N_merged * hdr.out_hidden * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_out = [dev newBufferWithLength:(size_t)N_merged * hdr.out_hidden * 2 options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        auto enc_ln = [&](id<MTLBuffer> xin, uint64_t woff, uint64_t boff, id<MTLBuffer> xout) {
            VisLnParams p{N, D, 1e-6f};
            [enc setComputePipelineState:pso_ln];
            [enc setBuffer:xin offset:0 atIndex:0];
            [enc setBuffer:vxv_buf offset:woff atIndex:1];
            [enc setBuffer:vxv_buf offset:boff atIndex:2];
            [enc setBuffer:xout offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        auto enc_lin = [&](id<MTLBuffer> xin, uint64_t qoff, uint64_t soff, uint64_t boff, id<MTLBuffer> xout, int nr, int nm, int nk, int act, int res) {
            VisLinParams p{nr, nm, nk, act, res};
            [enc setComputePipelineState:pso_lin];
            [enc setBuffer:xin offset:0 atIndex:0];
            [enc setBuffer:vxv_buf offset:qoff atIndex:1];
            [enc setBuffer:vxv_buf offset:soff atIndex:2];
            [enc setBuffer:vxv_buf offset:boff atIndex:3];
            [enc setBuffer:xout offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((nm + 7) / 8, nr, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        // PatchEmbed + PosEmbed
        {
            VisPeParams p{N, D, K_patch};
            [enc setComputePipelineState:pso_pe];
            [enc setBuffer:b_patches offset:0 atIndex:0];
            [enc setBuffer:vxv_buf offset:pe_w atIndex:1];
            [enc setBuffer:vxv_buf offset:pe_b atIndex:2];
            [enc setBuffer:vxv_buf offset:pos_emb atIndex:3];
            [enc setBuffer:b_pidx offset:0 atIndex:4];
            [enc setBuffer:b_pw offset:0 atIndex:5];
            [enc setBuffer:b_h offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        VisAttnParams ap{N, NH, Dh, 1.0f / std::sqrt((float)Dh)};
        int rope_tot = N * NH * (Dh / 2);
        for (uint32_t b = 0; b < hdr.depth; ++b) {
            const auto& bk = blocks[b];
            enc_ln(b_h, bk.n1_w, bk.n1_b, b_n);
            enc_lin(b_n, bk.qkv_q, bk.qkv_s, bk.qkv_b, b_qkv, N, 3 * D, D, 0, 0);
            [enc setComputePipelineState:pso_rope];
            [enc setBuffer:b_qkv offset:0 atIndex:0];
            [enc setBuffer:b_cos offset:0 atIndex:1];
            [enc setBuffer:b_sin offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((rope_tot + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_attn];
            [enc setBuffer:b_qkv offset:0 atIndex:0];
            [enc setBuffer:b_ao offset:0 atIndex:1];
            [enc setBytes:&ap length:sizeof(ap) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(N, NH, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            enc_lin(b_ao, bk.proj_q, bk.proj_s, bk.proj_b, b_h, N, D, D, 0, 1);
            enc_ln(b_h, bk.n2_w, bk.n2_b, b_n);
            enc_lin(b_n, bk.fc1_q, bk.fc1_s, bk.fc1_b, b_mlp, N, I, D, 1, 0);
            enc_lin(b_mlp, bk.fc2_q, bk.fc2_s, bk.fc2_b, b_h, N, D, I, 0, 1);
        }

        // Merger
        enc_ln(b_h, m_nw, m_nb, b_n);
        int Dm = D * 4;
        enc_lin(b_n, m_fc1_q, m_fc1_s, m_fc1_b, b_m1, N_merged, Dm, Dm, 2, 0);
        enc_lin(b_m1, m_fc2_q, m_fc2_s, m_fc2_b, b_m2, N_merged, (int)hdr.out_hidden, Dm, 0, 0);

        int tot_out = N_merged * (int)hdr.out_hidden;
        [enc setComputePipelineState:pso_f16];
        [enc setBuffer:b_m2 offset:0 atIndex:0];
        [enc setBuffer:b_out offset:0 atIndex:1];
        [enc setBytes:&tot_out length:sizeof(tot_out) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((tot_out + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        *out_num_tokens = N_merged;
        fprintf(stderr, "[VortexQ Metal Vision] Encoded %s (%dx%d -> %dx%d, %d vision tokens)\n",
                img_path.c_str(), orig_w, orig_h, W, H, N_merged);
        return b_out;
    }
};

// ============================================================================
// Main Runner
// ============================================================================
int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s <model.vxq> <ngram.int4> [-p prompt] [-n max_tokens] [-c max_ctx] [--slots N] [--ram-cap-gb GB] [--no-ssd-stream] [--vision model.vxv] [--image img.jpg] [--max-edge 512]\n", argv[0]);
            return 1;
        }
        std::string model_path = argv[1];
        std::string ngram_path = argv[2];
        std::string prompt = "Explain how a Mixture-of-Experts language model works in 3 concise sentences.";
        std::string vision_path, image_path;
        int max_tokens = 128, max_ctx = 4096, num_slots = 1, max_edge = 512;
        double ram_cap_gb = 0.0; // 0 = auto (activates hard-capped SSD streaming when model > 70% GPU working set)
        bool no_ssd_stream = false;
        bool raw_prompt = false, daemon_mode = false, profile_mode = false;
        int sfx_k = 15, sfx_min = 6;
        if (const char* e = getenv("VQ_SFX_K")) sfx_k = std::max(0, std::min(Q4_PF_MAX_B - 1, atoi(e)));
        if (const char* e = getenv("VQ_SFX_MIN")) sfx_min = std::max(2, std::min(64, atoi(e)));

        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "-p" && i + 1 < argc) prompt = argv[++i];
            else if (a == "-n" && i + 1 < argc) max_tokens = atoi(argv[++i]);
            else if (a == "-c" && i + 1 < argc) max_ctx = atoi(argv[++i]);
            else if (a == "--slots" && i + 1 < argc) num_slots = std::max(1, atoi(argv[++i]));
            else if (a == "--ram-cap-gb" && i + 1 < argc) ram_cap_gb = atof(argv[++i]);
            else if (a == "--no-ssd-stream") no_ssd_stream = true;
            else if (a == "--vision" && i + 1 < argc) vision_path = argv[++i];
            else if (a == "--image" && i + 1 < argc) image_path = argv[++i];
            else if (a == "--max-edge" && i + 1 < argc) max_edge = std::max(64, atoi(argv[++i]));
            else if (a == "--raw") raw_prompt = true;
            else if (a == "--daemon") daemon_mode = true;
            else if (a == "--profile") profile_mode = true;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal GPU device found.\n"); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLLibrary> lib = load_metal_library(dev);
        if (!lib) return 1;

        auto t_load0 = std::chrono::steady_clock::now();
        int vxq_fd = open(model_path.c_str(), O_RDONLY);
        if (vxq_fd < 0) { perror(model_path.c_str()); return 1; }
        struct stat vxq_st{}; fstat(vxq_fd, &vxq_st);
        size_t file_size = (size_t)vxq_st.st_size;

        // Read header + tensor directory via pread() FIRST (before deciding mmap vs hard-capped SSD stream!)
        VXQHeader hdr{};
        ssd_pread_exact(vxq_fd, &hdr, sizeof(hdr), 0);
        uint64_t dir_len = 0;
        ssd_pread_exact(vxq_fd, &dir_len, 8, hdr.dir_offset);
        std::vector<char> dir_buf((size_t)dir_len);
        ssd_pread_exact(vxq_fd, dir_buf.data(), (size_t)dir_len, hdr.dir_offset + 8);
        auto metas = parse_tensor_dir_json(dir_buf.data(), (size_t)dir_len);
        dir_buf.clear(); dir_buf.shrink_to_fit();
        std::unordered_map<std::string, TensorMeta> tmap;
        for (auto& m : metas) tmap[m.name] = m;

        // Check if all layers use TYPE_MOE_MIXED (required for per-expert LRU SSD streaming)
        bool all_moe_mixed = (hdr.num_layers > 0);
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            auto it_gu = tmap.find(p + "moe.gu");
            auto it_dn = tmap.find(p + "moe.dn");
            if (it_gu == tmap.end() || it_dn == tmap.end() ||
                (it_gu->second.qtype & ~TYPE_U8_BIT) != TYPE_MOE_MIXED ||
                (it_dn->second.qtype & ~TYPE_U8_BIT) != TYPE_MOE_MIXED) {
                all_moe_mixed = false;
                break;
            }
        }

        double max_ws_gib = (double)dev.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0);
        double file_gib = (double)file_size / (1024.0 * 1024.0 * 1024.0);
        bool ssd_stream = false;
        if (!no_ssd_stream && all_moe_mixed) {
            if (ram_cap_gb > 0.0) {
                ssd_stream = true;
            } else if (file_gib > 0.70 * max_ws_gib) {
                ssd_stream = true;
                ram_cap_gb = std::min(12.0, std::max(6.0, 0.70 * max_ws_gib));
                fprintf(stderr,
                        "[VortexQ Metal] Auto-enabling hard-capped SSD streaming (model %.2f GiB > 70%% of %.2f GiB Metal working set -> capping GPU RAM to %.2f GiB)\n",
                        file_gib, max_ws_gib, ram_cap_gb);
            }
        } else if (ram_cap_gb > 0.0 && !all_moe_mixed) {
            fprintf(stderr, "[VortexQ Metal] Warning: --ram-cap-gb requires TYPE_MOE_MIXED (.vxq v7/v8) checkpoints; falling back to mmap.\n");
        }
        if (ssd_stream) {
            sfx_k = 0; // Disable suffix speculation in SSD-stream mode (saves 72 MiB + avoids extra expert misses)
#ifdef F_NOCACHE
            fcntl(vxq_fd, F_NOCACHE, 1); // Bypass macOS unified buffer cache so SSD streaming causes ZERO OS memory pressure!
#endif
        }

        int ng_fd = open(ngram_path.c_str(), O_RDONLY);
        if (ng_fd < 0) { perror("open ngram"); return 1; }
        struct stat ng_st{}; fstat(ng_fd, &ng_st);
        const uint8_t* ng_map = (const uint8_t*)mmap(nullptr, (size_t)ng_st.st_size, PROT_READ, MAP_PRIVATE, ng_fd, 0);
        madvise((void*)ng_map, (size_t)ng_st.st_size, MADV_RANDOM);
        close(ng_fd);
        const uint8_t* ng_rows = ng_map + 20;

        // Load tokenizer via pread() (so SSD-stream mode NEVER mmaps the full .vxq file!)
        BPETokenizer tok;
        {
            uint64_t next_off = (uint64_t)file_size;
            if (hdr.dir_offset > hdr.tokenizer_offset && hdr.dir_offset < next_off) next_off = hdr.dir_offset;
            if (hdr.codebook_offset > hdr.tokenizer_offset && hdr.codebook_offset < next_off) next_off = hdr.codebook_offset;
            for (const auto& m : metas) {
                if (m.offset > hdr.tokenizer_offset && m.offset < next_off) next_off = m.offset;
            }
            size_t tok_bytes = (size_t)(next_off - hdr.tokenizer_offset);
            std::vector<uint8_t> tok_buf(tok_bytes);
            ssd_pread_exact(vxq_fd, tok_buf.data(), tok_bytes, hdr.tokenizer_offset);
            tok.load(tok_buf.data());
        }

        const uint8_t* mapped = nullptr;
        VxqShards vxq_shards;
        FixedMetalArenas fixed_arenas;
        MetalEmbedStreamer embed_streamer;
        MetalMoeSsdCache moe_cache;
        VxqRef cb_ref{};
        id<MTLBuffer> vxq_buf = nil;
        size_t active_weight_bytes = 0;

        uint32_t emb_bqt = tmap.at("embed_tokens").qtype & ~TYPE_U8_BIT;
        bool stream_embed_on = ssd_stream && (emb_bqt == TYPE_BF16 || emb_bqt == TYPE_Q8);

        if (!ssd_stream) {
            size_t vxq_ps = (size_t)getpagesize();
            size_t vxq_aligned = (file_size + vxq_ps - 1) & ~(vxq_ps - 1);
            mapped = (const uint8_t*)mmap(nullptr, vxq_aligned, PROT_READ, MAP_PRIVATE, vxq_fd, 0);
            close(vxq_fd);
            vxq_fd = -1;
            if (mapped == MAP_FAILED) { perror("mmap vxq"); return 1; }
            vxq_shards.init(dev, mapped, file_size, hdr.codebook_offset, metas);
            cb_ref = vxq_shards.ref(hdr.codebook_offset, 16384);
            vxq_buf = cb_ref.buf;
            active_weight_bytes = file_size;
            fprintf(stderr, "[VortexQ Metal Qwen4-35B-A3B] GPU: %s | File: %.2f GiB (zero-copy, %zu shard%s) + %.0f MB host N-gram\n",
                    [dev.name UTF8String], file_gib,
                    vxq_shards.shards.size(), vxq_shards.shards.size() == 1 ? "" : "s",
                    (double)ng_st.st_size / (1024.0*1024.0));
        } else {
            fixed_arenas.load(dev, vxq_fd, hdr.codebook_offset, metas, stream_embed_on);
            cb_ref = fixed_arenas.cb_ref;
            vxq_buf = cb_ref.buf;
            if (stream_embed_on) embed_streamer.init(dev, vxq_fd, tmap.at("embed_tokens"));
        }

        uint64_t cb4_h2_off = cb_ref.off;
        uint64_t signs_off = cb_ref.off + 2048;
        uint64_t cb8_h4_off = cb_ref.off + 3072;

        auto get_ref = [&](const std::string& name) -> VxqRef {
            return ssd_stream ? fixed_arenas.ref(name) : vxq_shards.ref(tmap.at(name));
        };
        auto get_qmat = [&](const std::string& name) -> QMatSlice {
            return make_qmat_slice_ref(tmap.at(name), get_ref(name));
        };

        QMatSlice d_embed = stream_embed_on ? embed_streamer.slice : get_qmat("embed_tokens");
        QMatSlice d_lm_head = get_qmat("lm_head");
        HCSlices final_hc;
        final_hc.norm_off = get_ref("final_hc.norm");
        final_hc.down = get_qmat("final_hc.down");
        final_hc.up = get_qmat("final_hc.up");

        VxqRef ple_nk = get_ref("ple.norm_key");
        VxqRef ple_nq = get_ref("ple.norm_query");
        VxqRef ple_nc = get_ref("ple.norm_conv");
        VxqRef ple_cw = get_ref("ple.conv1d");
        QMatSlice ple_kp = get_qmat("ple.key_proj");
        QMatSlice ple_vp = get_qmat("ple.value_proj");
        int64_t ple_mult[3], ple_vs[16], ple_vo[16];
        if (!ssd_stream) {
            memcpy(ple_mult, mapped + tmap.at("ple.multipliers").offset, 24);
            memcpy(ple_vs, mapped + tmap.at("ple.vocab_sizes").offset, 128);
            memcpy(ple_vo, mapped + tmap.at("ple.vocab_offsets").offset, 128);
        } else {
            ssd_pread_exact(vxq_fd, ple_mult, 24, tmap.at("ple.multipliers").offset);
            ssd_pread_exact(vxq_fd, ple_vs, 128, tmap.at("ple.vocab_sizes").offset);
            ssd_pread_exact(vxq_fd, ple_vo, 128, tmap.at("ple.vocab_offsets").offset);
        }

        std::vector<Qwen4LayerSlices> layers(hdr.num_layers);
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            auto& lw = layers[l];
            lw.is_full_attn = ((l + 1) % 4 == 0);
            lw.ahc.norm_off = get_ref(p + "ahc.norm");
            lw.ahc.down = get_qmat(p + "ahc.down");
            lw.ahc.up = get_qmat(p + "ahc.up");
            lw.ahc.inj_off = get_ref(p + "ahc.inj");
            lw.mhc.norm_off = get_ref(p + "mhc.norm");
            lw.mhc.down = get_qmat(p + "mhc.down");
            lw.mhc.up = get_qmat(p + "mhc.up");
            lw.mhc.inj_off = get_ref(p + "mhc.inj");
            if (!lw.is_full_attn) {
                lw.la_A_log = get_ref(p + "la.A_log");
                lw.la_dt_bias = get_ref(p + "la.dt_bias");
                lw.la_conv1d = get_ref(p + "la.conv1d");
                lw.la_norm = get_ref(p + "la.norm");
                lw.la_in_a = get_ref(p + "la.in_a");
                lw.la_in_b = get_ref(p + "la.in_b");
                lw.la_qkv = get_qmat(p + "la.qkv");
                lw.la_z = get_qmat(p + "la.z");
                lw.la_out = get_qmat(p + "la.out");
            } else {
                lw.sa_q_norm = get_ref(p + "sa.q_norm");
                lw.sa_k_norm = get_ref(p + "sa.k_norm");
                lw.sa_wq = get_qmat(p + "sa.wq");
                lw.sa_wk = get_qmat(p + "sa.wk");
                lw.sa_wv = get_qmat(p + "sa.wv");
                lw.sa_wo = get_qmat(p + "sa.wo");
            }
            lw.moe_gate = get_ref(p + "moe.gate");
            lw.moe_sh_gate = get_ref(p + "moe.sh_gate");
            lw.moe_sh_g = get_qmat(p + "moe.sh_g");
            lw.moe_sh_u = get_qmat(p + "moe.sh_u");
            lw.moe_sh_d = get_qmat(p + "moe.sh_d");
            if (!ssd_stream) {
                lw.moe_gu = get_qmat(p + "moe.gu");
                lw.moe_dn = get_qmat(p + "moe.dn");
            }
        }

        // Load optional Vision Encoder
        MetalVision vision;
        if (!vision_path.empty()) {
            if (!vision.load(dev, lib, vision_path)) return 1;
        }

        // Compile compute pipelines
        id<MTLComputePipelineState> pso_embed = make_pso(dev, lib, "embed_vq2_hc4_kernel");
        id<MTLComputePipelineState> pso_embed_vq4 = make_pso(dev, lib, "embed_vq4_hc4_kernel");
        id<MTLComputePipelineState> pso_embed_vq6 = make_pso(dev, lib, "embed_vq6_hc4_kernel");
        id<MTLComputePipelineState> pso_embed_q8 = make_pso(dev, lib, "embed_q8_hc4_kernel");
        id<MTLComputePipelineState> pso_embed_bf16 = make_pso(dev, lib, "embed_bf16_hc4_kernel");
        id<MTLComputePipelineState> pso_vis_emb = make_pso(dev, lib, "vision_embed_hc4_kernel");
        id<MTLComputePipelineState> pso_gnorm = make_pso(dev, lib, "qwen4_group_rmsnorm_kernel");
        id<MTLComputePipelineState> pso_gnorm_rht = make_pso(dev, lib, "qwen4_group_rmsnorm_rht256_h4_kernel");
        id<MTLComputePipelineState> pso_hc_add_gnorm_rht = make_pso(dev, lib, "qwen4_hc_add_gnorm_rht256_h4_kernel");
        id<MTLComputePipelineState> pso_moe_comb_hc_gnorm_rht = make_pso(dev, lib, "qwen4_moe_comb_hc_gnorm_rht256_h4_kernel");
        id<MTLComputePipelineState> pso_hnorm = make_pso(dev, lib, "qwen4_head_rmsnorm_kernel");
        id<MTLComputePipelineState> pso_rht = make_pso(dev, lib, "rht256_h4_kernel");
        id<MTLComputePipelineState> pso_hc_silu = make_pso(dev, lib, "hc_silu_div4_rht256_h4_kernel");
        id<MTLComputePipelineState> pso_hc_silu_sk4 = make_pso(dev, lib, "hc_silu_splitk4_rht256_h4_kernel");
        id<MTLComputePipelineState> pso_hc_mix = make_pso(dev, lib, "hc_mix_kernel");
        id<MTLComputePipelineState> pso_hc_mix_rht = make_pso(dev, lib, "hc_mix_rht256_h4_kernel");
        id<MTLComputePipelineState> pso_hc_injw = make_pso(dev, lib, "hc_inject_weights_kernel");
        id<MTLComputePipelineState> pso_hc_add = make_pso(dev, lib, "hc_inject_add_kernel");
        id<MTLComputePipelineState> pso_ple_gate = make_pso(dev, lib, "ple_gate_kernel");
        id<MTLComputePipelineState> pso_ple_conv = make_pso(dev, lib, "ple_dilated_conv_add_kernel");
        id<MTLComputePipelineState> pso_fp16 = make_pso(dev, lib, "fp16_gemv_kernel");
        id<MTLComputePipelineState> pso_vq4_h = make_pso(dev, lib, "vq4_h4_gemv_h_kernel");
        id<MTLComputePipelineState> pso_vq6_h = make_pso(dev, lib, "vq6_h4_gemv_h_kernel");
        id<MTLComputePipelineState> pso_q8_h = make_pso(dev, lib, "q8_h4_gemv_h_kernel");
        id<MTLComputePipelineState> pso_bf16_h = make_pso(dev, lib, "bf16_h4_gemv_h_kernel");
        id<MTLComputePipelineState> pso_vq4_sk4 = make_pso(dev, lib, "vq4_h4_gemv_splitk4_kernel");
        id<MTLComputePipelineState> pso_q8_sk4 = make_pso(dev, lib, "q8_h4_gemv_splitk4_kernel");
        id<MTLComputePipelineState> pso_hc_up_fused_sk8 = make_pso(dev, lib, "vq4_h4_hc_up_fused_sk8_kernel");
        id<MTLComputePipelineState> pso_q8_hc_up_fused_sk8 = make_pso(dev, lib, "q8_h4_hc_up_fused_sk8_kernel");
        id<MTLComputePipelineState> pso_vq4_dual512 = make_pso(dev, lib, "vq4_h4_dual512_kernel");
        id<MTLComputePipelineState> pso_sh_d_fused_swi = make_pso(dev, lib, "vq4_h4_sh_d_fused_swi_kernel");
        id<MTLComputePipelineState> pso_q8_sh_d_fused_swi = make_pso(dev, lib, "q8_h4_sh_d_fused_swi_kernel");
        id<MTLComputePipelineState> pso_vq4_f = make_pso(dev, lib, "vq4_h4_gemv_f_kernel");
        id<MTLComputePipelineState> pso_lmhead_am1 = make_pso(dev, lib, "vq4_h4_lmhead_argmax_stage1_kernel");
        id<MTLComputePipelineState> pso_lmhead_vq6_am1 = make_pso(dev, lib, "vq6_h4_lmhead_argmax_kernel");
        id<MTLComputePipelineState> pso_lmhead_q8_am1 = make_pso(dev, lib, "q8_h4_lmhead_argmax_kernel");
        id<MTLComputePipelineState> pso_lmhead_bf16_am1 = make_pso(dev, lib, "bf16_h4_lmhead_argmax_kernel");
        id<MTLComputePipelineState> pso_am2_256 = make_pso(dev, lib, "argmax_stage2_256_kernel");
        id<MTLComputePipelineState> pso_lmhead_am1_b = make_pso(dev, lib, "vq4_h4_lmhead_argmax_batch_kernel");
        id<MTLComputePipelineState> pso_lmhead_vq6_am1_b = make_pso(dev, lib, "vq6_h4_lmhead_argmax_batch_kernel");
        id<MTLComputePipelineState> pso_lmhead_q8_am1_b = make_pso(dev, lib, "q8_h4_lmhead_argmax_batch_kernel");
        id<MTLComputePipelineState> pso_lmhead_bf16_am1_b = make_pso(dev, lib, "bf16_h4_lmhead_argmax_batch_kernel");
        id<MTLComputePipelineState> pso_am2_256_b = make_pso(dev, lib, "argmax_stage2_256_batch_kernel");
        id<MTLComputePipelineState> pso_gdr_replay = make_pso(dev, lib, "gated_delta_rule_replay_kernel");
        id<MTLComputePipelineState> pso_ple_conv_replay = make_pso(dev, lib, "ple_dilated_conv_replay_kernel");
        id<MTLComputePipelineState> pso_la_conv = make_pso(dev, lib, "la_conv1d_silu_kernel");
        id<MTLComputePipelineState> pso_gdr = make_pso(dev, lib, "gated_delta_rule_kernel");
        id<MTLComputePipelineState> pso_gdr_s2 = make_pso(dev, lib, "gated_delta_rule_split2_kernel");
        id<MTLComputePipelineState> pso_gdr_s4 = make_pso(dev, lib, "gated_delta_rule_split4_kernel");
        id<MTLComputePipelineState> pso_gdr_s4_conv = make_pso(dev, lib, "gated_delta_rule_split4_fused_conv_kernel");
        id<MTLComputePipelineState> pso_gdr_ng_rht = make_pso(dev, lib, "gdr_norm_gate_rht256_h4_kernel");
        id<MTLComputePipelineState> pso_sa_pre_attn = make_pso(dev, lib, "qwen4_sa_pre_attn_i4_kernel");
        id<MTLComputePipelineState> pso_split_qg = make_pso(dev, lib, "split_q_gate_kernel");
        id<MTLComputePipelineState> pso_rope_kv = make_pso(dev, lib, "qwen4_rope_kv_store_i4_kernel");
        id<MTLComputePipelineState> pso_full_attn = make_pso(dev, lib, "qwen4_full_attn_i4_kernel");
        id<MTLComputePipelineState> pso_fd_split = make_pso(dev, lib, "qwen4_flash_decode_split_kernel");
        id<MTLComputePipelineState> pso_fd_reduce = make_pso(dev, lib, "qwen4_flash_decode_reduce_kernel");
        id<MTLComputePipelineState> pso_fd_red_rht = make_pso(dev, lib, "qwen4_flash_decode_reduce_rht256_h4_kernel");
        id<MTLComputePipelineState> pso_router = make_pso(dev, lib, "moe_topk8_router_kernel");
        id<MTLComputePipelineState> pso_moe_vq15[2] = {make_pso_u8(dev, lib, "moe_vq15_h4_kernel", false), make_pso_u8(dev, lib, "moe_vq15_h4_kernel", true)};
        id<MTLComputePipelineState> pso_moe_vq15_k512[2] = {make_pso_u8(dev, lib, "moe_vq15_h4_k512_kernel", false), make_pso_u8(dev, lib, "moe_vq15_h4_k512_kernel", true)};
        id<MTLComputePipelineState> pso_moe_vq2[2] = {make_pso_u8(dev, lib, "moe_vq2_h4_kernel", false), make_pso_u8(dev, lib, "moe_vq2_h4_kernel", true)};
        id<MTLComputePipelineState> pso_moe_vq2_dn_swi[2] = {make_pso_u8(dev, lib, "moe_vq2_dn_fused_swi_kernel", false), make_pso_u8(dev, lib, "moe_vq2_dn_fused_swi_kernel", true)};
        id<MTLComputePipelineState> pso_moe_vq4[2] = {make_pso_u8(dev, lib, "moe_vq4_h4_kernel", false), make_pso_u8(dev, lib, "moe_vq4_h4_kernel", true)};
        id<MTLComputePipelineState> pso_moe_vq4_dn_swi[2] = {make_pso_u8(dev, lib, "moe_vq4_dn_fused_swi_kernel", false), make_pso_u8(dev, lib, "moe_vq4_dn_fused_swi_kernel", true)};
        id<MTLComputePipelineState> pso_moe_mixed_gu = make_pso(dev, lib, "moe_mixed_gu_kernel");
        id<MTLComputePipelineState> pso_moe_mixed_dn_swi = make_pso(dev, lib, "moe_mixed_dn_fused_swi_kernel");
        id<MTLComputePipelineState> pso_moe_swi = make_pso(dev, lib, "moe_swiglu_rht256_h4_kernel");
        id<MTLComputePipelineState> pso_moe_swi_soa = make_pso(dev, lib, "moe_swiglu_rht256_h4_soa_kernel");
        id<MTLComputePipelineState> pso_sh_swi = make_pso(dev, lib, "shared_swiglu_rht256_h4_kernel");
        id<MTLComputePipelineState> pso_moe_comb = make_pso(dev, lib, "moe_combine_kernel");
        id<MTLComputePipelineState> pso_moe_comb_hc = make_pso(dev, lib, "moe_combine_hc_add_kernel");
        id<MTLComputePipelineState> pso_am1 = make_pso(dev, lib, "argmax_stage1_kernel");
        id<MTLComputePipelineState> pso_am2 = make_pso(dev, lib, "argmax_stage2_kernel");

        // Batched prefill pipelines (B <= Q4_PF_MAX_B)
        id<MTLComputePipelineState> pso_embed_b = make_pso(dev, lib, "embed_vq2_hc4_batch_kernel");
        id<MTLComputePipelineState> pso_embed_vq4_b = make_pso(dev, lib, "embed_vq4_hc4_batch_kernel");
        id<MTLComputePipelineState> pso_embed_vq6_b = make_pso(dev, lib, "embed_vq6_hc4_batch_kernel");
        id<MTLComputePipelineState> pso_embed_q8_b = make_pso(dev, lib, "embed_q8_hc4_batch_kernel");
        id<MTLComputePipelineState> pso_embed_bf16_b = make_pso(dev, lib, "embed_bf16_hc4_batch_kernel");
        id<MTLComputePipelineState> pso_gnorm_b = make_pso(dev, lib, "qwen4_group_rmsnorm_batch_kernel");
        id<MTLComputePipelineState> pso_rht_b = make_pso(dev, lib, "rht256_h4_batch_kernel");
        id<MTLComputePipelineState> pso_hc_silu_b = make_pso(dev, lib, "hc_silu_div4_rht256_h4_batch_kernel");
        id<MTLComputePipelineState> pso_hc_silu_h_b = make_pso(dev, lib, "hc_silu_div4_rht256_h4_half_batch_kernel");
        id<MTLComputePipelineState> pso_hc_mix_b = make_pso(dev, lib, "hc_mix_batch_kernel");
        id<MTLComputePipelineState> pso_hc_injw_b = make_pso(dev, lib, "hc_inject_weights_batch_kernel");
        id<MTLComputePipelineState> pso_hc_add_b = make_pso(dev, lib, "hc_inject_add_batch_kernel");
        id<MTLComputePipelineState> pso_ple_gate_b = make_pso(dev, lib, "ple_gate_batch_kernel");
        id<MTLComputePipelineState> pso_ple_conv_b = make_pso(dev, lib, "ple_dilated_conv_add_batch_kernel");
        id<MTLComputePipelineState> pso_fp16_b = make_pso(dev, lib, "fp16_gemm_batch_kernel");
        id<MTLComputePipelineState> pso_vq4_b = make_pso(dev, lib, "vq4_half4_batch_kernel");
        id<MTLComputePipelineState> pso_vq6_b = make_pso(dev, lib, "vq6_half4_batch_kernel");
        id<MTLComputePipelineState> pso_q8_b = make_pso(dev, lib, "q8_half4_batch_kernel");
        id<MTLComputePipelineState> pso_bf16_b = make_pso(dev, lib, "bf16_half4_batch_kernel");
        id<MTLComputePipelineState> pso_vq4_f32_b = make_pso(dev, lib, "vq4_half4_f32_batch_kernel");
        id<MTLComputePipelineState> pso_vq4_sgm_b = make_pso(dev, lib, "vq4_half4_sgm_batch_kernel");
        id<MTLComputePipelineState> pso_la_conv_b = make_pso(dev, lib, "la_conv1d_silu_batch_kernel");
        id<MTLComputePipelineState> pso_gdr_b = make_pso(dev, lib, "gated_delta_rule_batch_kernel");
        id<MTLComputePipelineState> pso_gdr_ng_rht_b = make_pso(dev, lib, "gdr_norm_gate_rht256_h4_batch_kernel");
        id<MTLComputePipelineState> pso_split_qg_b = make_pso(dev, lib, "split_q_gate_batch_kernel");
        id<MTLComputePipelineState> pso_hnorm_b = make_pso(dev, lib, "qwen4_head_rmsnorm_batch_kernel");
        id<MTLComputePipelineState> pso_rope_kv_b = make_pso(dev, lib, "qwen4_rope_kv_store_i4_batch_kernel");
        id<MTLComputePipelineState> pso_full_attn_b = make_pso(dev, lib, "qwen4_full_attn_i4_batch_kernel");
        id<MTLComputePipelineState> pso_router_b = make_pso(dev, lib, "moe_topk8_router_batch_kernel");
        id<MTLComputePipelineState> pso_moe_group = make_pso(dev, lib, "moe_group_experts_kernel");
        id<MTLComputePipelineState> pso_moe_vq15_g[2] = {make_pso_u8(dev, lib, "moe_vq15_h4_grouped_kernel", false), make_pso_u8(dev, lib, "moe_vq15_h4_grouped_kernel", true)};
        id<MTLComputePipelineState> pso_moe_vq15_g_k512[2] = {make_pso_u8(dev, lib, "moe_vq15_h4_grouped_k512_kernel", false), make_pso_u8(dev, lib, "moe_vq15_h4_grouped_k512_kernel", true)};
        id<MTLComputePipelineState> pso_moe_vq2_g[2] = {make_pso_u8(dev, lib, "moe_vq2_h4_grouped_kernel", false), make_pso_u8(dev, lib, "moe_vq2_h4_grouped_kernel", true)};
        id<MTLComputePipelineState> pso_moe_vq4_g[2] = {make_pso_u8(dev, lib, "moe_vq4_h4_grouped_kernel", false), make_pso_u8(dev, lib, "moe_vq4_h4_grouped_kernel", true)};
        id<MTLComputePipelineState> pso_moe_mixed_g = make_pso(dev, lib, "moe_mixed_grouped_kernel");
        id<MTLComputePipelineState> pso_sh_swi_b = make_pso(dev, lib, "shared_swiglu_rht256_h4_batch_kernel");
        id<MTLComputePipelineState> pso_moe_comb_b = make_pso(dev, lib, "moe_combine_batch_kernel");
        id<MTLComputePipelineState> pso_moe_comb_hc_b = make_pso(dev, lib, "moe_combine_hc_add_batch_kernel");

        // Allocate recurrent states (30 layers x num_slots) + INT4 KV caches (10 layers x num_slots x max_ctx)
        std::vector<id<MTLBuffer>> la_state(hdr.num_layers, nil), la_conv_st(hdr.num_layers, nil);
        std::vector<id<MTLBuffer>> sa_k_q(hdr.num_layers, nil), sa_v_q(hdr.num_layers, nil);
        std::vector<id<MTLBuffer>> sa_k_s(hdr.num_layers, nil), sa_v_s(hdr.num_layers, nil);
        size_t kv_alloc_bytes = 0;
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            if (!layers[l].is_full_attn) {
                size_t st_sz = (size_t)num_slots * Q4_LA_VH * 128 * 128 * 4;
                size_t cv_sz = (size_t)num_slots * 4 * Q4_LA_QKV * 4;
                la_state[l] = [dev newBufferWithLength:st_sz options:MTLResourceStorageModePrivate];
                la_conv_st[l] = [dev newBufferWithLength:cv_sz options:MTLResourceStorageModePrivate];
                kv_alloc_bytes += st_sz + cv_sz;
            } else {
                size_t q_sz = (size_t)num_slots * max_ctx * Q4_SA_NKV * (Q4_SA_D / 2);
                size_t s_sz = (size_t)num_slots * max_ctx * Q4_SA_NKV * 2;
                sa_k_q[l] = [dev newBufferWithLength:q_sz options:MTLResourceStorageModePrivate];
                sa_v_q[l] = [dev newBufferWithLength:q_sz options:MTLResourceStorageModePrivate];
                sa_k_s[l] = [dev newBufferWithLength:s_sz options:MTLResourceStorageModePrivate];
                sa_v_s[l] = [dev newBufferWithLength:s_sz options:MTLResourceStorageModePrivate];
                kv_alloc_bytes += 2 * (q_sz + s_sz);
            }
        }
        id<MTLBuffer> b_ple_conv_st = [dev newBufferWithLength:(size_t)num_slots * 9 * Q4_HCH * 4 options:MTLResourceStorageModePrivate];

        // Allocate Hard-Capped Metal LRU MoE Cache (strictly within ram_cap_gb!)
        if (ssd_stream) {
            size_t cap_bytes = (size_t)(ram_cap_gb * 1024.0 * 1024.0 * 1024.0);
            size_t vis_bytes = vision.loaded ? 451000000ULL : 0ULL;
            size_t safety_margin = 512ULL << 20; // 512 MiB headroom for Metal scratch + runtime + prefix snaps
            size_t overhead = fixed_arenas.total_bytes + kv_alloc_bytes + vis_bytes + safety_margin;
            size_t cache_budget = (cap_bytes > overhead) ? (cap_bytes - overhead) : 0;
            moe_cache.init(dev, vxq_fd, hdr.num_layers, tmap, cache_budget, layers);
            active_weight_bytes = fixed_arenas.total_bytes + moe_cache.total_metal_bytes;
            fprintf(stderr,
                    "[VortexQ Metal Qwen4-35B-A3B] GPU: %s | SSD-Stream (F_NOCACHE): %.2f GiB file | Hard Cap: %.2f GiB -> Fixed: %.2f GiB%s + MoE LRU: %d/256 slots/layer (%.2f GiB)\n",
                    [dev.name UTF8String], file_gib, ram_cap_gb,
                    (double)fixed_arenas.total_bytes / (1024.0*1024.0*1024.0),
                    stream_embed_on ? " (embed streamed)" : "",
                    moe_cache.slots, (double)moe_cache.total_metal_bytes / (1024.0*1024.0*1024.0));
        }

        // Scratch buffers
        //   Shared : written/read by the CPU (token id, positions, PLE rows, states)
        //   Private: GPU-only scratch, so Apple Silicon can keep the working set
        //            in VRAM instead of host-visible memory.
        int V = (int)hdr.vocab_size;
        auto mkbuf = [&](size_t bytes) { return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; };
        auto mkbuf_priv = [&](size_t bytes) { return [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate]; };
        id<MTLBuffer> b_hc = mkbuf_priv(Q4_HCH * 2), b_hn = mkbuf_priv(Q4_HCH * 2), b_hc_down = mkbuf_priv(Q4_HC_LR * 2);
        id<MTLBuffer> b_hc_up = mkbuf_priv(Q4_HCH * 2), b_x = mkbuf_priv(Q4_H * 2), b_y = mkbuf_priv(Q4_H * 2);
        id<MTLBuffer> b_qkv_raw = mkbuf_priv(Q4_LA_QKV * 2), b_qkv = mkbuf_priv(Q4_LA_QKV * 2), b_z = mkbuf_priv(Q4_LA_V * 2), b_la_o = mkbuf_priv(Q4_LA_V * 2);
        id<MTLBuffer> b_la_o_raw = mkbuf_priv(Q4_LA_V * 4);
        id<MTLBuffer> b_sa_qg = mkbuf_priv(Q4_SA_NH * 512 * 2), b_sa_q = mkbuf_priv(Q4_SA_NH * 256 * 2), b_sa_g = mkbuf_priv(Q4_SA_NH * 256 * 2);
        id<MTLBuffer> b_sa_k = mkbuf_priv(Q4_SA_NKV * 256 * 2), b_sa_v = mkbuf_priv(Q4_SA_NKV * 256 * 2), b_sa_o = mkbuf_priv(Q4_SA_NH * 256 * 2);
        id<MTLBuffer> b_exp_gu = mkbuf_priv(Q4_TOPK * 2 * Q4_MOE_I * 2), b_exp_out = mkbuf_priv(Q4_TOPK * Q4_H * 2);
        id<MTLBuffer> b_sh_g = mkbuf_priv(Q4_MOE_I * 2), b_sh_u = mkbuf_priv(Q4_MOE_I * 2), b_sh_o = mkbuf_priv(Q4_H * 2);
        id<MTLBuffer> b_ple_emb = mkbuf(Q4_H * 2);
        id<MTLBuffer> b_ple_k = mkbuf_priv(Q4_HCH * 2), b_ple_kn = mkbuf_priv(Q4_HCH * 2);
        id<MTLBuffer> b_ple_qn = mkbuf_priv(Q4_HCH * 2), b_ple_v = mkbuf_priv(Q4_H * 2), b_ple_gv = mkbuf_priv(Q4_HCH * 2), b_ple_gvn = mkbuf_priv(Q4_HCH * 2);
        id<MTLBuffer> b_x_h4 = mkbuf_priv(Q4_HCH * 2);
        id<MTLBuffer> b_exp_mid_h4 = mkbuf_priv(Q4_TOPK * Q4_MOE_I * 2);
        id<MTLBuffer> b_sh_mid_h4 = mkbuf_priv(Q4_MOE_I * 2);
        id<MTLBuffer> b_inj = mkbuf_priv(Q4_HC * 4), b_ab = mkbuf_priv(64 * 4), b_router = mkbuf_priv(Q4_E * 4);
        id<MTLBuffer> b_topk_w = mkbuf_priv(Q4_TOPK * 4);
        id<MTLBuffer> b_topk_ids = ssd_stream ? mkbuf(Q4_TOPK * 4) : mkbuf_priv(Q4_TOPK * 4);
        id<MTLBuffer> b_sh_gl = mkbuf_priv(4);
        id<MTLBuffer> b_logits = mkbuf_priv((size_t)V * 4), b_token_id = mkbuf(4), b_pos = mkbuf(4);
        id<MTLBuffer> b_fd_acc = mkbuf_priv((size_t)Q4_SA_NH * Q4_FLASH_SPLITS * 256 * 4);
        id<MTLBuffer> b_fd_m = mkbuf_priv((size_t)Q4_SA_NH * Q4_FLASH_SPLITS * 4);
        id<MTLBuffer> b_fd_l = mkbuf_priv((size_t)Q4_SA_NH * Q4_FLASH_SPLITS * 4);
        id<MTLBuffer> b_am_val = mkbuf_priv((size_t)Q4_LM_TGS * 4);
        id<MTLBuffer> b_am_idx = mkbuf_priv((size_t)Q4_LM_TGS * 4);
        id<MTLBuffer> b_hc_down_part = mkbuf_priv(8 * Q4_HC_LR * 4);

        // Batched prefill scratch buffers (all GPU-private, ~4.5 MiB total)
        id<MTLBuffer> pf_hc = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_HCH * 2);
        id<MTLBuffer> pf_hn = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_HCH * 2);
        id<MTLBuffer> pf_hc_down = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_HC_LR * 4);
        id<MTLBuffer> pf_hc_up = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_HCH * 2);
        id<MTLBuffer> pf_x = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_H * 2);
        id<MTLBuffer> pf_y = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_H * 2);
        id<MTLBuffer> pf_x_h4 = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_HCH * 2);
        id<MTLBuffer> pf_qkv_raw = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_LA_QKV * 2);
        id<MTLBuffer> pf_qkv = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_LA_QKV * 2);
        id<MTLBuffer> pf_z = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_LA_V * 2);
        id<MTLBuffer> pf_la_o = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_LA_V * 4);
        id<MTLBuffer> pf_ab_a = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_LA_VH * 4);
        id<MTLBuffer> pf_ab_b = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_LA_VH * 4);
        id<MTLBuffer> pf_sa_qg = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_SA_NH * 512 * 2);
        id<MTLBuffer> pf_sa_q = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_SA_NH * 256 * 2);
        id<MTLBuffer> pf_sa_g = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_SA_NH * 256 * 2);
        id<MTLBuffer> pf_sa_k = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_SA_NKV * 256 * 2);
        id<MTLBuffer> pf_sa_v = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_SA_NKV * 256 * 2);
        id<MTLBuffer> pf_sa_o = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_SA_NH * 256 * 2);
        id<MTLBuffer> pf_ple_k = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_HCH * 2);
        id<MTLBuffer> pf_ple_kn = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_HCH * 2);
        id<MTLBuffer> pf_ple_qn = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_HCH * 2);
        id<MTLBuffer> pf_ple_v = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_H * 2);
        id<MTLBuffer> pf_ple_gv = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_HCH * 2);
        id<MTLBuffer> pf_ple_gvn = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_HCH * 2);
        id<MTLBuffer> pf_inj = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_HC * 4);
        id<MTLBuffer> pf_router = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_E * 4);
        id<MTLBuffer> pf_topk_ids = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_TOPK * 4);
        id<MTLBuffer> pf_topk_w = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_TOPK * 4);
        id<MTLBuffer> pf_u_exp = ssd_stream ? mkbuf((size_t)Q4_PF_MAX_B * Q4_TOPK * 4) : mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_TOPK * 4);
        id<MTLBuffer> pf_u_off = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_TOPK * 4);
        id<MTLBuffer> pf_u_cnt = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_TOPK * 4);
        id<MTLBuffer> pf_g_bs = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_TOPK * 4);
        id<MTLBuffer> pf_n_unique = ssd_stream ? mkbuf(4) : mkbuf_priv(4);
        id<MTLBuffer> pf_sh_gl = mkbuf_priv((size_t)Q4_PF_MAX_B * 4);
        id<MTLBuffer> pf_sh_g = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_MOE_I * 2);
        id<MTLBuffer> pf_sh_u = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_MOE_I * 2);
        id<MTLBuffer> pf_sh_o = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_H * 2);
        id<MTLBuffer> pf_exp_gu = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_TOPK * 2 * Q4_MOE_I * 2);
        id<MTLBuffer> pf_exp_mid_h4 = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_TOPK * Q4_MOE_I * 2);
        id<MTLBuffer> pf_exp_out = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_TOPK * Q4_H * 2);

        // Lossless suffix speculative decoding buffers (~71.8 MiB GPU-Private when sfx_k > 0; 0 when disabled)
        std::vector<id<MTLBuffer>> spec_la_state(hdr.num_layers, nil), spec_la_conv_st(hdr.num_layers, nil);
        std::vector<id<MTLBuffer>> spec_qkv_raw(hdr.num_layers, nil), spec_ab_a(hdr.num_layers, nil), spec_ab_b(hdr.num_layers, nil);
        id<MTLBuffer> spec_ple_conv_st = nil;
        id<MTLBuffer> b_spec_am_val = nil, b_spec_am_idx = nil;
        id<MTLBuffer> b_spec_tok = nil, b_spec_vmap = nil, b_spec_pos = nil, b_spec_ple = nil, b_spec_out_ids = nil;
        if (sfx_k > 0) {
            for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                if (!layers[l].is_full_attn) {
                    spec_la_state[l] = mkbuf_priv((size_t)Q4_LA_VH * 128 * 128 * 4);
                    spec_la_conv_st[l] = mkbuf_priv((size_t)4 * Q4_LA_QKV * 4);
                    spec_qkv_raw[l] = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_LA_QKV * 2);
                    spec_ab_a[l] = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_LA_VH * 4);
                    spec_ab_b[l] = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_LA_VH * 4);
                }
            }
            spec_ple_conv_st = mkbuf_priv((size_t)9 * Q4_HCH * 4);
            b_spec_am_val = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_LM_TGS * 4);
            b_spec_am_idx = mkbuf_priv((size_t)Q4_PF_MAX_B * Q4_LM_TGS * 4);
            b_spec_tok = mkbuf((size_t)Q4_PF_MAX_B * 4);
            b_spec_vmap = mkbuf((size_t)Q4_PF_MAX_B * 4);
            b_spec_pos = mkbuf((size_t)Q4_PF_MAX_B * 4);
            b_spec_ple = mkbuf((size_t)Q4_PF_MAX_B * Q4_H * 2);
            b_spec_out_ids = mkbuf((size_t)Q4_PF_MAX_B * 4);
        }

        // One-time GPU page-table wire of zero-copy vxq_buf + GPU zero-fill of Private recurrent states
        {
            id<MTLCommandBuffer> wcb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [wcb blitCommandEncoder];
            for (const auto& sh : vxq_shards.shards) [blit copyFromBuffer:sh.buf sourceOffset:0 toBuffer:b_pos destinationOffset:0 size:4];
            for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                if (!layers[l].is_full_attn) {
                    [blit fillBuffer:la_state[l] range:NSMakeRange(0, la_state[l].length) value:0];
                    [blit fillBuffer:la_conv_st[l] range:NSMakeRange(0, la_conv_st[l].length) value:0];
                }
            }
            [blit fillBuffer:b_ple_conv_st range:NSMakeRange(0, b_ple_conv_st.length) value:0];
            [blit endEncoding];
            [wcb commit];
            [wcb waitUntilCompleted];
            *(int*)b_pos.contents = 0;
        }

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        size_t total_active_gpu_bytes = active_weight_bytes + kv_alloc_bytes + (vision.loaded ? 451000000ULL : 0ULL);
        fprintf(stderr, "[VortexQ Metal Qwen4-35B-A3B] Loaded in %.2fs | Active GPU alloc: %.2f GiB (slots=%d x ctx=%d INT4 KV%s%s)\n",
                load_s, (double)total_active_gpu_bytes / (1024.0*1024.0*1024.0),
                num_slots, max_ctx, vision.loaded ? " + Vision" : "", ssd_stream ? " + SSD-Stream" : "");

        // Optional image encoding
        id<MTLBuffer> b_vis_embeds = nil;
        int num_vis_tokens = 0;
        if (!image_path.empty()) {
            if (!vision.loaded) { fprintf(stderr, "Error: --image requires --vision <file.vxv>\n"); return 1; }
            auto t_v0 = std::chrono::steady_clock::now();
            b_vis_embeds = vision.encode_image(dev, queue, image_path, max_edge, &num_vis_tokens);
            if (!b_vis_embeds) return 1;
            double v_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_v0).count() * 1000.0;
            fprintf(stderr, "[VortexQ Metal Vision] Forward pass: %.1f ms\n", v_ms);
        }

        // Format prompt (Qwen4 ChatML + optional vision tokens)
        std::vector<int> prompt_ids, vis_map;
        int im_start = tok.special_id("<|im_start|>"), im_end = tok.special_id("<|im_end|>");
        int vis_start = 248053, vis_end = 248054, img_pad = 248056;
        auto push_tok = [&](int id, int vidx = -1) { prompt_ids.push_back(id); vis_map.push_back(vidx); };
        auto push_str = [&](const std::string& s) { for (int id : tok.encode(s)) push_tok(id, -1); };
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

        int64_t eos = (int64_t)hdr.eos_token_id;
        int64_t hist[3] = {eos, eos, eos};
        auto fill_ple_into = [&](int tid, uint16_t* dst_all) {
            if (hist[0] == eos) { hist[2] = eos; hist[1] = eos; }
            else { hist[2] = hist[1]; hist[1] = hist[0]; }
            hist[0] = (int64_t)tid;
            int64_t mixed2 = (hist[0] * ple_mult[0]) ^ (hist[1] * ple_mult[1]);
            int64_t mixed3 = mixed2 ^ (hist[2] * ple_mult[2]);
            dispatch_apply(16, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
                int64_t mixed = (idx < 8) ? mixed2 : mixed3;
                int64_t vs = ple_vs[idx];
                int64_t rem = mixed % vs;
                if (rem < 0) rem += vs;
                int64_t row_id = rem + ple_vo[idx];
                const uint8_t* rp = ng_rows + (size_t)row_id * 68;
                __fp16 sc_h; memcpy(&sc_h, rp + 64, 2);
                float sc = (float)sc_h;
                __fp16* dst = (__fp16*)(dst_all + idx * 128);
                for (int j = 0; j < 64; ++j) {
                    uint8_t byte = rp[j];
                    dst[2 * j] = (__fp16)(((float)(byte & 0xF) - 7.5f) * sc);
                    dst[2 * j + 1] = (__fp16)(((float)(byte >> 4) - 7.5f) * sc);
                }
            });
        };

        // Encode a range of layers for one token forward pass onto an active concurrent compute encoder.
        // Splitting into cb0 (embed + L0) and cb1 (L1..39 + lm_head) lets CPU run fill_ple_into in parallel with cb0!
        auto encode_token_range = [&](id<MTLComputeCommandEncoder> enc,
                                      id<MTLBuffer> tok_buf, size_t tok_off,
                                      id<MTLBuffer> pos_buf, size_t pos_off,
                                      id<MTLBuffer> ple_buf, size_t ple_off,
                                      int vidx, bool do_embed, uint32_t l_start, uint32_t l_end, bool need_logits,
                                      MetalLayerPhase phase = PHASE_FULL) {
            auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            auto enc_vq4_h_x = [&](const QMatSlice& w, id<MTLBuffer> xh4_b, id<MTLBuffer> out_b) {
                GemvParams gp{w.rows, w.cols, 1.0f, 0};
                uint32_t bqt = w.qtype & ~TYPE_U8_BIT;
                if (bqt == TYPE_Q8) {
                    [enc setComputePipelineState:pso_q8_h];
                    [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                    [enc setBuffer:w.buf offset:w.i0_off atIndex:1];
                    [enc setBuffer:xh4_b offset:0 atIndex:2];
                    [enc setBuffer:out_b offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    int n_tg = (w.cols == 256) ? ((w.rows + 31) / 32) : ((w.rows + 15) / 16);
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
                if (bqt == TYPE_BF16) {
                    [enc setComputePipelineState:pso_bf16_h];
                    [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                    [enc setBuffer:xh4_b offset:0 atIndex:1];
                    [enc setBuffer:out_b offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    int n_tg = (w.cols == 256) ? ((w.rows + 31) / 32) : ((w.rows + 15) / 16);
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
                if (bqt == TYPE_VQ6) {
                    [enc setComputePipelineState:pso_vq6_h];
                    [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                    [enc setBuffer:w.buf offset:w.s1_off atIndex:1];
                    [enc setBuffer:w.buf offset:w.s2_off atIndex:2];
                    [enc setBuffer:w.buf offset:w.i0_off atIndex:3];
                    [enc setBuffer:w.buf offset:w.i1_off atIndex:4];
                    [enc setBuffer:w.buf offset:w.i2_off atIndex:5];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:6];
                    [enc setBuffer:xh4_b offset:0 atIndex:7];
                    [enc setBuffer:out_b offset:0 atIndex:8];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    int n_tg = (w.cols == 256) ? ((w.rows + 31) / 32) : ((w.rows + 15) / 16);
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
                [enc setComputePipelineState:pso_vq4_h];
                [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                [enc setBuffer:w.buf offset:w.s1_off atIndex:1];
                [enc setBuffer:w.buf offset:w.i0_off atIndex:2];
                [enc setBuffer:w.buf offset:w.i1_off atIndex:3];
                [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                [enc setBuffer:xh4_b offset:0 atIndex:5];
                [enc setBuffer:out_b offset:0 atIndex:6];
                [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                int n_tg = (w.cols == 256 || w.rows >= 2048) ? ((w.rows + 63) / 64) :
                           (w.rows <= 512) ? ((w.rows + 7) / 8) : ((w.rows + 15) / 16);
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            auto enc_vq4_h = [&](const QMatSlice& w, id<MTLBuffer> out_b) { enc_vq4_h_x(w, b_x_h4, out_b); };
            auto enc_vq4_dual512 = [&](const QMatSlice& wa, const QMatSlice& wb, id<MTLBuffer> oa, id<MTLBuffer> ob) {
                if ((wa.qtype & ~TYPE_U8_BIT) != TYPE_VQ4 || (wb.qtype & ~TYPE_U8_BIT) != TYPE_VQ4) {
                    enc_vq4_h(wa, oa);
                    enc_vq4_h(wb, ob);
                    return;
                }
                [enc setComputePipelineState:pso_vq4_dual512];
                [enc setBuffer:wa.buf offset:wa.s0_off atIndex:0];
                [enc setBuffer:wa.buf offset:wa.s1_off atIndex:1];
                [enc setBuffer:wa.buf offset:wa.i0_off atIndex:2];
                [enc setBuffer:wa.buf offset:wa.i1_off atIndex:3];
                [enc setBuffer:wb.buf offset:wb.s0_off atIndex:4];
                [enc setBuffer:wb.buf offset:wb.s1_off atIndex:5];
                [enc setBuffer:wb.buf offset:wb.i0_off atIndex:6];
                [enc setBuffer:wb.buf offset:wb.i1_off atIndex:7];
                [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:8];
                [enc setBuffer:b_x_h4 offset:0 atIndex:9];
                [enc setBuffer:oa offset:0 atIndex:10];
                [enc setBuffer:ob offset:0 atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            auto enc_rht = [&](id<MTLBuffer> xin, size_t x_off, int K) {
                [enc setComputePipelineState:pso_rht];
                [enc setBuffer:xin offset:x_off atIndex:0];
                [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(K / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            };
            auto enc_gnorm = [&](id<MTLBuffer> xin, VxqRef woff, id<MTLBuffer> xout) {
                NormParams np{Q4_H, hdr.rms_norm_eps};
                [enc setComputePipelineState:pso_gnorm];
                [enc setBuffer:xin offset:0 atIndex:0];
                [enc setBuffer:woff.buf offset:woff.off atIndex:1];
                [enc setBuffer:xout offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            auto enc_fp16 = [&](int M, int K, VxqRef woff, id<MTLBuffer> xin, id<MTLBuffer> xout, size_t out_off = 0) {
                GemvParams gp{M, K, 1.0f, 0};
                [enc setComputePipelineState:pso_fp16];
                [enc setBuffer:woff.buf offset:woff.off atIndex:0];
                [enc setBuffer:xin offset:0 atIndex:1];
                [enc setBuffer:xout offset:out_off atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            // HC mixer body (assumes b_hn & b_x_h4 already produced by gnorm_rht or fused add+gnorm_rht!)
            auto enc_hc_mix_after_gnorm = [&](const HCSlices& hc, bool compute_inj) {
                uint32_t dqt = hc.down.qtype & ~TYPE_U8_BIT;
                uint32_t uqt = hc.up.qtype & ~TYPE_U8_BIT;
                // hc.down + hc_injw run CONCURRENTLY!
                if (dqt == TYPE_VQ4 && uqt == TYPE_VQ4) {
                    GemvParams gp{hc.down.rows, hc.down.cols, 1.0f, 0};
                    [enc setComputePipelineState:pso_vq4_sk4];
                    [enc setBuffer:hc.down.buf offset:hc.down.s0_off atIndex:0];
                    [enc setBuffer:hc.down.buf offset:hc.down.s1_off atIndex:1];
                    [enc setBuffer:hc.down.buf offset:hc.down.i0_off atIndex:2];
                    [enc setBuffer:hc.down.buf offset:hc.down.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:5];
                    [enc setBuffer:b_hc_down_part offset:0 atIndex:6];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((hc.down.rows + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (dqt == TYPE_Q8 && uqt == TYPE_Q8) {
                    GemvParams gp{hc.down.rows, hc.down.cols, 1.0f, 0};
                    [enc setComputePipelineState:pso_q8_sk4];
                    [enc setBuffer:hc.down.buf offset:hc.down.s0_off atIndex:0];
                    [enc setBuffer:hc.down.buf offset:hc.down.i0_off atIndex:1];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                    [enc setBuffer:b_hc_down_part offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((hc.down.rows + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    enc_vq4_h(hc.down, b_hc_down);
                }
                if (compute_inj) {
                    [enc setComputePipelineState:pso_hc_injw];
                    [enc setBuffer:b_hn offset:0 atIndex:0];
                    [enc setBuffer:hc.inj_off.buf offset:hc.inj_off.off atIndex:1];
                    [enc setBuffer:b_inj offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
                if (dqt == TYPE_VQ4 && uqt == TYPE_VQ4) {
                    GemvParams gp{hc.up.rows, hc.up.cols, 1.0f, 0};
                    [enc setComputePipelineState:pso_hc_up_fused_sk8];
                    [enc setBuffer:hc.up.buf offset:hc.up.s0_off atIndex:0];
                    [enc setBuffer:hc.up.buf offset:hc.up.s1_off atIndex:1];
                    [enc setBuffer:hc.up.buf offset:hc.up.i0_off atIndex:2];
                    [enc setBuffer:hc.up.buf offset:hc.up.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:b_hc_down_part offset:0 atIndex:5];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:6];
                    [enc setBuffer:b_hc_up offset:0 atIndex:7];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((hc.up.rows + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (dqt == TYPE_Q8 && uqt == TYPE_Q8) {
                    GemvParams gp{hc.up.rows, hc.up.cols, 1.0f, 0};
                    [enc setComputePipelineState:pso_q8_hc_up_fused_sk8];
                    [enc setBuffer:hc.up.buf offset:hc.up.s0_off atIndex:0];
                    [enc setBuffer:hc.up.buf offset:hc.up.i0_off atIndex:1];
                    [enc setBuffer:b_hc_down_part offset:0 atIndex:2];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:3];
                    [enc setBuffer:b_hc_up offset:0 atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((hc.up.rows + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_hc_silu];
                    [enc setBuffer:b_hc_down offset:0 atIndex:0];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier();
                    enc_vq4_h(hc.up, b_hc_up);
                }
                barrier();
                [enc setComputePipelineState:pso_hc_mix_rht];
                [enc setBuffer:b_hn offset:0 atIndex:0];
                [enc setBuffer:b_hc_up offset:0 atIndex:1];
                [enc setBuffer:vxq_buf offset:signs_off atIndex:2];
                [enc setBuffer:b_x offset:0 atIndex:3];
                [enc setBuffer:b_x_h4 offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();
            };
            auto enc_hc_mix = [&](const HCSlices& hc, bool compute_inj) {
                {
                    NormParams np{Q4_H, hdr.rms_norm_eps};
                    [enc setComputePipelineState:pso_gnorm_rht];
                    [enc setBuffer:b_hc offset:0 atIndex:0];
                    [enc setBuffer:hc.norm_off.buf offset:hc.norm_off.off atIndex:1];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:2];
                    [enc setBuffer:b_hn offset:0 atIndex:3];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:4];
                    [enc setBytes:&np length:sizeof(np) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
                enc_hc_mix_after_gnorm(hc, compute_inj);
            };

            // 1. Embed or Vision Inject
            if (do_embed) {
                if (vidx >= 0) {
                    [enc setComputePipelineState:pso_vis_emb];
                    [enc setBuffer:b_vis_embeds offset:(size_t)vidx * Q4_H * 2 atIndex:0];
                    [enc setBuffer:b_hc offset:0 atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if ((d_embed.qtype & ~TYPE_U8_BIT) == TYPE_BF16) {
                    [enc setComputePipelineState:pso_embed_bf16];
                    [enc setBuffer:tok_buf offset:tok_off atIndex:0];
                    [enc setBuffer:d_embed.buf offset:d_embed.s0_off atIndex:1];
                    [enc setBuffer:b_hc offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else if ((d_embed.qtype & ~TYPE_U8_BIT) == TYPE_Q8) {
                    [enc setComputePipelineState:pso_embed_q8];
                    [enc setBuffer:tok_buf offset:tok_off atIndex:0];
                    [enc setBuffer:d_embed.buf offset:d_embed.s0_off atIndex:1];
                    [enc setBuffer:d_embed.buf offset:d_embed.i0_off atIndex:2];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:3];
                    [enc setBuffer:b_hc offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else if ((d_embed.qtype & ~TYPE_U8_BIT) == TYPE_VQ6) {
                    [enc setComputePipelineState:pso_embed_vq6];
                    [enc setBuffer:tok_buf offset:tok_off atIndex:0];
                    [enc setBuffer:d_embed.buf offset:d_embed.s0_off atIndex:1];
                    [enc setBuffer:d_embed.buf offset:d_embed.s1_off atIndex:2];
                    [enc setBuffer:d_embed.buf offset:d_embed.s2_off atIndex:3];
                    [enc setBuffer:d_embed.buf offset:d_embed.i0_off atIndex:4];
                    [enc setBuffer:d_embed.buf offset:d_embed.i1_off atIndex:5];
                    [enc setBuffer:d_embed.buf offset:d_embed.i2_off atIndex:6];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:7];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:8];
                    [enc setBuffer:b_hc offset:0 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else if ((d_embed.qtype & ~TYPE_U8_BIT) == TYPE_VQ4) {
                    [enc setComputePipelineState:pso_embed_vq4];
                    [enc setBuffer:tok_buf offset:tok_off atIndex:0];
                    [enc setBuffer:d_embed.buf offset:d_embed.s0_off atIndex:1];
                    [enc setBuffer:d_embed.buf offset:d_embed.s1_off atIndex:2];
                    [enc setBuffer:d_embed.buf offset:d_embed.i0_off atIndex:3];
                    [enc setBuffer:d_embed.buf offset:d_embed.i1_off atIndex:4];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:5];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:6];
                    [enc setBuffer:b_hc offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_embed];
                    [enc setBuffer:tok_buf offset:tok_off atIndex:0];
                    [enc setBuffer:d_embed.buf offset:d_embed.s0_off atIndex:1];
                    [enc setBuffer:d_embed.buf offset:d_embed.i0_off atIndex:2];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:4];
                    [enc setBuffer:b_hc offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                barrier();
            }

            // 2. Layers [l_start, l_end)
            for (uint32_t l = l_start; l < l_end; ++l) {
                const auto& lw = layers[l];
                if (phase != PHASE_POST_MOE) {
                if (l == 1) {
                    enc_rht(ple_buf, ple_off, Q4_H);
                    enc_gnorm(b_hc, ple_nq, b_ple_qn);
                    barrier();
                    enc_vq4_h(ple_kp, b_ple_k);
                    enc_vq4_h(ple_vp, b_ple_v);
                    barrier();
                    enc_gnorm(b_ple_k, ple_nk, b_ple_kn);
                    barrier();
                    [enc setComputePipelineState:pso_ple_gate];
                    [enc setBuffer:b_ple_kn offset:0 atIndex:0];
                    [enc setBuffer:b_ple_qn offset:0 atIndex:1];
                    [enc setBuffer:b_ple_v offset:0 atIndex:2];
                    [enc setBuffer:b_ple_gv offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    enc_gnorm(b_ple_gv, ple_nc, b_ple_gvn);
                    barrier();
                    [enc setComputePipelineState:pso_ple_conv];
                    [enc setBuffer:b_hc offset:0 atIndex:0];
                    [enc setBuffer:b_ple_gv offset:0 atIndex:1];
                    [enc setBuffer:b_ple_gvn offset:0 atIndex:2];
                    [enc setBuffer:ple_cw.buf offset:ple_cw.off atIndex:3];
                    [enc setBuffer:b_ple_conv_st offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HCH / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }

                // Attention HC (for l >= 2, ahc.gnorm_rht was already fused into layer l-1's moe_comb_hc!)
                if (l < 2) enc_hc_mix(lw.ahc, true);
                else enc_hc_mix_after_gnorm(lw.ahc, true);
                if (!lw.is_full_attn) {
                    // Wave 1: la_qkv (128 TGs) + la_z (64 TGs) + la_in_a (4 TGs) + la_in_b (4 TGs) = 200 TGs (10x20 cores!)
                    enc_vq4_h(lw.la_qkv, b_qkv_raw);
                    enc_vq4_h(lw.la_z, b_z);
                    enc_fp16(Q4_LA_VH, Q4_H, lw.la_in_a, b_x, b_ab, 0);
                    enc_fp16(Q4_LA_VH, Q4_H, lw.la_in_b, b_x, b_ab, 32 * 4);
                    barrier();
                    // Wave 2: Fused Conv1D(4-slot ring)+SiLU + Split-4 GDR (128 TGs, eliminates 30 la_conv launches + barriers!)
                    [enc setComputePipelineState:pso_gdr_s4_conv];
                    [enc setBuffer:b_qkv_raw offset:0 atIndex:0];
                    [enc setBuffer:lw.la_conv1d.buf offset:lw.la_conv1d.off atIndex:1];
                    [enc setBuffer:la_conv_st[l] offset:0 atIndex:2];
                    [enc setBuffer:pos_buf offset:pos_off atIndex:3];
                    [enc setBuffer:b_ab offset:0 atIndex:4];
                    [enc setBuffer:lw.la_A_log.buf offset:lw.la_A_log.off atIndex:5];
                    [enc setBuffer:lw.la_dt_bias.buf offset:lw.la_dt_bias.off atIndex:6];
                    [enc setBuffer:la_state[l] offset:0 atIndex:7];
                    [enc setBuffer:b_la_o_raw offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_LA_VH, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();
                    [enc setComputePipelineState:pso_gdr_ng_rht];
                    [enc setBuffer:b_la_o_raw offset:0 atIndex:0];
                    [enc setBuffer:b_z offset:0 atIndex:1];
                    [enc setBuffer:lw.la_norm.buf offset:lw.la_norm.off atIndex:2];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:3];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:4];
                    [enc setBytes:&hdr.rms_norm_eps length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_LA_V / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier();
                    enc_vq4_h(lw.la_out, b_y);
                    barrier();
                } else {
                    // ALL 3 Q/K/V projections run CONCURRENTLY (sa_wk+sa_wv fused into 1 dual512 launch)!
                    enc_vq4_h(lw.sa_wq, b_sa_qg);
                    enc_vq4_dual512(lw.sa_wk, lw.sa_wv, b_sa_k, b_sa_v);
                    barrier();
                    // Fused split_qg + head_rmsnorm(q, k) + RoPE(q, k) + INT4 KV quant/store (1 launch, 1 barrier!)
                    NormParams np_h{256, hdr.rms_norm_eps};
                    [enc setComputePipelineState:pso_sa_pre_attn];
                    [enc setBuffer:b_sa_qg offset:0 atIndex:0];
                    [enc setBuffer:b_sa_q offset:0 atIndex:1];
                    [enc setBuffer:b_sa_g offset:0 atIndex:2];
                    [enc setBuffer:b_sa_k offset:0 atIndex:3];
                    [enc setBuffer:b_sa_v offset:0 atIndex:4];
                    [enc setBuffer:lw.sa_q_norm.buf offset:lw.sa_q_norm.off atIndex:5];
                    [enc setBuffer:lw.sa_k_norm.buf offset:lw.sa_k_norm.off atIndex:6];
                    [enc setBuffer:sa_k_q[l] offset:0 atIndex:7];
                    [enc setBuffer:sa_k_s[l] offset:0 atIndex:8];
                    [enc setBuffer:sa_v_q[l] offset:0 atIndex:9];
                    [enc setBuffer:sa_v_s[l] offset:0 atIndex:10];
                    [enc setBuffer:pos_buf offset:pos_off atIndex:11];
                    [enc setBytes:&np_h length:sizeof(np_h) atIndex:12];
                    [enc setBytes:&hdr.rope_theta length:4 atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_SA_NH + Q4_SA_NKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    [enc setComputePipelineState:pso_fd_split];
                    [enc setBuffer:b_sa_q offset:0 atIndex:0];
                    [enc setBuffer:sa_k_q[l] offset:0 atIndex:1];
                    [enc setBuffer:sa_k_s[l] offset:0 atIndex:2];
                    [enc setBuffer:sa_v_q[l] offset:0 atIndex:3];
                    [enc setBuffer:sa_v_s[l] offset:0 atIndex:4];
                    [enc setBuffer:pos_buf offset:pos_off atIndex:5];
                    [enc setBuffer:b_fd_acc offset:0 atIndex:6];
                    [enc setBuffer:b_fd_m offset:0 atIndex:7];
                    [enc setBuffer:b_fd_l offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_SA_NH, Q4_FLASH_SPLITS, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier();
                    [enc setComputePipelineState:pso_fd_red_rht];
                    [enc setBuffer:b_sa_g offset:0 atIndex:0];
                    [enc setBuffer:b_fd_acc offset:0 atIndex:1];
                    [enc setBuffer:b_fd_m offset:0 atIndex:2];
                    [enc setBuffer:b_fd_l offset:0 atIndex:3];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:4];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_SA_NH, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier();
                    enc_vq4_h(lw.sa_wo, b_y);
                    barrier();
                }
                // Fused hc_add + mhc.gnorm_rht (eliminates 40 hc_add launches + 40 barriers!)
                {
                    NormParams np{Q4_H, hdr.rms_norm_eps};
                    [enc setComputePipelineState:pso_hc_add_gnorm_rht];
                    [enc setBuffer:b_hc offset:0 atIndex:0];
                    [enc setBuffer:b_y offset:0 atIndex:1];
                    [enc setBuffer:b_inj offset:0 atIndex:2];
                    [enc setBuffer:lw.mhc.norm_off.buf offset:lw.mhc.norm_off.off atIndex:3];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:4];
                    [enc setBuffer:b_hn offset:0 atIndex:5];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:6];
                    [enc setBytes:&np length:sizeof(np) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();

                // MLP HC body (gnorm_rht already done above!) + 256-Expert MoE + Shared Expert
                enc_hc_mix_after_gnorm(lw.mhc, true);

                // Zero-bubble MoE concurrent schedule (hides ALL 40 router & sh_gate waves + fuses sh_swi into sh_d!):
                // Wave 1: moe_gate (32 TGs) + sh_gate (1 TG) + moe_sh_g (64 TGs) = 97 TGs!
                enc_fp16(Q4_E, Q4_H, lw.moe_gate, b_x, b_router);
                enc_fp16(1, Q4_H, lw.moe_sh_gate, b_x, b_sh_gl);
                enc_vq4_h(lw.moe_sh_g, b_sh_g);
                barrier();

                // Wave 2: router (1 TG) + moe_sh_u (64 TGs) -> router 100% hidden!
                [enc setComputePipelineState:pso_router];
                [enc setBuffer:b_router offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_w offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                enc_vq4_h(lw.moe_sh_u, b_sh_u);
                barrier();
                } // end if (phase != PHASE_POST_MOE)
                if (phase == PHASE_PRE_MOE) continue;

                auto enc_moe = [&](const QMatSlice& w, int M, int K, int per_slot, id<MTLBuffer> xh4, id<MTLBuffer> out_b) {
                    GemvParams gp{M, K, 1.0f, per_slot};
                    int u8 = (w.qtype & TYPE_U8_BIT) ? 1 : 0;
                    uint32_t bqt = w.qtype & ~TYPE_U8_BIT;
                    if (bqt == TYPE_VQ15) {
                        [enc setComputePipelineState:(K == 512) ? pso_moe_vq15_k512[u8] : pso_moe_vq15[u8]];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:1];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:2];
                        [enc setBuffer:w.buf offset:w.i1_off atIndex:3];
                        [enc setBuffer:vxq_buf offset:cb8_h4_off atIndex:4];
                        [enc setBuffer:xh4 offset:0 atIndex:5];
                        [enc setBuffer:out_b offset:0 atIndex:6];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                        [enc setBuffer:w.buf offset:w.s0_u8_off atIndex:8];
                    } else if (bqt == TYPE_MOE_MIXED) {
                        [enc setComputePipelineState:pso_moe_mixed_gu];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:1];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:2];
                        [enc setBuffer:vxq_buf offset:cb8_h4_off atIndex:3];
                        [enc setBuffer:xh4 offset:0 atIndex:4];
                        [enc setBuffer:out_b offset:0 atIndex:5];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                    } else if (bqt == TYPE_VQ4) {
                        [enc setComputePipelineState:pso_moe_vq4[u8]];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:1];
                        [enc setBuffer:w.buf offset:w.s1_off atIndex:2];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:3];
                        [enc setBuffer:w.buf offset:w.i1_off atIndex:4];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:5];
                        [enc setBuffer:xh4 offset:0 atIndex:6];
                        [enc setBuffer:out_b offset:0 atIndex:7];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                        [enc setBuffer:w.buf offset:w.s0_u8_off atIndex:9];
                        [enc setBuffer:w.buf offset:w.s1_u8_off atIndex:10];
                    } else {
                        [enc setComputePipelineState:pso_moe_vq2[u8]];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:1];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:2];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:3];
                        [enc setBuffer:xh4 offset:0 atIndex:4];
                        [enc setBuffer:out_b offset:0 atIndex:5];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                        [enc setBuffer:w.buf offset:w.s0_u8_off atIndex:7];
                    }
                    int n_tg;
                    if (bqt == TYPE_VQ15) {
                        n_tg = (K == 512) ? ((M + 31) / 32) : ((M + 15) / 16);
                    } else if (bqt == TYPE_MOE_MIXED) {
                        n_tg = (M + 15) / 16;
                    } else if (bqt == TYPE_VQ4) {
                        n_tg = (M + 31) / 32;
                    } else {
                        n_tg = (K == 512) ? ((M + 63) / 64) : ((M + 31) / 32);
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, Q4_TOPK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                };
                // Wave 3: moe_gu (256 TGs)
                enc_moe(lw.moe_gu, 2 * Q4_MOE_I, Q4_H, 0, b_x_h4, b_exp_gu);
                barrier();
                // Wave 4: moe_dn_fused (VQ2=256 TGs, VQ4/MIXED=512 TGs) + fused sh_swi+moe_sh_d (64 TGs) CONCURRENTLY!
                {
                    uint32_t dn_bqt = lw.moe_dn.qtype & ~TYPE_U8_BIT;
                    int dn_u8 = (lw.moe_dn.qtype & TYPE_U8_BIT) ? 1 : 0;
                    if (dn_bqt == TYPE_VQ2 || dn_bqt == TYPE_VQ4 || dn_bqt == TYPE_MOE_MIXED) {
                        GemvParams gp{Q4_H, Q4_MOE_I, 1.0f, 1};
                        int dn_ntg = (dn_bqt == TYPE_VQ2) ? ((Q4_H + 63) / 64) : ((Q4_H + 31) / 32);
                        if (dn_bqt == TYPE_MOE_MIXED) {
                            [enc setComputePipelineState:pso_moe_mixed_dn_swi];
                            [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                            [enc setBuffer:lw.moe_dn.buf offset:lw.moe_dn.s0_off atIndex:1];
                            [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:2];
                            [enc setBuffer:vxq_buf offset:cb8_h4_off atIndex:3];
                            [enc setBuffer:b_exp_gu offset:0 atIndex:4];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:5];
                            [enc setBuffer:b_exp_out offset:0 atIndex:6];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                        } else if (dn_bqt == TYPE_VQ2) {
                            [enc setComputePipelineState:pso_moe_vq2_dn_swi[dn_u8]];
                            [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                            [enc setBuffer:lw.moe_dn.buf offset:lw.moe_dn.s0_off atIndex:1];
                            [enc setBuffer:lw.moe_dn.buf offset:lw.moe_dn.i0_off atIndex:2];
                            [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:3];
                            [enc setBuffer:b_exp_gu offset:0 atIndex:4];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:5];
                            [enc setBuffer:b_exp_out offset:0 atIndex:6];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                            [enc setBuffer:lw.moe_dn.buf offset:lw.moe_dn.s0_u8_off atIndex:8];
                        } else {
                            [enc setComputePipelineState:pso_moe_vq4_dn_swi[dn_u8]];
                            [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                            [enc setBuffer:lw.moe_dn.buf offset:lw.moe_dn.s0_off atIndex:1];
                            [enc setBuffer:lw.moe_dn.buf offset:lw.moe_dn.s1_off atIndex:2];
                            [enc setBuffer:lw.moe_dn.buf offset:lw.moe_dn.i0_off atIndex:3];
                            [enc setBuffer:lw.moe_dn.buf offset:lw.moe_dn.i1_off atIndex:4];
                            [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:5];
                            [enc setBuffer:b_exp_gu offset:0 atIndex:6];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:7];
                            [enc setBuffer:b_exp_out offset:0 atIndex:8];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                            [enc setBuffer:lw.moe_dn.buf offset:lw.moe_dn.s0_u8_off atIndex:10];
                            [enc setBuffer:lw.moe_dn.buf offset:lw.moe_dn.s1_u8_off atIndex:11];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(dn_ntg, Q4_TOPK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        uint32_t sh_qt = lw.moe_sh_d.qtype & ~TYPE_U8_BIT;
                        if (sh_qt == TYPE_VQ4) {
                            [enc setComputePipelineState:pso_sh_d_fused_swi];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.s0_off atIndex:0];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.s1_off atIndex:1];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.i0_off atIndex:2];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.i1_off atIndex:3];
                            [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                            [enc setBuffer:b_sh_g offset:0 atIndex:5];
                            [enc setBuffer:b_sh_u offset:0 atIndex:6];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:7];
                            [enc setBuffer:b_sh_o offset:0 atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else if (sh_qt == TYPE_Q8) {
                            [enc setComputePipelineState:pso_q8_sh_d_fused_swi];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.s0_off atIndex:0];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.i0_off atIndex:1];
                            [enc setBuffer:b_sh_g offset:0 atIndex:2];
                            [enc setBuffer:b_sh_u offset:0 atIndex:3];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:4];
                            [enc setBuffer:b_sh_o offset:0 atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            [enc setComputePipelineState:pso_sh_swi];
                            [enc setBuffer:b_sh_g offset:0 atIndex:0];
                            [enc setBuffer:b_sh_u offset:0 atIndex:1];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:2];
                            [enc setBuffer:b_x_h4 offset:0 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            barrier();
                            enc_vq4_h(lw.moe_sh_d, b_sh_o);
                        }
                    } else {
                        [enc setComputePipelineState:pso_moe_swi];
                        [enc setBuffer:b_exp_gu offset:0 atIndex:0];
                        [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                        [enc setBuffer:b_exp_mid_h4 offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(2, Q4_TOPK, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        uint32_t sh_qt = lw.moe_sh_d.qtype & ~TYPE_U8_BIT;
                        if (sh_qt == TYPE_VQ4) {
                            [enc setComputePipelineState:pso_sh_d_fused_swi];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.s0_off atIndex:0];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.s1_off atIndex:1];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.i0_off atIndex:2];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.i1_off atIndex:3];
                            [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                            [enc setBuffer:b_sh_g offset:0 atIndex:5];
                            [enc setBuffer:b_sh_u offset:0 atIndex:6];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:7];
                            [enc setBuffer:b_sh_o offset:0 atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            barrier();
                            enc_moe(lw.moe_dn, Q4_H, Q4_MOE_I, 1, b_exp_mid_h4, b_exp_out);
                        } else if (sh_qt == TYPE_Q8) {
                            [enc setComputePipelineState:pso_q8_sh_d_fused_swi];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.s0_off atIndex:0];
                            [enc setBuffer:lw.moe_sh_d.buf offset:lw.moe_sh_d.i0_off atIndex:1];
                            [enc setBuffer:b_sh_g offset:0 atIndex:2];
                            [enc setBuffer:b_sh_u offset:0 atIndex:3];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:4];
                            [enc setBuffer:b_sh_o offset:0 atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            barrier();
                            enc_moe(lw.moe_dn, Q4_H, Q4_MOE_I, 1, b_exp_mid_h4, b_exp_out);
                        } else {
                            [enc setComputePipelineState:pso_sh_swi];
                            [enc setBuffer:b_sh_g offset:0 atIndex:0];
                            [enc setBuffer:b_sh_u offset:0 atIndex:1];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:2];
                            [enc setBuffer:b_x_h4 offset:0 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            barrier();
                            enc_vq4_h(lw.moe_sh_d, b_sh_o);
                            enc_moe(lw.moe_dn, Q4_H, Q4_MOE_I, 1, b_exp_mid_h4, b_exp_out);
                        }
                    }
                }
                barrier();
                if (l == 0 || (l + 1 == hdr.num_layers && !need_logits)) {
                    [enc setComputePipelineState:pso_moe_comb_hc];
                    [enc setBuffer:b_exp_out offset:0 atIndex:0];
                    [enc setBuffer:b_topk_w offset:0 atIndex:1];
                    [enc setBuffer:b_sh_o offset:0 atIndex:2];
                    [enc setBuffer:b_sh_gl offset:0 atIndex:3];
                    [enc setBuffer:b_inj offset:0 atIndex:4];
                    [enc setBuffer:b_hc offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    VxqRef next_norm_off = (l + 1 < hdr.num_layers) ? layers[l + 1].ahc.norm_off : final_hc.norm_off;
                    NormParams np{Q4_H, hdr.rms_norm_eps};
                    [enc setComputePipelineState:pso_moe_comb_hc_gnorm_rht];
                    [enc setBuffer:b_exp_out offset:0 atIndex:0];
                    [enc setBuffer:b_topk_w offset:0 atIndex:1];
                    [enc setBuffer:b_sh_o offset:0 atIndex:2];
                    [enc setBuffer:b_sh_gl offset:0 atIndex:3];
                    [enc setBuffer:b_inj offset:0 atIndex:4];
                    [enc setBuffer:b_hc offset:0 atIndex:5];
                    [enc setBuffer:next_norm_off.buf offset:next_norm_off.off atIndex:6];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:7];
                    [enc setBuffer:b_hn offset:0 atIndex:8];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:9];
                    [enc setBytes:&np length:sizeof(np) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
            }

            // 3. Final HC (gnorm_rht already fused into L39 moe_comb_hc!) + Fused LM Head + Argmax
            if (need_logits && phase != PHASE_PRE_MOE) {
                enc_hc_mix_after_gnorm(final_hc, false);
                GemvParams gp{V, Q4_H, 1.0f, 0};
                uint32_t lm_qt = d_lm_head.qtype & ~TYPE_U8_BIT;
                if (lm_qt == TYPE_Q8) {
                    [enc setComputePipelineState:pso_lmhead_q8_am1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:1];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                    [enc setBuffer:b_am_val offset:0 atIndex:3];
                    [enc setBuffer:b_am_idx offset:0 atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                } else if (lm_qt == TYPE_BF16) {
                    [enc setComputePipelineState:pso_lmhead_bf16_am1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:1];
                    [enc setBuffer:b_am_val offset:0 atIndex:2];
                    [enc setBuffer:b_am_idx offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                } else if (lm_qt == TYPE_VQ6) {
                    [enc setComputePipelineState:pso_lmhead_vq6_am1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s1_off atIndex:1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s2_off atIndex:2];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:3];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i1_off atIndex:4];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i2_off atIndex:5];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:6];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:7];
                    [enc setBuffer:b_am_val offset:0 atIndex:8];
                    [enc setBuffer:b_am_idx offset:0 atIndex:9];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                } else {
                    [enc setComputePipelineState:pso_lmhead_am1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s1_off atIndex:1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:2];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:5];
                    [enc setBuffer:b_am_val offset:0 atIndex:6];
                    [enc setBuffer:b_am_idx offset:0 atIndex:7];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                }
                [enc dispatchThreadgroups:MTLSizeMake(Q4_LM_TGS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                [enc setComputePipelineState:pso_am2_256];
                [enc setBuffer:b_am_val offset:0 atIndex:0];
                [enc setBuffer:b_am_idx offset:0 atIndex:1];
                [enc setBuffer:b_token_id offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        };

        auto run_decode_token_ssd = [&](int tid, int cur_pos, int vidx = -1) -> int {
            id<MTLBuffer> tok_b = b_token_id;
            if (stream_embed_on && vidx < 0) {
                embed_streamer.fetch_row(0, tid);
                tok_b = embed_streamer.tok_zero;
            } else {
                *(int*)b_token_id.contents = tid;
            }
            *(int*)b_pos.contents = cur_pos;

            // Layer 0 pre-MoE overlaps with CPU PLE lookup!
            {
                id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_token_range(enc, tok_b, 0, b_pos, 0, b_ple_emb, 0, vidx, true, 0, 1, false, PHASE_PRE_MOE);
                [enc endEncoding];
                [cb commit];
                fill_ple_into(tid, (uint16_t*)b_ple_emb.contents);
                [cb waitUntilCompleted];
            }
            moe_cache.ensure_experts(0, (const int*)b_topk_ids.contents, Q4_TOPK);

            // Fuse [Layer l POST_MOE + Layer l+1 PRE_MOE] into 1 CB (41 CBs total instead of 80!)
            for (uint32_t l = 0; l + 1 < hdr.num_layers; ++l) {
                id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_token_range(enc, tok_b, 0, b_pos, 0, b_ple_emb, 0, -1, false, l, l + 1, false, PHASE_POST_MOE);
                encode_token_range(enc, tok_b, 0, b_pos, 0, b_ple_emb, 0, -1, false, l + 1, l + 2, false, PHASE_PRE_MOE);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                moe_cache.ensure_experts((int)(l + 1), (const int*)b_topk_ids.contents, Q4_TOPK);
            }

            // Final layer POST_MOE + final_hc + lm_head + argmax
            {
                uint32_t last_l = hdr.num_layers - 1;
                id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_token_range(enc, tok_b, 0, b_pos, 0, b_ple_emb, 0, -1, false, last_l, last_l + 1, true, PHASE_POST_MOE);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            return *(int*)b_token_id.contents;
        };

        auto pre_encode_decode_pair = [&](__strong id<MTLCommandBuffer>& out_cb0, __strong id<MTLCommandBuffer>& out_cb1) {
            id<MTLCommandBuffer> cb0 = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_token_range(enc0, b_token_id, 0, b_pos, 0, b_ple_emb, 0, -1, true, 0, 1, false);
            [enc0 endEncoding];
            id<MTLCommandBuffer> cb1 = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_token_range(enc1, b_token_id, 0, b_pos, 0, b_ple_emb, 0, -1, false, 1, hdr.num_layers, true);
            [enc1 endEncoding];
            out_cb0 = cb0;
            out_cb1 = cb1;
        };

        // Batched prefill chunk encoder (B <= Q4_PF_MAX_B):
        // Reads every dense VQ4/FP16 weight ONCE per B tokens, keeps DeltaNet & PLE conv states
        // in registers across all B tokens, and groups active MoE experts so each unique expert is read ONCE!
        auto encode_prefill_chunk = [&](id<MTLComputeCommandEncoder> enc,
                                        id<MTLBuffer> tok_buf, size_t tok_off,
                                        id<MTLBuffer> vmap_buf, size_t vmap_off,
                                        id<MTLBuffer> pos_buf, size_t pos_off,
                                        id<MTLBuffer> ple_buf, size_t ple_off,
                                        id<MTLBuffer> vis_buf,
                                        int B, bool need_logits, bool spec_mode = false,
                                        bool do_embed = true, uint32_t l_start = 0, uint32_t l_end = 0,
                                        MetalLayerPhase phase = PHASE_FULL) {
            if (l_end == 0) l_end = hdr.num_layers;
            auto enc_vq4_b = [&](const QMatSlice& w, id<MTLBuffer> out_b) {
                GemvParams gp{w.rows, w.cols, 1.0f, 0};
                uint32_t bqt = w.qtype & ~TYPE_U8_BIT;
                if (bqt == TYPE_Q8) {
                    [enc setComputePipelineState:pso_q8_b];
                    [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                    [enc setBuffer:w.buf offset:w.i0_off atIndex:1];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:2];
                    [enc setBuffer:out_b offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc setBytes:&B length:4 atIndex:5];
                    int n_tg = (w.cols == 256) ? ((w.rows + 31) / 32) : (w.cols == 512) ? ((w.rows + 15) / 16) : ((w.rows + 7) / 8);
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
                if (bqt == TYPE_BF16) {
                    [enc setComputePipelineState:pso_bf16_b];
                    [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:1];
                    [enc setBuffer:out_b offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc setBytes:&B length:4 atIndex:4];
                    int n_tg = (w.cols == 256) ? ((w.rows + 31) / 32) : (w.cols == 512) ? ((w.rows + 15) / 16) : ((w.rows + 7) / 8);
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
                if (bqt == TYPE_VQ6) {
                    [enc setComputePipelineState:pso_vq6_b];
                    [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                    [enc setBuffer:w.buf offset:w.s1_off atIndex:1];
                    [enc setBuffer:w.buf offset:w.s2_off atIndex:2];
                    [enc setBuffer:w.buf offset:w.i0_off atIndex:3];
                    [enc setBuffer:w.buf offset:w.i1_off atIndex:4];
                    [enc setBuffer:w.buf offset:w.i2_off atIndex:5];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:6];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:7];
                    [enc setBuffer:out_b offset:0 atIndex:8];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    [enc setBytes:&B length:4 atIndex:10];
                    int n_tg = (w.cols == 256) ? ((w.rows + 31) / 32) : (w.cols == 512) ? ((w.rows + 15) / 16) : ((w.rows + 7) / 8);
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
                if (!spec_mode && B >= 8 && w.rows >= 2048) {
                    [enc setComputePipelineState:pso_vq4_sgm_b];
                    [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                    [enc setBuffer:w.buf offset:w.s1_off atIndex:1];
                    [enc setBuffer:w.buf offset:w.i0_off atIndex:2];
                    [enc setBuffer:w.buf offset:w.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:5];
                    [enc setBuffer:out_b offset:0 atIndex:6];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                    [enc setBytes:&B length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_vq4_b];
                    [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                    [enc setBuffer:w.buf offset:w.s1_off atIndex:1];
                    [enc setBuffer:w.buf offset:w.i0_off atIndex:2];
                    [enc setBuffer:w.buf offset:w.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:5];
                    [enc setBuffer:out_b offset:0 atIndex:6];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                    [enc setBytes:&B length:4 atIndex:8];
                    int n_tg = (w.cols == 256) ? ((w.rows + 31) / 32) : (w.cols == 512) ? ((w.rows + 15) / 16) : ((w.rows + 7) / 8);
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            };
            auto enc_rht_b = [&](id<MTLBuffer> xin, size_t x_off, int K) {
                [enc setComputePipelineState:pso_rht_b];
                [enc setBuffer:xin offset:x_off atIndex:0];
                [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                [enc setBuffer:pf_x_h4 offset:0 atIndex:2];
                [enc setBytes:&K length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(K / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            };
            auto enc_gnorm_b = [&](id<MTLBuffer> xin, VxqRef woff, id<MTLBuffer> xout) {
                NormParams np{Q4_H, hdr.rms_norm_eps};
                [enc setComputePipelineState:pso_gnorm_b];
                [enc setBuffer:xin offset:0 atIndex:0];
                [enc setBuffer:woff.buf offset:woff.off atIndex:1];
                [enc setBuffer:xout offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            auto enc_fp16_b = [&](int M, int K, VxqRef woff, id<MTLBuffer> xin, id<MTLBuffer> xout) {
                GemvParams gp{M, K, 1.0f, 0};
                [enc setComputePipelineState:pso_fp16_b];
                [enc setBuffer:woff.buf offset:woff.off atIndex:0];
                [enc setBuffer:xin offset:0 atIndex:1];
                [enc setBuffer:xout offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc setBytes:&B length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            auto enc_hc_mix_b = [&](const HCSlices& hc, bool compute_inj = true) {
                enc_gnorm_b(pf_hc, hc.norm_off, pf_hn);
                enc_rht_b(pf_hn, 0, Q4_HCH);
                if ((hc.down.qtype & ~TYPE_U8_BIT) == TYPE_VQ4) {
                    GemvParams gp{hc.down.rows, hc.down.cols, 1.0f, 0};
                    [enc setComputePipelineState:pso_vq4_f32_b];
                    [enc setBuffer:hc.down.buf offset:hc.down.s0_off atIndex:0];
                    [enc setBuffer:hc.down.buf offset:hc.down.s1_off atIndex:1];
                    [enc setBuffer:hc.down.buf offset:hc.down.i0_off atIndex:2];
                    [enc setBuffer:hc.down.buf offset:hc.down.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:5];
                    [enc setBuffer:pf_hc_down offset:0 atIndex:6];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                    [enc setBytes:&B length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((hc.down.rows + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_hc_silu_b];
                    [enc setBuffer:pf_hc_down offset:0 atIndex:0];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    enc_vq4_b(hc.down, pf_hc_down);
                    [enc setComputePipelineState:pso_hc_silu_h_b];
                    [enc setBuffer:pf_hc_down offset:0 atIndex:0];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                enc_vq4_b(hc.up, pf_hc_up);
                [enc setComputePipelineState:pso_hc_mix_b];
                [enc setBuffer:pf_hn offset:0 atIndex:0];
                [enc setBuffer:pf_hc_up offset:0 atIndex:1];
                [enc setBuffer:pf_x offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (compute_inj) {
                    [enc setComputePipelineState:pso_hc_injw_b];
                    [enc setBuffer:pf_hn offset:0 atIndex:0];
                    [enc setBuffer:hc.inj_off.buf offset:hc.inj_off.off atIndex:1];
                    [enc setBuffer:pf_inj offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            };

            // 1. Batched Embed / Vision Inject -> pf_hc[B][Q4_HCH]
            if (do_embed && phase != PHASE_POST_MOE) {
                id<MTLBuffer> vb = vis_buf ? vis_buf : b_x;
                uint32_t emb_qt = d_embed.qtype & ~TYPE_U8_BIT;
                if (emb_qt == TYPE_BF16) {
                    [enc setComputePipelineState:pso_embed_bf16_b];
                    [enc setBuffer:tok_buf offset:tok_off atIndex:0];
                    [enc setBuffer:vmap_buf offset:vmap_off atIndex:1];
                    [enc setBuffer:vb offset:0 atIndex:2];
                    [enc setBuffer:d_embed.buf offset:d_embed.s0_off atIndex:3];
                    [enc setBuffer:pf_hc offset:0 atIndex:4];
                } else if (emb_qt == TYPE_Q8) {
                    [enc setComputePipelineState:pso_embed_q8_b];
                    [enc setBuffer:tok_buf offset:tok_off atIndex:0];
                    [enc setBuffer:vmap_buf offset:vmap_off atIndex:1];
                    [enc setBuffer:vb offset:0 atIndex:2];
                    [enc setBuffer:d_embed.buf offset:d_embed.s0_off atIndex:3];
                    [enc setBuffer:d_embed.buf offset:d_embed.i0_off atIndex:4];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:5];
                    [enc setBuffer:pf_hc offset:0 atIndex:6];
                } else if (emb_qt == TYPE_VQ6) {
                    [enc setComputePipelineState:pso_embed_vq6_b];
                    [enc setBuffer:tok_buf offset:tok_off atIndex:0];
                    [enc setBuffer:vmap_buf offset:vmap_off atIndex:1];
                    [enc setBuffer:vb offset:0 atIndex:2];
                    [enc setBuffer:d_embed.buf offset:d_embed.s0_off atIndex:3];
                    [enc setBuffer:d_embed.buf offset:d_embed.s1_off atIndex:4];
                    [enc setBuffer:d_embed.buf offset:d_embed.s2_off atIndex:5];
                    [enc setBuffer:d_embed.buf offset:d_embed.i0_off atIndex:6];
                    [enc setBuffer:d_embed.buf offset:d_embed.i1_off atIndex:7];
                    [enc setBuffer:d_embed.buf offset:d_embed.i2_off atIndex:8];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:9];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:10];
                    [enc setBuffer:pf_hc offset:0 atIndex:11];
                } else if ((d_embed.qtype & ~TYPE_U8_BIT) == TYPE_VQ4) {
                    [enc setComputePipelineState:pso_embed_vq4_b];
                    [enc setBuffer:tok_buf offset:tok_off atIndex:0];
                    [enc setBuffer:vmap_buf offset:vmap_off atIndex:1];
                    [enc setBuffer:vb offset:0 atIndex:2];
                    [enc setBuffer:d_embed.buf offset:d_embed.s0_off atIndex:3];
                    [enc setBuffer:d_embed.buf offset:d_embed.s1_off atIndex:4];
                    [enc setBuffer:d_embed.buf offset:d_embed.i0_off atIndex:5];
                    [enc setBuffer:d_embed.buf offset:d_embed.i1_off atIndex:6];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:7];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:8];
                    [enc setBuffer:pf_hc offset:0 atIndex:9];
                } else {
                    [enc setComputePipelineState:pso_embed_b];
                    [enc setBuffer:tok_buf offset:tok_off atIndex:0];
                    [enc setBuffer:vmap_buf offset:vmap_off atIndex:1];
                    [enc setBuffer:vb offset:0 atIndex:2];
                    [enc setBuffer:d_embed.buf offset:d_embed.s0_off atIndex:3];
                    [enc setBuffer:d_embed.buf offset:d_embed.i0_off atIndex:4];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:5];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:6];
                    [enc setBuffer:pf_hc offset:0 atIndex:7];
                }
                [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            // 2. Qwen4 layers [l_start, l_end) in batched mode
            for (uint32_t l = l_start; l < l_end; ++l) {
                const auto& lw = layers[l];
                if (phase != PHASE_POST_MOE) {
                if (l == 1) {
                    enc_rht_b(ple_buf, ple_off, Q4_H);
                    enc_vq4_b(ple_kp, pf_ple_k);
                    enc_vq4_b(ple_vp, pf_ple_v);
                    enc_gnorm_b(pf_ple_k, ple_nk, pf_ple_kn);
                    enc_gnorm_b(pf_hc, ple_nq, pf_ple_qn);
                    [enc setComputePipelineState:pso_ple_gate_b];
                    [enc setBuffer:pf_ple_kn offset:0 atIndex:0];
                    [enc setBuffer:pf_ple_qn offset:0 atIndex:1];
                    [enc setBuffer:pf_ple_v offset:0 atIndex:2];
                    [enc setBuffer:pf_ple_gv offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_gnorm_b(pf_ple_gv, ple_nc, pf_ple_gvn);
                    [enc setComputePipelineState:pso_ple_conv_b];
                    [enc setBuffer:pf_hc offset:0 atIndex:0];
                    [enc setBuffer:pf_ple_gv offset:0 atIndex:1];
                    [enc setBuffer:pf_ple_gvn offset:0 atIndex:2];
                    [enc setBuffer:ple_cw.buf offset:ple_cw.off atIndex:3];
                    [enc setBuffer:b_ple_conv_st offset:0 atIndex:4];
                    [enc setBuffer:(spec_mode ? spec_ple_conv_st : b_ple_conv_st) offset:0 atIndex:5];
                    [enc setBytes:&B length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HCH / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // Batched Attention HC + Attention
                enc_hc_mix_b(lw.ahc);
                enc_rht_b(pf_x, 0, Q4_H);
                if (!lw.is_full_attn) {
                    id<MTLBuffer> qkv_raw_dst = spec_mode ? spec_qkv_raw[l] : pf_qkv_raw;
                    id<MTLBuffer> ab_a_dst = spec_mode ? spec_ab_a[l] : pf_ab_a;
                    id<MTLBuffer> ab_b_dst = spec_mode ? spec_ab_b[l] : pf_ab_b;
                    enc_vq4_b(lw.la_qkv, qkv_raw_dst);
                    enc_vq4_b(lw.la_z, pf_z);
                    enc_fp16_b(Q4_LA_VH, Q4_H, lw.la_in_a, pf_x, ab_a_dst);
                    enc_fp16_b(Q4_LA_VH, Q4_H, lw.la_in_b, pf_x, ab_b_dst);
                    [enc setComputePipelineState:pso_la_conv_b];
                    [enc setBuffer:qkv_raw_dst offset:0 atIndex:0];
                    [enc setBuffer:lw.la_conv1d.buf offset:lw.la_conv1d.off atIndex:1];
                    [enc setBuffer:la_conv_st[l] offset:0 atIndex:2];
                    [enc setBuffer:(spec_mode ? spec_la_conv_st[l] : la_conv_st[l]) offset:0 atIndex:3];
                    [enc setBuffer:pf_qkv offset:0 atIndex:4];
                    [enc setBuffer:pos_buf offset:pos_off atIndex:5];
                    [enc setBytes:&B length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_LA_QKV / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_gdr_b];
                    [enc setBuffer:pf_qkv offset:0 atIndex:0];
                    [enc setBuffer:ab_a_dst offset:0 atIndex:1];
                    [enc setBuffer:ab_b_dst offset:0 atIndex:2];
                    [enc setBuffer:lw.la_A_log.buf offset:lw.la_A_log.off atIndex:3];
                    [enc setBuffer:lw.la_dt_bias.buf offset:lw.la_dt_bias.off atIndex:4];
                    [enc setBuffer:la_state[l] offset:0 atIndex:5];
                    [enc setBuffer:(spec_mode ? spec_la_state[l] : la_state[l]) offset:0 atIndex:6];
                    [enc setBuffer:pf_la_o offset:0 atIndex:7];
                    [enc setBytes:&B length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_LA_VH, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_gdr_ng_rht_b];
                    [enc setBuffer:pf_la_o offset:0 atIndex:0];
                    [enc setBuffer:pf_z offset:0 atIndex:1];
                    [enc setBuffer:lw.la_norm.buf offset:lw.la_norm.off atIndex:2];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:3];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:4];
                    [enc setBytes:&hdr.rms_norm_eps length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_LA_V / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    enc_vq4_b(lw.la_out, pf_y);
                } else {
                    enc_vq4_b(lw.sa_wq, pf_sa_qg);
                    enc_vq4_b(lw.sa_wk, pf_sa_k);
                    enc_vq4_b(lw.sa_wv, pf_sa_v);
                    [enc setComputePipelineState:pso_split_qg_b];
                    [enc setBuffer:pf_sa_qg offset:0 atIndex:0];
                    [enc setBuffer:pf_sa_q offset:0 atIndex:1];
                    [enc setBuffer:pf_sa_g offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_SA_NH, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    NormParams np_h{256, hdr.rms_norm_eps};
                    [enc setComputePipelineState:pso_hnorm_b];
                    [enc setBuffer:pf_sa_q offset:0 atIndex:0];
                    [enc setBuffer:lw.sa_q_norm.buf offset:lw.sa_q_norm.off atIndex:1];
                    [enc setBytes:&np_h length:sizeof(np_h) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_SA_NH, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:pf_sa_k offset:0 atIndex:0];
                    [enc setBuffer:lw.sa_k_norm.buf offset:lw.sa_k_norm.off atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_SA_NKV, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_rope_kv_b];
                    [enc setBuffer:pf_sa_q offset:0 atIndex:0];
                    [enc setBuffer:pf_sa_k offset:0 atIndex:1];
                    [enc setBuffer:pf_sa_v offset:0 atIndex:2];
                    [enc setBuffer:sa_k_q[l] offset:0 atIndex:3];
                    [enc setBuffer:sa_k_s[l] offset:0 atIndex:4];
                    [enc setBuffer:sa_v_q[l] offset:0 atIndex:5];
                    [enc setBuffer:sa_v_s[l] offset:0 atIndex:6];
                    [enc setBuffer:pos_buf offset:pos_off atIndex:7];
                    [enc setBytes:&hdr.rope_theta length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_SA_NH + Q4_SA_NKV, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_full_attn_b];
                    [enc setBuffer:pf_sa_q offset:0 atIndex:0];
                    [enc setBuffer:pf_sa_g offset:0 atIndex:1];
                    [enc setBuffer:sa_k_q[l] offset:0 atIndex:2];
                    [enc setBuffer:sa_k_s[l] offset:0 atIndex:3];
                    [enc setBuffer:sa_v_q[l] offset:0 atIndex:4];
                    [enc setBuffer:sa_v_s[l] offset:0 atIndex:5];
                    [enc setBuffer:pos_buf offset:pos_off atIndex:6];
                    [enc setBuffer:pf_sa_o offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_SA_NH, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    enc_rht_b(pf_sa_o, 0, Q4_SA_NH * 256);
                    enc_vq4_b(lw.sa_wo, pf_y);
                }
                [enc setComputePipelineState:pso_hc_add_b];
                [enc setBuffer:pf_hc offset:0 atIndex:0];
                [enc setBuffer:pf_y offset:0 atIndex:1];
                [enc setBuffer:pf_inj offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Batched MLP HC + Grouped-Expert MoE + Batched Shared Expert
                enc_hc_mix_b(lw.mhc);
                enc_fp16_b(Q4_E, Q4_H, lw.moe_gate, pf_x, pf_router);
                [enc setComputePipelineState:pso_router_b];
                [enc setBuffer:pf_router offset:0 atIndex:0];
                [enc setBuffer:pf_topk_ids offset:0 atIndex:1];
                [enc setBuffer:pf_topk_w offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:pso_moe_group];
                [enc setBuffer:pf_topk_ids offset:0 atIndex:0];
                [enc setBuffer:pf_u_exp offset:0 atIndex:1];
                [enc setBuffer:pf_u_off offset:0 atIndex:2];
                [enc setBuffer:pf_u_cnt offset:0 atIndex:3];
                [enc setBuffer:pf_g_bs offset:0 atIndex:4];
                [enc setBuffer:pf_n_unique offset:0 atIndex:5];
                [enc setBytes:&B length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                enc_fp16_b(1, Q4_H, lw.moe_sh_gate, pf_x, pf_sh_gl);
                enc_rht_b(pf_x, 0, Q4_H);
                enc_vq4_b(lw.moe_sh_g, pf_sh_g);
                enc_vq4_b(lw.moe_sh_u, pf_sh_u);
                } // end if (phase != PHASE_POST_MOE)
                if (phase == PHASE_PRE_MOE) continue;

                auto enc_moe_g = [&](const QMatSlice& w, int M, int K, int per_slot, id<MTLBuffer> xh4, id<MTLBuffer> out_b) {
                    GemvParams gp{M, K, 1.0f, per_slot};
                    int u8 = (w.qtype & TYPE_U8_BIT) ? 1 : 0;
                    uint32_t bqt = w.qtype & ~TYPE_U8_BIT;
                    if (bqt == TYPE_VQ15) {
                        [enc setComputePipelineState:(K == 512) ? pso_moe_vq15_g_k512[u8] : pso_moe_vq15_g[u8]];
                        [enc setBuffer:pf_n_unique offset:0 atIndex:0];
                        [enc setBuffer:pf_u_exp offset:0 atIndex:1];
                        [enc setBuffer:pf_u_off offset:0 atIndex:2];
                        [enc setBuffer:pf_u_cnt offset:0 atIndex:3];
                        [enc setBuffer:pf_g_bs offset:0 atIndex:4];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:5];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:6];
                        [enc setBuffer:w.buf offset:w.i1_off atIndex:7];
                        [enc setBuffer:vxq_buf offset:cb8_h4_off atIndex:8];
                        [enc setBuffer:xh4 offset:0 atIndex:9];
                        [enc setBuffer:out_b offset:0 atIndex:10];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:11];
                        [enc setBuffer:w.buf offset:w.s0_u8_off atIndex:12];
                    } else if (bqt == TYPE_MOE_MIXED) {
                        [enc setComputePipelineState:pso_moe_mixed_g];
                        [enc setBuffer:pf_n_unique offset:0 atIndex:0];
                        [enc setBuffer:pf_u_exp offset:0 atIndex:1];
                        [enc setBuffer:pf_u_off offset:0 atIndex:2];
                        [enc setBuffer:pf_u_cnt offset:0 atIndex:3];
                        [enc setBuffer:pf_g_bs offset:0 atIndex:4];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:5];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:6];
                        [enc setBuffer:vxq_buf offset:cb8_h4_off atIndex:7];
                        [enc setBuffer:xh4 offset:0 atIndex:8];
                        [enc setBuffer:out_b offset:0 atIndex:9];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                    } else if (bqt == TYPE_VQ4) {
                        [enc setComputePipelineState:pso_moe_vq4_g[u8]];
                        [enc setBuffer:pf_n_unique offset:0 atIndex:0];
                        [enc setBuffer:pf_u_exp offset:0 atIndex:1];
                        [enc setBuffer:pf_u_off offset:0 atIndex:2];
                        [enc setBuffer:pf_u_cnt offset:0 atIndex:3];
                        [enc setBuffer:pf_g_bs offset:0 atIndex:4];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:5];
                        [enc setBuffer:w.buf offset:w.s1_off atIndex:6];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:7];
                        [enc setBuffer:w.buf offset:w.i1_off atIndex:8];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:9];
                        [enc setBuffer:xh4 offset:0 atIndex:10];
                        [enc setBuffer:out_b offset:0 atIndex:11];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:12];
                        [enc setBuffer:w.buf offset:w.s0_u8_off atIndex:13];
                        [enc setBuffer:w.buf offset:w.s1_u8_off atIndex:14];
                    } else {
                        [enc setComputePipelineState:pso_moe_vq2_g[u8]];
                        [enc setBuffer:pf_n_unique offset:0 atIndex:0];
                        [enc setBuffer:pf_u_exp offset:0 atIndex:1];
                        [enc setBuffer:pf_u_off offset:0 atIndex:2];
                        [enc setBuffer:pf_u_cnt offset:0 atIndex:3];
                        [enc setBuffer:pf_g_bs offset:0 atIndex:4];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:5];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:6];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:7];
                        [enc setBuffer:xh4 offset:0 atIndex:8];
                        [enc setBuffer:out_b offset:0 atIndex:9];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                        [enc setBuffer:w.buf offset:w.s0_u8_off atIndex:11];
                    }
                    int n_tg;
                    if (bqt == TYPE_VQ15) {
                        n_tg = (K == 512) ? ((M + 15) / 16) : ((M + 7) / 8);
                    } else {
                        n_tg = (K == 512) ? ((M + 31) / 32) : ((M + 15) / 16);
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, B * Q4_TOPK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                };

                enc_moe_g(lw.moe_gu, 2 * Q4_MOE_I, Q4_H, 0, pf_x_h4, pf_exp_gu);
                [enc setComputePipelineState:pso_moe_swi];
                [enc setBuffer:pf_exp_gu offset:0 atIndex:0];
                [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                [enc setBuffer:pf_exp_mid_h4 offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(2, B * Q4_TOPK, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                enc_moe_g(lw.moe_dn, Q4_H, Q4_MOE_I, 1, pf_exp_mid_h4, pf_exp_out);

                [enc setComputePipelineState:pso_sh_swi_b];
                [enc setBuffer:pf_sh_g offset:0 atIndex:0];
                [enc setBuffer:pf_sh_u offset:0 atIndex:1];
                [enc setBuffer:vxq_buf offset:signs_off atIndex:2];
                [enc setBuffer:pf_x_h4 offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                enc_vq4_b(lw.moe_sh_d, pf_sh_o);

                [enc setComputePipelineState:pso_moe_comb_hc_b];
                [enc setBuffer:pf_exp_out offset:0 atIndex:0];
                [enc setBuffer:pf_topk_w offset:0 atIndex:1];
                [enc setBuffer:pf_sh_o offset:0 atIndex:2];
                [enc setBuffer:pf_sh_gl offset:0 atIndex:3];
                [enc setBuffer:pf_inj offset:0 atIndex:4];
                [enc setBuffer:pf_hc offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 3. Final HC + LM Head + Argmax (all B tokens in spec_mode, or final token B-1 in prefill)
            if (need_logits && spec_mode && phase != PHASE_PRE_MOE) {
                enc_hc_mix_b(final_hc, false);
                enc_rht_b(pf_x, 0, Q4_H);
                GemvParams gp{V, Q4_H, 1.0f, 0};
                uint32_t lm_qt = d_lm_head.qtype & ~TYPE_U8_BIT;
                if (lm_qt == TYPE_Q8) {
                    [enc setComputePipelineState:pso_lmhead_q8_am1_b];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:1];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:2];
                    [enc setBuffer:b_spec_am_val offset:0 atIndex:3];
                    [enc setBuffer:b_spec_am_idx offset:0 atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    [enc setBytes:&B length:4 atIndex:6];
                } else if (lm_qt == TYPE_BF16) {
                    [enc setComputePipelineState:pso_lmhead_bf16_am1_b];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:1];
                    [enc setBuffer:b_spec_am_val offset:0 atIndex:2];
                    [enc setBuffer:b_spec_am_idx offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc setBytes:&B length:4 atIndex:5];
                } else if (lm_qt == TYPE_VQ6) {
                    [enc setComputePipelineState:pso_lmhead_vq6_am1_b];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s1_off atIndex:1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s2_off atIndex:2];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:3];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i1_off atIndex:4];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i2_off atIndex:5];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:6];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:7];
                    [enc setBuffer:b_spec_am_val offset:0 atIndex:8];
                    [enc setBuffer:b_spec_am_idx offset:0 atIndex:9];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                    [enc setBytes:&B length:4 atIndex:11];
                } else {
                    [enc setComputePipelineState:pso_lmhead_am1_b];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s1_off atIndex:1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:2];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:pf_x_h4 offset:0 atIndex:5];
                    [enc setBuffer:b_spec_am_val offset:0 atIndex:6];
                    [enc setBuffer:b_spec_am_idx offset:0 atIndex:7];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                    [enc setBytes:&B length:4 atIndex:9];
                }
                [enc dispatchThreadgroups:MTLSizeMake(Q4_LM_TGS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pso_am2_256_b];
                [enc setBuffer:b_spec_am_val offset:0 atIndex:0];
                [enc setBuffer:b_spec_am_idx offset:0 atIndex:1];
                [enc setBuffer:b_spec_out_ids offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (need_logits && phase != PHASE_PRE_MOE) {
                size_t last_hc_off = (size_t)(B - 1) * Q4_HCH * 2;
                NormParams np{Q4_H, hdr.rms_norm_eps};
                [enc setComputePipelineState:pso_gnorm];
                [enc setBuffer:pf_hc offset:last_hc_off atIndex:0];
                [enc setBuffer:final_hc.norm_off.buf offset:final_hc.norm_off.off atIndex:1];
                [enc setBuffer:b_hn offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_rht];
                [enc setBuffer:b_hn offset:0 atIndex:0];
                [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HCH / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                uint32_t fd_qt = final_hc.down.qtype & ~TYPE_U8_BIT;
                uint32_t fu_qt = final_hc.up.qtype & ~TYPE_U8_BIT;
                if (fd_qt == TYPE_VQ4) {
                    GemvParams gp{final_hc.down.rows, final_hc.down.cols, 1.0f, 0};
                    [enc setComputePipelineState:pso_vq4_sk4];
                    [enc setBuffer:final_hc.down.buf offset:final_hc.down.s0_off atIndex:0];
                    [enc setBuffer:final_hc.down.buf offset:final_hc.down.s1_off atIndex:1];
                    [enc setBuffer:final_hc.down.buf offset:final_hc.down.i0_off atIndex:2];
                    [enc setBuffer:final_hc.down.buf offset:final_hc.down.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:5];
                    [enc setBuffer:b_hc_down_part offset:0 atIndex:6];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((final_hc.down.rows + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_hc_silu_sk4];
                    [enc setBuffer:b_hc_down_part offset:0 atIndex:0];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else if (fd_qt == TYPE_Q8) {
                    GemvParams gp{final_hc.down.rows, final_hc.down.cols, 1.0f, 0};
                    [enc setComputePipelineState:pso_q8_sk4];
                    [enc setBuffer:final_hc.down.buf offset:final_hc.down.s0_off atIndex:0];
                    [enc setBuffer:final_hc.down.buf offset:final_hc.down.i0_off atIndex:1];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                    [enc setBuffer:b_hc_down_part offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((final_hc.down.rows + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_hc_silu_sk4];
                    [enc setBuffer:b_hc_down_part offset:0 atIndex:0];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    GemvParams gp{final_hc.down.rows, final_hc.down.cols, 1.0f, 0};
                    if (fd_qt == TYPE_BF16) {
                        [enc setComputePipelineState:pso_bf16_h];
                        [enc setBuffer:final_hc.down.buf offset:final_hc.down.s0_off atIndex:0];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:1];
                        [enc setBuffer:b_hc_down offset:0 atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    } else {
                        [enc setComputePipelineState:pso_vq6_h];
                        [enc setBuffer:final_hc.down.buf offset:final_hc.down.s0_off atIndex:0];
                        [enc setBuffer:final_hc.down.buf offset:final_hc.down.s1_off atIndex:1];
                        [enc setBuffer:final_hc.down.buf offset:final_hc.down.s2_off atIndex:2];
                        [enc setBuffer:final_hc.down.buf offset:final_hc.down.i0_off atIndex:3];
                        [enc setBuffer:final_hc.down.buf offset:final_hc.down.i1_off atIndex:4];
                        [enc setBuffer:final_hc.down.buf offset:final_hc.down.i2_off atIndex:5];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:6];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:7];
                        [enc setBuffer:b_hc_down offset:0 atIndex:8];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((final_hc.down.rows + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_hc_silu];
                    [enc setBuffer:b_hc_down offset:0 atIndex:0];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                {
                    GemvParams gp{final_hc.up.rows, final_hc.up.cols, 1.0f, 0};
                    if (fu_qt == TYPE_Q8) {
                        [enc setComputePipelineState:pso_q8_h];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.s0_off atIndex:0];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.i0_off atIndex:1];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                        [enc setBuffer:b_hc_up offset:0 atIndex:3];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((final_hc.up.rows + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (fu_qt == TYPE_BF16) {
                        [enc setComputePipelineState:pso_bf16_h];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.s0_off atIndex:0];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:1];
                        [enc setBuffer:b_hc_up offset:0 atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((final_hc.up.rows + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (fu_qt == TYPE_VQ6) {
                        [enc setComputePipelineState:pso_vq6_h];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.s0_off atIndex:0];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.s1_off atIndex:1];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.s2_off atIndex:2];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.i0_off atIndex:3];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.i1_off atIndex:4];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.i2_off atIndex:5];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:6];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:7];
                        [enc setBuffer:b_hc_up offset:0 atIndex:8];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((final_hc.up.rows + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_vq4_h];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.s0_off atIndex:0];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.s1_off atIndex:1];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.i0_off atIndex:2];
                        [enc setBuffer:final_hc.up.buf offset:final_hc.up.i1_off atIndex:3];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:5];
                        [enc setBuffer:b_hc_up offset:0 atIndex:6];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((final_hc.up.rows + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }

                [enc setComputePipelineState:pso_hc_mix];
                [enc setBuffer:b_hn offset:0 atIndex:0];
                [enc setBuffer:b_hc_up offset:0 atIndex:1];
                [enc setBuffer:b_x offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_rht];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                GemvParams gp{V, Q4_H, 1.0f, 0};
                uint32_t lm_qt = d_lm_head.qtype & ~TYPE_U8_BIT;
                if (lm_qt == TYPE_Q8) {
                    [enc setComputePipelineState:pso_lmhead_q8_am1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:1];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                    [enc setBuffer:b_am_val offset:0 atIndex:3];
                    [enc setBuffer:b_am_idx offset:0 atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                } else if (lm_qt == TYPE_BF16) {
                    [enc setComputePipelineState:pso_lmhead_bf16_am1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:1];
                    [enc setBuffer:b_am_val offset:0 atIndex:2];
                    [enc setBuffer:b_am_idx offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                } else if (lm_qt == TYPE_VQ6) {
                    [enc setComputePipelineState:pso_lmhead_vq6_am1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s1_off atIndex:1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s2_off atIndex:2];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:3];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i1_off atIndex:4];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i2_off atIndex:5];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:6];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:7];
                    [enc setBuffer:b_am_val offset:0 atIndex:8];
                    [enc setBuffer:b_am_idx offset:0 atIndex:9];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                } else {
                    [enc setComputePipelineState:pso_lmhead_am1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.s1_off atIndex:1];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:2];
                    [enc setBuffer:d_lm_head.buf offset:d_lm_head.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:5];
                    [enc setBuffer:b_am_val offset:0 atIndex:6];
                    [enc setBuffer:b_am_idx offset:0 atIndex:7];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                }
                [enc dispatchThreadgroups:MTLSizeMake(Q4_LM_TGS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_am2_256];
                [enc setBuffer:b_am_val offset:0 atIndex:0];
                [enc setBuffer:b_am_idx offset:0 atIndex:1];
                [enc setBuffer:b_token_id offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        };

        // 2-slot exact-boundary Prefix KV + DeltaNet State Cache (~63 MiB/slot GPU-Private blit!)
        struct PrefixSnap {
            std::vector<int> tokens;
            int64_t hist[3] = {0, 0, 0};
            std::vector<id<MTLBuffer>> la_state;
            std::vector<id<MTLBuffer>> la_conv;
            id<MTLBuffer> ple_conv = nil;
            bool allocated = false;

            void alloc(id<MTLDevice> dev_ref, const std::vector<Qwen4LayerSlices>& layers_ref) {
                if (allocated) return;
                la_state.assign(layers_ref.size(), nil);
                la_conv.assign(layers_ref.size(), nil);
                for (size_t l = 0; l < layers_ref.size(); ++l) {
                    if (!layers_ref[l].is_full_attn) {
                        la_state[l] = [dev_ref newBufferWithLength:(size_t)Q4_LA_VH * 128 * 128 * sizeof(float) options:MTLResourceStorageModePrivate];
                        la_conv[l] = [dev_ref newBufferWithLength:(size_t)4 * Q4_LA_QKV * sizeof(float) options:MTLResourceStorageModePrivate];
                    }
                }
                ple_conv = [dev_ref newBufferWithLength:(size_t)9 * Q4_HCH * sizeof(float) options:MTLResourceStorageModePrivate];
                allocated = true;
            }
        };
        PrefixSnap sys_snap, turn_snap;
        std::vector<int> kv_tokens;

        auto reset_states = [&]() {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                if (!layers[l].is_full_attn) {
                    [blit fillBuffer:la_state[l] range:NSMakeRange(0, (size_t)Q4_LA_VH * 128 * 128 * sizeof(float)) value:0];
                    [blit fillBuffer:la_conv_st[l] range:NSMakeRange(0, (size_t)4 * Q4_LA_QKV * sizeof(float)) value:0];
                }
            }
            [blit fillBuffer:b_ple_conv_st range:NSMakeRange(0, (size_t)9 * Q4_HCH * sizeof(float)) value:0];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            hist[0] = eos; hist[1] = eos; hist[2] = eos;
        };

        auto save_snap = [&](PrefixSnap& snap, const std::vector<int>& toks, int len, const int64_t snap_hist[3]) {
            if (!snap.allocated) snap.alloc(dev, layers);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                if (!layers[l].is_full_attn) {
                    [blit copyFromBuffer:la_state[l] sourceOffset:0 toBuffer:snap.la_state[l] destinationOffset:0 size:(size_t)Q4_LA_VH * 128 * 128 * sizeof(float)];
                    [blit copyFromBuffer:la_conv_st[l] sourceOffset:0 toBuffer:snap.la_conv[l] destinationOffset:0 size:(size_t)4 * Q4_LA_QKV * sizeof(float)];
                }
            }
            [blit copyFromBuffer:b_ple_conv_st sourceOffset:0 toBuffer:snap.ple_conv destinationOffset:0 size:(size_t)9 * Q4_HCH * sizeof(float)];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            snap.tokens.assign(toks.begin(), toks.begin() + len);
            snap.hist[0] = snap_hist[0]; snap.hist[1] = snap_hist[1]; snap.hist[2] = snap_hist[2];
        };

        auto restore_snap = [&](const PrefixSnap& snap) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                if (!layers[l].is_full_attn) {
                    [blit copyFromBuffer:snap.la_state[l] sourceOffset:0 toBuffer:la_state[l] destinationOffset:0 size:(size_t)Q4_LA_VH * 128 * 128 * sizeof(float)];
                    [blit copyFromBuffer:snap.la_conv[l] sourceOffset:0 toBuffer:la_conv_st[l] destinationOffset:0 size:(size_t)4 * Q4_LA_QKV * sizeof(float)];
                }
            }
            [blit copyFromBuffer:snap.ple_conv sourceOffset:0 toBuffer:b_ple_conv_st destinationOffset:0 size:(size_t)9 * Q4_HCH * sizeof(float)];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            hist[0] = snap.hist[0]; hist[1] = snap.hist[1]; hist[2] = snap.hist[2];
        };

        auto snap_matches = [&](const PrefixSnap& snap, const std::vector<int>& r_ids, int n_pf) -> bool {
            size_t sl = snap.tokens.size();
            if (sl == 0 || (int)sl >= n_pf || kv_tokens.size() < sl) return false;
            return std::equal(snap.tokens.begin(), snap.tokens.end(), r_ids.begin()) &&
                   std::equal(snap.tokens.begin(), snap.tokens.end(), kv_tokens.begin());
        };

        auto run_batched_prefill = [&](const std::vector<int>& ids, const std::vector<int>& vmap,
                                       id<MTLBuffer> vis_buf, int start_pos = 0, int sys_boundary = -1) -> size_t {
            size_t n_p = std::min(ids.size(), (size_t)max_ctx);
            if (n_p == 0 || start_pos >= (int)n_p) return n_p;
            size_t rem = n_p - (size_t)start_pos;
            id<MTLBuffer> b_tok_a = mkbuf(rem * 4);
            id<MTLBuffer> b_vmap_a = mkbuf(rem * 4);
            id<MTLBuffer> b_pos_a = mkbuf(rem * 4);
            id<MTLBuffer> b_ple_a = mkbuf(rem * Q4_H * 2);
            int* tp = (int*)b_tok_a.contents;
            int* vp = (int*)b_vmap_a.contents;
            int* pp = (int*)b_pos_a.contents;
            uint16_t* ep = (uint16_t*)b_ple_a.contents;
            int64_t sys_hist[3] = {eos, eos, eos};
            for (size_t i = (size_t)start_pos; i < n_p; ++i) {
                size_t j = i - (size_t)start_pos;
                tp[j] = ids[i];
                vp[j] = vmap[i];
                pp[j] = (int)i;
                fill_ple_into(ids[i], ep + j * Q4_H);
                if (sys_boundary > 0 && (int)i + 1 == sys_boundary) {
                    sys_hist[0] = hist[0]; sys_hist[1] = hist[1]; sys_hist[2] = hist[2];
                }
            }
            id<MTLCommandBuffer> last_cb = nil;
            int pending = 0;
            int pos = start_pos;
            int max_pf_chunk = ssd_stream ? std::min(Q4_PF_MAX_B, std::max(1, moe_cache.slots / Q4_TOPK)) : Q4_PF_MAX_B;
            while (pos < (int)n_p) {
                int limit = (int)n_p - pos;
                if (sys_boundary > pos && sys_boundary < (int)n_p) {
                    limit = std::min(limit, sys_boundary - pos);
                }
                int chunk_b = std::min(max_pf_chunk, limit);
                bool is_sys_end = (sys_boundary > 0 && pos + chunk_b == sys_boundary);
                bool is_last = (pos + chunk_b == (int)n_p);
                size_t off = (size_t)(pos - start_pos);
                if (!ssd_stream) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_prefill_chunk(enc, b_tok_a, off * 4, b_vmap_a, off * 4,
                                         b_pos_a, off * 4, b_ple_a, off * Q4_H * 2,
                                         vis_buf, chunk_b, is_last);
                    [enc endEncoding];
                    [cb commit];
                    last_cb = cb;
                    if (is_sys_end || is_last || ++pending >= 8) {
                        [last_cb waitUntilCompleted];
                        pending = 0;
                    }
                } else {
                    @autoreleasepool {
                        id<MTLBuffer> chunk_tok_b = b_tok_a;
                        size_t chunk_tok_off = off * 4;
                        if (stream_embed_on) {
                            embed_streamer.fetch_batch(ids.data() + pos, vmap.data() + pos, chunk_b);
                            chunk_tok_b = embed_streamer.tok_seq;
                            chunk_tok_off = 0;
                        }
                        {
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            encode_prefill_chunk(enc, chunk_tok_b, chunk_tok_off, b_vmap_a, off * 4,
                                                 b_pos_a, off * 4, b_ple_a, off * Q4_H * 2,
                                                 vis_buf, chunk_b, false, false, true, 0, 1, PHASE_PRE_MOE);
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                        }
                        moe_cache.ensure_experts(0, (const int*)pf_u_exp.contents, *(const int*)pf_n_unique.contents);
                        for (uint32_t l = 0; l + 1 < hdr.num_layers; ++l) {
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            encode_prefill_chunk(enc, chunk_tok_b, chunk_tok_off, b_vmap_a, off * 4,
                                                 b_pos_a, off * 4, b_ple_a, off * Q4_H * 2,
                                                 vis_buf, chunk_b, false, false, false, l, l + 1, PHASE_POST_MOE);
                            encode_prefill_chunk(enc, chunk_tok_b, chunk_tok_off, b_vmap_a, off * 4,
                                                 b_pos_a, off * 4, b_ple_a, off * Q4_H * 2,
                                                 vis_buf, chunk_b, false, false, false, l + 1, l + 2, PHASE_PRE_MOE);
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            moe_cache.ensure_experts((int)(l + 1), (const int*)pf_u_exp.contents, *(const int*)pf_n_unique.contents);
                        }
                        {
                            uint32_t last_l = hdr.num_layers - 1;
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            encode_prefill_chunk(enc, chunk_tok_b, chunk_tok_off, b_vmap_a, off * 4,
                                                 b_pos_a, off * 4, b_ple_a, off * Q4_H * 2,
                                                 vis_buf, chunk_b, is_last, false, false, last_l, last_l + 1, PHASE_POST_MOE);
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                        }
                    }
                }
                pos += chunk_b;
                if (is_sys_end) {
                    save_snap(sys_snap, ids, sys_boundary, sys_hist);
                }
            }
            return n_p;
        };

        // Lossless suffix-match draft finder: scans trailing history for longest match >= sfx_min
        auto find_suffix_draft = [&](const std::vector<int>& h, int max_draft, int* out_draft) -> int {
            int n = (int)h.size();
            if (sfx_k <= 0 || max_draft < 2 || n < sfx_min + 1) return 0;
            int last = h[n - 1];
            int lo = std::max(0, n - 8192);
            int best_j = -1, best_ml = sfx_min - 1;
            for (int j = n - 2; j >= lo; --j) {
                if (h[j] != last) continue;
                int ml = 1;
                while (ml < 64 && j - ml >= 0 && h[j - ml] == h[n - 1 - ml]) ++ml;
                if (ml > best_ml) {
                    best_ml = ml;
                    best_j = j;
                    if (ml >= 16) break;
                }
            }
            if (best_j < 0) return 0;
            int dlen = 0;
            int avail = (n - 1) - best_j;
            int lim = std::min(max_draft, avail);
            for (int k = 0; k < lim; ++k) {
                int dt = h[best_j + 1 + k];
                if (dt == (int)hdr.eos_token_id || dt == im_end) break;
                out_draft[dlen++] = dt;
            }
            return (dlen >= 2) ? dlen : 0;
        };

        auto run_suffix_verify = [&](int cur_tok, const int* draft, int dlen, int start_pos,
                                     int* out_pred, int64_t spec_hist_out[Q4_PF_MAX_B][3]) {
            int B = dlen + 1;
            int* tp = (int*)b_spec_tok.contents;
            int* vp = (int*)b_spec_vmap.contents;
            int* pp = (int*)b_spec_pos.contents;
            uint16_t* ep = (uint16_t*)b_spec_ple.contents;
            for (int b = 0; b < B; ++b) {
                int tid = (b == 0) ? cur_tok : draft[b - 1];
                tp[b] = tid;
                vp[b] = -1;
                pp[b] = start_pos + b;
                fill_ple_into(tid, ep + (size_t)b * Q4_H);
                spec_hist_out[b][0] = hist[0];
                spec_hist_out[b][1] = hist[1];
                spec_hist_out[b][2] = hist[2];
            }
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_prefill_chunk(enc, b_spec_tok, 0, b_spec_vmap, 0, b_spec_pos, 0, b_spec_ple, 0, nil, B, true, true);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            memcpy(out_pred, b_spec_out_ids.contents, (size_t)B * sizeof(int));
        };

        auto finish_suffix_verify = [&](int B, int n_keep, const int64_t spec_hist_out[Q4_PF_MAX_B][3]) {
            if (n_keep == B) {
                // Full accept: 0.000 ms zero-copy pointer swap!
                for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                    if (!layers[l].is_full_attn) {
                        std::swap(la_state[l], spec_la_state[l]);
                        std::swap(la_conv_st[l], spec_la_conv_st[l]);
                    }
                }
                std::swap(b_ple_conv_st, spec_ple_conv_st);
            } else {
                // Partial accept / mismatch: fast ~0.85 ms state-only replay directly on untouched pre-verify states!
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_ple_conv_replay];
                [enc setBuffer:pf_ple_gvn offset:0 atIndex:0];
                [enc setBuffer:b_ple_conv_st offset:0 atIndex:1];
                [enc setBytes:&n_keep length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HCH / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                    if (!layers[l].is_full_attn) {
                        const auto& lw = layers[l];
                        [enc setComputePipelineState:pso_la_conv_b];
                        [enc setBuffer:spec_qkv_raw[l] offset:0 atIndex:0];
                        [enc setBuffer:lw.la_conv1d.buf offset:lw.la_conv1d.off atIndex:1];
                        [enc setBuffer:la_conv_st[l] offset:0 atIndex:2];
                        [enc setBuffer:la_conv_st[l] offset:0 atIndex:3];
                        [enc setBuffer:pf_qkv offset:0 atIndex:4];
                        [enc setBuffer:b_spec_pos offset:0 atIndex:5];
                        [enc setBytes:&n_keep length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_LA_QKV / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_gdr_replay];
                        [enc setBuffer:pf_qkv offset:0 atIndex:0];
                        [enc setBuffer:spec_ab_a[l] offset:0 atIndex:1];
                        [enc setBuffer:spec_ab_b[l] offset:0 atIndex:2];
                        [enc setBuffer:lw.la_A_log.buf offset:lw.la_A_log.off atIndex:3];
                        [enc setBuffer:lw.la_dt_bias.buf offset:lw.la_dt_bias.off atIndex:4];
                        [enc setBuffer:la_state[l] offset:0 atIndex:5];
                        [enc setBytes:&n_keep length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_LA_VH, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            hist[0] = spec_hist_out[n_keep - 1][0];
            hist[1] = spec_hist_out[n_keep - 1][1];
            hist[2] = spec_hist_out[n_keep - 1][2];
        };

        // Persistent daemon mode for server.py (same stdin/stdout protocol as CUDA vortexq_qwen4)
        auto run_request = [&](const std::string& req_prompt, const std::string& req_img, int req_max_tok, bool stream_hex) {
            double vis_ms = 0.0;
            int r_nvis = 0;
            if (!req_img.empty() && req_img != "-" && vision.loaded) {
                auto t_v0 = std::chrono::steady_clock::now();
                b_vis_embeds = vision.encode_image(dev, queue, req_img, max_edge, &r_nvis);
                vis_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_v0).count() * 1000.0;
            }

            std::vector<int> r_ids, r_vmap;
            auto r_push = [&](int id, int vidx = -1) { r_ids.push_back(id); r_vmap.push_back(vidx); };
            auto r_str = [&](const std::string& s) { for (int id : tok.encode(s)) r_push(id, -1); };
            if (!raw_prompt && im_start >= 0 && im_end >= 0) {
                r_push(im_start); r_str("system\nYou are a helpful, concise assistant."); r_push(im_end); r_str("\n");
                r_push(im_start); r_str("user\n");
                if (r_nvis > 0) {
                    r_push(vis_start);
                    for (int v = 0; v < r_nvis; ++v) r_push(img_pad, v);
                    r_push(vis_end);
                }
                r_str(req_prompt); r_push(im_end); r_str("\n");
                r_push(im_start); r_str("assistant\n");
            } else {
                const std::string pad_tag = "<|image_pad|>";
                size_t pad_pos = (r_nvis > 0) ? req_prompt.find(pad_tag) : std::string::npos;
                if (r_nvis > 0 && pad_pos != std::string::npos) {
                    r_str(req_prompt.substr(0, pad_pos));
                    r_push(vis_start);
                    for (int v = 0; v < r_nvis; ++v) r_push(img_pad, v);
                    r_push(vis_end);
                    r_str(req_prompt.substr(pad_pos + pad_tag.size()));
                } else {
                    if (r_nvis > 0) {
                        r_push(vis_start);
                        for (int v = 0; v < r_nvis; ++v) r_push(img_pad, v);
                        r_push(vis_end);
                    }
                    r_str(req_prompt);
                }
            }

            auto t_pf0 = std::chrono::steady_clock::now();
            int n_pf = std::min((int)r_ids.size(), max_ctx);
            int start_pos = 0;
            // Exact-boundary Prefix KV + DeltaNet State Cache lookup (text-only requests)
            if (r_nvis == 0 && snap_matches(turn_snap, r_ids, n_pf)) {
                restore_snap(turn_snap);
                start_pos = (int)turn_snap.tokens.size();
            } else if (r_nvis == 0 && snap_matches(sys_snap, r_ids, n_pf)) {
                restore_snap(sys_snap);
                start_pos = (int)sys_snap.tokens.size();
            } else {
                reset_states();
                kv_tokens.clear();
            }

            // Find end of first <|im_end|> (system + tools block) as system snapshot boundary
            int sys_boundary = -1;
            if (r_nvis == 0 && im_end >= 0) {
                for (int k = 0; k + 1 < n_pf; ++k) {
                    if (r_ids[k] == im_end) {
                        sys_boundary = k + 1;
                        break;
                    }
                }
                if (sys_boundary < 32 || sys_boundary >= n_pf - 1) sys_boundary = -1;
            }

            size_t n_p = run_batched_prefill(r_ids, r_vmap, b_vis_embeds, start_pos, sys_boundary);
            int r_pos = (int)n_p;
            int r_next = *(int*)b_token_id.contents;
            double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();

            // Track exact token sequence currently stored in Full-Attention KV cache
            if (r_nvis == 0) kv_tokens.assign(r_ids.begin(), r_ids.begin() + n_p);
            else kv_tokens.clear();

            auto t_dec0 = std::chrono::steady_clock::now();
            int gen = 0;
            std::vector<int> sfx_hist(r_ids.begin(), r_ids.begin() + n_p);
            auto emit_tok_r = [&](int t_id) {
                std::string piece = tok.decode_token(t_id);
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
            id<MTLCommandBuffer> nxt_cb0 = nil, nxt_cb1 = nil;
            if (!ssd_stream && req_max_tok > 1 && r_pos < max_ctx) pre_encode_decode_pair(nxt_cb0, nxt_cb1);
            while (gen < req_max_tok && r_pos < max_ctx) {
                if (r_next == (int)hdr.eos_token_id || r_next == im_end) break;
                emit_tok_r(r_next);
                gen++;
                sfx_hist.push_back(r_next);
                if (gen >= req_max_tok || r_pos >= max_ctx) break;
                @autoreleasepool {
                    if (ssd_stream) {
                        int cur_tok = r_next;
                        r_next = run_decode_token_ssd(cur_tok, r_pos++);
                        if (r_nvis == 0) kv_tokens.push_back(cur_tok);
                        continue;
                    }
                    int max_draft = std::min({sfx_k, req_max_tok - gen - 1, max_ctx - r_pos - 1});
                    int draft[Q4_PF_MAX_B];
                    int dlen = (max_draft >= 2) ? find_suffix_draft(sfx_hist, max_draft, draft) : 0;
                    if (dlen >= 2) {
                        nxt_cb0 = nil; nxt_cb1 = nil;
                        int pred[Q4_PF_MAX_B];
                        int64_t spec_hist[Q4_PF_MAX_B][3];
                        int B = dlen + 1;
                        run_suffix_verify(r_next, draft, dlen, r_pos, pred, spec_hist);
                        if (r_nvis == 0) kv_tokens.push_back(r_next);
                        int n_acc = 0;
                        while (n_acc < dlen && pred[n_acc] == draft[n_acc]) {
                            int at = draft[n_acc];
                            emit_tok_r(at);
                            gen++;
                            sfx_hist.push_back(at);
                            if (r_nvis == 0) kv_tokens.push_back(at);
                            n_acc++;
                        }
                        int n_keep = n_acc + 1;
                        finish_suffix_verify(B, n_keep, spec_hist);
                        r_pos += n_keep;
                        r_next = pred[n_acc];
                    } else {
                        if (!nxt_cb0) pre_encode_decode_pair(nxt_cb0, nxt_cb1);
                        *(int*)b_token_id.contents = r_next;
                        *(int*)b_pos.contents = r_pos++;
                        id<MTLCommandBuffer> cb0 = nxt_cb0, cb1 = nxt_cb1;
                        nxt_cb0 = nil; nxt_cb1 = nil;
                        [cb0 commit];
                        fill_ple_into(r_next, (uint16_t*)b_ple_emb.contents);
                        [cb1 commit];
                        if (gen + 1 < req_max_tok && r_pos < max_ctx) {
                            pre_encode_decode_pair(nxt_cb0, nxt_cb1);
                        }
                        [cb1 waitUntilCompleted];
                        if (r_nvis == 0) kv_tokens.push_back(r_next);
                        r_next = *(int*)b_token_id.contents;
                    }
                }
            }
            nxt_cb0 = nil; nxt_cb1 = nil;
            // Snapshot full multi-turn state for instant follow-up turns
            if (r_nvis == 0 && (int)kv_tokens.size() == r_pos && r_pos >= 32) {
                save_snap(turn_snap, kv_tokens, r_pos, hist);
            }
            double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
            if (stream_hex) {
                fprintf(stdout, "DONE %zu %.2f %d %.2f %.2f\n", n_p, pf_s * 1000.0, gen, dec_s * 1000.0, vis_ms);
                fflush(stdout);
            } else {
                fprintf(stderr,
                        "\n\n[VortexQ Metal Qwen4-35B-A3B] prompt=%zu tok (%.3fs, %.1f tok/s) | decode=%d tok (%.3fs, %.2f tok/s)\n",
                        n_p, pf_s, (double)n_p / std::max(pf_s, 1e-6),
                        gen, dec_s, (double)gen / std::max(dec_s, 1e-6));
            }
        };

        if (daemon_mode) {
            double used_gib = (double)total_active_gpu_bytes / (1024.0*1024.0*1024.0);
            double tot_gib = (double)dev.recommendedMaxWorkingSetSize / (1024.0*1024.0*1024.0);
            fprintf(stdout, "READY %.2f %.2f\n", used_gib, tot_gib);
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

        // Batched Prefill (chunks of up to Q4_PF_MAX_B=16 tokens)
        auto t_pf0 = std::chrono::steady_clock::now();
        size_t n_prompt = run_batched_prefill(prompt_ids, vis_map, b_vis_embeds);
        int pos = (int)n_prompt;
        int next_tok = *(int*)b_token_id.contents;
        double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();

        // Decode (pre-encoded 2-CB split + lossless suffix speculative decoding when VQ_SFX_K > 0)
        auto t_dec0 = std::chrono::steady_clock::now();
        int generated = 0, sfx_steps = 0, sfx_drafted = 0, sfx_accepted = 0;
        std::vector<int> sfx_hist(prompt_ids.begin(), prompt_ids.begin() + n_prompt);
        double sum_ple_ms = 0.0, sum_enc_ms = 0.0, sum_wait_ms = 0.0, sum_gpu_ms = 0.0, sum_cb0_ms = 0.0;
        int n_timed = 0;
        id<MTLCommandBuffer> nxt_cb0 = nil, nxt_cb1 = nil;
        if (!ssd_stream && max_tokens > 1 && pos < max_ctx) pre_encode_decode_pair(nxt_cb0, nxt_cb1);
        while (generated < max_tokens && pos < max_ctx) {
            if (next_tok == (int)hdr.eos_token_id || next_tok == im_end) break;
            std::string piece = tok.decode_token(next_tok);
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
            generated++;
            sfx_hist.push_back(next_tok);
            if (generated >= max_tokens || pos >= max_ctx) break;
            @autoreleasepool {
                if (ssd_stream) {
                    next_tok = run_decode_token_ssd(next_tok, pos++);
                    continue;
                }
                int max_draft = std::min({sfx_k, max_tokens - generated - 1, max_ctx - pos - 1});
                int draft[Q4_PF_MAX_B];
                int dlen = (max_draft >= 2) ? find_suffix_draft(sfx_hist, max_draft, draft) : 0;
                if (dlen >= 2) {
                    nxt_cb0 = nil; nxt_cb1 = nil;
                    int pred[Q4_PF_MAX_B];
                    int64_t spec_hist[Q4_PF_MAX_B][3];
                    int B = dlen + 1;
                    run_suffix_verify(next_tok, draft, dlen, pos, pred, spec_hist);
                    int n_acc = 0;
                    while (n_acc < dlen && pred[n_acc] == draft[n_acc]) {
                        int at = draft[n_acc];
                        std::string ap = tok.decode_token(at);
                        fwrite(ap.data(), 1, ap.size(), stdout);
                        generated++;
                        sfx_hist.push_back(at);
                        n_acc++;
                    }
                    if (n_acc > 0) fflush(stdout);
                    int n_keep = n_acc + 1;
                    finish_suffix_verify(B, n_keep, spec_hist);
                    pos += n_keep;
                    next_tok = pred[n_acc];
                    sfx_steps++; sfx_drafted += dlen; sfx_accepted += n_acc;
                } else {
                    if (!nxt_cb0) pre_encode_decode_pair(nxt_cb0, nxt_cb1);
                    auto tp0 = std::chrono::steady_clock::now();
                    *(int*)b_token_id.contents = next_tok;
                    *(int*)b_pos.contents = pos++;
                    id<MTLCommandBuffer> cb0 = nxt_cb0, cb1 = nxt_cb1;
                    nxt_cb0 = nil; nxt_cb1 = nil;
                    [cb0 commit];
                    fill_ple_into(next_tok, (uint16_t*)b_ple_emb.contents);
                    [cb1 commit];
                    auto tp1 = std::chrono::steady_clock::now();
                    if (generated + 1 < max_tokens && pos < max_ctx) {
                        pre_encode_decode_pair(nxt_cb0, nxt_cb1);
                    }
                    auto tp2 = std::chrono::steady_clock::now();
                    [cb1 waitUntilCompleted];
                    auto tp3 = std::chrono::steady_clock::now();
                    if (profile_mode && generated >= 5) {
                        sum_ple_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                        sum_enc_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                        sum_wait_ms += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
                        sum_cb0_ms += (cb0.GPUEndTime - cb0.GPUStartTime) * 1000.0;
                        sum_gpu_ms += ((cb0.GPUEndTime - cb0.GPUStartTime) + (cb1.GPUEndTime - cb1.GPUStartTime)) * 1000.0;
                        n_timed++;
                    }
                    next_tok = *(int*)b_token_id.contents;
                }
            }
        }
        nxt_cb0 = nil; nxt_cb1 = nil;
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        fprintf(stderr,
                "\n\n[VortexQ Metal Qwen4-35B-A3B] prompt=%zu tok (%.3fs, %.1f tok/s) | decode=%d tok (%.3fs, %.2f tok/s)",
                prompt_ids.size(), pf_s, (double)prompt_ids.size() / std::max(pf_s, 1e-6),
                generated, dec_s, (double)generated / std::max(dec_s, 1e-6));
        if (sfx_steps > 0) {
            fprintf(stderr, " | suffix_spec: %d steps, %d/%d accepted (%.1f%%)",
                    sfx_steps, sfx_accepted, sfx_drafted, 100.0 * sfx_accepted / std::max(sfx_drafted, 1));
        }
        fprintf(stderr, "\n");
        if (ssd_stream) moe_cache.print_stats();

        if (profile_mode && n_timed > 0) {
            fprintf(stderr,
                    "[Profile Decode] avg over %d tok: ple_cpu=%.3f ms (cb0_gpu=%.3f ms) | enc_hidden=%.3f ms | wait=%.3f ms | metal_gpu=%.3f ms | wall=%.3f ms\n",
                    n_timed, sum_ple_ms / n_timed, sum_cb0_ms / n_timed, sum_enc_ms / n_timed, sum_wait_ms / n_timed,
                    sum_gpu_ms / n_timed, (sum_ple_ms + sum_enc_ms + sum_wait_ms) / n_timed);
            // Per-category GPU microbenchmark: 1 CB per category across all 40 layers (zero CB inflation!)
            std::unordered_map<std::string, double> cat_ms;
            std::vector<std::string> cat_order;
            auto time_cb = [&](const std::string& name, auto&& fn) {
                if (cat_ms.find(name) == cat_ms.end()) { cat_ms[name] = 0.0; cat_order.push_back(name); }
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                fn(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                cat_ms[name] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            };
            constexpr int N_PROF = 5;
            for (int it = 0; it < N_PROF; ++it) {
                auto enc_vq4_h_p = [&](id<MTLComputeCommandEncoder> enc, const QMatSlice& w, id<MTLBuffer> out_b) {
                    GemvParams gp{w.rows, w.cols, 1.0f, 0};
                    uint32_t bqt = w.qtype & ~TYPE_U8_BIT;
                    if (bqt == TYPE_Q8) {
                        [enc setComputePipelineState:pso_q8_h];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:1];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                        [enc setBuffer:out_b offset:0 atIndex:3];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                        int n_tg = (w.cols == 256) ? ((w.rows + 31) / 32) : ((w.rows + 15) / 16);
                        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        return;
                    }
                    if (bqt == TYPE_BF16) {
                        [enc setComputePipelineState:pso_bf16_h];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:1];
                        [enc setBuffer:out_b offset:0 atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        int n_tg = (w.cols == 256) ? ((w.rows + 31) / 32) : ((w.rows + 15) / 16);
                        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        return;
                    }
                    if (bqt == TYPE_VQ6) {
                        [enc setComputePipelineState:pso_vq6_h];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                        [enc setBuffer:w.buf offset:w.s1_off atIndex:1];
                        [enc setBuffer:w.buf offset:w.s2_off atIndex:2];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:3];
                        [enc setBuffer:w.buf offset:w.i1_off atIndex:4];
                        [enc setBuffer:w.buf offset:w.i2_off atIndex:5];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:6];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:7];
                        [enc setBuffer:out_b offset:0 atIndex:8];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                        int n_tg = (w.cols == 256) ? ((w.rows + 31) / 32) : ((w.rows + 15) / 16);
                        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        return;
                    }
                    [enc setComputePipelineState:pso_vq4_h];
                    [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                    [enc setBuffer:w.buf offset:w.s1_off atIndex:1];
                    [enc setBuffer:w.buf offset:w.i0_off atIndex:2];
                    [enc setBuffer:w.buf offset:w.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:5];
                    [enc setBuffer:out_b offset:0 atIndex:6];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                    int n_tg = (w.cols == 256 || w.rows >= 2048) ? ((w.rows + 63) / 64) :
                               (w.rows <= 512) ? ((w.rows + 7) / 8) : ((w.rows + 15) / 16);
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                };
                auto enc_hc_down_p = [&](id<MTLComputeCommandEncoder> enc, const QMatSlice& w) {
                    GemvParams gp{w.rows, w.cols, 1.0f, 0};
                    uint32_t bqt = w.qtype & ~TYPE_U8_BIT;
                    if (bqt == TYPE_Q8) {
                        [enc setComputePipelineState:pso_q8_sk4];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:1];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                        [enc setBuffer:b_hc_down_part offset:0 atIndex:3];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((w.rows + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        return;
                    }
                    if (bqt != TYPE_VQ4) {
                        enc_vq4_h_p(enc, w, b_hc_down);
                        return;
                    }
                    [enc setComputePipelineState:pso_vq4_sk4];
                    [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                    [enc setBuffer:w.buf offset:w.s1_off atIndex:1];
                    [enc setBuffer:w.buf offset:w.i0_off atIndex:2];
                    [enc setBuffer:w.buf offset:w.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:5];
                    [enc setBuffer:b_hc_down_part offset:0 atIndex:6];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                };
                auto enc_hc_up_p = [&](id<MTLComputeCommandEncoder> enc, const QMatSlice& w) {
                    GemvParams gp{w.rows, w.cols, 1.0f, 0};
                    uint32_t bqt = w.qtype & ~TYPE_U8_BIT;
                    if (bqt == TYPE_Q8) {
                        [enc setComputePipelineState:pso_q8_hc_up_fused_sk8];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:1];
                        [enc setBuffer:b_hc_down_part offset:0 atIndex:2];
                        [enc setBuffer:vxq_buf offset:signs_off atIndex:3];
                        [enc setBuffer:b_hc_up offset:0 atIndex:4];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((w.rows + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        return;
                    }
                    if (bqt != TYPE_VQ4) {
                        enc_vq4_h_p(enc, w, b_hc_up);
                        return;
                    }
                    [enc setComputePipelineState:pso_hc_up_fused_sk8];
                    [enc setBuffer:w.buf offset:w.s0_off atIndex:0];
                    [enc setBuffer:w.buf offset:w.s1_off atIndex:1];
                    [enc setBuffer:w.buf offset:w.i0_off atIndex:2];
                    [enc setBuffer:w.buf offset:w.i1_off atIndex:3];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                    [enc setBuffer:b_hc_down_part offset:0 atIndex:5];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:6];
                    [enc setBuffer:b_hc_up offset:0 atIndex:7];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                };
                auto enc_dual512_p = [&](id<MTLComputeCommandEncoder> enc, const QMatSlice& wa, const QMatSlice& wb, id<MTLBuffer> oa, id<MTLBuffer> ob) {
                    if ((wa.qtype & ~TYPE_U8_BIT) != TYPE_VQ4 || (wb.qtype & ~TYPE_U8_BIT) != TYPE_VQ4) {
                        enc_vq4_h_p(enc, wa, oa);
                        enc_vq4_h_p(enc, wb, ob);
                        return;
                    }
                    [enc setComputePipelineState:pso_vq4_dual512];
                    [enc setBuffer:wa.buf offset:wa.s0_off atIndex:0];
                    [enc setBuffer:wa.buf offset:wa.s1_off atIndex:1];
                    [enc setBuffer:wa.buf offset:wa.i0_off atIndex:2];
                    [enc setBuffer:wa.buf offset:wa.i1_off atIndex:3];
                    [enc setBuffer:wb.buf offset:wb.s0_off atIndex:4];
                    [enc setBuffer:wb.buf offset:wb.s1_off atIndex:5];
                    [enc setBuffer:wb.buf offset:wb.i0_off atIndex:6];
                    [enc setBuffer:wb.buf offset:wb.i1_off atIndex:7];
                    [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:8];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:9];
                    [enc setBuffer:oa offset:0 atIndex:10];
                    [enc setBuffer:ob offset:0 atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                };
                auto enc_rht_p = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xin, size_t x_off, int K) {
                    [enc setComputePipelineState:pso_rht];
                    [enc setBuffer:xin offset:x_off atIndex:0];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(K / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                };
                auto enc_gnorm_p = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xin, VxqRef woff, id<MTLBuffer> xout) {
                    NormParams np{Q4_H, hdr.rms_norm_eps};
                    [enc setComputePipelineState:pso_gnorm];
                    [enc setBuffer:xin offset:0 atIndex:0];
                    [enc setBuffer:woff.buf offset:woff.off atIndex:1];
                    [enc setBuffer:xout offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                };
                auto enc_fp16_p = [&](id<MTLComputeCommandEncoder> enc, int M, int K, VxqRef woff, id<MTLBuffer> xin, id<MTLBuffer> xout, size_t out_off = 0) {
                    GemvParams gp{M, K, 1.0f, 0};
                    [enc setComputePipelineState:pso_fp16];
                    [enc setBuffer:woff.buf offset:woff.off atIndex:0];
                    [enc setBuffer:xin offset:0 atIndex:1];
                    [enc setBuffer:xout offset:out_off atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                };
                auto enc_moe_p = [&](id<MTLComputeCommandEncoder> enc, const QMatSlice& w, int M, int K, int per_slot, id<MTLBuffer> xh4, id<MTLBuffer> out_b) {
                    GemvParams gp{M, K, 1.0f, per_slot};
                    int u8 = (w.qtype & TYPE_U8_BIT) ? 1 : 0;
                    uint32_t bqt = w.qtype & ~TYPE_U8_BIT;
                    if (bqt == TYPE_VQ15) {
                        [enc setComputePipelineState:(K == 512) ? pso_moe_vq15_k512[u8] : pso_moe_vq15[u8]];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:1];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:2];
                        [enc setBuffer:w.buf offset:w.i1_off atIndex:3];
                        [enc setBuffer:vxq_buf offset:cb8_h4_off atIndex:4];
                        [enc setBuffer:xh4 offset:0 atIndex:5];
                        [enc setBuffer:out_b offset:0 atIndex:6];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                        [enc setBuffer:w.buf offset:w.s0_u8_off atIndex:8];
                    } else if (bqt == TYPE_MOE_MIXED) {
                        [enc setComputePipelineState:pso_moe_mixed_gu];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:1];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:2];
                        [enc setBuffer:vxq_buf offset:cb8_h4_off atIndex:3];
                        [enc setBuffer:xh4 offset:0 atIndex:4];
                        [enc setBuffer:out_b offset:0 atIndex:5];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                    } else if (bqt == TYPE_VQ4) {
                        [enc setComputePipelineState:pso_moe_vq4[u8]];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:1];
                        [enc setBuffer:w.buf offset:w.s1_off atIndex:2];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:3];
                        [enc setBuffer:w.buf offset:w.i1_off atIndex:4];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:5];
                        [enc setBuffer:xh4 offset:0 atIndex:6];
                        [enc setBuffer:out_b offset:0 atIndex:7];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                        [enc setBuffer:w.buf offset:w.s0_u8_off atIndex:9];
                        [enc setBuffer:w.buf offset:w.s1_u8_off atIndex:10];
                    } else {
                        [enc setComputePipelineState:pso_moe_vq2[u8]];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:w.buf offset:w.s0_off atIndex:1];
                        [enc setBuffer:w.buf offset:w.i0_off atIndex:2];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:3];
                        [enc setBuffer:xh4 offset:0 atIndex:4];
                        [enc setBuffer:out_b offset:0 atIndex:5];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                        [enc setBuffer:w.buf offset:w.s0_u8_off atIndex:7];
                    }
                    int n_tg;
                    if (bqt == TYPE_VQ15) {
                        n_tg = (K == 512) ? ((M + 31) / 32) : ((M + 15) / 16);
                    } else if (bqt == TYPE_MOE_MIXED) {
                        n_tg = (M + 15) / 16;
                    } else if (bqt == TYPE_VQ4) {
                        n_tg = (M + 31) / 32;
                    } else {
                        n_tg = (K == 512) ? ((M + 63) / 64) : ((M + 31) / 32);
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, Q4_TOPK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                };

                time_cb("1. lm_head + argmax (248320x2048)", [&](id<MTLComputeCommandEncoder> enc) {
                    GemvParams gp{V, Q4_H, 1.0f, 0};
                    uint32_t lm_qt = d_lm_head.qtype & ~TYPE_U8_BIT;
                    if (lm_qt == TYPE_Q8) {
                        [enc setComputePipelineState:pso_lmhead_q8_am1];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:1];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:2];
                        [enc setBuffer:b_am_val offset:0 atIndex:3];
                        [enc setBuffer:b_am_idx offset:0 atIndex:4];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    } else if (lm_qt == TYPE_BF16) {
                        [enc setComputePipelineState:pso_lmhead_bf16_am1];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:1];
                        [enc setBuffer:b_am_val offset:0 atIndex:2];
                        [enc setBuffer:b_am_idx offset:0 atIndex:3];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    } else if (lm_qt == TYPE_VQ6) {
                        [enc setComputePipelineState:pso_lmhead_vq6_am1];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.s1_off atIndex:1];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.s2_off atIndex:2];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:3];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.i1_off atIndex:4];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.i2_off atIndex:5];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:6];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:7];
                        [enc setBuffer:b_am_val offset:0 atIndex:8];
                        [enc setBuffer:b_am_idx offset:0 atIndex:9];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                    } else {
                        [enc setComputePipelineState:pso_lmhead_am1];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.s0_off atIndex:0];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.s1_off atIndex:1];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.i0_off atIndex:2];
                        [enc setBuffer:d_lm_head.buf offset:d_lm_head.i1_off atIndex:3];
                        [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:5];
                        [enc setBuffer:b_am_val offset:0 atIndex:6];
                        [enc setBuffer:b_am_idx offset:0 atIndex:7];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_LM_TGS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_am2_256];
                    [enc setBuffer:b_am_val offset:0 atIndex:0];
                    [enc setBuffer:b_am_idx offset:0 atIndex:1];
                    [enc setBuffer:b_token_id offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                time_cb("2. la_qkv + la_z + la_out (30L VQ4)", [&](id<MTLComputeCommandEncoder> enc) {
                    for (uint32_t l = 0; l < hdr.num_layers; ++l) if (!layers[l].is_full_attn) {
                        enc_vq4_h_p(enc, layers[l].la_qkv, b_qkv_raw);
                        enc_vq4_h_p(enc, layers[l].la_z, b_z);
                        enc_vq4_h_p(enc, layers[l].la_out, b_y);
                    }
                });
                time_cb("3. sa_wq+wk+wv+wo (10L VQ4)", [&](id<MTLComputeCommandEncoder> enc) {
                    for (uint32_t l = 0; l < hdr.num_layers; ++l) if (layers[l].is_full_attn) {
                        enc_vq4_h_p(enc, layers[l].sa_wq, b_sa_qg);
                        enc_dual512_p(enc, layers[l].sa_wk, layers[l].sa_wv, b_sa_k, b_sa_v);
                        enc_vq4_h_p(enc, layers[l].sa_wo, b_y);
                    }
                });
                time_cb("4. hc_down + hc_up_fused (81x VQ4)", [&](id<MTLComputeCommandEncoder> enc) {
                    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                        enc_hc_down_p(enc, layers[l].ahc.down);
                        enc_hc_up_p(enc, layers[l].ahc.up);
                        enc_hc_down_p(enc, layers[l].mhc.down);
                        enc_hc_up_p(enc, layers[l].mhc.up);
                    }
                    enc_hc_down_p(enc, final_hc.down);
                    enc_hc_up_p(enc, final_hc.up);
                });
                time_cb("5. moe_gu (40L 8x 1024x2048)", [&](id<MTLComputeCommandEncoder> enc) {
                    for (uint32_t l = 0; l < hdr.num_layers; ++l)
                        enc_moe_p(enc, layers[l].moe_gu, 2 * Q4_MOE_I, Q4_H, 0, b_x_h4, b_exp_gu);
                });
                time_cb("6. moe_dn_fused (40L 8x 2048x512)", [&](id<MTLComputeCommandEncoder> enc) {
                    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                        const auto& w = layers[l].moe_dn;
                        uint32_t dn_bqt = w.qtype & ~TYPE_U8_BIT;
                        int u8 = (w.qtype & TYPE_U8_BIT) ? 1 : 0;
                        if (dn_bqt == TYPE_VQ2 || dn_bqt == TYPE_VQ4 || dn_bqt == TYPE_MOE_MIXED) {
                            GemvParams gp{Q4_H, Q4_MOE_I, 1.0f, 1};
                            if (dn_bqt == TYPE_MOE_MIXED) {
                                [enc setComputePipelineState:pso_moe_mixed_dn_swi];
                                [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                                [enc setBuffer:w.buf offset:w.s0_off atIndex:1];
                                [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:2];
                                [enc setBuffer:vxq_buf offset:cb8_h4_off atIndex:3];
                                [enc setBuffer:b_exp_gu offset:0 atIndex:4];
                                [enc setBuffer:vxq_buf offset:signs_off atIndex:5];
                                [enc setBuffer:b_exp_out offset:0 atIndex:6];
                                [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                            } else if (dn_bqt == TYPE_VQ2) {
                                [enc setComputePipelineState:pso_moe_vq2_dn_swi[u8]];
                                [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                                [enc setBuffer:w.buf offset:w.s0_off atIndex:1];
                                [enc setBuffer:w.buf offset:w.i0_off atIndex:2];
                                [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:3];
                                [enc setBuffer:b_exp_gu offset:0 atIndex:4];
                                [enc setBuffer:vxq_buf offset:signs_off atIndex:5];
                                [enc setBuffer:b_exp_out offset:0 atIndex:6];
                                [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                                [enc setBuffer:w.buf offset:w.s0_u8_off atIndex:8];
                            } else {
                                [enc setComputePipelineState:pso_moe_vq4_dn_swi[u8]];
                                [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                                [enc setBuffer:w.buf offset:w.s0_off atIndex:1];
                                [enc setBuffer:w.buf offset:w.s1_off atIndex:2];
                                [enc setBuffer:w.buf offset:w.i0_off atIndex:3];
                                [enc setBuffer:w.buf offset:w.i1_off atIndex:4];
                                [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:5];
                                [enc setBuffer:b_exp_gu offset:0 atIndex:6];
                                [enc setBuffer:vxq_buf offset:signs_off atIndex:7];
                                [enc setBuffer:b_exp_out offset:0 atIndex:8];
                                [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                                [enc setBuffer:w.buf offset:w.s0_u8_off atIndex:10];
                                [enc setBuffer:w.buf offset:w.s1_u8_off atIndex:11];
                            }
                            int dn_ntg = (dn_bqt == TYPE_VQ2) ? ((Q4_H + 63) / 64) : ((Q4_H + 31) / 32);
                            [enc dispatchThreadgroups:MTLSizeMake(dn_ntg, Q4_TOPK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            enc_moe_p(enc, w, Q4_H, Q4_MOE_I, 1, b_exp_mid_h4, b_exp_out);
                        }
                    }
                });
                time_cb("7. moe_shared_fused (40L dual512+sh_d)", [&](id<MTLComputeCommandEncoder> enc) {
                    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                        enc_dual512_p(enc, layers[l].moe_sh_g, layers[l].moe_sh_u, b_sh_g, b_sh_u);
                        uint32_t sh_qt = layers[l].moe_sh_d.qtype & ~TYPE_U8_BIT;
                        if (sh_qt == TYPE_Q8) {
                            [enc setComputePipelineState:pso_q8_sh_d_fused_swi];
                            [enc setBuffer:layers[l].moe_sh_d.buf offset:layers[l].moe_sh_d.s0_off atIndex:0];
                            [enc setBuffer:layers[l].moe_sh_d.buf offset:layers[l].moe_sh_d.i0_off atIndex:1];
                            [enc setBuffer:b_sh_g offset:0 atIndex:2];
                            [enc setBuffer:b_sh_u offset:0 atIndex:3];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:4];
                            [enc setBuffer:b_sh_o offset:0 atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else if (sh_qt == TYPE_VQ4) {
                            [enc setComputePipelineState:pso_sh_d_fused_swi];
                            [enc setBuffer:layers[l].moe_sh_d.buf offset:layers[l].moe_sh_d.s0_off atIndex:0];
                            [enc setBuffer:layers[l].moe_sh_d.buf offset:layers[l].moe_sh_d.s1_off atIndex:1];
                            [enc setBuffer:layers[l].moe_sh_d.buf offset:layers[l].moe_sh_d.i0_off atIndex:2];
                            [enc setBuffer:layers[l].moe_sh_d.buf offset:layers[l].moe_sh_d.i1_off atIndex:3];
                            [enc setBuffer:vxq_buf offset:cb4_h2_off atIndex:4];
                            [enc setBuffer:b_sh_g offset:0 atIndex:5];
                            [enc setBuffer:b_sh_u offset:0 atIndex:6];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:7];
                            [enc setBuffer:b_sh_o offset:0 atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            [enc setComputePipelineState:pso_sh_swi];
                            [enc setBuffer:b_sh_g offset:0 atIndex:0];
                            [enc setBuffer:b_sh_u offset:0 atIndex:1];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:2];
                            [enc setBuffer:b_x_h4 offset:0 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            enc_vq4_h_p(enc, layers[l].moe_sh_d, b_sh_o);
                        }
                    }
                });
                time_cb("8. moe_gate + router + sh_gate (40L)", [&](id<MTLComputeCommandEncoder> enc) {
                    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                        enc_fp16_p(enc, Q4_E, Q4_H, layers[l].moe_gate, b_x, b_router);
                        [enc setComputePipelineState:pso_router];
                        [enc setBuffer:b_router offset:0 atIndex:0];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                        [enc setBuffer:b_topk_w offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        enc_fp16_p(enc, 1, Q4_H, layers[l].moe_sh_gate, b_x, b_sh_gl);
                    }
                });
                time_cb("9. fused la_conv + gated_delta_rule (30L)", [&](id<MTLComputeCommandEncoder> enc) {
                    for (uint32_t l = 0; l < hdr.num_layers; ++l) if (!layers[l].is_full_attn) {
                        enc_fp16_p(enc, Q4_LA_VH, Q4_H, layers[l].la_in_a, b_x, b_ab, 0);
                        enc_fp16_p(enc, Q4_LA_VH, Q4_H, layers[l].la_in_b, b_x, b_ab, 32 * 4);
                        [enc setComputePipelineState:pso_gdr_s4_conv];
                        [enc setBuffer:b_qkv_raw offset:0 atIndex:0];
                        [enc setBuffer:layers[l].la_conv1d.buf offset:layers[l].la_conv1d.off atIndex:1];
                        [enc setBuffer:la_conv_st[l] offset:0 atIndex:2];
                        [enc setBuffer:b_pos offset:0 atIndex:3];
                        [enc setBuffer:b_ab offset:0 atIndex:4];
                        [enc setBuffer:layers[l].la_A_log.buf offset:layers[l].la_A_log.off atIndex:5];
                        [enc setBuffer:layers[l].la_dt_bias.buf offset:layers[l].la_dt_bias.off atIndex:6];
                        [enc setBuffer:la_state[l] offset:0 atIndex:7];
                        [enc setBuffer:b_la_o_raw offset:0 atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_LA_VH, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:pso_gdr_ng_rht];
                        [enc setBuffer:b_la_o_raw offset:0 atIndex:0];
                        [enc setBuffer:b_z offset:0 atIndex:1];
                        [enc setBuffer:layers[l].la_norm.buf offset:layers[l].la_norm.off atIndex:2];
                        [enc setBuffer:vxq_buf offset:signs_off atIndex:3];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:4];
                        [enc setBytes:&hdr.rms_norm_eps length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_LA_V / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                });
                time_cb("10. small kernels (fused norms/hc/sa)", [&](id<MTLComputeCommandEncoder> enc) {
                    NormParams np{Q4_H, hdr.rms_norm_eps};
                    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                        const auto& lw = layers[l];
                        if (l < 2) {
                            [enc setComputePipelineState:pso_gnorm_rht];
                            [enc setBuffer:b_hc offset:0 atIndex:0];
                            [enc setBuffer:lw.ahc.norm_off.buf offset:lw.ahc.norm_off.off atIndex:1];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:2];
                            [enc setBuffer:b_hn offset:0 atIndex:3];
                            [enc setBuffer:b_x_h4 offset:0 atIndex:4];
                            [enc setBytes:&np length:sizeof(np) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [enc setComputePipelineState:pso_hc_injw];
                        [enc setBuffer:b_hn offset:0 atIndex:0];
                        [enc setBuffer:lw.ahc.inj_off.buf offset:lw.ahc.inj_off.off atIndex:1];
                        [enc setBuffer:b_inj offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_hc_mix_rht];
                        [enc setBuffer:b_hn offset:0 atIndex:0];
                        [enc setBuffer:b_hc_up offset:0 atIndex:1];
                        [enc setBuffer:vxq_buf offset:signs_off atIndex:2];
                        [enc setBuffer:b_x offset:0 atIndex:3];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setComputePipelineState:pso_hc_add_gnorm_rht];
                        [enc setBuffer:b_hc offset:0 atIndex:0];
                        [enc setBuffer:b_y offset:0 atIndex:1];
                        [enc setBuffer:b_inj offset:0 atIndex:2];
                        [enc setBuffer:lw.mhc.norm_off.buf offset:lw.mhc.norm_off.off atIndex:3];
                        [enc setBuffer:vxq_buf offset:signs_off atIndex:4];
                        [enc setBuffer:b_hn offset:0 atIndex:5];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:6];
                        [enc setBytes:&np length:sizeof(np) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_hc_injw];
                        [enc setBuffer:b_hn offset:0 atIndex:0];
                        [enc setBuffer:lw.mhc.inj_off.buf offset:lw.mhc.inj_off.off atIndex:1];
                        [enc setBuffer:b_inj offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_hc_mix_rht];
                        [enc setBuffer:b_hn offset:0 atIndex:0];
                        [enc setBuffer:b_hc_up offset:0 atIndex:1];
                        [enc setBuffer:vxq_buf offset:signs_off atIndex:2];
                        [enc setBuffer:b_x offset:0 atIndex:3];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        if ((lw.moe_dn.qtype & ~TYPE_U8_BIT) == TYPE_VQ15) {
                            [enc setComputePipelineState:pso_moe_swi];
                            [enc setBuffer:b_exp_gu offset:0 atIndex:0];
                            [enc setBuffer:vxq_buf offset:signs_off atIndex:1];
                            [enc setBuffer:b_exp_mid_h4 offset:0 atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(2, Q4_TOPK, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                        VxqRef next_norm_off = (l + 1 < hdr.num_layers) ? layers[l + 1].ahc.norm_off : final_hc.norm_off;
                        [enc setComputePipelineState:pso_moe_comb_hc_gnorm_rht];
                        [enc setBuffer:b_exp_out offset:0 atIndex:0];
                        [enc setBuffer:b_topk_w offset:0 atIndex:1];
                        [enc setBuffer:b_sh_o offset:0 atIndex:2];
                        [enc setBuffer:b_sh_gl offset:0 atIndex:3];
                        [enc setBuffer:b_inj offset:0 atIndex:4];
                        [enc setBuffer:b_hc offset:0 atIndex:5];
                        [enc setBuffer:next_norm_off.buf offset:next_norm_off.off atIndex:6];
                        [enc setBuffer:vxq_buf offset:signs_off atIndex:7];
                        [enc setBuffer:b_hn offset:0 atIndex:8];
                        [enc setBuffer:b_x_h4 offset:0 atIndex:9];
                        [enc setBytes:&np length:sizeof(np) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc setComputePipelineState:pso_hc_mix_rht];
                    [enc setBuffer:b_hn offset:0 atIndex:0];
                    [enc setBuffer:b_hc_up offset:0 atIndex:1];
                    [enc setBuffer:vxq_buf offset:signs_off atIndex:2];
                    [enc setBuffer:b_x offset:0 atIndex:3];
                    [enc setBuffer:b_x_h4 offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_H / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                });
            }
            double sum_cat = 0.0;
            for (const auto& k : cat_order) sum_cat += cat_ms[k] / N_PROF;
            fprintf(stderr, "=== Per-Category GPU Time (ms/tok, sum=%.3f ms) ===\n", sum_cat);
            for (const auto& k : cat_order) {
                double v = cat_ms[k] / N_PROF;
                fprintf(stderr, "  %-36s : %6.3f ms (%4.1f%%)\n", k.c_str(), v, 100.0 * v / std::max(sum_cat, 1e-6));
            }
        }
        return 0;
    }
}
