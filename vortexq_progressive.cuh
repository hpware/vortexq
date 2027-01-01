#pragma once
// VortexQ Bit-Sliced Mid-Riser RHT-256 INT8 Progressive Weight Format (Q3 / Q4 / Q6 / Q8)
// =======================================================================================
// Shared header for CUDA inference engines (vortexq_hy41.cu, vortexq_qwen4.cu) AND
// pure C++17 host verification tests (compilable without nvcc via #ifdef __CUDACC__).
//
// Format Overview:
//   - *.p0_q3.vxq : Standard VXQ2 base (header, codebooks, signs, tokenizer, raw tensors,
//                   FP16 group-128 scales s0 + packed top 3 bits p0 [b7..b5], 3.125 bpw)
//   - *.p1_q4.vxq : Compact VXP1 delta (packed bit b4, +1.000 bpw -> Q4 = 4.125 bpw)
//   - *.p2_q6.vxq : Compact VXP1 delta (packed bits b3..b2, +2.000 bpw -> Q6 = 6.125 bpw)
//   - *.p3_q8.vxq : Compact VXP1 delta (packed bits b1..b0, +2.000 bpw -> Q8 = 8.125 bpw)
//
// Load-time GPU bit-merge kernels assemble ONLY the requested planes (--bits 3|4|6|8 or
// dynamic --vram-budget-gb per-layer / per-expert mixed precision) into native packed
// Q3 (3.125 bpw), Q4 (4.125 bpw), Q6 (6.125 bpw), or Q8 (8.125 bpw) dp4a buffers!

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define VQ_PROG_HD __host__ __device__ __forceinline__
#else
#define VQ_PROG_HD inline
#endif

namespace vxq_prog {

// Progressive qtype IDs (non-overlapping with existing VortexQ v2/v8 qtypes)
constexpr int TYPE_PROG_Q3       = 21;   // s0 [M, K/128] fp16 + p0 [M, K/32, 3] u32 (3.125 bpw)
constexpr int TYPE_PROG_Q4       = 22;   // s0 [M, K/128] fp16 + q4 [M, K/16] int2   (4.125 bpw)
constexpr int TYPE_PROG_Q6       = 23;   // s0 [M, K/128] fp16 + q4 [M, K/16] int2 + p2 [M, K/16] u32 (6.125 bpw)
constexpr int TYPE_PROG_Q8       = 24;   // s0 [M, K/128] fp16 + q8 [M, K/16] int4   (8.125 bpw)
constexpr int TYPE_MOE_PROG      = 25;   // On-disk MoE container: E contiguous TYPE_PROG_Q3 slices
constexpr int TYPE_PROG_SYMM_BIT = 128;  // Bit flag: lossless bijective symmetric grid (u-128)*s
constexpr int PROG_GROUP_SIZE    = 128;

constexpr uint64_t FNV1A64_INIT  = 0xCBF29CE484222325ULL;
constexpr uint64_t FNV1A64_PRIME = 0x100000001B3ULL;

#pragma pack(push, 1)
struct VXPHeader {
    char     magic[4];         // "VXP1"
    uint32_t version;          // 1
    uint32_t plane_id;         // 1 (p1_q4), 2 (p2_q6), 3 (p3_q8)
    uint32_t bits_per_weight;  // 1, 2, or 2
    uint32_t group_size;       // 128
    uint32_t flags;            // bit 0: 0 = mid-riser (u-127.5)*s, 1 = lossless-sym (u-128)*s
    uint32_t num_tensors;
    uint32_t reserved0;
    uint64_t dir_offset;
    uint64_t base_checksum;    // FNV-1a 64-bit hash of p0 signs + progressive tensor names/shapes
    uint64_t reserved1[2];
};
#pragma pack(pop)
static_assert(sizeof(VXPHeader) == 64, "VXPHeader must be 64 bytes");

struct PlaneEntry {
    std::string name;
    int qtype = 0, rows = 0, cols = 0;
    uint64_t offset = 0, nbytes = 0;
};

struct ProgressiveConfig {
    int default_bits    = 0;      // 0 = auto (highest available plane on disk, or budget-driven); else 3, 4, 6, 8
    int dense_bits      = 0;      // 0 = follow default_bits / budget
    int lm_head_bits    = 0;      // 0 = follow dense_bits / budget
    int embed_bits      = 0;      // 0 = follow dense_bits / budget
    int moe_hot_bits    = 0;      // 0 = follow default_bits / budget
    int moe_cold_bits   = 0;      // 0 = follow moe_hot_bits / default_bits / budget
    float moe_hot_frac  = 0.25f;  // fraction of experts treated as hot when hot != cold
    double vram_budget_gb = 0.0;  // >0: dynamic VRAM budget solver across dense & per-expert MoE
};

// ============================================================================
// Helper Queries & Size Calculators
// ============================================================================
VQ_PROG_HD bool is_prog_qtype(int qtype) {
    int b = qtype & ~(64 | TYPE_PROG_SYMM_BIT);
    return b == TYPE_PROG_Q3 || b == TYPE_PROG_Q4 || b == TYPE_PROG_Q6 || b == TYPE_PROG_Q8;
}

VQ_PROG_HD bool is_moe_prog_qtype(int qtype) {
    return (qtype & ~(64 | TYPE_PROG_SYMM_BIT)) == TYPE_MOE_PROG;
}

VQ_PROG_HD bool is_prog_symm(int qtype) {
    return (qtype & TYPE_PROG_SYMM_BIT) != 0;
}

VQ_PROG_HD int clamp_prog_bits(int req, int max_avail) {
    int b = (req <= 0) ? max_avail : req;
    if (b > max_avail) b = max_avail;
    if (b >= 8) return 8;
    if (b >= 6) return 6;
    if (b >= 4) return 4;
    return 3;
}

VQ_PROG_HD int bits_to_prog_qtype(int bits, bool symm) {
    int qt = TYPE_PROG_Q3;
    if (bits >= 8) qt = TYPE_PROG_Q8;
    else if (bits >= 6) qt = TYPE_PROG_Q6;
    else if (bits >= 4) qt = TYPE_PROG_Q4;
    return symm ? (qt | TYPE_PROG_SYMM_BIT) : qt;
}

VQ_PROG_HD size_t s0_nbytes(int rows, int cols) {
    return (size_t)rows * (size_t)(cols / PROG_GROUP_SIZE) * 2ULL;
}

VQ_PROG_HD size_t plane_payload_nbytes(int rows, int cols, int plane_id) {
    size_t n32 = (size_t)rows * (size_t)(cols / 32);
    if (plane_id == 0) return s0_nbytes(rows, cols) + n32 * 12ULL;  // s0 + p0
    if (plane_id == 1) return n32 * 4ULL;                           // p1
    if (plane_id == 2) return n32 * 8ULL;                           // p2
    if (plane_id == 3) return n32 * 8ULL;                           // p3
    return 0;
}

VQ_PROG_HD size_t p0_data_nbytes(int rows, int cols) {
    return (size_t)rows * (size_t)(cols / 32) * 12ULL;
}

VQ_PROG_HD size_t gpu_mat_nbytes(int rows, int cols, int bits) {
    size_t sb = s0_nbytes(rows, cols);
    if (bits <= 3) return sb + (size_t)rows * (size_t)(cols / 32) * 12ULL;  // 3.125 bpw
    if (bits <= 4) return sb + (size_t)rows * (size_t)(cols / 2);           // 4.125 bpw
    if (bits <= 6) return sb + (size_t)rows * (size_t)(cols / 2) + (size_t)rows * (size_t)(cols / 4);  // 6.125 bpw
    return sb + (size_t)rows * (size_t)cols;                                // 8.125 bpw
}

inline uint64_t fnv1a64_update(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= FNV1A64_PRIME;
    }
    return h;
}

inline uint64_t fnv1a64_tensor_meta(uint64_t h, const std::string& name, uint32_t rows, uint32_t cols) {
    h = fnv1a64_update(h, name.data(), name.size());
    h = fnv1a64_update(h, &rows, 4);
    h = fnv1a64_update(h, &cols, 4);
    return h;
}

// ============================================================================
// Core SIMD 4-Byte Swizzled Bit-Unpack & Bit-Merge Primitives (Host & Device!)
// Operates on 32 weights = 8 x 4-byte dp4a SIMD vectors (v0..v7).
// ============================================================================
VQ_PROG_HD void unpack_p0_32(
    uint32_t w0, uint32_t w1, uint32_t w2,
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3,
    uint32_t& v4, uint32_t& v5, uint32_t& v6, uint32_t& v7) {
    v0 =  w0       & 0x07070707u;
    v1 = (w0 >> 3) & 0x07070707u;
    v2 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x01010101u) << 2);
    v3 = (w1 >> 1) & 0x07070707u;
    v4 = (w1 >> 4) & 0x07070707u;
    v5 = ((w1 >> 7) & 0x01010101u) | ((w2 & 0x03030303u) << 1);
    v6 = (w2 >> 2) & 0x07070707u;
    v7 = (w2 >> 5) & 0x07070707u;
}

VQ_PROG_HD void merge_p0_p1_to_q4_32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t p1_w,
    uint32_t& q4_0, uint32_t& q4_1, uint32_t& q4_2, uint32_t& q4_3,
    uint32_t& q4_4, uint32_t& q4_5, uint32_t& q4_6, uint32_t& q4_7) {
    uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
    unpack_p0_32(w0, w1, w2, v0, v1, v2, v3, v4, v5, v6, v7);
    q4_0 = (v0 << 1) | ( p1_w       & 0x01010101u);
    q4_1 = (v1 << 1) | ((p1_w >> 1) & 0x01010101u);
    q4_2 = (v2 << 1) | ((p1_w >> 2) & 0x01010101u);
    q4_3 = (v3 << 1) | ((p1_w >> 3) & 0x01010101u);
    q4_4 = (v4 << 1) | ((p1_w >> 4) & 0x01010101u);
    q4_5 = (v5 << 1) | ((p1_w >> 5) & 0x01010101u);
    q4_6 = (v6 << 1) | ((p1_w >> 6) & 0x01010101u);
    q4_7 = (v7 << 1) | ((p1_w >> 7) & 0x01010101u);
}

// Pack 32 Q4 values (q4_0..q4_7) into two native int2-equivalent (px, py) pairs:
//   lo_x = q4_0 | (q4_1 << 4), lo_y = q4_2 | (q4_3 << 4)
//   hi_x = q4_4 | (q4_5 << 4), hi_y = q4_6 | (q4_7 << 4)
VQ_PROG_HD void pack_q4_pairs_32(
    uint32_t q4_0, uint32_t q4_1, uint32_t q4_2, uint32_t q4_3,
    uint32_t q4_4, uint32_t q4_5, uint32_t q4_6, uint32_t q4_7,
    uint32_t& lo_x, uint32_t& lo_y, uint32_t& hi_x, uint32_t& hi_y) {
    lo_x = q4_0 | (q4_1 << 4);
    lo_y = q4_2 | (q4_3 << 4);
    hi_x = q4_4 | (q4_5 << 4);
    hi_y = q4_6 | (q4_7 << 4);
}

// Merge all 4 planes (p0 + p1 + p2 + p3) -> 8 signed int8x4 words (u ^ 0x80 = u - 128)
// Contiguous linear weight order [0..31] matching native VortexQ Q8 int4 layout!
VQ_PROG_HD void merge_all_to_q8_32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t p1_w,
    uint32_t p2_lo, uint32_t p2_hi, uint32_t p3_lo, uint32_t p3_hi,
    uint32_t& u0, uint32_t& u1, uint32_t& u2, uint32_t& u3,
    uint32_t& u4, uint32_t& u5, uint32_t& u6, uint32_t& u7) {
    uint32_t q4_0, q4_1, q4_2, q4_3, q4_4, q4_5, q4_6, q4_7;
    merge_p0_p1_to_q4_32(w0, w1, w2, p1_w, q4_0, q4_1, q4_2, q4_3, q4_4, q4_5, q4_6, q4_7);
    u0 = ((((q4_0 << 2) | ( p2_lo       & 0x03030303u)) << 2) | ( p3_lo       & 0x03030303u)) ^ 0x80808080u;
    u1 = ((((q4_1 << 2) | ((p2_lo >> 2) & 0x03030303u)) << 2) | ((p3_lo >> 2) & 0x03030303u)) ^ 0x80808080u;
    u2 = ((((q4_2 << 2) | ((p2_lo >> 4) & 0x03030303u)) << 2) | ((p3_lo >> 4) & 0x03030303u)) ^ 0x80808080u;
    u3 = ((((q4_3 << 2) | ((p2_lo >> 6) & 0x03030303u)) << 2) | ((p3_lo >> 6) & 0x03030303u)) ^ 0x80808080u;
    u4 = ((((q4_4 << 2) | ( p2_hi       & 0x03030303u)) << 2) | ( p3_hi       & 0x03030303u)) ^ 0x80808080u;
    u5 = ((((q4_5 << 2) | ((p2_hi >> 2) & 0x03030303u)) << 2) | ((p3_hi >> 2) & 0x03030303u)) ^ 0x80808080u;
    u6 = ((((q4_6 << 2) | ((p2_hi >> 4) & 0x03030303u)) << 2) | ((p3_hi >> 4) & 0x03030303u)) ^ 0x80808080u;
    u7 = ((((q4_7 << 2) | ((p2_hi >> 6) & 0x03030303u)) << 2) | ((p3_hi >> 6) & 0x03030303u)) ^ 0x80808080u;
}

// Unpack 16 Q6 weights from packed q4 (lo_x, lo_y) + p2w into 4 dp4a-ready int8x4 words (values in 0..63)
VQ_PROG_HD void unpack_q6_16(
    uint32_t q4x, uint32_t q4y, uint32_t p2w,
    uint32_t& q6a, uint32_t& q6b, uint32_t& q6c, uint32_t& q6d) {
    q6a = (((q4x & 0x0F0F0F0Fu) << 2))       | ( p2w       & 0x03030303u);
    q6b = ((((q4x >> 4) & 0x0F0F0F0Fu) << 2)) | ((p2w >> 2) & 0x03030303u);
    q6c = (((q4y & 0x0F0F0F0Fu) << 2))       | ((p2w >> 4) & 0x03030303u);
    q6d = ((((q4y >> 4) & 0x0F0F0F0Fu) << 2)) | ((p2w >> 6) & 0x03030303u);
}

// ============================================================================
// Plane File Discovery, Directory Parsing & Dynamic VRAM Budget Planner (Host)
// ============================================================================
inline std::vector<PlaneEntry> parse_plane_dir_json(const std::string& s) {
    std::vector<PlaneEntry> out;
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
            PlaneEntry m;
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
            out.push_back(std::move(m));
        } else i++;
    }
    return out;
}

inline void pread_exact(int fd, void* dst, size_t nbytes, off_t off) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, off + (off_t)done);
        if (r <= 0) {
            perror("vxq_prog pread");
            exit(1);
        }
        done += (size_t)r;
    }
}

struct ProgressivePlaneSet {
    bool is_progressive = false;
    int max_avail_bits = 3;
    std::string paths[4];
    int fds[4] = {-1, -1, -1, -1};
    VXPHeader hdrs[4]{};
    std::unordered_map<std::string, PlaneEntry> dirs[4];  // populated for planes 1..3

    ~ProgressivePlaneSet() { close_all(); }

    void close_all() {
        for (int i = 1; i < 4; ++i) {
            if (fds[i] >= 0) { close(fds[i]); fds[i] = -1; }
        }
    }

    static bool has_p0_suffix(const std::string& p) {
        const std::string suf = ".p0_q3.vxq";
        return p.size() > suf.size() && p.compare(p.size() - suf.size(), suf.size(), suf) == 0;
    }

    // Open companion plane files (p1_q4, p2_q6, p3_q8) next to a .p0_q3.vxq shard.
    // Verifies VXP1 magic, plane_id, and base_checksum (when expected_checksum != 0).
    bool open_companions(const std::string& p0_path, uint64_t expected_checksum = 0) {
        close_all();
        is_progressive = false;
        max_avail_bits = 3;
        paths[0] = p0_path;
        if (!has_p0_suffix(p0_path)) return false;

        is_progressive = true;
        std::string stem = p0_path.substr(0, p0_path.size() - 10);  // strip ".p0_q3.vxq"
        static const char* SUFS[4] = {".p0_q3.vxq", ".p1_q4.vxq", ".p2_q6.vxq", ".p3_q8.vxq"};
        static const int BITS_AT[4] = {3, 4, 6, 8};

        for (int pid = 1; pid <= 3; ++pid) {
            paths[pid] = stem + SUFS[pid];
            struct stat st{};
            if (stat(paths[pid].c_str(), &st) != 0) break;  // stop at first missing plane
            int fd = open(paths[pid].c_str(), O_RDONLY);
            if (fd < 0) break;
            VXPHeader h{};
            pread_exact(fd, &h, sizeof(VXPHeader), 0);
            if (memcmp(h.magic, "VXP1", 4) != 0 || h.plane_id != (uint32_t)pid) {
                fprintf(stderr, "[vxq_prog] Invalid VXP1 header in %s\n", paths[pid].c_str());
                close(fd);
                exit(1);
            }
            if (expected_checksum != 0 && h.base_checksum != expected_checksum) {
                fprintf(stderr, "[vxq_prog] Checksum mismatch in %s (got 0x%llx, expected 0x%llx)\n",
                        paths[pid].c_str(), (unsigned long long)h.base_checksum, (unsigned long long)expected_checksum);
                close(fd);
                exit(1);
            }
            uint64_t dlen = 0;
            pread_exact(fd, &dlen, 8, (off_t)h.dir_offset);
            std::string djson((size_t)dlen, '\0');
            pread_exact(fd, djson.data(), (size_t)dlen, (off_t)(h.dir_offset + 8));
            auto entries = parse_plane_dir_json(djson);
            dirs[pid].clear();
            for (auto& e : entries) dirs[pid][e.name] = std::move(e);
            fds[pid] = fd;
            hdrs[pid] = h;
            max_avail_bits = BITS_AT[pid];
        }
        return true;
    }

    int planes_needed(int bits) const {
        if (bits <= 3) return 1;
        if (bits <= 4) return 2;
        if (bits <= 6) return 3;
        return 4;
    }
};

// Dynamic VRAM Budget Solver:
// Given fixed_bytes (non-sliced tensors + KV/activation reserve), dense tensor sizes,
// and MoE expert dimensions + salience scores, assigns per-tensor & per-expert bit widths
// from {3, 4, 6, 8} <= max_avail_bits to maximize quality within budget_bytes!
struct BudgetTarget {
    int rows = 0, cols = 0;
    int priority = 1;       // 0 = lm_head/embed (highest), 1 = dense, 2 = MoE expert
    float salience = 1.0f;  // within same priority, higher salience upgrades first
    int assigned_bits = 3;
};

inline void solve_vram_budget(
    std::vector<BudgetTarget>& targets,
    size_t fixed_bytes,
    size_t budget_bytes,
    int max_avail_bits) {
    max_avail_bits = clamp_prog_bits(max_avail_bits, 8);
    size_t used = fixed_bytes;
    for (auto& t : targets) {
        t.assigned_bits = 3;
        used += gpu_mat_nbytes(t.rows, t.cols, 3);
    }
    if (used >= budget_bytes || max_avail_bits <= 3) return;

    // Order targets by (priority ASC, salience DESC)
    std::vector<size_t> order(targets.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (targets[a].priority != targets[b].priority) return targets[a].priority < targets[b].priority;
        return targets[a].salience > targets[b].salience;
    });

    // Staged ladder: first bring priority 0 & 1 up to Q4->Q6->Q8, then MoE experts Q4->Q6->Q8
    const int ladder[] = {4, 6, 8};
    // Pass 1: priority 0 (lm_head/embed) and priority 1 (dense) get full ladder priority
    for (int prio = 0; prio <= 1; ++prio) {
        for (int next_b : ladder) {
            if (next_b > max_avail_bits) break;
            for (size_t idx : order) {
                auto& t = targets[idx];
                if (t.priority != prio || t.assigned_bits >= next_b) continue;
                size_t delta = gpu_mat_nbytes(t.rows, t.cols, next_b) - gpu_mat_nbytes(t.rows, t.cols, t.assigned_bits);
                if (used + delta <= budget_bytes) {
                    t.assigned_bits = next_b;
                    used += delta;
                }
            }
        }
    }
    // Pass 2: MoE experts (priority 2) upgrade by salience stage-by-stage (Q3->Q4, then Q4->Q6, then Q6->Q8)
    for (int next_b : ladder) {
        if (next_b > max_avail_bits) break;
        for (size_t idx : order) {
            auto& t = targets[idx];
            if (t.priority != 2 || t.assigned_bits >= next_b) continue;
            size_t delta = gpu_mat_nbytes(t.rows, t.cols, next_b) - gpu_mat_nbytes(t.rows, t.cols, t.assigned_bits);
            if (used + delta <= budget_bytes) {
                t.assigned_bits = next_b;
                used += delta;
            }
        }
    }
}

// Assign per-expert bit widths for a single MoE layer given salience[E] and ProgressiveConfig
inline std::vector<int> plan_moe_expert_bits(
    int E, const float* salience, const ProgressiveConfig& cfg, int max_avail_bits,
    int rows_per_exp = 0, int cols_per_exp = 0, size_t layer_moe_budget = 0) {
    std::vector<int> plan(E, clamp_prog_bits(cfg.default_bits, max_avail_bits));
    if (layer_moe_budget > 0 && rows_per_exp > 0 && cols_per_exp > 0) {
        std::vector<BudgetTarget> tgts(E);
        for (int e = 0; e < E; ++e) {
            tgts[e] = {rows_per_exp, cols_per_exp, 2, salience ? salience[e] : 1.0f, 3};
        }
        solve_vram_budget(tgts, 0, layer_moe_budget, max_avail_bits);
        for (int e = 0; e < E; ++e) plan[e] = tgts[e].assigned_bits;
        return plan;
    }
    int hot_b = clamp_prog_bits(cfg.moe_hot_bits > 0 ? cfg.moe_hot_bits : cfg.default_bits, max_avail_bits);
    int cold_b = clamp_prog_bits(cfg.moe_cold_bits > 0 ? cfg.moe_cold_bits : hot_b, max_avail_bits);
    if (hot_b == cold_b || salience == nullptr) {
        std::fill(plan.begin(), plan.end(), hot_b);
        return plan;
    }
    std::vector<int> ord(E);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return salience[a] > salience[b]; });
    int n_hot = std::max(0, std::min(E, (int)std::lrintf(cfg.moe_hot_frac * (float)E)));
    for (int i = 0; i < E; ++i) plan[ord[i]] = (i < n_hot) ? hot_b : cold_b;
    return plan;
}

// ============================================================================
// CUDA Load-Time Bit-Merge Kernels & Native Zero-Slowdown DP4A GEMV/GEMM Kernels
// ============================================================================
#ifdef __CUDACC__

__device__ __forceinline__ int prog_dp4a(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// ---- Load-time GPU bit-plane merge kernels (1 thread = 32 weights, coalesced!) ----
// Merge p0 (3 u32) + p1 (1 u32) -> native Q4 packed int2 (2 int2 / 32 weights, 4.125 bpw)
__global__ void prog_merge_to_q4_kernel(
    size_t n_blk32,
    const uint32_t* __restrict__ p0_u32,
    const uint32_t* __restrict__ p1_u32,
    int2* __restrict__ out_q4_i2) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blk32) return;
    uint32_t w0 = p0_u32[i * 3 + 0];
    uint32_t w1 = p0_u32[i * 3 + 1];
    uint32_t w2 = p0_u32[i * 3 + 2];
    uint32_t p1 = p1_u32[i];
    uint32_t q4_0, q4_1, q4_2, q4_3, q4_4, q4_5, q4_6, q4_7;
    merge_p0_p1_to_q4_32(w0, w1, w2, p1, q4_0, q4_1, q4_2, q4_3, q4_4, q4_5, q4_6, q4_7);
    uint32_t lx, ly, hx, hy;
    pack_q4_pairs_32(q4_0, q4_1, q4_2, q4_3, q4_4, q4_5, q4_6, q4_7, lx, ly, hx, hy);
    out_q4_i2[i * 2 + 0] = make_int2((int)lx, (int)ly);
    out_q4_i2[i * 2 + 1] = make_int2((int)hx, (int)hy);
}

// Merge p0 + p1 + p2 -> native Q6 (out_q4_i2 [4 bpw] + out_p2_u32 [2 bpw] = 6.125 bpw)
__global__ void prog_merge_to_q6_kernel(
    size_t n_blk32,
    const uint32_t* __restrict__ p0_u32,
    const uint32_t* __restrict__ p1_u32,
    const uint32_t* __restrict__ p2_u32,
    int2* __restrict__ out_q4_i2,
    uint32_t* __restrict__ out_p2_u32) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blk32) return;
    uint32_t w0 = p0_u32[i * 3 + 0];
    uint32_t w1 = p0_u32[i * 3 + 1];
    uint32_t w2 = p0_u32[i * 3 + 2];
    uint32_t p1 = p1_u32[i];
    uint32_t q4_0, q4_1, q4_2, q4_3, q4_4, q4_5, q4_6, q4_7;
    merge_p0_p1_to_q4_32(w0, w1, w2, p1, q4_0, q4_1, q4_2, q4_3, q4_4, q4_5, q4_6, q4_7);
    uint32_t lx, ly, hx, hy;
    pack_q4_pairs_32(q4_0, q4_1, q4_2, q4_3, q4_4, q4_5, q4_6, q4_7, lx, ly, hx, hy);
    out_q4_i2[i * 2 + 0]  = make_int2((int)lx, (int)ly);
    out_q4_i2[i * 2 + 1]  = make_int2((int)hx, (int)hy);
    out_p2_u32[i * 2 + 0] = p2_u32[i * 2 + 0];
    out_p2_u32[i * 2 + 1] = p2_u32[i * 2 + 1];
}

// Merge p0 + p1 + p2 + p3 -> native Q8 int4 (2 int4 / 32 weights, 8.125 bpw, bit-exact!)
__global__ void prog_merge_to_q8_kernel(
    size_t n_blk32,
    const uint32_t* __restrict__ p0_u32,
    const uint32_t* __restrict__ p1_u32,
    const uint32_t* __restrict__ p2_u32,
    const uint32_t* __restrict__ p3_u32,
    int4* __restrict__ out_q8_i4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blk32) return;
    uint32_t w0 = p0_u32[i * 3 + 0];
    uint32_t w1 = p0_u32[i * 3 + 1];
    uint32_t w2 = p0_u32[i * 3 + 2];
    uint32_t p1 = p1_u32[i];
    uint32_t p2_lo = p2_u32[i * 2 + 0], p2_hi = p2_u32[i * 2 + 1];
    uint32_t p3_lo = p3_u32[i * 2 + 0], p3_hi = p3_u32[i * 2 + 1];
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    merge_all_to_q8_32(w0, w1, w2, p1, p2_lo, p2_hi, p3_lo, p3_hi,
                       u0, u1, u2, u3, u4, u5, u6, u7);
    out_q8_i4[i * 2 + 0] = make_int4((int)u0, (int)u1, (int)u2, (int)u3);
    out_q8_i4[i * 2 + 1] = make_int4((int)u4, (int)u5, (int)u6, (int)u7);
}

// Expand Q3 (32*q3 - 112), Q4 (16*q4 - 120), or Q6 (4*q6 - 126) into exact signed int8 [-126..+126]
// Used for specialized Q8-only consumers (e.g., absorbed MLA kv_b_proj or embed_tokens lookup)
// so they work at ANY bit-width (--bits 3|4|6|8) with zero extra kernel variants!
__global__ void prog_expand_to_i8_kernel(
    size_t n_blk32, int bits,
    const uint32_t* __restrict__ p0_u32,
    const uint32_t* __restrict__ p1_u32,
    const uint32_t* __restrict__ p2_u32,
    int4* __restrict__ out_i8_i4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blk32) return;
    uint32_t w0 = p0_u32[i * 3 + 0], w1 = p0_u32[i * 3 + 1], w2 = p0_u32[i * 3 + 2];
    uint32_t v[8];
    if (bits <= 3) {
        unpack_p0_32(w0, w1, w2, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t res = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int q = (int)((v[k] >> (b * 8)) & 7u);
                int8_t val = (int8_t)(q * 32 - 112);
                res |= ((uint32_t)(uint8_t)val) << (b * 8);
            }
            v[k] = res;
        }
    } else if (bits <= 4) {
        uint32_t p1 = p1_u32[i];
        merge_p0_p1_to_q4_32(w0, w1, w2, p1, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t res = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int q = (int)((v[k] >> (b * 8)) & 15u);
                int8_t val = (int8_t)(q * 16 - 120);
                res |= ((uint32_t)(uint8_t)val) << (b * 8);
            }
            v[k] = res;
        }
    } else {
        uint32_t p1 = p1_u32[i];
        uint32_t p2_lo = p2_u32[i * 2 + 0], p2_hi = p2_u32[i * 2 + 1];
        merge_p0_p1_to_q4_32(w0, w1, w2, p1, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t p2w = (k < 4) ? p2_lo : p2_hi;
            int sh = (k & 3) * 2;
            uint32_t q6 = (v[k] << 2) | ((p2w >> sh) & 0x03030303u);
            uint32_t res = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int q = (int)((q6 >> (b * 8)) & 63u);
                int8_t val = (int8_t)(q * 4 - 126);
                res |= ((uint32_t)(uint8_t)val) << (b * 8);
            }
            v[k] = res;
        }
    }
    out_i8_i4[i * 2 + 0] = make_int4((int)v[0], (int)v[1], (int)v[2], (int)v[3]);
    out_i8_i4[i * 2 + 1] = make_int4((int)v[4], (int)v[5], (int)v[6], (int)v[7]);
}

inline void launch_gpu_expand_to_i8(
    int rows, int cols, int target_bits,
    const uint8_t* d_p0_full, const uint8_t* d_p1, const uint8_t* d_p2, const uint8_t* d_p3,
    uint8_t* dst_gpu, cudaStream_t stream) {
    size_t sb = s0_nbytes(rows, cols);
    size_t n32 = (size_t)rows * (size_t)(cols / 32);
    cudaMemcpyAsync(dst_gpu, d_p0_full, sb, cudaMemcpyDeviceToDevice, stream);
    const uint32_t* p0_u32 = (const uint32_t*)(d_p0_full + sb);
    int4* body = (int4*)(dst_gpu + sb);
    int blocks = (int)((n32 + 255) / 256);
    if (target_bits >= 8) {
        prog_merge_to_q8_kernel<<<blocks, 256, 0, stream>>>(
            n32, p0_u32, (const uint32_t*)d_p1, (const uint32_t*)d_p2, (const uint32_t*)d_p3, body);
    } else {
        prog_expand_to_i8_kernel<<<blocks, 256, 0, stream>>>(
            n32, target_bits, p0_u32, (const uint32_t*)d_p1, (const uint32_t*)d_p2, body);
    }
}

// ---- Native Progressive Q3 dp4a GEMM (3.125 bpw, zero merge needed!) ----
// Weight-stationary register-tiled across NB tokens (works for NB=1 decode & NB=8 verify/prefill!)
template <typename OutT, int NB>
__global__ void __launch_bounds__(256) prog_q3_dp4a_gemm_kernel(
    int M, int K, bool symm,
    const half* __restrict__ s0, const uint32_t* __restrict__ p0_u32,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all,
    OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int n32 = K >> 5, n16 = K >> 4, ng = K >> 7, nblk = K >> 8;
    const half* rs0 = s0 + (size_t)row0 * ng;
    const uint32_t* rp0 = p0_u32 + (size_t)row0 * (size_t)n32 * 3;
    bool has1 = (row0 + 1 < M);
    float neg_bias = symm ? -112.5f : -112.0f;

    float acc0[NB], acc1[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    for (int i32 = lane; i32 < n32; i32 += 32) {
        uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
        unpack_p0_32(__ldg(rp0 + i32 * 3 + 0), __ldg(rp0 + i32 * 3 + 1), __ldg(rp0 + i32 * 3 + 2),
                     v0, v1, v2, v3, v4, v5, v6, v7);
        float ws0 = __half2float(__ldg(rs0 + (i32 >> 2)));

        uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
        float ws1 = 0.0f;
        if (has1) {
            const uint32_t* rp1 = rp0 + (size_t)n32 * 3;
            unpack_p0_32(__ldg(rp1 + i32 * 3 + 0), __ldg(rp1 + i32 * 3 + 1), __ldg(rp1 + i32 * 3 + 2),
                         w0, w1, w2, w3, w4, w5, w6, w7);
            ws1 = __half2float(__ldg(rs0 + ng + (i32 >> 2)));
        }
        int xblk = i32 >> 3;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            int4 xa = __ldg(x4_all + (size_t)b * n16 + i32 * 2 + 0);
            int4 xb = __ldg(x4_all + (size_t)b * n16 + i32 * 2 + 1);
            float xs = __ldg(xsc_all + (size_t)b * nblk + xblk);
            int xsum = prog_dp4a(0x01010101, xa.x, prog_dp4a(0x01010101, xa.y, prog_dp4a(0x01010101, xa.z, prog_dp4a(0x01010101, xa.w,
                       prog_dp4a(0x01010101, xb.x, prog_dp4a(0x01010101, xb.y, prog_dp4a(0x01010101, xb.z, prog_dp4a(0x01010101, xb.w, 0))))))));
            int d0 = prog_dp4a((int)v0, xa.x, prog_dp4a((int)v1, xa.y, prog_dp4a((int)v2, xa.z, prog_dp4a((int)v3, xa.w,
                     prog_dp4a((int)v4, xb.x, prog_dp4a((int)v5, xb.y, prog_dp4a((int)v6, xb.z, prog_dp4a((int)v7, xb.w, 0))))))));
            acc0[b] = fmaf(ws0 * xs, fmaf(32.0f, (float)d0, neg_bias * (float)xsum), acc0[b]);
            if (has1) {
                int d1 = prog_dp4a((int)w0, xa.x, prog_dp4a((int)w1, xa.y, prog_dp4a((int)w2, xa.z, prog_dp4a((int)w3, xa.w,
                         prog_dp4a((int)w4, xb.x, prog_dp4a((int)w5, xb.y, prog_dp4a((int)w6, xb.z, prog_dp4a((int)w7, xb.w, 0))))))));
                acc1[b] = fmaf(ws1 * xs, fmaf(32.0f, (float)d1, neg_bias * (float)xsum), acc1[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        for (int m = 16; m > 0; m >>= 1) {
            acc0[b] += __shfl_xor_sync(0xffffffffu, acc0[b], m);
            if (has1) acc1[b] += __shfl_xor_sync(0xffffffffu, acc1[b], m);
        }
        if (lane == 0) {
            if constexpr (std::is_same<OutT, half>::value) {
                out_all[(size_t)b * M + row0] = __float2half(acc0[b]);
                if (has1) out_all[(size_t)b * M + row0 + 1] = __float2half(acc1[b]);
            } else {
                out_all[(size_t)b * M + row0] = acc0[b];
                if (has1) out_all[(size_t)b * M + row0 + 1] = acc1[b];
            }
        }
    }
}

// ---- Native Progressive Q4 dp4a GEMM (4.125 bpw, half traffic of Q8!) ----
template <typename OutT, int NB>
__global__ void __launch_bounds__(256) prog_q4_dp4a_gemm_kernel(
    int M, int K, bool symm,
    const half* __restrict__ s0, const int2* __restrict__ q4_i2,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all,
    OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int n16 = K >> 4, ng = K >> 7, nblk = K >> 8;
    const half* rs0 = s0 + (size_t)row0 * ng;
    const int2* rq0 = q4_i2 + (size_t)row0 * n16;
    bool has1 = (row0 + 1 < M);
    float neg_bias = symm ? -120.5f : -120.0f;

    float acc0[NB], acc1[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    for (int idx = lane; idx < n16; idx += 32) {
        int2 p0 = __ldg(rq0 + idx);
        uint32_t u0a = (uint32_t)p0.x & 0x0F0F0F0Fu;
        uint32_t u0b = ((uint32_t)p0.x >> 4) & 0x0F0F0F0Fu;
        uint32_t u0c = (uint32_t)p0.y & 0x0F0F0F0Fu;
        uint32_t u0d = ((uint32_t)p0.y >> 4) & 0x0F0F0F0Fu;
        float ws0 = __half2float(__ldg(rs0 + (idx >> 3)));

        uint32_t u1a = 0, u1b = 0, u1c = 0, u1d = 0;
        float ws1 = 0.0f;
        if (has1) {
            int2 p1 = __ldg(rq0 + n16 + idx);
            u1a = (uint32_t)p1.x & 0x0F0F0F0Fu;
            u1b = ((uint32_t)p1.x >> 4) & 0x0F0F0F0Fu;
            u1c = (uint32_t)p1.y & 0x0F0F0F0Fu;
            u1d = ((uint32_t)p1.y >> 4) & 0x0F0F0F0Fu;
            ws1 = __half2float(__ldg(rs0 + ng + (idx >> 3)));
        }
        int xblk = idx >> 4;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            int4 xv = __ldg(x4_all + (size_t)b * n16 + idx);
            float xs = __ldg(xsc_all + (size_t)b * nblk + xblk);
            int xsum = prog_dp4a(0x01010101, xv.x, prog_dp4a(0x01010101, xv.y, prog_dp4a(0x01010101, xv.z, prog_dp4a(0x01010101, xv.w, 0))));
            int d0 = prog_dp4a((int)u0a, xv.x, prog_dp4a((int)u0b, xv.y, prog_dp4a((int)u0c, xv.z, prog_dp4a((int)u0d, xv.w, 0))));
            acc0[b] = fmaf(ws0 * xs, fmaf(16.0f, (float)d0, neg_bias * (float)xsum), acc0[b]);
            if (has1) {
                int d1 = prog_dp4a((int)u1a, xv.x, prog_dp4a((int)u1b, xv.y, prog_dp4a((int)u1c, xv.z, prog_dp4a((int)u1d, xv.w, 0))));
                acc1[b] = fmaf(ws1 * xs, fmaf(16.0f, (float)d1, neg_bias * (float)xsum), acc1[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        for (int m = 16; m > 0; m >>= 1) {
            acc0[b] += __shfl_xor_sync(0xffffffffu, acc0[b], m);
            if (has1) acc1[b] += __shfl_xor_sync(0xffffffffu, acc1[b], m);
        }
        if (lane == 0) {
            if constexpr (std::is_same<OutT, half>::value) {
                out_all[(size_t)b * M + row0] = __float2half(acc0[b]);
                if (has1) out_all[(size_t)b * M + row0 + 1] = __float2half(acc1[b]);
            } else {
                out_all[(size_t)b * M + row0] = acc0[b];
                if (has1) out_all[(size_t)b * M + row0 + 1] = acc1[b];
            }
        }
    }
}

// ---- Native Progressive Q6 dp4a GEMM (6.125 bpw: 4-bit q4_i2 + 2-bit p2_u32!) ----
template <typename OutT, int NB>
__global__ void __launch_bounds__(256) prog_q6_dp4a_gemm_kernel(
    int M, int K, bool symm,
    const half* __restrict__ s0, const int2* __restrict__ q4_i2, const uint32_t* __restrict__ p2_u32,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all,
    OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int n16 = K >> 4, ng = K >> 7, nblk = K >> 8;
    const half* rs0 = s0 + (size_t)row0 * ng;
    const int2* rq0 = q4_i2 + (size_t)row0 * n16;
    const uint32_t* rp2 = p2_u32 + (size_t)row0 * n16;
    bool has1 = (row0 + 1 < M);
    float neg_bias = symm ? -126.5f : -126.0f;

    float acc0[NB], acc1[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    for (int idx = lane; idx < n16; idx += 32) {
        int2 p0 = __ldg(rq0 + idx);
        uint32_t w2_0 = __ldg(rp2 + idx);
        uint32_t u0a, u0b, u0c, u0d;
        unpack_q6_16((uint32_t)p0.x, (uint32_t)p0.y, w2_0, u0a, u0b, u0c, u0d);
        float ws0 = __half2float(__ldg(rs0 + (idx >> 3)));

        uint32_t u1a = 0, u1b = 0, u1c = 0, u1d = 0;
        float ws1 = 0.0f;
        if (has1) {
            int2 p1 = __ldg(rq0 + n16 + idx);
            uint32_t w2_1 = __ldg(rp2 + n16 + idx);
            unpack_q6_16((uint32_t)p1.x, (uint32_t)p1.y, w2_1, u1a, u1b, u1c, u1d);
            ws1 = __half2float(__ldg(rs0 + ng + (idx >> 3)));
        }
        int xblk = idx >> 4;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            int4 xv = __ldg(x4_all + (size_t)b * n16 + idx);
            float xs = __ldg(xsc_all + (size_t)b * nblk + xblk);
            int xsum = prog_dp4a(0x01010101, xv.x, prog_dp4a(0x01010101, xv.y, prog_dp4a(0x01010101, xv.z, prog_dp4a(0x01010101, xv.w, 0))));
            int d0 = prog_dp4a((int)u0a, xv.x, prog_dp4a((int)u0b, xv.y, prog_dp4a((int)u0c, xv.z, prog_dp4a((int)u0d, xv.w, 0))));
            acc0[b] = fmaf(ws0 * xs, fmaf(4.0f, (float)d0, neg_bias * (float)xsum), acc0[b]);
            if (has1) {
                int d1 = prog_dp4a((int)u1a, xv.x, prog_dp4a((int)u1b, xv.y, prog_dp4a((int)u1c, xv.z, prog_dp4a((int)u1d, xv.w, 0))));
                acc1[b] = fmaf(ws1 * xs, fmaf(4.0f, (float)d1, neg_bias * (float)xsum), acc1[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        for (int m = 16; m > 0; m >>= 1) {
            acc0[b] += __shfl_xor_sync(0xffffffffu, acc0[b], m);
            if (has1) acc1[b] += __shfl_xor_sync(0xffffffffu, acc1[b], m);
        }
        if (lane == 0) {
            if constexpr (std::is_same<OutT, half>::value) {
                out_all[(size_t)b * M + row0] = __float2half(acc0[b]);
                if (has1) out_all[(size_t)b * M + row0 + 1] = __float2half(acc1[b]);
            } else {
                out_all[(size_t)b * M + row0] = acc0[b];
                if (has1) out_all[(size_t)b * M + row0 + 1] = acc1[b];
            }
        }
    }
}

// ---- Native Progressive Q8 Mid-Riser dp4a GEMM (8.125 bpw, bit-exact Q8!) ----
// q_i8 = u ^ 0x80 = u - 128; mid-riser adds exact +0.5*xsum, lossless-sym adds 0.0!
template <typename OutT, int NB>
__global__ void __launch_bounds__(256) prog_q8_dp4a_gemm_kernel(
    int M, int K, bool symm,
    const half* __restrict__ s0, const int4* __restrict__ q_i8,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all,
    OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int n16 = K >> 4, ng = K >> 7, nblk = K >> 8;
    const half* rs0 = s0 + (size_t)row0 * ng;
    const int4* rq0 = q_i8 + (size_t)row0 * n16;
    bool has1 = (row0 + 1 < M);
    float bias = symm ? 0.0f : 0.5f;

    float acc0[NB], acc1[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    for (int idx = lane; idx < n16; idx += 32) {
        int4 w0 = __ldg(rq0 + idx);
        float ws0 = __half2float(__ldg(rs0 + (idx >> 3)));
        int4 w1;
        float ws1 = 0.0f;
        if (has1) {
            w1 = __ldg(rq0 + n16 + idx);
            ws1 = __half2float(__ldg(rs0 + ng + (idx >> 3)));
        }
        int xblk = idx >> 4;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            int4 xv = __ldg(x4_all + (size_t)b * n16 + idx);
            float xs = __ldg(xsc_all + (size_t)b * nblk + xblk);
            int d0 = prog_dp4a(w0.x, xv.x, prog_dp4a(w0.y, xv.y, prog_dp4a(w0.z, xv.z, prog_dp4a(w0.w, xv.w, 0))));
            int xsum = symm ? 0 : prog_dp4a(0x01010101, xv.x, prog_dp4a(0x01010101, xv.y, prog_dp4a(0x01010101, xv.z, prog_dp4a(0x01010101, xv.w, 0))));
            acc0[b] = fmaf(ws0 * xs, fmaf(bias, (float)xsum, (float)d0), acc0[b]);
            if (has1) {
                int d1 = prog_dp4a(w1.x, xv.x, prog_dp4a(w1.y, xv.y, prog_dp4a(w1.z, xv.z, prog_dp4a(w1.w, xv.w, 0))));
                acc1[b] = fmaf(ws1 * xs, fmaf(bias, (float)xsum, (float)d1), acc1[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        for (int m = 16; m > 0; m >>= 1) {
            acc0[b] += __shfl_xor_sync(0xffffffffu, acc0[b], m);
            if (has1) acc1[b] += __shfl_xor_sync(0xffffffffu, acc1[b], m);
        }
        if (lane == 0) {
            if constexpr (std::is_same<OutT, half>::value) {
                out_all[(size_t)b * M + row0] = __float2half(acc0[b]);
                if (has1) out_all[(size_t)b * M + row0 + 1] = __float2half(acc1[b]);
            } else {
                out_all[(size_t)b * M + row0] = acc0[b];
                if (has1) out_all[(size_t)b * M + row0 + 1] = acc1[b];
            }
        }
    }
}

// ---- Dynamic-B Progressive Batched Kernels (for Qwen4 variable-batch prefill!) ----
template <typename OutT, int MAXB = 16>
__global__ void __launch_bounds__(256) prog_q3_dp4a_batch_kernel(
    int B, int M, int K, bool symm,
    const half* __restrict__ s0, const uint32_t* __restrict__ p0_u32,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all, OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    int n32 = K >> 5, n16 = K >> 4, ng = K >> 7, n_blks = K >> 8;
    const half* rs = s0 + (size_t)row * ng;
    const uint32_t* rp = p0_u32 + (size_t)row * (size_t)n32 * 3;
    float neg_bias = symm ? -112.5f : -112.0f;
    for (int b0 = 0; b0 < B; b0 += MAXB) {
        int cnt = min(MAXB, B - b0);
        float acc[MAXB];
        for (int j = 0; j < MAXB; ++j) acc[j] = 0.0f;
        for (int i32 = lane; i32 < n32; i32 += 32) {
            uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
            unpack_p0_32(__ldg(rp + i32 * 3 + 0), __ldg(rp + i32 * 3 + 1), __ldg(rp + i32 * 3 + 2),
                         v0, v1, v2, v3, v4, v5, v6, v7);
            float s = __half2float(__ldg(rs + (i32 >> 2)));
            for (int j = 0; j < cnt; ++j) {
                int bi = b0 + j;
                int4 xa = __ldg(x4_all + (size_t)bi * n16 + i32 * 2 + 0);
                int4 xb = __ldg(x4_all + (size_t)bi * n16 + i32 * 2 + 1);
                float xs = __ldg(xsc_all + (size_t)bi * n_blks + (i32 >> 3));
                int xsum = prog_dp4a(0x01010101, xa.x, prog_dp4a(0x01010101, xa.y, prog_dp4a(0x01010101, xa.z, prog_dp4a(0x01010101, xa.w,
                           prog_dp4a(0x01010101, xb.x, prog_dp4a(0x01010101, xb.y, prog_dp4a(0x01010101, xb.z, prog_dp4a(0x01010101, xb.w, 0))))))));
                int d = prog_dp4a((int)v0, xa.x, prog_dp4a((int)v1, xa.y, prog_dp4a((int)v2, xa.z, prog_dp4a((int)v3, xa.w,
                        prog_dp4a((int)v4, xb.x, prog_dp4a((int)v5, xb.y, prog_dp4a((int)v6, xb.z, prog_dp4a((int)v7, xb.w, 0))))))));
                acc[j] = fmaf(s * xs, fmaf(32.0f, (float)d, neg_bias * (float)xsum), acc[j]);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            float a = acc[j];
            for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
            if (lane == 0) {
                if constexpr (std::is_same<OutT, half>::value) out_all[(size_t)(b0 + j) * M + row] = __float2half(a);
                else out_all[(size_t)(b0 + j) * M + row] = a;
            }
        }
    }
}

template <typename OutT, int MAXB = 16>
__global__ void __launch_bounds__(256) prog_q4_dp4a_batch_kernel(
    int B, int M, int K, bool symm,
    const half* __restrict__ s0, const int2* __restrict__ q4_i2,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all, OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    int n16 = K >> 4, ng = K >> 7, n_blks = K >> 8;
    const half* rs = s0 + (size_t)row * ng;
    const int2* rq = q4_i2 + (size_t)row * n16;
    float neg_bias = symm ? -120.5f : -120.0f;
    for (int b0 = 0; b0 < B; b0 += MAXB) {
        int cnt = min(MAXB, B - b0);
        float acc[MAXB];
        for (int j = 0; j < MAXB; ++j) acc[j] = 0.0f;
        for (int idx = lane; idx < n16; idx += 32) {
            int2 pv = __ldg(rq + idx);
            uint32_t ua = (uint32_t)pv.x & 0x0F0F0F0Fu, ub = ((uint32_t)pv.x >> 4) & 0x0F0F0F0Fu;
            uint32_t uc = (uint32_t)pv.y & 0x0F0F0F0Fu, ud = ((uint32_t)pv.y >> 4) & 0x0F0F0F0Fu;
            float s = __half2float(__ldg(rs + (idx >> 3)));
            for (int j = 0; j < cnt; ++j) {
                int bi = b0 + j;
                int4 xv = __ldg(x4_all + (size_t)bi * n16 + idx);
                float xs = __ldg(xsc_all + (size_t)bi * n_blks + (idx >> 4));
                int xsum = prog_dp4a(0x01010101, xv.x, prog_dp4a(0x01010101, xv.y, prog_dp4a(0x01010101, xv.z, prog_dp4a(0x01010101, xv.w, 0))));
                int d = prog_dp4a((int)ua, xv.x, prog_dp4a((int)ub, xv.y, prog_dp4a((int)uc, xv.z, prog_dp4a((int)ud, xv.w, 0))));
                acc[j] = fmaf(s * xs, fmaf(16.0f, (float)d, neg_bias * (float)xsum), acc[j]);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            float a = acc[j];
            for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
            if (lane == 0) {
                if constexpr (std::is_same<OutT, half>::value) out_all[(size_t)(b0 + j) * M + row] = __float2half(a);
                else out_all[(size_t)(b0 + j) * M + row] = a;
            }
        }
    }
}

template <typename OutT, int MAXB = 16>
__global__ void __launch_bounds__(256) prog_q6_dp4a_batch_kernel(
    int B, int M, int K, bool symm,
    const half* __restrict__ s0, const int2* __restrict__ q4_i2, const uint32_t* __restrict__ p2_u32,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all, OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    int n16 = K >> 4, ng = K >> 7, n_blks = K >> 8;
    const half* rs = s0 + (size_t)row * ng;
    const int2* rq = q4_i2 + (size_t)row * n16;
    const uint32_t* rp2 = p2_u32 + (size_t)row * n16;
    float neg_bias = symm ? -126.5f : -126.0f;
    for (int b0 = 0; b0 < B; b0 += MAXB) {
        int cnt = min(MAXB, B - b0);
        float acc[MAXB];
        for (int j = 0; j < MAXB; ++j) acc[j] = 0.0f;
        for (int idx = lane; idx < n16; idx += 32) {
            int2 pv = __ldg(rq + idx);
            uint32_t w2 = __ldg(rp2 + idx);
            uint32_t ua, ub, uc, ud;
            unpack_q6_16((uint32_t)pv.x, (uint32_t)pv.y, w2, ua, ub, uc, ud);
            float s = __half2float(__ldg(rs + (idx >> 3)));
            for (int j = 0; j < cnt; ++j) {
                int bi = b0 + j;
                int4 xv = __ldg(x4_all + (size_t)bi * n16 + idx);
                float xs = __ldg(xsc_all + (size_t)bi * n_blks + (idx >> 4));
                int xsum = prog_dp4a(0x01010101, xv.x, prog_dp4a(0x01010101, xv.y, prog_dp4a(0x01010101, xv.z, prog_dp4a(0x01010101, xv.w, 0))));
                int d = prog_dp4a((int)ua, xv.x, prog_dp4a((int)ub, xv.y, prog_dp4a((int)uc, xv.z, prog_dp4a((int)ud, xv.w, 0))));
                acc[j] = fmaf(s * xs, fmaf(4.0f, (float)d, neg_bias * (float)xsum), acc[j]);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            float a = acc[j];
            for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
            if (lane == 0) {
                if constexpr (std::is_same<OutT, half>::value) out_all[(size_t)(b0 + j) * M + row] = __float2half(a);
                else out_all[(size_t)(b0 + j) * M + row] = a;
            }
        }
    }
}

template <typename OutT, int MAXB = 16>
__global__ void __launch_bounds__(256) prog_q8_dp4a_batch_kernel(
    int B, int M, int K, bool symm,
    const half* __restrict__ s0, const int4* __restrict__ q_i8,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all, OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    int n16 = K >> 4, ng = K >> 7, n_blks = K >> 8;
    const half* rs = s0 + (size_t)row * ng;
    const int4* rq = q_i8 + (size_t)row * n16;
    float bias = symm ? 0.0f : 0.5f;
    for (int b0 = 0; b0 < B; b0 += MAXB) {
        int cnt = min(MAXB, B - b0);
        float acc[MAXB];
        for (int j = 0; j < MAXB; ++j) acc[j] = 0.0f;
        for (int idx = lane; idx < n16; idx += 32) {
            int4 wv = __ldg(rq + idx);
            float s = __half2float(__ldg(rs + (idx >> 3)));
            for (int j = 0; j < cnt; ++j) {
                int bi = b0 + j;
                int4 xv = __ldg(x4_all + (size_t)bi * n16 + idx);
                float xs = __ldg(xsc_all + (size_t)bi * n_blks + (idx >> 4));
                int d = prog_dp4a(wv.x, xv.x, prog_dp4a(wv.y, xv.y, prog_dp4a(wv.z, xv.z, prog_dp4a(wv.w, xv.w, 0))));
                int xsum = symm ? 0 : prog_dp4a(0x01010101, xv.x, prog_dp4a(0x01010101, xv.y, prog_dp4a(0x01010101, xv.z, prog_dp4a(0x01010101, xv.w, 0))));
                acc[j] = fmaf(s * xs, fmaf(bias, (float)xsum, (float)d), acc[j]);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            float a = acc[j];
            for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
            if (lane == 0) {
                if constexpr (std::is_same<OutT, half>::value) out_all[(size_t)(b0 + j) * M + row] = __float2half(a);
                else out_all[(size_t)(b0 + j) * M + row] = a;
            }
        }
    }
}

// Launch helper for assembling a progressive tensor [rows, cols] at `target_bits` on GPU
// from staged plane buffers (d_p0_full = [s0, p0], d_p1, d_p2, d_p3) into `dst_gpu`.
inline void launch_gpu_assemble_matrix(
    int rows, int cols, int target_bits,
    const uint8_t* d_p0_full, const uint8_t* d_p1, const uint8_t* d_p2, const uint8_t* d_p3,
    uint8_t* dst_gpu, cudaStream_t stream) {
    size_t sb = s0_nbytes(rows, cols);
    size_t n32 = (size_t)rows * (size_t)(cols / 32);
    // Copy FP16 scales s0 verbatim (zero re-rounding!)
    cudaMemcpyAsync(dst_gpu, d_p0_full, sb, cudaMemcpyDeviceToDevice, stream);
    const uint32_t* p0_u32 = (const uint32_t*)(d_p0_full + sb);
    uint8_t* body = dst_gpu + sb;
    int threads = 256;
    int blocks = (int)((n32 + threads - 1) / threads);

    if (target_bits <= 3) {
        cudaMemcpyAsync(body, p0_u32, n32 * 12ULL, cudaMemcpyDeviceToDevice, stream);
    } else if (target_bits <= 4) {
        prog_merge_to_q4_kernel<<<blocks, threads, 0, stream>>>(
            n32, p0_u32, (const uint32_t*)d_p1, (int2*)body);
    } else if (target_bits <= 6) {
        int2* q4_dst = (int2*)body;
        uint32_t* p2_dst = (uint32_t*)(body + (size_t)rows * (size_t)(cols / 2));
        prog_merge_to_q6_kernel<<<blocks, threads, 0, stream>>>(
            n32, p0_u32, (const uint32_t*)d_p1, (const uint32_t*)d_p2, q4_dst, p2_dst);
    } else {
        prog_merge_to_q8_kernel<<<blocks, threads, 0, stream>>>(
            n32, p0_u32, (const uint32_t*)d_p1, (const uint32_t*)d_p2, (const uint32_t*)d_p3, (int4*)body);
    }
}

#endif  // __CUDACC__

}  // namespace vxq_prog
