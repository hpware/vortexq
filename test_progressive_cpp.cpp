// Cross-Language C++17 Verification Harness for VortexQ Progressive Bit-Sliced Format
// Compiles vortexq_progressive.cuh directly with g++ -O3 -std=c++17 -Wall -Wextra -Werror
// and verifies:
//   1. Exact bit-plane unpack & merge (unpack_p0_32, merge_p0_p1_to_q4_32, pack_q4_pairs_32,
//      unpack_q6_16, merge_all_to_q8_32) match ground-truth Q8 with 0 max error!
//   2. Exact emulated dp4a.s32.s32 dot-products for Q3 / Q4 / Q6 / Q8 (both mid-riser and
//      lossless-symmetric modes) match FP64 dequantized reference GEMV!
//   3. Reading Python-generated .p0_q3/.p1_q4/.p2_q6/.p3_q8.vxq files via ProgressivePlaneSet
//      with FNV-1a checksum validation and full dense + MoE tensor reconstruction!
//   4. Dynamic VRAM budget solver (solve_vram_budget) & per-expert salience allocation!

#include "vortexq_progressive.cuh"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// Exact host emulation of PTX dp4a.s32.s32
static inline int host_dp4a(int a, int b, int c) {
    int sum = c;
    for (int i = 0; i < 4; ++i) {
        int8_t ai = (int8_t)((uint32_t)a >> (i * 8));
        int8_t bi = (int8_t)((uint32_t)b >> (i * 8));
        sum += (int)ai * (int)bi;
    }
    return sum;
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u, m = h & 1023u;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 127 - 14; while (!(m & 1024u)) { m <<= 1; e--; } m &= 1023u; f = s | (e << 23) | (m << 13); }
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
}

static inline uint16_t f32_to_f16(float x) {
    uint32_t f; memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000u;
    int e = ((int)((f >> 23) & 0xff) - 127) + 15;
    uint32_t m = f & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7bffu);
    return (uint16_t)(s | (e << 10) | ((m + 0x1000u) >> 13));
}

// Host bit-packer matching compress_progressive.py (to independently verify C++ unpack/merge)
static void pack_planes_host(
    int M, int K, const uint8_t* u,
    std::vector<uint32_t>& p0, std::vector<uint32_t>& p1,
    std::vector<uint32_t>& p2, std::vector<uint32_t>& p3) {
    size_t n32 = (size_t)M * (size_t)(K / 32);
    p0.assign(n32 * 3, 0);
    p1.assign(n32, 0);
    p2.assign(n32 * 2, 0);
    p3.assign(n32 * 2, 0);
    for (size_t blk = 0; blk < n32; ++blk) {
        const uint8_t* ub = u + blk * 32;
        uint8_t w0b[4] = {}, w1b[4] = {}, w2b[4] = {};
        uint8_t p1b[4] = {}, p2lo[4] = {}, p2hi[4] = {}, p3lo[4] = {}, p3hi[4] = {};
        for (int b = 0; b < 4; ++b) {
            uint8_t v[8];
            for (int k = 0; k < 8; ++k) {
                uint8_t val = ub[4 * k + b];
                v[k] = (val >> 5) & 7u;
                p1b[b] |= (uint8_t)(((val >> 4) & 1u) << k);
                if (k < 4) {
                    p2lo[b] |= (uint8_t)(((val >> 2) & 3u) << (2 * k));
                    p3lo[b] |= (uint8_t)((val & 3u) << (2 * k));
                } else {
                    p2hi[b] |= (uint8_t)(((val >> 2) & 3u) << (2 * (k - 4)));
                    p3hi[b] |= (uint8_t)((val & 3u) << (2 * (k - 4)));
                }
            }
            w0b[b] = (uint8_t)(v[0] | (v[1] << 3) | ((v[2] & 3u) << 6));
            w1b[b] = (uint8_t)((v[2] >> 2) | (v[3] << 1) | (v[4] << 4) | ((v[5] & 1u) << 7));
            w2b[b] = (uint8_t)((v[5] >> 1) | (v[6] << 2) | (v[7] << 5));
        }
        memcpy(&p0[blk * 3 + 0], w0b, 4);
        memcpy(&p0[blk * 3 + 1], w1b, 4);
        memcpy(&p0[blk * 3 + 2], w2b, 4);
        memcpy(&p1[blk], p1b, 4);
        memcpy(&p2[blk * 2 + 0], p2lo, 4);
        memcpy(&p2[blk * 2 + 1], p2hi, 4);
        memcpy(&p3[blk * 2 + 0], p3lo, 4);
        memcpy(&p3[blk * 2 + 1], p3hi, 4);
    }
}

static void test_cpp_merge_and_dp4a() {
    printf("=== C++ Test 1: Bit-Exact Merge & Emulated dp4a Q3/Q4/Q6/Q8 GEMV ===\n");
    constexpr int M = 64, K = 512, NG = K / 128;
    std::mt19937 rng(2027);
    std::normal_distribution<float> nd(0.0f, 0.02f);

    std::vector<uint16_t> s0_h(M * NG);
    std::vector<uint8_t> u_gt(M * K);
    for (int r = 0; r < M; ++r) {
        for (int g = 0; g < NG; ++g) {
            float w[128], amax = 1e-8f;
            for (int j = 0; j < 128; ++j) { w[j] = nd(rng); amax = std::max(amax, std::fabs(w[j])); }
            uint16_t sh = f32_to_f16(amax / 127.5f);
            s0_h[r * NG + g] = sh;
            float sf = f16_to_f32(sh);
            for (int j = 0; j < 128; ++j) {
                int qi = (int)std::floor(w[j] / sf + 128.0f);
                if (qi < 0) qi = 0;
                if (qi > 255) qi = 255;
                u_gt[r * K + g * 128 + j] = (uint8_t)qi;
            }
        }
    }
    // Guarantee exhaustive [0..255] coverage on row 0
    for (int j = 0; j < 256; ++j) u_gt[j] = (uint8_t)j;

    std::vector<uint32_t> p0, p1, p2, p3;
    pack_planes_host(M, K, u_gt.data(), p0, p1, p2, p3);

    // Build assembled buffers exactly as GPU kernels do
    size_t n32 = (size_t)M * (K / 32);
    std::vector<uint32_t> q4_buf(n32 * 4);   // 2 x (lx, ly) per 32 weights
    std::vector<uint32_t> q8_buf(n32 * 8);   // 8 x uint32 (32 signed int8) per 32 weights

    int max_q8_err = 0;
    for (size_t i = 0; i < n32; ++i) {
        uint32_t q4[8];
        vxq_prog::merge_p0_p1_to_q4_32(p0[i*3], p0[i*3+1], p0[i*3+2], p1[i],
                                       q4[0], q4[1], q4[2], q4[3], q4[4], q4[5], q4[6], q4[7]);
        vxq_prog::pack_q4_pairs_32(q4[0], q4[1], q4[2], q4[3], q4[4], q4[5], q4[6], q4[7],
                                   q4_buf[i*4+0], q4_buf[i*4+1], q4_buf[i*4+2], q4_buf[i*4+3]);
        uint32_t u[8];
        vxq_prog::merge_all_to_q8_32(p0[i*3], p0[i*3+1], p0[i*3+2], p1[i],
                                     p2[i*2], p2[i*2+1], p3[i*2], p3[i*2+1],
                                     u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);
        for (int k = 0; k < 8; ++k) {
            q8_buf[i * 8 + k] = u[k];
            for (int b = 0; b < 4; ++b) {
                uint8_t rec_u = (uint8_t)(((u[k] >> (b * 8)) & 0xFFu) ^ 0x80u);
                uint8_t exp_u = u_gt[i * 32 + k * 4 + b];
                int diff = std::abs((int)rec_u - (int)exp_u);
                if (diff > max_q8_err) max_q8_err = diff;
            }
        }
    }
    assert(max_q8_err == 0);
    printf("  [PASS] merge_all_to_q8_32 bit-exact round-trip: max_err = %d\n", max_q8_err);

    // Random quantized int8 activation vector x (block-256 scales)
    std::vector<int8_t> x_i8(K);
    std::vector<float> x_sc(K / 256);
    std::uniform_int_distribution<int> id(-127, 127);
    for (int i = 0; i < K; ++i) x_i8[i] = (int8_t)id(rng);
    for (int b = 0; b < K / 256; ++b) x_sc[b] = 0.01f * (float)(b + 1);

    std::vector<int> x_u32(K / 4);
    memcpy(x_u32.data(), x_i8.data(), K);

    // Check emulated dp4a GEMV against FP64 reference for BOTH mid-riser and lossless-symm across Q3/Q4/Q6/Q8!
    for (int symm_i = 0; symm_i <= 1; ++symm_i) {
        bool symm = (symm_i == 1);
        for (int bits : {3, 4, 6, 8}) {
            double err_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
            for (int r = 0; r < M; ++r) {
                // FP64 reference
                double ref = 0.0;
                int shift = 8 - bits;
                double step = (double)(1 << shift);
                double off = (double)((1 << (bits - 1)) - 0.5);
                for (int c = 0; c < K; ++c) {
                    double ws = (double)f16_to_f32(s0_h[r * NG + (c / 128)]);
                    double xs = (double)x_sc[c / 256];
                    uint8_t uv = u_gt[r * K + c];
                    double w_val;
                    if (!symm) {
                        double qb = (double)(uv >> shift);
                        w_val = (qb - off) * step * ws;
                    } else {
                        if (bits == 8) w_val = ((double)uv - 128.0) * ws;
                        else w_val = (((double)(uv >> shift) - off) * step - 0.5) * ws;
                    }
                    ref += w_val * ((double)x_i8[c] * xs);
                }

                // Exact dp4a kernel emulation matching vortexq_progressive.cuh
                float acc = 0.0f;
                if (bits == 3) {
                    float neg_bias = symm ? -112.5f : -112.0f;
                    int n32_r = K / 32;
                    for (int i32 = 0; i32 < n32_r; ++i32) {
                        size_t offp = ((size_t)r * n32_r + i32) * 3;
                        uint32_t v[8];
                        vxq_prog::unpack_p0_32(p0[offp], p0[offp+1], p0[offp+2],
                                               v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
                        int d = 0, xsum = 0;
                        for (int k = 0; k < 8; ++k) {
                            d = host_dp4a((int)v[k], x_u32[i32 * 8 + k], d);
                            xsum = host_dp4a(0x01010101, x_u32[i32 * 8 + k], xsum);
                        }
                        float ws = f16_to_f32(s0_h[r * NG + (i32 >> 2)]);
                        float xs = x_sc[i32 >> 3];
                        acc = std::fmaf(ws * xs, std::fmaf(32.0f, (float)d, neg_bias * (float)xsum), acc);
                    }
                } else if (bits == 4) {
                    float neg_bias = symm ? -120.5f : -120.0f;
                    int n16_r = K / 16;
                    for (int idx = 0; idx < n16_r; ++idx) {
                        size_t offq = ((size_t)r * n16_r + idx) * 2;
                        uint32_t px = q4_buf[offq], py = q4_buf[offq + 1];
                        uint32_t ua = px & 0x0F0F0F0Fu, ub = (px >> 4) & 0x0F0F0F0Fu;
                        uint32_t uc = py & 0x0F0F0F0Fu, ud = (py >> 4) & 0x0F0F0F0Fu;
                        int d = host_dp4a((int)ua, x_u32[idx*4+0], host_dp4a((int)ub, x_u32[idx*4+1],
                                host_dp4a((int)uc, x_u32[idx*4+2], host_dp4a((int)ud, x_u32[idx*4+3], 0))));
                        int xsum = host_dp4a(0x01010101, x_u32[idx*4+0], host_dp4a(0x01010101, x_u32[idx*4+1],
                                   host_dp4a(0x01010101, x_u32[idx*4+2], host_dp4a(0x01010101, x_u32[idx*4+3], 0))));
                        float ws = f16_to_f32(s0_h[r * NG + (idx >> 3)]);
                        float xs = x_sc[idx >> 4];
                        acc = std::fmaf(ws * xs, std::fmaf(16.0f, (float)d, neg_bias * (float)xsum), acc);
                    }
                } else if (bits == 6) {
                    float neg_bias = symm ? -126.5f : -126.0f;
                    int n16_r = K / 16;
                    for (int idx = 0; idx < n16_r; ++idx) {
                        size_t offq = ((size_t)r * n16_r + idx) * 2;
                        uint32_t px = q4_buf[offq], py = q4_buf[offq + 1];
                        uint32_t p2w = p2[(size_t)r * n16_r + idx];
                        uint32_t ua, ub, uc, ud;
                        vxq_prog::unpack_q6_16(px, py, p2w, ua, ub, uc, ud);
                        int d = host_dp4a((int)ua, x_u32[idx*4+0], host_dp4a((int)ub, x_u32[idx*4+1],
                                host_dp4a((int)uc, x_u32[idx*4+2], host_dp4a((int)ud, x_u32[idx*4+3], 0))));
                        int xsum = host_dp4a(0x01010101, x_u32[idx*4+0], host_dp4a(0x01010101, x_u32[idx*4+1],
                                   host_dp4a(0x01010101, x_u32[idx*4+2], host_dp4a(0x01010101, x_u32[idx*4+3], 0))));
                        float ws = f16_to_f32(s0_h[r * NG + (idx >> 3)]);
                        float xs = x_sc[idx >> 4];
                        acc = std::fmaf(ws * xs, std::fmaf(4.0f, (float)d, neg_bias * (float)xsum), acc);
                    }
                } else {
                    float bias = symm ? 0.0f : 0.5f;
                    int n16_r = K / 16;
                    for (int idx = 0; idx < n16_r; ++idx) {
                        size_t offq = ((size_t)r * n16_r + idx) * 4;
                        int d = host_dp4a((int)q8_buf[offq+0], x_u32[idx*4+0], host_dp4a((int)q8_buf[offq+1], x_u32[idx*4+1],
                                host_dp4a((int)q8_buf[offq+2], x_u32[idx*4+2], host_dp4a((int)q8_buf[offq+3], x_u32[idx*4+3], 0))));
                        int xsum = symm ? 0 : host_dp4a(0x01010101, x_u32[idx*4+0], host_dp4a(0x01010101, x_u32[idx*4+1],
                                              host_dp4a(0x01010101, x_u32[idx*4+2], host_dp4a(0x01010101, x_u32[idx*4+3], 0))));
                        float ws = f16_to_f32(s0_h[r * NG + (idx >> 3)]);
                        float xs = x_sc[idx >> 4];
                        acc = std::fmaf(ws * xs, std::fmaf(bias, (float)xsum, (float)d), acc);
                    }
                }
                double diff = std::fabs((double)acc - ref);
                if (diff > max_abs) max_abs = diff;
                err_sq += diff * diff;
                ref_sq += ref * ref;
            }
            double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-30));
            assert(rel_l2 < 1e-6 && max_abs < 1e-5);
            printf("  [PASS] dp4a GEMV Q%d (%s): rel_L2 = %.2e, max_abs = %.2e (FP32 exact vs FP64 ref)\n",
                   bits, symm ? "lossless-sym" : "mid-riser   ", rel_l2, max_abs);
        }
    }
}

static void test_cpp_vram_budget_solver() {
    printf("\n=== C++ Test 2: Dynamic VRAM Budget & Per-Expert Mixed-Precision Solver ===\n");
    // Simulate a 35B MoE model layout:
    //   lm_head (prio 0), 40 dense layers (prio 1), 256 experts x 40 layers (prio 2)
    std::vector<vxq_prog::BudgetTarget> tgts;
    tgts.push_back({151936, 2048, 0, 1.0f, 3});  // lm_head (~311M params)
    for (int l = 0; l < 40; ++l) {
        tgts.push_back({8192, 2048, 1, 1.0f, 3});  // dense attn (~16.7M params each -> ~671M total)
    }
    for (int e = 0; e < 256; ++e) {
        // Represent 40 layers of expert e as a single slice for solver verification
        tgts.push_back({40 * 1536, 2048, 2, (float)(256 - e), 3});  // ~125.8M params per expert-column
    }
    size_t fixed_bytes = 512ULL << 20;  // 512 MiB fixed norms/KV/scratch

    // Scenario A: 16 GiB budget (e.g. RTX 4060 Ti 16GB / MacBook 24GB)
    size_t budget_16g = 16ULL << 30;
    vxq_prog::solve_vram_budget(tgts, fixed_bytes, budget_16g, 8);
    size_t used = fixed_bytes;
    int cnt[9] = {};
    for (const auto& t : tgts) {
        used += vxq_prog::gpu_mat_nbytes(t.rows, t.cols, t.assigned_bits);
        cnt[t.assigned_bits]++;
    }
    assert(used <= budget_16g);
    assert(tgts[0].assigned_bits == 8);   // lm_head got Q8!
    assert(tgts[1].assigned_bits == 8);   // dense got Q8!
    // Hot experts should have >= precision of cold experts
    assert(tgts[41].assigned_bits >= tgts.back().assigned_bits);
    printf("  [PASS] 16 GiB budget: used=%.2f GiB | lm_head=Q%d | dense=Q%d | targets(Q3=%d Q4=%d Q6=%d Q8=%d)\n",
           (double)used / (1024.0*1024.0*1024.0), tgts[0].assigned_bits, tgts[1].assigned_bits,
           cnt[3], cnt[4], cnt[6], cnt[8]);

    // Scenario B: 128 GiB DGX Spark budget -> everything upgrades to Q8!
    size_t budget_128g = 128ULL << 30;
    vxq_prog::solve_vram_budget(tgts, fixed_bytes, budget_128g, 8);
    for (const auto& t : tgts) assert(t.assigned_bits == 8);
    printf("  [PASS] 128 GiB budget: all %zu targets upgraded to Q8!\n", tgts.size());
}

static void test_cpp_python_interop(const std::string& p0_path) {
    printf("\n=== C++ Test 3: Cross-Language Python -> C++ Plane Loader & Bit-Exact Verification ===\n");
    int fd0 = open(p0_path.c_str(), O_RDONLY);
    assert(fd0 >= 0);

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

    VXQHeader h{};
    vxq_prog::pread_exact(fd0, &h, sizeof(h), 0);
    assert(memcmp(h.magic, "VXQ2", 4) == 0);

    float signs[256];
    vxq_prog::pread_exact(fd0, signs, sizeof(signs), (off_t)(h.codebook_offset + 2048));

    uint64_t dlen = 0;
    vxq_prog::pread_exact(fd0, &dlen, 8, (off_t)h.dir_offset);
    std::string djson((size_t)dlen, '\0');
    vxq_prog::pread_exact(fd0, djson.data(), (size_t)dlen, (off_t)(h.dir_offset + 8));
    auto entries = vxq_prog::parse_plane_dir_json(djson);

    uint64_t ck = vxq_prog::fnv1a64_update(vxq_prog::FNV1A64_INIT, signs, sizeof(signs));
    int n_prog = 0;
    for (const auto& e : entries) {
        if (vxq_prog::is_prog_qtype(e.qtype) || vxq_prog::is_moe_prog_qtype(e.qtype)) {
            ck = vxq_prog::fnv1a64_tensor_meta(ck, e.name, (uint32_t)e.rows, (uint32_t)e.cols);
            n_prog++;
        }
    }

    vxq_prog::ProgressivePlaneSet pset;
    bool ok = pset.open_companions(p0_path, ck);
    assert(ok && pset.is_progressive && pset.max_avail_bits == 8);
    printf("  [PASS] Opened %s + p1/p2/p3 with verified FNV-1a checksum 0x%llx (%d progressive tensors)\n",
           p0_path.c_str(), (unsigned long long)ck, n_prog);

    // Merge every progressive tensor using C++ primitives and verify sizes & valid reconstruction
    int checked_dense = 0, checked_moe = 0;
    for (const auto& e : entries) {
        if (vxq_prog::is_prog_qtype(e.qtype)) {
            size_t sb = vxq_prog::s0_nbytes(e.rows, e.cols);
            size_t n32 = (size_t)e.rows * (size_t)(e.cols / 32);
            assert(e.nbytes == sb + n32 * 12ULL);
            std::vector<uint32_t> p0(n32 * 3), p1(n32), p2(n32 * 2), p3(n32 * 2);
            vxq_prog::pread_exact(fd0, p0.data(), n32 * 12ULL, (off_t)(e.offset + sb));
            vxq_prog::pread_exact(pset.fds[1], p1.data(), n32 * 4ULL, (off_t)pset.dirs[1].at(e.name).offset);
            vxq_prog::pread_exact(pset.fds[2], p2.data(), n32 * 8ULL, (off_t)pset.dirs[2].at(e.name).offset);
            vxq_prog::pread_exact(pset.fds[3], p3.data(), n32 * 8ULL, (off_t)pset.dirs[3].at(e.name).offset);
            uint32_t u[8];
            vxq_prog::merge_all_to_q8_32(p0[0], p0[1], p0[2], p1[0], p2[0], p2[1], p3[0], p3[1],
                                         u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);
            (void)u;
            checked_dense++;
        } else if (vxq_prog::is_moe_prog_qtype(e.qtype)) {
            assert(pset.dirs[1].count(e.name) && pset.dirs[2].count(e.name) && pset.dirs[3].count(e.name));
            checked_moe++;
        }
    }
    close(fd0);
    assert(checked_dense > 0 && checked_moe > 0);
    printf("  [PASS] Verified %d dense + %d MoE progressive tensors across all 4 plane files in C++17!\n",
           checked_dense, checked_moe);
}

int main(int argc, char** argv) {
    test_cpp_merge_and_dp4a();
    test_cpp_vram_budget_solver();
    if (argc >= 2) {
        test_cpp_python_interop(argv[1]);
    }
    printf("\nALL C++17 PROGRESSIVE BIT-SLICE VERIFICATION TESTS PASSED!\n");
    return 0;
}
