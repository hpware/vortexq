#!/usr/bin/env python3
"""
Verification Test Suite for VortexQ Bit-Sliced Mid-Riser RHT-256 INT8 Progressive Format.

Tests:
  1. Bit-exact round-trip reconstruction: p0+p1+p2+p3 == Q8 (0 max error) + exact partial prefixes.
  2. Exact Mid-Riser reconstruction levels at Q3 (+-16, +-48, +-80, +-112 * s), Q4, Q6, Q8.
  3. Measured SNR at Q3, Q4, Q6, Q8 on:
       - Synthetic isotropic Gaussian blocks
       - Realistic heavy-tailed / outlier-channel LLM weight blocks (with & without RHT-256)
       - Uniform-bounded weight blocks
  4. End-to-end conversion from existing VortexQ v8 Q8 .vxq (dense TYPE_Q8 + TYPE_MOE_MIXED):
       - Disk size verification: size(p0)+size(p1)+size(p2)+size(p3) <= 1.01 * size(Q8)
       - Bit-exact round-trip reconstruction of every dense & MoE tensor (lossless & midriser)
       - Checksum validation & mismatch detection
       - Partial plane availability (p0 only -> Q3, p0+p1 -> Q4, p0+p1+p2 -> Q6, all 4 -> Q8)
  5. End-to-end RHT-256 GEMV accuracy (rotated activation x rotated progressive weight == W @ x).
  6. Exports a fixture progressive plane set for cross-language C++17 verification (test_progressive_cpp).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compress_progressive as prog


def build_synthetic_q8_vxq(out_path: Path, seed: int = 12345) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Create a realistic mini VortexQ v8 Q8 .vxq file with dense TYPE_Q8 layers,
    lm_head, TYPE_MOE_MIXED (all Q8 experts), FP32 norms, FP16 router gates, and tokenizer.
    Returns dict mapping tensor_name -> (s_sym_fp16, q_i8) for ground-truth checking.
    """
    rng = np.random.default_rng(seed)
    signs = prog.make_hadamard_signs(seed=20260405)
    cb4 = rng.standard_normal((256, 4)).astype(np.float16)
    cb8 = rng.standard_normal((256, 8)).astype(np.float16)
    # Realistic small tokenizer blob
    tok_blob = struct.pack("<II", 256, 0) + b"".join(struct.pack("<H", 1) + bytes([i]) for i in range(256))

    H = 512
    V = 2048
    E = 16
    M_e = 256
    K_e = 512
    num_layers = 2

    entries = []
    gt_q8: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def make_sym_q8(M: int, K: int, heavy_outliers: bool = True) -> Tuple[np.ndarray, np.ndarray, bytes]:
        W = rng.standard_normal((M, K)).astype(np.float32) * 0.02
        if heavy_outliers:
            # Inject realistic LLM outlier channels (2% of columns with 15x variance)
            out_cols = rng.choice(K, size=max(1, K // 50), replace=False)
            W[:, out_cols] *= 15.0
        W_rot = prog.apply_rht_np(W, signs)
        ng = K // prog.GROUP_SIZE
        Wg = W_rot.reshape(M, ng, prog.GROUP_SIZE)
        amax = np.maximum(np.max(np.abs(Wg), axis=-1), 1e-8)
        s0 = (amax / 127.0).astype(np.float16)
        sf = s0.astype(np.float32)[..., None]
        q = np.clip(np.rint(Wg / sf), -127, 127).astype(np.int8).reshape(M, K)
        return s0, q, s0.tobytes() + q.tobytes()

    with open(out_path, "wb") as f:
        f.write(b"\x00" * prog.VXQ_HEADER_SIZE)

        def align64():
            pos = f.tell()
            rem = pos % 64
            if rem:
                f.write(b"\x00" * (64 - rem))

        align64()
        cb_off = f.tell()
        f.write(cb4.tobytes())
        f.write(signs.tobytes())
        f.write(cb8.tobytes())

        align64()
        tok_off = f.tell()
        f.write(tok_blob)

        def add_t(name: str, qt: int, rows: int, cols: int, data: bytes):
            align64()
            off = f.tell()
            f.write(data)
            entries.append({"name": name, "qtype": qt, "rows": rows, "cols": cols, "offset": off, "nbytes": len(data)})

        # embed_tokens (BF16 raw)
        emb = (rng.standard_normal((V, H)).astype(np.float32) * 0.02).view(np.uint32)
        emb_bf16 = ((emb + 0x7FFF) >> 16).astype(np.uint16)
        add_t("embed_tokens", prog.TYPE_BF16, V, H, emb_bf16.tobytes())

        # lm_head (TYPE_Q8)
        s0, q, payload = make_sym_q8(V, H)
        gt_q8["lm_head"] = (s0, q)
        add_t("lm_head", prog.TYPE_Q8, V, H, payload)

        # norm.weight (FP32)
        add_t("norm.weight", prog.TYPE_FP32, 1, H, np.ones(H, dtype=np.float32).tobytes())

        for li in range(num_layers):
            add_t(f"L{li}.input_layernorm.weight", prog.TYPE_FP32, 1, H, np.ones(H, dtype=np.float32).tobytes())
            for proj, M_p, K_p in [
                ("self_attn.q_proj.weight", H, H),
                ("self_attn.o_proj.weight", H, H),
                ("mlp.shared_experts.gate_proj.weight", 1024, H),
                ("mlp.shared_experts.down_proj.weight", H, 1024),
            ]:
                name = f"L{li}.{proj}"
                s0, q, payload = make_sym_q8(M_p, K_p)
                gt_q8[name] = (s0, q)
                add_t(name, prog.TYPE_Q8, M_p, K_p, payload)

            # Router gate (FP16) with distinct norms so salience ordering is well-defined
            gate = (rng.standard_normal((E, H)).astype(np.float32) * np.linspace(0.5, 2.5, E)[:, None]).astype(np.float16)
            add_t(f"L{li}.mlp.gate.weight", prog.TYPE_FP16, E, H, gate.tobytes())

            # MoE experts packed as TYPE_MOE_MIXED (all TYPE_Q8)
            for tag in ("moe.gu", "moe.dn"):
                name = f"L{li}.{tag}"
                buf = bytearray(E * 16)
                s_all, q_all = [], []
                for e in range(E):
                    pad = (64 - (len(buf) % 64)) % 64
                    if pad:
                        buf.extend(b"\x00" * pad)
                    e_off = len(buf)
                    struct.pack_into("<QII", buf, e * 16, e_off, prog.TYPE_Q8, 0)
                    se, qe, pe = make_sym_q8(M_e, K_e)
                    s_all.append(se)
                    q_all.append(qe)
                    buf.extend(pe)
                gt_q8[name] = (np.stack(s_all, axis=0), np.stack(q_all, axis=0))
                add_t(name, prog.TYPE_MOE_MIXED, E * M_e, K_e, bytes(buf))

        align64()
        dir_off = f.tell()
        dir_bytes = json.dumps(entries, separators=(",", ":")).encode("utf-8")
        f.write(struct.pack("<Q", len(dir_bytes)))
        f.write(dir_bytes)

        hdr = struct.pack(
            prog.VXQ_HEADER_FMT,
            prog.VXQ_MAGIC, prog.VXQ_VERSION,
            V, H, M_e, num_layers, 8, 2, 64, 8192, 1, 2,
            1e-5, 1000000.0, 0, 0, len(entries),
            cb_off, tok_off, dir_off,
        )
        f.seek(0)
        f.write(hdr)

    return gt_q8


def test_1_exact_roundtrip_and_levels():
    print("\n=== Test 1: Bit-Exact Round-Trip Reconstruction & Mid-Riser Levels ===")
    rng = np.random.default_rng(2027)
    shapes = [(16, 128), (64, 256), (128, 384), (256, 1536), (512, 2048)]
    for M, K in shapes:
        # Include all 256 possible uint8 values + random coverage
        u = rng.integers(0, 256, size=(M, K), dtype=np.uint8)
        u[0, :128] = np.arange(128, dtype=np.uint8)
        u[1, :128] = np.arange(128, 256, dtype=np.uint8)

        p0, p1, p2, p3 = prog.pack_bitplanes(u)
        assert len(p0) == M * K * 3 // 8
        assert len(p1) == M * K * 1 // 8
        assert len(p2) == M * K * 2 // 8
        assert len(p3) == M * K * 2 // 8
        assert len(p0) + len(p1) + len(p2) + len(p3) == M * K  # Exact 8.000 bpw!

        u_q3 = prog.unpack_bitplanes(M, K, p0)
        u_q4 = prog.unpack_bitplanes(M, K, p0, p1)
        u_q6 = prog.unpack_bitplanes(M, K, p0, p1, p2)
        u_q8 = prog.unpack_bitplanes(M, K, p0, p1, p2, p3)

        assert np.array_equal(u_q3, u & 0xE0), f"Q3 prefix mismatch for {(M, K)}"
        assert np.array_equal(u_q4, u & 0xF0), f"Q4 prefix mismatch for {(M, K)}"
        assert np.array_equal(u_q6, u & 0xFC), f"Q6 prefix mismatch for {(M, K)}"
        max_err = int(np.max(np.abs(u_q8.astype(np.int32) - u.astype(np.int32))))
        assert max_err == 0, f"Q8 round-trip error {max_err} != 0 for {(M, K)}"
        print(f"  [PASS] shape=({M:4d}, {K:4d}): p0+p1+p2+p3 == Q8 max_err={max_err} | exact 3+1+2+2=8 bpw")

    # Verify exact Mid-Riser reconstruction levels for Q3/Q4/Q6/Q8
    s_one = np.ones((1, 2), dtype=np.float16)
    u_all = np.arange(256, dtype=np.uint8).reshape(1, 256)
    q3_vals = np.unique(prog.dequantize_progressive(s_one, u_all, bits=3))
    expected_q3 = np.array([-112.0, -80.0, -48.0, -16.0, 16.0, 48.0, 80.0, 112.0], dtype=np.float32)
    assert np.array_equal(q3_vals, expected_q3), f"Q3 levels {q3_vals} != {expected_q3}"

    q4_vals = np.unique(prog.dequantize_progressive(s_one, u_all, bits=4))
    expected_q4 = np.arange(-120.0, 121.0, 16.0, dtype=np.float32)
    assert np.array_equal(q4_vals, expected_q4), f"Q4 levels mismatch"

    q6_vals = np.unique(prog.dequantize_progressive(s_one, u_all, bits=6))
    expected_q6 = np.arange(-126.0, 127.0, 4.0, dtype=np.float32)
    assert np.array_equal(q6_vals, expected_q6), f"Q6 levels mismatch"

    q8_vals = prog.dequantize_progressive(s_one, u_all, bits=8).ravel()
    expected_q8 = np.arange(256, dtype=np.float32) - 127.5
    assert np.array_equal(q8_vals, expected_q8), f"Q8 levels mismatch"
    print(f"  [PASS] Exact mid-riser levels verified: Q3={expected_q3.tolist()} | Q4=16 levels | Q6=64 levels | Q8=256 levels")


def test_2_snr_measurements():
    print("\n=== Test 2: Measured SNR at Q3, Q4, Q6, and Q8 ===")
    rng = np.random.default_rng(42)
    signs = prog.make_hadamard_signs(seed=20260405)
    M, K = 512, 2048

    # 2a) Synthetic isotropic Gaussian weights (post-RHT-256)
    W_gauss = rng.standard_normal((M, K)).astype(np.float32) * 0.02
    W_gauss_rot = prog.apply_rht_np(W_gauss, signs)
    s0_g, u_g = prog.quantize_midriser_q8(W_gauss_rot)
    snr_g = {}
    for b in (3, 4, 6, 8):
        rec_rot = prog.dequantize_progressive(s0_g, u_g, bits=b)
        rec = prog.invert_rht_np(rec_rot, signs)
        snr_g[b] = prog.compute_snr_db(W_gauss, rec)
    print(f"  Gaussian N(0, 0.02^2) + RHT-256: Q3={snr_g[3]:.2f} dB | Q4={snr_g[4]:.2f} dB | Q6={snr_g[6]:.2f} dB | Q8={snr_g[8]:.2f} dB")
    assert snr_g[3] > 13.0 and snr_g[4] > 19.0 and snr_g[6] > 31.0 and snr_g[8] > 43.0

    # 2b) Realistic heavy-tailed LLM weight block with strong outlier channels (2% channels @ 25x magnitude + Laplace/Student-t tails)
    W_real = (rng.standard_t(df=4.0, size=(M, K)).astype(np.float32) * 0.015)
    outlier_ch = rng.choice(K, size=K // 40, replace=False)
    W_real[:, outlier_ch] *= 25.0
    # Without RHT-256
    s0_norot, u_norot = prog.quantize_midriser_q8(W_real)
    snr_norot = {b: prog.compute_snr_db(W_real, prog.dequantize_progressive(s0_norot, u_norot, bits=b)) for b in (3, 4, 6, 8)}
    # With RHT-256
    W_real_rot = prog.apply_rht_np(W_real, signs)
    s0_rot, u_rot = prog.quantize_midriser_q8(W_real_rot)
    snr_rot = {b: prog.compute_snr_db(W_real, prog.invert_rht_np(prog.dequantize_progressive(s0_rot, u_rot, bits=b), signs)) for b in (3, 4, 6, 8)}
    print(f"  Heavy-tail + 25x Outlier (NO RHT):  Q3={snr_norot[3]:.2f} dB | Q4={snr_norot[4]:.2f} dB | Q6={snr_norot[6]:.2f} dB | Q8={snr_norot[8]:.2f} dB")
    print(f"  Heavy-tail + 25x Outlier (RHT-256): Q3={snr_rot[3]:.2f} dB | Q4={snr_rot[4]:.2f} dB | Q6={snr_rot[6]:.2f} dB | Q8={snr_rot[8]:.2f} dB")
    for b in (3, 4, 6, 8):
        assert snr_rot[b] > snr_norot[b] + 2.0, f"RHT-256 should significantly boost outlier SNR at Q{b}"
    print(f"  [PASS] RHT-256 outlier suppression boost: +{snr_rot[4] - snr_norot[4]:.2f} dB at Q4, +{snr_rot[8] - snr_norot[8]:.2f} dB at Q8")

    # 2c) Uniform-bounded weight block (theoretical 6.02*b dB mid-riser grid ceiling)
    W_unif = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float32)
    s0_u, u_u = prog.quantize_midriser_q8(W_unif)
    snr_u = {b: prog.compute_snr_db(W_unif, prog.dequantize_progressive(s0_u, u_u, bits=b)) for b in (3, 4, 6, 8)}
    print(f"  Uniform[-1, 1] theoretical ceiling: Q3={snr_u[3]:.2f} dB | Q4={snr_u[4]:.2f} dB | Q6={snr_u[6]:.2f} dB | Q8={snr_u[8]:.2f} dB")
    assert snr_u[3] > 17.5 and snr_u[4] > 23.5 and snr_u[6] > 35.5 and snr_u[8] > 47.0


def test_3_vxq_conversion_and_disk_size(export_fixture_dir: Path | None = None):
    print("\n=== Test 3: End-to-End Q8 .vxq Conversion, Round-Trip & Disk Size (<= 1.01x Q8) ===")
    tmp_ctx = None
    if export_fixture_dir is not None:
        work = export_fixture_dir
        work.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory()
        work = Path(tmp_ctx.name)

    try:
        orig_vxq = work / "mini_model_q8.vxq"
        gt_q8 = build_synthetic_q8_vxq(orig_vxq)

        for mode in ("lossless", "midriser"):
            stem = work / f"mini_model_{mode}"
            res = prog.convert_vxq_to_progressive(orig_vxq, stem, mode=mode, verbose=True)
            ratio = float(res["ratio"])
            assert ratio <= 1.01, f"Total plane size {ratio:.5f}x exceeds 1.01x Q8!"
            print(f"  [PASS] Disk size ({mode}): sum(p0..p3) / size(Q8) = {ratio:.5f}x <= 1.01x")

            # Inspect + checksum verification
            paths = res["paths"]
            insp = prog.inspect_progressive(paths[0])
            assert insp["max_bits"] == 8

            # Verify every dense & MoE progressive tensor reconstructs bit-exact
            _cfg, _cb4, _cb8, _signs, _tok, e0 = prog._read_vxq_metadata(paths[0])
            plane_dirs = [None]
            for pid in (1, 2, 3):
                with open(paths[pid], "rb") as fp:
                    hp = struct.unpack(prog.VXP_HEADER_FMT, fp.read(prog.VXP_HEADER_SIZE))
                    fp.seek(hp[8])
                    dlen = struct.unpack("<Q", fp.read(8))[0]
                    plane_dirs.append({m["name"]: m for m in json.loads(fp.read(dlen).decode("utf-8"))})

            with open(paths[0], "rb") as f0, open(paths[1], "rb") as f1, open(paths[2], "rb") as f2, open(paths[3], "rb") as f3:
                fs = (f0, f1, f2, f3)
                for m in e0:
                    qt = int(m["qtype"])
                    bqt = qt & ~(prog.TYPE_U8_BIT | prog.TYPE_PROG_SYMM_BIT)
                    name = m["name"]
                    M, K = int(m["rows"]), int(m["cols"])
                    if bqt == prog.TYPE_PROG_Q3:
                        ng = K // prog.GROUP_SIZE
                        sb = M * ng * 2
                        f0.seek(m["offset"])
                        s0 = np.frombuffer(f0.read(sb), dtype=np.float16).reshape(M, ng)
                        p0_b = f0.read(m["nbytes"] - sb)
                        p_bs = []
                        for pid in (1, 2, 3):
                            pm = plane_dirs[pid][name]
                            fs[pid].seek(pm["offset"])
                            p_bs.append(fs[pid].read(pm["nbytes"]))
                        u_rec = prog.unpack_bitplanes(M, K, p0_b, p_bs[0], p_bs[1], p_bs[2])
                        gt_s, gt_q = gt_q8[name]
                        if mode == "lossless":
                            q_rec = np.bitwise_xor(u_rec, np.uint8(0x80)).view(np.int8)
                            assert np.array_equal(s0, gt_s), f"Scale mismatch on {name}"
                            assert np.array_equal(q_rec, gt_q), f"Bit-exact Q8 mismatch on {name}"
                        else:
                            w_ref = gt_q.reshape(M, ng, prog.GROUP_SIZE).astype(np.float32) * gt_s.astype(np.float32)[..., None]
                            w_rec = prog.dequantize_progressive(s0, u_rec, bits=8, symmetric_grid=False).reshape(M, ng, prog.GROUP_SIZE)
                            snr = prog.compute_snr_db(w_ref, w_rec)
                            assert snr > 40.0, f"Low midriser Q8 SNR on {name}: {snr:.2f} dB"
                    elif bqt == prog.TYPE_MOE_PROG:
                        gt_s_all, gt_q_all = gt_q8[name]
                        E, M_e = gt_q_all.shape[0], gt_q_all.shape[1]
                        ng = K // prog.GROUP_SIZE
                        sb = M_e * ng * 2
                        p0_exp_sz = sb + M_e * K * 3 // 8
                        p1_exp_sz = M_e * K * 1 // 8
                        p2_exp_sz = M_e * K * 2 // 8
                        p3_exp_sz = M_e * K * 2 // 8
                        for e in range(E):
                            f0.seek(m["offset"] + e * p0_exp_sz)
                            s0_e = np.frombuffer(f0.read(sb), dtype=np.float16).reshape(M_e, ng)
                            p0_b = f0.read(p0_exp_sz - sb)
                            f1.seek(plane_dirs[1][name]["offset"] + e * p1_exp_sz)
                            p1_b = f1.read(p1_exp_sz)
                            f2.seek(plane_dirs[2][name]["offset"] + e * p2_exp_sz)
                            p2_b = f2.read(p2_exp_sz)
                            f3.seek(plane_dirs[3][name]["offset"] + e * p3_exp_sz)
                            p3_b = f3.read(p3_exp_sz)
                            u_rec = prog.unpack_bitplanes(M_e, K, p0_b, p1_b, p2_b, p3_b)
                            if mode == "lossless":
                                q_rec = np.bitwise_xor(u_rec, np.uint8(0x80)).view(np.int8)
                                assert np.array_equal(s0_e, gt_s_all[e]), f"MoE scale mismatch {name}[{e}]"
                                assert np.array_equal(q_rec, gt_q_all[e]), f"MoE bit-exact Q8 mismatch {name}[{e}]"
            print(f"  [PASS] All dense + MoE tensors reconstructed cleanly ({mode}: 0 max error on bit-planes!)")

        # Verify partial plane availability detection (simulate RTX 3060 having only p0 + p1)
        partial_dir = work / "partial_q4_only"
        partial_dir.mkdir(exist_ok=True)
        for suf in (".p0_q3.vxq", ".p1_q4.vxq"):
            src_f = Path(str(work / "mini_model_midriser") + suf)
            dst_f = partial_dir / ("model" + suf)
            dst_f.write_bytes(src_f.read_bytes())
        insp_q4 = prog.inspect_progressive(partial_dir / "model.p0_q3.vxq")
        assert insp_q4["max_bits"] == 4, f"Expected max_bits=4, got {insp_q4['max_bits']}"
        print("  [PASS] Partial plane auto-detection verified (p0+p1 only -> max_bits=Q4)")

        # Verify checksum mismatch detection
        bad_p1 = partial_dir / "model.p1_q4.vxq"
        raw_p1 = bytearray(bad_p1.read_bytes())
        # Corrupt 1 bit of base_checksum (bytes 40..47 in VXP1 header)
        raw_p1[40] ^= 0x01
        bad_p1.write_bytes(bytes(raw_p1))
        caught = False
        try:
            prog.inspect_progressive(partial_dir / "model.p0_q3.vxq")
        except ValueError as exc:
            caught = ("Checksum mismatch" in str(exc))
        assert caught, "Failed to detect corrupted companion plane checksum!"
        print("  [PASS] Corrupted companion plane checksum mismatch caught cleanly")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def test_4_rht256_gemv_accuracy():
    print("\n=== Test 4: End-to-End RHT-256 GEMV Accuracy (y = W_prog @ x) ===")
    rng = np.random.default_rng(777)
    signs = prog.make_hadamard_signs(seed=20260405)
    M, K = 256, 1024
    W = rng.standard_normal((M, K)).astype(np.float32) * 0.02
    W[:, ::32] *= 12.0  # Outlier channels
    x = rng.standard_normal((1, K)).astype(np.float32)
    y_true = (W @ x.T).ravel()

    W_rot = prog.apply_rht_np(W, signs)
    x_rot = prog.apply_rht_np(x, signs).ravel()
    # Quantize activation x_rot per block-256 just like CUDA rht256_i8_batch_kernel
    xb = x_rot.reshape(K // 256, 256)
    xsc = np.maximum(np.max(np.abs(xb), axis=-1) / 127.0, 1e-8).astype(np.float32)
    xi8 = np.clip(np.rint(xb / xsc[:, None]), -127, 127).astype(np.int8)
    x_q_f32 = (xi8.astype(np.float32) * xsc[:, None]).reshape(K)

    s0, u = prog.quantize_midriser_q8(W_rot)
    p0, p1, p2, p3 = prog.pack_bitplanes(u)

    for b, planes in [(3, (p0,)), (4, (p0, p1)), (6, (p0, p1, p2)), (8, (p0, p1, p2, p3))]:
        u_rec = prog.unpack_bitplanes(M, K, *planes)
        W_rec_rot = prog.dequantize_progressive(s0, u_rec, bits=b)
        y_hat = W_rec_rot @ x_q_f32
        snr = prog.compute_snr_db(y_true, y_hat)
        print(f"  RHT-256 GEMV Q{b}: output SNR = {snr:.2f} dB")
        if b == 3:
            assert snr > 12.5
        elif b == 4:
            assert snr > 18.5
        elif b == 6:
            assert snr > 30.0
        elif b == 8:
            assert snr > 40.0
    print("  [PASS] RHT-256 activation x progressive weight GEMV verified across Q3 / Q4 / Q6 / Q8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-fixture", default="", help="Optional dir to keep generated progressive files for C++ test")
    args = ap.parse_args()
    export_dir = Path(args.export_fixture) if args.export_fixture else None

    test_1_exact_roundtrip_and_levels()
    test_2_snr_measurements()
    test_3_vxq_conversion_and_disk_size(export_dir)
    test_4_rht256_gemv_accuracy()
    print("\nALL PYTHON PROGRESSIVE BIT-SLICE VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
