#!/usr/bin/env python3
"""
VortexQ v8 Hybrid Compressor for NVIDIA DGX Spark (128 GB Unified Memory, sm_121)
=================================================================================
Runs ONE real BF16 forward calibration + Hessian Cholesky-LDLQ pass on Qwen4-35B-A3B
and emits the DGX Spark hybrid precision ladder in a single run:

  - Qwen4-35B-A3B-v8-spark-24gb.vxq (~24.8 GB): BF16 embed + Q8 lm_head/dense + GEMQ(Q8/VQ6/VQ4) MoE
  - Qwen4-35B-A3B-v8-spark-40gb.vxq (~40.4 GB): BF16 embed/lm_head/dense + GEMQ(BF16/Q8/VQ6) MoE
  - Qwen4-35B-A3B-v8-spark-64gb.vxq (~63.3 GB): BF16 embed/lm_head/dense + GEMQ(BF16/Q8) MoE

(Optional: --profiles 9gb,15gb,24gb,40gb,64gb also builds v7-spark-9gb / v7-spark-15gb.)

Usage on DGX Spark (or any >=96 GB CUDA GPU):
  python3 compress_v8_spark.py --out-dir ./models --profiles 24gb,40gb,64gb
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compress as vxq

TYPE_Q8 = 7
TYPE_BF16 = 8

CALIB_TEXTS = [
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)\n",
    "The Fourier transform decomposes a function of time into its constituent frequencies. For a continuous function f(t), F(omega) = integral f(t) exp(-i omega t) dt. Parseval's theorem guarantees energy conservation between time and frequency domains.",
    "Theorem: Every bounded monotonic sequence of real numbers converges. Proof: Suppose {a_n} is monotonically increasing and bounded above. Let L = sup{a_n}. For every epsilon > 0, there exists N such that L - epsilon < a_N <= a_n <= L for all n >= N.",
    "SELECT u.id, u.email, COUNT(o.id) AS order_count, COALESCE(SUM(o.total_cents), 0) AS revenue FROM users u LEFT JOIN orders o ON o.user_id = u.id AND o.status = 'paid' GROUP BY u.id, u.email HAVING COUNT(o.id) >= 3 ORDER BY revenue DESC LIMIT 50;",
    "In CUDA, a warp consists of 32 threads executing in lockstep (SIMT). Coalesced global memory accesses allow a single 128-byte cache line transaction to serve all 32 threads simultaneously, while bank conflicts in shared memory serialize accesses across 32 banks.",
    "To solve the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} with a_0 = 1, a_1 = 4, form the characteristic polynomial r^2 - 3r + 2 = (r - 1)(r - 2) = 0. Thus a_n = A + B * 2^n. Solving A + B = 1 and A + 2B = 4 yields B = 3, A = -2, so a_n = 3 * 2^n - 2.",
    "class LRUCache:\n    def __init__(self, cap: int):\n        self.cap = cap\n        self.od = OrderedDict()\n    def get(self, k: int) -> int:\n        if k not in self.od: return -1\n        self.od.move_to_end(k)\n        return self.od[k]\n",
    "HTTP/2 multiplexes multiple request-response streams over a single TCP connection using binary framing, HPACK header compression, and stream prioritization, eliminating HTTP/1.1 head-of-line blocking at the application layer.",
    "The Karush-Kuhn-Tucker (KKT) conditions provide first-order necessary conditions for a solution in nonlinear programming to be optimal, assuming regularity conditions (constraint qualifications) hold: stationarity, primal feasibility, dual feasibility, and complementary slackness.",
    "In Rust, ownership ensures memory safety without garbage collection: each value has a single owner, values can be borrowed immutably multiple times or mutably once, and lifetimes prevent dangling references at compile time.",
    "Mixture-of-Experts (MoE) layers route each token to top-k experts via a learned gating network, decoupling total parameter capacity from per-token FLOPs while requiring load-balancing losses or auxiliary-loss-free bias updates to prevent expert collapse.",
    "Given an array of intervals [[s_i, e_i]], sort by start time s_i ascending. Maintain a merged list; if the current interval overlaps the last merged interval (s_i <= last_e), extend last_e = max(last_e, e_i), else append.",
]


@torch.no_grad()
def rht256_matrix(W_f32: torch.Tensor, signs: torch.Tensor, h256: torch.Tensor) -> torch.Tensor:
    """Apply RHT-256 along the last dimension (K must be a multiple of 256)."""
    M, K = W_f32.shape
    blocks = W_f32.reshape(M, K // 256, 256) * signs.view(1, 1, 256)
    return torch.matmul(blocks, h256).reshape(M, K)


@torch.no_grad()
def quantize_q8_rotated(W_f32: torch.Tensor, signs: torch.Tensor, h256: torch.Tensor) -> tuple[bytes, float]:
    """Group-128 symmetric INT8 in RHT-256 space: [s0 (M*ng*fp16), q_i8 (M*K*int8)]."""
    M, K = W_f32.shape
    ng = K // vxq.GROUP_SIZE
    W_rot = rht256_matrix(W_f32, signs, h256)
    Wg = W_rot.reshape(M, ng, vxq.GROUP_SIZE)
    amax = Wg.abs().amax(dim=-1).clamp(min=1e-8)
    s0 = (amax / 127.0).to(torch.float16)
    s0_f = s0.float().unsqueeze(-1)
    q = torch.clamp(torch.round(Wg / s0_f), -127, 127).to(torch.int8)
    recon = q.float() * s0_f
    err = (Wg - recon).pow(2).sum().item()
    sig = Wg.pow(2).sum().item()
    snr = 10.0 * np.log10(max(sig, 1e-12) / max(err, 1e-12))
    payload = np.ascontiguousarray(s0.cpu().numpy(), dtype=np.float16).tobytes()
    payload += np.ascontiguousarray(q.reshape(M, K).cpu().numpy(), dtype=np.int8).tobytes()
    return payload, float(snr)


@torch.no_grad()
def pack_bf16_matrix(W_f32: torch.Tensor, signs: torch.Tensor, h256: torch.Tensor, rotate: bool = True) -> tuple[bytes, float]:
    """Raw BF16 matrix (rotated for linear/MoE layers, unrotated for embed_tokens)."""
    W_out = rht256_matrix(W_f32, signs, h256) if rotate else W_f32
    W_bf16 = W_out.to(torch.bfloat16)
    # View raw uint16 bits directly
    u16 = W_bf16.view(torch.uint16).cpu().numpy()
    err = (W_out - W_bf16.float()).pow(2).sum().item()
    sig = W_out.pow(2).sum().item()
    snr = 10.0 * np.log10(max(sig, 1e-12) / max(err, 1e-12))
    return np.ascontiguousarray(u16, dtype=np.uint16).tobytes(), float(snr)


def pack_u8_scales(s_fp16: np.ndarray) -> bytes:
    """Pack [M, ng] FP16 scales into [M/16 fp16 block-max, M*ng uint8]."""
    M, ng = s_fp16.shape
    sf = s_fp16.astype(np.float32).reshape(M // 16, 16, ng)
    bmax = np.maximum(sf.max(axis=(1, 2)), 1e-8).astype(np.float16)
    u8 = np.clip(np.round(sf / (bmax.astype(np.float32)[:, None, None] / 255.0)), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(bmax, dtype=np.float16).tobytes() + np.ascontiguousarray(u8.reshape(M, ng), dtype=np.uint8).tobytes()


def convert_vq_payload_to_u8(payload: bytes, M: int, K: int, mode: int) -> bytes:
    """Convert FP16-scale VQ payload (VQ15/VQ2/VQ4/VQ6) into block16 uint8-scale layout."""
    ng = K // vxq.GROUP_SIZE
    s_bytes = M * ng * 2
    if mode in (vxq.TYPE_VQ15, vxq.TYPE_VQ2):
        s0 = np.frombuffer(payload[:s_bytes], dtype=np.float16).reshape(M, ng)
        return pack_u8_scales(s0) + payload[s_bytes:]
    elif mode == vxq.TYPE_VQ4:
        s0 = np.frombuffer(payload[:s_bytes], dtype=np.float16).reshape(M, ng)
        s1 = np.frombuffer(payload[s_bytes : 2 * s_bytes], dtype=np.float16).reshape(M, ng)
        return pack_u8_scales(s0) + pack_u8_scales(s1) + payload[2 * s_bytes :]
    elif mode == vxq.TYPE_VQ6:
        s0 = np.frombuffer(payload[:s_bytes], dtype=np.float16).reshape(M, ng)
        s1 = np.frombuffer(payload[s_bytes : 2 * s_bytes], dtype=np.float16).reshape(M, ng)
        s2 = np.frombuffer(payload[2 * s_bytes : 3 * s_bytes], dtype=np.float16).reshape(M, ng)
        return pack_u8_scales(s0) + pack_u8_scales(s1) + pack_u8_scales(s2) + payload[3 * s_bytes :]
    raise ValueError(f"Unsupported u8 mode {mode}")


# Profile definitions: (embed_mode, lm_mode, dense_mode, gu_counts, dn_counts, out_filename)
# Counts are fractions out of 256 experts per layer, ordered from highest to lowest GEMQ priority.
SPARK_PROFILES = {
    "9gb": {
        "file": "Qwen4-35B-A3B-v7-spark-9gb.vxq",
        "embed": vxq.TYPE_VQ2,
        "lm_head": vxq.TYPE_VQ4,
        "dense": vxq.TYPE_VQ4,
        "gu": [(vxq.TYPE_VQ4, 48), (vxq.TYPE_VQ2, 160), (vxq.TYPE_VQ15, 48)],
        "dn": [(vxq.TYPE_VQ4, 96), (vxq.TYPE_VQ2, 128), (vxq.TYPE_VQ15, 32)],
    },
    "15gb": {
        "file": "Qwen4-35B-A3B-v7-spark-15gb.vxq",
        "embed": vxq.TYPE_VQ4,
        "lm_head": vxq.TYPE_VQ6,
        "dense": vxq.TYPE_VQ4,
        "gu": [(vxq.TYPE_VQ6, 24), (vxq.TYPE_VQ4, 104), (vxq.TYPE_VQ2, 128)],
        "dn": [(vxq.TYPE_VQ6, 48), (vxq.TYPE_VQ4, 144), (vxq.TYPE_VQ2, 64)],
    },
    "24gb": {
        "file": "Qwen4-35B-A3B-v8-spark-24gb.vxq",
        "embed": TYPE_BF16,
        "lm_head": TYPE_Q8,
        "dense": TYPE_Q8,
        "gu": [(TYPE_Q8, 32), (vxq.TYPE_VQ6, 144), (vxq.TYPE_VQ4, 80)],
        "dn": [(TYPE_Q8, 64), (vxq.TYPE_VQ6, 128), (vxq.TYPE_VQ4, 64)],
    },
    "40gb": {
        "file": "Qwen4-35B-A3B-v8-spark-40gb.vxq",
        "embed": TYPE_BF16,
        "lm_head": TYPE_BF16,
        "dense": TYPE_BF16,
        "gu": [(TYPE_BF16, 48), (TYPE_Q8, 160), (vxq.TYPE_VQ6, 48)],
        "dn": [(TYPE_BF16, 64), (TYPE_Q8, 160), (vxq.TYPE_VQ6, 32)],
    },
    "64gb": {
        "file": "Qwen4-35B-A3B-v8-spark-64gb.vxq",
        "embed": TYPE_BF16,
        "lm_head": TYPE_BF16,
        "dense": TYPE_BF16,
        "gu": [(TYPE_BF16, 208), (TYPE_Q8, 48)],
        "dn": [(TYPE_BF16, 224), (TYPE_Q8, 32)],
    },
}


def build_gemq_plan(exp_mass: np.ndarray, spec: list[tuple[int, int]]) -> np.ndarray:
    """Global Hessian/traffic-weighted expert type assignment across all (L, E) experts."""
    L, E = exp_mass.shape
    total_e = L * E
    order = np.argsort(-exp_mass.reshape(-1))
    plan = np.zeros(total_e, dtype=np.int32)
    cur = 0
    for qtype, frac256 in spec:
        cnt = int(round(total_e * frac256 / 256.0))
        end = min(total_e, cur + cnt)
        plan[order[cur:end]] = qtype
        cur = end
    if cur < total_e:
        plan[order[cur:]] = spec[-1][0]
    return plan.reshape(L, E)


def main():
    ap = argparse.ArgumentParser(description="Build VortexQ v8 DGX Spark hybrid checkpoints in one calibration pass.")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="HF model ID or local path")
    ap.add_argument("--out-dir", default="./models", help="Output directory for .vxq files")
    ap.add_argument("--profiles", default="24gb,40gb,64gb", help="Comma-separated profiles: 9gb,15gb,24gb,40gb,64gb")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    for p in profiles:
        if p not in SPARK_PROFILES:
            raise SystemExit(f"Unknown profile '{p}'. Choose from: {list(SPARK_PROFILES)}")

    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v8-spark] Device: {dev} | Model: {args.model} | Profiles: {profiles}", flush=True)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    tc = getattr(cfg, "text_config", cfg)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    print("[v8-spark] Loading BF16 model for single-pass calibration...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        experts_implementation="eager",
    )
    model.eval()

    hidden = int(tc.hidden_size)
    num_layers = int(tc.num_hidden_layers)
    num_experts = int(getattr(tc, "num_experts", 256))
    vocab_size = int(tc.vocab_size)
    layer_types = list(getattr(tc, "layer_types", ["linear_attention" if (i + 1) % 4 != 0 else "full_attention" for i in range(num_layers)]))

    # Build RHT-256 transform + VQ codebooks
    rng = np.random.default_rng(args.seed)
    signs_np = rng.choice([-1.0, 1.0], size=256).astype(np.float32)
    signs = torch.from_numpy(signs_np).to(dev)
    h256 = vxq.make_hadamard(256, dev)
    cb4 = vxq.build_cb4(dev)
    cb8 = vxq.build_cb8(dev)

    # 1. Single BF16 calibration forward pass: collect expert routing mass + Hessians
    print("[v8-spark] Running BF16 calibration pass...", flush=True)
    exp_mass = torch.zeros((num_layers, num_experts), dtype=torch.float64, device=dev)
    H_lm = torch.zeros((hidden, hidden), dtype=torch.float32, device=dev)
    H_attn = [torch.zeros((hidden, hidden), dtype=torch.float32, device=dev) for _ in range(num_layers)]
    H_moe = [torch.zeros((hidden, hidden), dtype=torch.float32, device=dev) for _ in range(num_layers)]
    hooks = []

    def add_rht_h(H_buf: torch.Tensor, x: torch.Tensor):
        x2 = x.detach().reshape(-1, x.shape[-1]).to(dev, dtype=torch.float32)
        xr = rht256_matrix(x2, signs, h256)
        H_buf.add_(xr.T @ xr)

    lm_mod = getattr(model, "lm_head", None)
    if lm_mod is not None:
        hooks.append(lm_mod.register_forward_pre_hook(lambda _m, inp: add_rht_h(H_lm, inp[0]) if inp and torch.is_tensor(inp[0]) else None))

    lm_root = getattr(model, "model", model)
    if hasattr(lm_root, "language_model"):
        lm_root = lm_root.language_model

    for li, layer in enumerate(lm_root.layers):
        attn_mod = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None)
        if attn_mod is not None:
            hooks.append(attn_mod.register_forward_pre_hook(lambda _m, inp, idx=li: add_rht_h(H_attn[idx], inp[0]) if inp and torch.is_tensor(inp[0]) else None))
        if hasattr(layer, "mlp"):
            hooks.append(layer.mlp.register_forward_pre_hook(lambda _m, inp, idx=li: add_rht_h(H_moe[idx], inp[0]) if inp and torch.is_tensor(inp[0]) else None))
            if hasattr(layer.mlp, "gate"):
                def _mk_gate(idx):
                    def _hk(_m, _inp, out):
                        logits = out[0] if isinstance(out, tuple) else out
                        if torch.is_tensor(logits) and logits.shape[-1] == num_experts:
                            probs = torch.softmax(logits.detach().float(), dim=-1)
                            topw, topi = torch.topk(probs, k=8, dim=-1)
                            exp_mass[idx].index_add_(0, topi.reshape(-1), topw.reshape(-1).double())
                    return _hk
                hooks.append(layer.mlp.gate.register_forward_hook(_mk_gate(li)))

    total_nll, total_tok = 0.0, 0
    with torch.no_grad():
        for i, txt in enumerate(CALIB_TEXTS):
            pair = txt + "\n\n" + CALIB_TEXTS[(i + 5) % len(CALIB_TEXTS)]
            ids = tok.encode(pair, return_tensors="pt")[:, :512].to(dev)
            out = model(ids, labels=ids)
            n_pred = ids.shape[1] - 1
            total_nll += float(out.loss.item()) * n_pred
            total_tok += n_pred

    for h in hooks:
        h.remove()

    bf16_ppl = float(np.exp(total_nll / max(total_tok, 1)))
    exp_mass_np = exp_mass.cpu().numpy()
    print(f"[v8-spark] Calibration done in {time.time()-t0:.1f}s | BF16 PPL = {bf16_ppl:.3f}", flush=True)

    sd = model.state_dict()
    def get_t(name: str) -> torch.Tensor:
        if name in sd:
            return sd[name]
        alt = name.replace("model.language_model.", "model.")
        return sd[alt]

    tok_blob = vxq.pack_tokenizer(tok)

    def compress_any(W: torch.Tensor, mode: int, hessian=None, rotate: bool = True) -> tuple[bytes, float]:
        Wf = W.reshape(-1, W.shape[-1]).to(dev, dtype=torch.float32)
        if mode == TYPE_BF16:
            return pack_bf16_matrix(Wf, signs, h256, rotate=rotate)
        if mode == TYPE_Q8:
            return quantize_q8_rotated(Wf, signs, h256)
        return vxq.compress_matrix(Wf, mode, cb4, cb8, signs, h256, hessian=hessian)

    # 2. Emit each requested profile reusing the same BF16 weights + calibration!
    for prof_name in profiles:
        pt0 = time.time()
        spec = SPARK_PROFILES[prof_name]
        out_path = os.path.join(args.out_dir, spec["file"])
        gu_plan = build_gemq_plan(exp_mass_np, spec["gu"])
        dn_plan = build_gemq_plan(exp_mass_np, spec["dn"])
        print(f"\n[v8-spark] === Building profile '{prof_name}' -> {out_path} ===", flush=True)

        writer = vxq.VXQWriter(
            out_path,
            vocab_size=vocab_size,
            hidden_size=hidden,
            intermediate_size=int(getattr(tc, "moe_intermediate_size", 512)),
            num_layers=num_layers,
            num_heads=int(getattr(tc, "num_attention_heads", 16)),
            num_kv_heads=int(getattr(tc, "num_key_value_heads", 2)),
            head_dim=int(getattr(tc, "head_dim", 256)),
            max_pos=int(getattr(tc, "max_position_embeddings", 262144)),
            bos_id=int(getattr(tc, "bos_token_id", 0) or 0),
            eos_id=int(getattr(tc, "eos_token_id", 248044) if not isinstance(getattr(tc, "eos_token_id", 248044), list) else getattr(tc, "eos_token_id")[0]),
            rms_eps=float(getattr(tc, "rms_norm_eps", 1e-6)),
            rope_theta=float(getattr(tc, "rope_theta", 10000000.0)),
            cb4=cb4.cpu().numpy(),
            cb8=cb8.cpu().numpy(),
            signs=signs_np,
            tok_blob=tok_blob,
        )

        def add_f32(name: str, t: torch.Tensor):
            arr = np.ascontiguousarray(t.float().cpu().numpy(), dtype=np.float32)
            writer.add_tensor(name, vxq.TYPE_FP32, 1, arr.size, arr.tobytes())

        def add_f16(name: str, t: torch.Tensor):
            arr = np.ascontiguousarray(t.to(torch.float16).cpu().numpy(), dtype=np.float16)
            rows = t.shape[0] if t.ndim >= 2 else 1
            writer.add_tensor(name, vxq.TYPE_FP16, rows, arr.size // rows, arr.tobytes())

        def add_lin(name: str, t: torch.Tensor, mode: int, hessian=None, rotate: bool = True):
            m_mat = t.reshape(-1, t.shape[-1])
            payload, snr = compress_any(m_mat, mode, hessian=hessian, rotate=rotate)
            writer.add_tensor(name, mode, m_mat.shape[0], m_mat.shape[1], payload)
            return snr

        # Embeddings (unrotated if BF16!) & LM head
        emb_snr = add_lin("embed_tokens", get_t("model.language_model.embed_tokens.weight"), spec["embed"], rotate=(spec["embed"] != TYPE_BF16))
        lm_snr = add_lin("lm_head", get_t("lm_head.weight"), spec["lm_head"], hessian=H_lm)
        print(f"  embed(t={spec['embed']}) {emb_snr:.2f}dB | lm_head(t={spec['lm_head']}) {lm_snr:.2f}dB", flush=True)

        dm = spec["dense"]
        add_f32("final_hc.norm", get_t("model.language_model.hyper_connection_mixer.hc_norm.weight"))
        add_lin("final_hc.down", get_t("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"), dm)
        add_lin("final_hc.up", get_t("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"), dm)

        mult = get_t("model.language_model.layers.1.ple.ple_embedding.layer_multipliers").to(torch.int64).cpu().numpy()
        vsizes = get_t("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes").to(torch.int64).cpu().numpy()
        voffs = get_t("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets").to(torch.int64).cpu().numpy()
        add_f32("ple.norm_key", get_t("model.language_model.layers.1.ple.norm_key.weight"))
        add_f32("ple.norm_query", get_t("model.language_model.layers.1.ple.norm_query.weight"))
        add_f32("ple.norm_conv", get_t("model.language_model.layers.1.ple.norm_conv.weight"))
        add_f32("ple.conv1d", get_t("model.language_model.layers.1.ple.conv1d.weight"))
        add_lin("ple.key_proj", get_t("model.language_model.layers.1.ple.key_proj.weight"), dm)
        add_lin("ple.value_proj", get_t("model.language_model.layers.1.ple.value_proj.weight"), dm)
        writer.add_tensor("ple.multipliers", vxq.TYPE_FP32, 1, mult.size * 2, mult.tobytes())
        writer.add_tensor("ple.vocab_sizes", vxq.TYPE_FP32, 1, vsizes.size * 2, vsizes.tobytes())
        writer.add_tensor("ple.vocab_offsets", vxq.TYPE_FP32, 1, voffs.size * 2, voffs.tobytes())

        for li in range(num_layers):
            lp = f"model.language_model.layers.{li}"
            ltype = layer_types[li]
            H_a, H_m = H_attn[li], H_moe[li]

            for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
                short = "ahc" if tag.startswith("attn") else "mhc"
                add_f32(f"L{li}.{short}.norm", get_t(f"{lp}.{tag}.hc_norm.weight"))
                add_lin(f"L{li}.{short}.down", get_t(f"{lp}.{tag}.input_mix_weight_down.weight"), dm)
                add_lin(f"L{li}.{short}.up", get_t(f"{lp}.{tag}.input_mix_weight_up.weight"), dm)
                add_f16(f"L{li}.{short}.inj", get_t(f"{lp}.{tag}.block_inject_weight.weight"))

            if ltype == "linear_attention":
                add_f32(f"L{li}.la.A_log", get_t(f"{lp}.linear_attn.A_log"))
                add_f32(f"L{li}.la.dt_bias", get_t(f"{lp}.linear_attn.dt_bias"))
                add_f32(f"L{li}.la.conv1d", get_t(f"{lp}.linear_attn.conv1d.weight"))
                add_f32(f"L{li}.la.norm", get_t(f"{lp}.linear_attn.norm.weight"))
                add_f16(f"L{li}.la.in_a", get_t(f"{lp}.linear_attn.in_proj_a.weight"))
                add_f16(f"L{li}.la.in_b", get_t(f"{lp}.linear_attn.in_proj_b.weight"))
                add_lin(f"L{li}.la.qkv", get_t(f"{lp}.linear_attn.in_proj_qkv.weight"), dm, hessian=H_a)
                add_lin(f"L{li}.la.z", get_t(f"{lp}.linear_attn.in_proj_z.weight"), dm, hessian=H_a)
                add_lin(f"L{li}.la.out", get_t(f"{lp}.linear_attn.out_proj.weight"), dm)
            else:
                add_f32(f"L{li}.sa.q_norm", get_t(f"{lp}.self_attn.q_norm.weight"))
                add_f32(f"L{li}.sa.k_norm", get_t(f"{lp}.self_attn.k_norm.weight"))
                add_lin(f"L{li}.sa.wq", get_t(f"{lp}.self_attn.q_proj.weight"), dm, hessian=H_a)
                add_lin(f"L{li}.sa.wk", get_t(f"{lp}.self_attn.k_proj.weight"), dm, hessian=H_a)
                add_lin(f"L{li}.sa.wv", get_t(f"{lp}.self_attn.v_proj.weight"), dm, hessian=H_a)
                add_lin(f"L{li}.sa.wo", get_t(f"{lp}.self_attn.o_proj.weight"), dm)

            add_f16(f"L{li}.moe.gate", get_t(f"{lp}.mlp.gate.weight"))
            add_f16(f"L{li}.moe.sh_gate", get_t(f"{lp}.mlp.shared_expert_gate.weight"))
            add_lin(f"L{li}.moe.sh_g", get_t(f"{lp}.mlp.shared_expert.gate_proj.weight"), dm, hessian=H_m)
            add_lin(f"L{li}.moe.sh_u", get_t(f"{lp}.mlp.shared_expert.up_proj.weight"), dm, hessian=H_m)
            add_lin(f"L{li}.moe.sh_d", get_t(f"{lp}.mlp.shared_expert.down_proj.weight"), dm)

            # Per-expert mixed precision (TYPE_MOE_MIXED = 20): header [E * 16B ExpMeta] + packed payloads
            gu_all = get_t(f"{lp}.mlp.experts.gate_up_proj")
            dn_all = get_t(f"{lp}.mlp.experts.down_proj")

            for proj_name, W_exp, plan_row, H_use in [
                (f"L{li}.moe.gu", gu_all, gu_plan[li], H_m),
                (f"L{li}.moe.dn", dn_all, dn_plan[li], None),
            ]:
                M_e, K_e = W_exp.shape[1], W_exp.shape[2]
                header_size = num_experts * 16
                chunks = []
                metas = []
                cur_off = header_size
                for e in range(num_experts):
                    qt = int(plan_row[e])
                    if qt in (TYPE_BF16, TYPE_Q8):
                        buf, _ = compress_any(W_exp[e], qt, hessian=H_use)
                        stored_qt = qt
                    else:
                        raw_buf, _ = vxq.compress_matrix(W_exp[e].to(dev, dtype=torch.float32), qt, cb4, cb8, signs, h256, hessian=H_use)
                        buf = convert_vq_payload_to_u8(raw_buf, M_e, K_e, qt)
                        stored_qt = qt | 64  # TYPE_U8_BIT
                    # 16-byte align every expert payload for vectorized int4/uint2 loads
                    pad = (-len(buf)) & 15
                    if pad:
                        buf += b"\x00" * pad
                    metas.append(struct.pack("<QII", cur_off, stored_qt, 0))
                    chunks.append(buf)
                    cur_off += len(buf)
                blob = b"".join(metas) + b"".join(chunks)
                writer.add_tensor(proj_name, 20, num_experts * M_e, K_e, blob)

            if (li + 1) % 10 == 0 or li == num_layers - 1:
                print(f"  [{prof_name}] Layer {li+1}/{num_layers} done ({time.time()-pt0:.1f}s)", flush=True)

        writer.finalize()
        sz_gib = os.path.getsize(out_path) / (1024 ** 3)
        print(f"[v8-spark] Finished {out_path} -> {sz_gib:.3f} GiB in {time.time()-pt0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
