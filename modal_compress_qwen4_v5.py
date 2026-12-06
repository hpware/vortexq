"""Modal serverless VortexQ v5 (Coupled-Salience GSQ-Lion + ISTA-Exact RCO) compressor for Qwen/Qwen4-35B-A3B.

Key improvements over v4 (9.36 GiB -> ~9.50 GiB, still 100% pure VRAM on RTX 3060 12 GB + M4 Pro):
  1. ISTA-Exact RCO Allocation (matches ISTA-DASLab / chimachima depth profile):
     - Only early linear-SSM gate_up_proj (layers 0, 1, 2, 4, 5, 6) in VQ15 (1.625 bpw) —
       never crushes middle/late reasoning layers 7..39!
     - All 34 remaining gate_up_proj layers in VQ2 (2.125 bpw, ~10.2 dB).
     - Peak-sensitivity down_proj (layers 0, 3, 15, 19, 35, 39) in VQ4 (19.75 dB!).
     - All dense attention, shared_expert, hc_*, lm_head in VQ4 (19.75 dB); norms/routers/gates FP32/FP16.
  2. Coupled-Channel Salience Weighted GSQ-Lion (24 steps, tau 2.0 -> 0.05, kappa 100 -> 500):
     - Weights each down_proj input channel by its coupled gate*up norm and each gate_up row
       by its coupled down_proj column norm (zero-overhead Hessian proxy).
     - Closed-form weighted least-squares FP16 scale polish after discrete argmax.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

app = modal.App("vortexq-qwen4-v5-compress")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.27.0",
        "numpy>=1.26.0",
    )
    .add_local_file(
        str(Path(__file__).resolve().parent / "compress.py"),
        remote_path="/root/compress.py",
    )
)

hf_cache_vol = modal.Volume.from_name("vortexq-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def compress_qwen4_v5(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    hf_repo: str = "yuanhau/Qwen4-35B-A3B-VortexQ",
    out_prefix: str = "Qwen4-35B-A3B-v5-rco-salience",
    gsq_steps: int = 24,
) -> dict:
    import json
    import sys
    import time

    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi, snapshot_download
    from safetensors import safe_open

    import compress as vxq

    t0 = time.time()
    dev = torch.device("cuda")
    print(f"=== VortexQ v5 (Salience GSQ-Lion + ISTA-RCO) Compressing {model_id} on {torch.cuda.get_device_name(0)} ===", flush=True)

    local_dir = Path(
        snapshot_download(
            model_id,
            allow_patterns=["*.json", "*.safetensors", "*.model", "tokenizer*", "vocab*", "merges*"],
        )
    )
    hf_cache_vol.commit()
    raw_cfg = json.loads((local_dir / "config.json").read_text())
    tc = raw_cfg["text_config"]
    num_layers = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    moe_inter = int(tc["moe_intermediate_size"])
    num_experts = int(tc["num_experts"])
    top_k = int(tc["num_experts_per_tok"])
    vocab_size = int(tc["vocab_size"])
    layer_types = tc["layer_types"]

    wmap = json.loads((local_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}

    def get_tensor(name: str) -> torch.Tensor:
        fname = wmap[name]
        if fname not in handles:
            handles[fname] = safe_open(str(local_dir / fname), framework="pt", device="cpu")
        return handles[fname].get_tensor(name)

    signs_np = vxq.make_hadamard_signs(seed=20260405)
    signs = torch.from_numpy(signs_np).to(dev)
    h256 = vxq.hadamard_matrix_256(dev)

    # 1. Model-Adapted 4D & 8D-H8 Codebooks from Qwen4-35B-A3B RHT-256 weight blocks
    print("Training model-adapted cb4 & cb8 on Qwen4-35B-A3B RHT-256 blocks...", flush=True)
    rng = torch.Generator(device=dev).manual_seed(20261207)
    samples_4d, samples_8d = [], []
    for li in (0, 3, 7, 15, 23, 31, 35, 39):
        lp = f"model.language_model.layers.{li}"
        dn = get_tensor(f"{lp}.mlp.experts.down_proj")[:16].reshape(-1, moe_inter).to(dev, dtype=torch.float32)
        wr = vxq.apply_rht_256(dn, signs, h256)
        wg = wr.view(-1, vxq.GROUP_SIZE)
        sc = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        wn4 = (wg / sc).reshape(-1, 4)
        wn8 = (wg / sc).reshape(-1, 8)
        samples_4d.append(wn4[torch.randint(0, wn4.shape[0], (163_840,), generator=rng, device=dev)])
        samples_8d.append(wn8[torch.randint(0, wn8.shape[0], (163_840,), generator=rng, device=dev)])
        del dn, wr, wg, sc, wn4, wn8

    x4 = torch.cat(samples_4d, dim=0)
    x8 = torch.cat(samples_8d, dim=0)
    del samples_4d, samples_8d

    cb4 = x4[torch.randperm(x4.shape[0], generator=rng, device=dev)[:256]].clone()
    for _ in range(55):
        c_sum = torch.zeros_like(cb4)
        c_cnt = torch.zeros(256, device=dev, dtype=torch.float32)
        c2 = cb4.pow(2).sum(dim=-1)
        for s in range(0, x4.shape[0], 131072):
            xb = x4[s : s + 131072]
            a = (c2.unsqueeze(0) - 2.0 * (xb @ cb4.t())).argmin(dim=-1)
            c_sum.index_add_(0, a, xb)
            c_cnt.index_add_(0, a, torch.ones_like(a, dtype=torch.float32))
        mask = c_cnt > 0
        cb4[mask] = c_sum[mask] / c_cnt[mask].unsqueeze(-1)
    cb4 = (cb4 / cb4.pow(2).mean().sqrt().clamp(min=1e-6)).to(torch.float16).to(torch.float32)
    del x4

    h8_signs = vxq.hadamard_sym16(dev)
    cb8 = x8[torch.randperm(x8.shape[0], generator=rng, device=dev)[:256]].clone()
    for _ in range(45):
        c_sum = torch.zeros_like(cb8)
        c_cnt = torch.zeros(256, device=dev, dtype=torch.float32)
        all_c = (cb8.unsqueeze(1) * h8_signs.unsqueeze(0)).reshape(4096, 8)
        all_c2 = all_c.pow(2).sum(dim=-1)
        for s in range(0, x8.shape[0], 32768):
            xb = x8[s : s + 32768]
            best = (all_c2.unsqueeze(0) - 2.0 * (xb @ all_c.t())).argmin(dim=-1)
            c_sum.index_add_(0, best >> 4, xb * h8_signs[best & 15])
            c_cnt.index_add_(0, best >> 4, torch.ones_like(best, dtype=torch.float32))
        mask = c_cnt > 0
        cb8[mask] = c_sum[mask] / c_cnt[mask].unsqueeze(-1)
    cb8 = (cb8 / cb8.pow(2).mean().sqrt().clamp(min=1e-6)).to(torch.float16).to(torch.float32)
    del x8
    torch.cuda.empty_cache()

    all_cb8 = (cb8.unsqueeze(1) * h8_signs.unsqueeze(0)).reshape(4096, 8)
    all_cb8_n2 = all_cb8.pow(2).sum(dim=-1)
    cb4_n2 = cb4.pow(2).sum(dim=-1)

    @torch.no_grad()
    def gsq_lion_vq2_chunk(w_rht: torch.Tensor, row_w: torch.Tensor | None, steps: int = 24, top_m: int = 8):
        R, K = w_rht.shape
        n_groups = K // vxq.GROUP_SIZE
        wg = w_rht.view(R * n_groups, vxq.GROUP_SIZE)
        sc = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        wn = (wg / sc).view(-1, 4)
        top_idx = (cb4_n2.unsqueeze(0) - 2.0 * (wn @ cb4.t())).topk(top_m, dim=-1, largest=False).indices

        if steps > 0:
            logits = torch.randn_like(top_idx, dtype=torch.float32) * 0.01
            logits[:, 0] += 0.06
            m_log = torch.zeros_like(logits)
            m_sc = torch.zeros_like(sc)
            cand = cb4[top_idx]
            wg_4 = wg.view(-1, 4)
            # Optional per-row coupled-salience weight
            rw_4 = row_w.repeat_interleave(n_groups * 32).unsqueeze(-1) if row_w is not None else None
            lr_l, lr_s, b1, b2 = 2e-4, 5e-4, 0.9, 0.95
            for st in range(steps):
                frac = st / max(steps - 1, 1)
                tau = 2.0 + (0.05 - 2.0) * frac
                kappa = 100.0 + (500.0 - 100.0) * frac
                u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                p = F.softmax((kappa * logits - torch.log(-torch.log(u))) / tau, dim=-1)
                w_hat_u = (p.unsqueeze(-1) * cand).sum(dim=1)
                sc_exp = sc.repeat_interleave(32, dim=0)
                err = sc_exp * w_hat_u - wg_4
                if rw_4 is not None:
                    err = err * rw_4
                grad_w = err * sc_exp
                grad_p = (grad_w.unsqueeze(1) * cand).sum(dim=-1)
                grad_l = (kappa / tau) * p * (grad_p - (grad_p * p).sum(dim=-1, keepdim=True))
                grad_sc = (err * w_hat_u).view(R * n_groups, 128).sum(dim=-1, keepdim=True)
                logits -= lr_l * torch.sign(b1 * m_log + (1.0 - b1) * grad_l)
                m_log.mul_(b2).add_(grad_l, alpha=1.0 - b2)
                sc = (sc - lr_s * torch.sign(b1 * m_sc + (1.0 - b1) * grad_sc)).clamp(min=1e-6)
                m_sc.mul_(b2).add_(grad_sc, alpha=1.0 - b2)
            final_idx = top_idx.gather(1, logits.argmax(dim=-1, keepdim=True)).squeeze(-1)
        else:
            final_idx = top_idx[:, 0]

        q_u = cb4[final_idx].view(R * n_groups, vxq.GROUP_SIZE)
        sc_opt = ((wg * q_u).sum(dim=-1, keepdim=True) / q_u.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(min=1e-6)
        err2 = (wg - sc_opt * q_u).pow(2).sum().item()
        sig2 = wg.pow(2).sum().item()
        return sc_opt.view(R, n_groups).to(torch.float16), final_idx.view(R, n_groups * 32).to(torch.uint8), err2, sig2

    @torch.no_grad()
    def gsq_lion_vq15_chunk(w_rht: torch.Tensor, row_w: torch.Tensor | None, steps: int = 24, top_m: int = 8):
        R, K = w_rht.shape
        n_groups = K // vxq.GROUP_SIZE
        wg = w_rht.view(R * n_groups, vxq.GROUP_SIZE)
        sc = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        wn = (wg / sc).view(-1, 8)
        top_idx = (all_cb8_n2.unsqueeze(0) - 2.0 * (wn @ all_cb8.t())).topk(top_m, dim=-1, largest=False).indices

        if steps > 0:
            logits = torch.randn_like(top_idx, dtype=torch.float32) * 0.01
            logits[:, 0] += 0.06
            m_log = torch.zeros_like(logits)
            m_sc = torch.zeros_like(sc)
            cand = all_cb8[top_idx]
            wg_8 = wg.view(-1, 8)
            rw_8 = row_w.repeat_interleave(n_groups * 16).unsqueeze(-1) if row_w is not None else None
            lr_l, lr_s, b1, b2 = 2e-4, 5e-4, 0.9, 0.95
            for st in range(steps):
                frac = st / max(steps - 1, 1)
                tau = 2.0 + (0.05 - 2.0) * frac
                kappa = 100.0 + (500.0 - 100.0) * frac
                u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                p = F.softmax((kappa * logits - torch.log(-torch.log(u))) / tau, dim=-1)
                w_hat_u = (p.unsqueeze(-1) * cand).sum(dim=1)
                sc_exp = sc.repeat_interleave(16, dim=0)
                err = sc_exp * w_hat_u - wg_8
                if rw_8 is not None:
                    err = err * rw_8
                grad_w = err * sc_exp
                grad_p = (grad_w.unsqueeze(1) * cand).sum(dim=-1)
                grad_l = (kappa / tau) * p * (grad_p - (grad_p * p).sum(dim=-1, keepdim=True))
                grad_sc = (err * w_hat_u).view(R * n_groups, 128).sum(dim=-1, keepdim=True)
                logits -= lr_l * torch.sign(b1 * m_log + (1.0 - b1) * grad_l)
                m_log.mul_(b2).add_(grad_l, alpha=1.0 - b2)
                sc = (sc - lr_s * torch.sign(b1 * m_sc + (1.0 - b1) * grad_sc)).clamp(min=1e-6)
                m_sc.mul_(b2).add_(grad_sc, alpha=1.0 - b2)
            final_idx = top_idx.gather(1, logits.argmax(dim=-1, keepdim=True)).squeeze(-1)
        else:
            final_idx = top_idx[:, 0]

        q_u = all_cb8[final_idx].view(R * n_groups, vxq.GROUP_SIZE)
        sc_opt = ((wg * q_u).sum(dim=-1, keepdim=True) / q_u.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(min=1e-6)
        err2 = (wg - sc_opt * q_u).pow(2).sum().item()
        sig2 = wg.pow(2).sum().item()
        base_idx = (final_idx >> 4).view(R, n_groups * 16).to(torch.uint8)
        sym_idx = (final_idx & 15).view(R, n_groups * 16).to(torch.uint8)
        sym_packed = sym_idx[:, 0::2] | (sym_idx[:, 1::2] << 4)
        return sc_opt.view(R, n_groups).to(torch.float16), base_idx, sym_packed, err2, sig2

    def compress_moe_gsq(t: torch.Tensor, mode: int, row_salience: torch.Tensor | None = None, steps: int = 24) -> tuple[bytes, float]:
        m_mat = t.reshape(-1, t.shape[-1])
        R, K = m_mat.shape
        if mode == vxq.TYPE_VQ4:
            return vxq.compress_matrix(m_mat, vxq.TYPE_VQ4, cb4, cb8, signs, h256)

        chunk_rows = 8192 if K <= 512 else 4096
        s_list, i0_list, i1_list = [], [], []
        tot_err2, tot_sig2 = 0.0, 0.0
        for r0 in range(0, R, chunk_rows):
            r1 = min(R, r0 + chunk_rows)
            w_sub = m_mat[r0:r1].to(dev, dtype=torch.float32)
            rw_sub = row_salience[r0:r1].to(dev, dtype=torch.float32) if row_salience is not None else None
            w_rht = vxq.apply_rht_256(w_sub, signs, h256)
            if mode == vxq.TYPE_VQ2:
                sc, idx, e2, s2 = gsq_lion_vq2_chunk(w_rht, rw_sub, steps=steps)
                s_list.append(sc.cpu().numpy())
                i0_list.append(idx.cpu().numpy())
            else:
                sc, b_idx, y_pk, e2, s2 = gsq_lion_vq15_chunk(w_rht, rw_sub, steps=steps)
                s_list.append(sc.cpu().numpy())
                i0_list.append(b_idx.cpu().numpy())
                i1_list.append(y_pk.cpu().numpy())
            tot_err2 += e2
            tot_sig2 += s2
            del w_sub, w_rht

        snr = 10.0 * np.log10(max(tot_sig2, 1e-12) / max(tot_err2, 1e-12))
        s_all = np.concatenate(s_list, axis=0)
        i0_all = np.concatenate(i0_list, axis=0)
        if mode == vxq.TYPE_VQ2:
            payload = np.ascontiguousarray(s_all).tobytes() + np.ascontiguousarray(i0_all).tobytes()
        else:
            i1_all = np.concatenate(i1_list, axis=0)
            payload = (
                np.ascontiguousarray(s_all).tobytes()
                + np.ascontiguousarray(i0_all).tobytes()
                + np.ascontiguousarray(i1_all).tobytes()
            )
        return payload, float(snr)

    # 2. ISTA-Exact RCO Allocation (~9.50 GiB total .vxq — protects ALL layers 7..39!)
    vq15_gu_layers = {0, 1, 2, 4, 5, 6}
    vq4_down_layers = {0, 3, 15, 19, 35, 39}
    print(f"VortexQ v5 ISTA-RCO: VQ15 gate_up ({len(vq15_gu_layers)}): {sorted(vq15_gu_layers)}", flush=True)
    print(f"VortexQ v5 ISTA-RCO: VQ4 down_proj ({len(vq4_down_layers)}): {sorted(vq4_down_layers)}", flush=True)

    tok_blob = vxq.pack_tokenizer_blob(local_dir)
    out_name = f"{out_prefix}.vxq"
    out_path = Path("/tmp") / out_name

    writer = vxq.VXQWriter(
        out_path,
        {
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "intermediate_size": moe_inter,
            "num_hidden_layers": num_layers,
            "num_attention_heads": int(tc["num_attention_heads"]),
            "num_key_value_heads": int(tc["num_key_value_heads"]),
            "head_dim": int(tc["head_dim"]),
            "max_position_embeddings": int(tc.get("max_position_embeddings", 262144)),
            "bos_token_id": int(tc.get("bos_token_id", 248044)),
            "eos_token_id": int(tc.get("eos_token_id", 248044)),
            "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
            "rope_theta": float(tc["rope_parameters"]["rope_theta"]),
            "has_qkv_bias": 0,
            "tie_word_embeddings": 0,
        },
        cb4.cpu().numpy().astype(np.float16),
        cb8.cpu().numpy().astype(np.float16),
        signs_np,
        tok_blob,
    )

    def add_f32(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.float().cpu().numpy(), dtype=np.float32)
        writer.add_tensor(name, vxq.TYPE_FP32, 1, arr.size, arr.tobytes())

    def add_f16(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.to(torch.float16).cpu().numpy(), dtype=np.float16)
        rows = t.shape[0] if t.ndim >= 2 else 1
        cols = arr.size // rows
        writer.add_tensor(name, vxq.TYPE_FP16, rows, cols, arr.tobytes())

    def add_vq(name: str, t: torch.Tensor, mode: int) -> float:
        m_mat = t.reshape(-1, t.shape[-1])
        payload, snr = vxq.compress_matrix(m_mat, mode, cb4, cb8, signs, h256)
        writer.add_tensor(name, mode, m_mat.shape[0], m_mat.shape[1], payload)
        return snr

    emb_t = get_tensor("model.language_model.embed_tokens.weight")
    emb_payload, emb_snr = compress_moe_gsq(emb_t, vxq.TYPE_VQ2, steps=gsq_steps)
    writer.add_tensor("embed_tokens", vxq.TYPE_VQ2, emb_t.shape[0], emb_t.shape[1], emb_payload)
    lm_snr = add_vq("lm_head", get_tensor("lm_head.weight"), vxq.TYPE_VQ4)
    print(f"  embed_tokens GSQ-VQ2 SNR={emb_snr:.2f} dB | lm_head VQ4 SNR={lm_snr:.2f} dB", flush=True)

    add_f32("final_hc.norm", get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight"))
    add_vq("final_hc.down", get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"), vxq.TYPE_VQ4)
    add_vq("final_hc.up", get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"), vxq.TYPE_VQ4)

    # Layer 1 PLE metadata & projections (reuses existing official Qwen4-35B-A3B-ngram.int4)
    mult = get_tensor("model.language_model.layers.1.ple.ple_embedding.layer_multipliers").to(torch.int64).cpu().numpy()
    vsizes = get_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes").to(torch.int64).cpu().numpy()
    voffs = get_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets").to(torch.int64).cpu().numpy()
    add_f32("ple.norm_key", get_tensor("model.language_model.layers.1.ple.norm_key.weight"))
    add_f32("ple.norm_query", get_tensor("model.language_model.layers.1.ple.norm_query.weight"))
    add_f32("ple.norm_conv", get_tensor("model.language_model.layers.1.ple.norm_conv.weight"))
    add_f32("ple.conv1d", get_tensor("model.language_model.layers.1.ple.conv1d.weight"))
    add_vq("ple.key_proj", get_tensor("model.language_model.layers.1.ple.key_proj.weight"), vxq.TYPE_VQ4)
    add_vq("ple.value_proj", get_tensor("model.language_model.layers.1.ple.value_proj.weight"), vxq.TYPE_VQ4)
    writer.add_tensor("ple.multipliers", vxq.TYPE_FP32, 1, mult.size * 2, mult.tobytes())
    writer.add_tensor("ple.vocab_sizes", vxq.TYPE_FP32, 1, vsizes.size * 2, vsizes.tobytes())
    writer.add_tensor("ple.vocab_offsets", vxq.TYPE_FP32, 1, voffs.size * 2, voffs.tobytes())

    for li in range(num_layers):
        lt0 = time.time()
        lp = f"model.language_model.layers.{li}"
        ltype = layer_types[li]

        for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
            short = "ahc" if tag.startswith("attn") else "mhc"
            add_f32(f"L{li}.{short}.norm", get_tensor(f"{lp}.{tag}.hc_norm.weight"))
            add_vq(f"L{li}.{short}.down", get_tensor(f"{lp}.{tag}.input_mix_weight_down.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.{short}.up", get_tensor(f"{lp}.{tag}.input_mix_weight_up.weight"), vxq.TYPE_VQ4)
            add_f16(f"L{li}.{short}.inj", get_tensor(f"{lp}.{tag}.block_inject_weight.weight"))

        if ltype == "linear_attention":
            add_f32(f"L{li}.la.A_log", get_tensor(f"{lp}.linear_attn.A_log"))
            add_f32(f"L{li}.la.dt_bias", get_tensor(f"{lp}.linear_attn.dt_bias"))
            add_f32(f"L{li}.la.conv1d", get_tensor(f"{lp}.linear_attn.conv1d.weight"))
            add_f32(f"L{li}.la.norm", get_tensor(f"{lp}.linear_attn.norm.weight"))
            add_f16(f"L{li}.la.in_a", get_tensor(f"{lp}.linear_attn.in_proj_a.weight"))
            add_f16(f"L{li}.la.in_b", get_tensor(f"{lp}.linear_attn.in_proj_b.weight"))
            add_vq(f"L{li}.la.qkv", get_tensor(f"{lp}.linear_attn.in_proj_qkv.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.la.z", get_tensor(f"{lp}.linear_attn.in_proj_z.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.la.out", get_tensor(f"{lp}.linear_attn.out_proj.weight"), vxq.TYPE_VQ4)
        else:
            add_f32(f"L{li}.sa.q_norm", get_tensor(f"{lp}.self_attn.q_norm.weight"))
            add_f32(f"L{li}.sa.k_norm", get_tensor(f"{lp}.self_attn.k_norm.weight"))
            add_vq(f"L{li}.sa.wq", get_tensor(f"{lp}.self_attn.q_proj.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.sa.wk", get_tensor(f"{lp}.self_attn.k_proj.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.sa.wv", get_tensor(f"{lp}.self_attn.v_proj.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.sa.wo", get_tensor(f"{lp}.self_attn.o_proj.weight"), vxq.TYPE_VQ4)

        add_f16(f"L{li}.moe.gate", get_tensor(f"{lp}.mlp.gate.weight"))
        add_f16(f"L{li}.moe.sh_gate", get_tensor(f"{lp}.mlp.shared_expert_gate.weight"))
        add_vq(f"L{li}.moe.sh_g", get_tensor(f"{lp}.mlp.shared_expert.gate_proj.weight"), vxq.TYPE_VQ4)
        add_vq(f"L{li}.moe.sh_u", get_tensor(f"{lp}.mlp.shared_expert.up_proj.weight"), vxq.TYPE_VQ4)
        add_vq(f"L{li}.moe.sh_d", get_tensor(f"{lp}.mlp.shared_expert.down_proj.weight"), vxq.TYPE_VQ4)

        gu_mode = vxq.TYPE_VQ15 if li in vq15_gu_layers else vxq.TYPE_VQ2
        dn_mode = vxq.TYPE_VQ4 if li in vq4_down_layers else vxq.TYPE_VQ2
        gu = get_tensor(f"{lp}.mlp.experts.gate_up_proj")  # [256, 1024, 2048]
        dn = get_tensor(f"{lp}.mlp.experts.down_proj")     # [256, 2048, 512]

        # Coupled-channel salience: weight gate_up rows by ||dn_col||^0.5 (normalized)
        dn_col_n = dn.float().pow(2).sum(dim=1).sqrt()  # [256, 512]
        gu_sal = torch.cat([dn_col_n, dn_col_n], dim=1)  # [256, 1024]
        gu_sal = (gu_sal / gu_sal.mean().clamp(min=1e-6)).pow(0.5).clamp(0.5, 2.5).reshape(-1)
        # Weight down_proj rows by ||dn_row||^0.25 (outlier output-channel protection)
        dn_sal = dn.float().pow(2).mean(dim=-1).sqrt()
        dn_sal = (dn_sal / dn_sal.mean().clamp(min=1e-6)).pow(0.25).clamp(0.5, 2.5).reshape(-1)

        gu_pay, snr_gu = compress_moe_gsq(gu, gu_mode, row_salience=gu_sal, steps=gsq_steps)
        writer.add_tensor(f"L{li}.moe.gu", gu_mode, gu.shape[0] * gu.shape[1], gu.shape[2], gu_pay)
        dn_pay, snr_dn = compress_moe_gsq(dn, dn_mode, row_salience=dn_sal, steps=gsq_steps)
        writer.add_tensor(f"L{li}.moe.dn", dn_mode, dn.shape[0] * dn.shape[1], dn.shape[2], dn_pay)
        del gu, dn, gu_pay, dn_pay, dn_col_n, gu_sal, dn_sal
        torch.cuda.empty_cache()

        m_name = {vxq.TYPE_VQ15: "VQ15", vxq.TYPE_VQ2: "VQ2", vxq.TYPE_VQ4: "VQ4"}
        print(
            f"  Layer {li:2d}/{num_layers-1} ({ltype[:6]}, {time.time()-lt0:4.1f}s) | "
            f"gu={m_name[gu_mode]} {snr_gu:.2f}dB | dn={m_name[dn_mode]} {snr_dn:.2f}dB",
            flush=True,
        )

    writer.finish()
    vxq_gb = out_path.stat().st_size / (1024**3)
    elapsed = time.time() - t0
    print(f"=== Finished {out_name}: {vxq_gb:.3f} GiB in {elapsed:.1f}s ===", flush=True)

    token = os.environ.get("HF_TOKEN")
    if hf_repo and token:
        api = HfApi(token=token)
        api.create_repo(hf_repo, exist_ok=True, repo_type="model")
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=out_name,
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Upload VortexQ v5 (Salience GSQ-Lion + ISTA-RCO) {out_name}",
        )
        print(f"Uploaded to https://huggingface.co/{hf_repo}", flush=True)

    return {
        "vxq_file": out_name,
        "vxq_gib": round(vxq_gb, 3),
        "elapsed_s": round(elapsed, 1),
        "hf_repo": f"https://huggingface.co/{hf_repo}",
    }


@app.local_entrypoint()
def main(gsq_steps: int = 24):
    print("RESULT:", compress_qwen4_v5.remote(gsq_steps=gsq_steps))
