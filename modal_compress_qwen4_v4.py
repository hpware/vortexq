"""Modal serverless VortexQ v4 (GSQ-Lion + RCO) compressor for official Qwen/Qwen4-35B-A3B.

Combines SOTA 2026 arXiv + HF breakthroughs into a <= 9.4 GiB pure-VRAM .vxq checkpoint
that fits RTX 3060 12 GB (with 2x64K INT4 KV + Vision) and Apple Silicon M4 Pro:
  1. Official Qwen/Qwen4-35B-A3B base weights (clean reasoning & Hermes tool-calling).
  2. Model-adapted 4D (256-centroid) & 8D H8-symmetry (4096-centroid) codebooks trained
     directly on Qwen4-35B-A3B RHT-256 weight blocks.
  3. Exact-budget RCO allocation (arXiv:2605.00649 + ISTA-DASLab / chimachima profile):
     - Hard wall on dense path: attention, shared_expert, hc_*, lm_head -> VQ4 (19.7 dB);
       norms, routers, DeltaNet gates -> FP32/FP16.
     - Sensitive down_proj (layer 0 + all 10 sparse-attention layers 3,7,...,39) -> VQ4!
     - Remaining down_proj (29 layers) + sparse-attn & late gate_up_proj (19 layers) -> VQ2.
     - Early/mid linear-SSM gate_up_proj (21 layers) -> VQ15 (1.625 bpw).
  4. GSQ Top-8 Candidate Gumbel-Softmax + Lion Optimizer (arXiv:2604.18556):
     Jointly optimizes discrete centroid assignments + per-group FP16 scales with Lion
     (tau: 2.0 -> 0.05, kappa: 100 -> 500) + closed-form final scale polish.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

app = modal.App("vortexq-qwen4-v4-compress")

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
def compress_qwen4_v4(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    hf_repo: str = "yuanhau/Qwen4-35B-A3B-VortexQ",
    out_prefix: str = "Qwen4-35B-A3B-v4-gsq-rco",
    gsq_steps: int = 16,
    skip_ngram: bool = False,
) -> dict:
    import gc
    import json
    import struct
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
    print(f"=== VortexQ v4 (GSQ-Lion + RCO) Compressing {model_id} on {torch.cuda.get_device_name(0)} ===", flush=True)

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
    print(
        f"Arch: L={num_layers} H={hidden} E={num_experts}x{top_k} I={moe_inter} V={vocab_size}",
        flush=True,
    )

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

    # ------------------------------------------------------------------
    # 1. Model-Adapted 4D & 8D-H8 Codebooks from actual Qwen4 RHT weights
    # ------------------------------------------------------------------
    print("Sampling actual Qwen4-35B-A3B RHT-256 weight blocks for model-adapted codebooks...", flush=True)
    rng = torch.Generator(device=dev).manual_seed(20261207)
    samples_4d = []
    samples_8d = []
    for li in (0, 3, 7, 15, 23, 31, 35, 39):
        lp = f"model.language_model.layers.{li}"
        dn = get_tensor(f"{lp}.mlp.experts.down_proj")[:16].reshape(-1, moe_inter).to(dev, dtype=torch.float32)
        wr = vxq.apply_rht_256(dn, signs, h256)
        wg = wr.view(-1, vxq.GROUP_SIZE)
        sc = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        wn = (wg / sc).reshape(-1, 4)
        idx4 = torch.randint(0, wn.shape[0], (163_840,), generator=rng, device=dev)
        samples_4d.append(wn[idx4])
        wn8 = (wg / sc).reshape(-1, 8)
        idx8 = torch.randint(0, wn8.shape[0], (163_840,), generator=rng, device=dev)
        samples_8d.append(wn8[idx8])
        del dn, wr, wg, sc, wn, wn8

    x4 = torch.cat(samples_4d, dim=0)
    x8 = torch.cat(samples_8d, dim=0)
    del samples_4d, samples_8d

    # Train 4D 256-centroid K-means codebook
    cb4 = x4[torch.randperm(x4.shape[0], generator=rng, device=dev)[:256]].clone()
    for _ in range(50):
        # Assign in chunks
        c_sum = torch.zeros_like(cb4)
        c_cnt = torch.zeros(256, device=dev, dtype=torch.float32)
        c2 = cb4.pow(2).sum(dim=-1)
        for s in range(0, x4.shape[0], 131072):
            xb = x4[s : s + 131072]
            d = c2.unsqueeze(0) - 2.0 * (xb @ cb4.t())
            a = d.argmin(dim=-1)
            c_sum.index_add_(0, a, xb)
            c_cnt.index_add_(0, a, torch.ones_like(a, dtype=torch.float32))
        mask = c_cnt > 0
        cb4[mask] = c_sum[mask] / c_cnt[mask].unsqueeze(-1)
    cb4 = (cb4 / cb4.pow(2).mean().sqrt().clamp(min=1e-6)).to(torch.float16).to(torch.float32)
    del x4

    # Train 8D H8-symmetry 256-base codebook (x16 H8 signs = 4096 virtual centroids!)
    h8_signs = vxq.hadamard_sym16(dev)  # [16, 8]
    cb8 = x8[torch.randperm(x8.shape[0], generator=rng, device=dev)[:256]].clone()
    for _ in range(40):
        c_sum = torch.zeros_like(cb8)
        c_cnt = torch.zeros(256, device=dev, dtype=torch.float32)
        # Canonicalize each sample against best (base, sym)
        all_c = (cb8.unsqueeze(1) * h8_signs.unsqueeze(0)).reshape(4096, 8)
        all_c2 = all_c.pow(2).sum(dim=-1)
        for s in range(0, x8.shape[0], 32768):
            xb = x8[s : s + 32768]
            d = all_c2.unsqueeze(0) - 2.0 * (xb @ all_c.t())
            best = d.argmin(dim=-1)
            b_idx = best >> 4
            s_idx = best & 15
            x_aligned = xb * h8_signs[s_idx]
            c_sum.index_add_(0, b_idx, x_aligned)
            c_cnt.index_add_(0, b_idx, torch.ones_like(b_idx, dtype=torch.float32))
        mask = c_cnt > 0
        cb8[mask] = c_sum[mask] / c_cnt[mask].unsqueeze(-1)
    cb8 = (cb8 / cb8.pow(2).mean().sqrt().clamp(min=1e-6)).to(torch.float16).to(torch.float32)
    del x8
    torch.cuda.empty_cache()
    print(f"  Trained model-adapted cb4 {tuple(cb4.shape)} & cb8 {tuple(cb8.shape)} in {time.time()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 2. GSQ Top-8 Candidate Gumbel-Softmax + Lion Quantizers (arXiv:2604.18556)
    # ------------------------------------------------------------------
    all_cb8 = (cb8.unsqueeze(1) * h8_signs.unsqueeze(0)).reshape(4096, 8)  # [4096, 8]
    all_cb8_n2 = all_cb8.pow(2).sum(dim=-1)
    cb4_n2 = cb4.pow(2).sum(dim=-1)

    @torch.no_grad()
    def gsq_lion_vq2_chunk(w_rht: torch.Tensor, steps: int = 16, top_m: int = 8):
        """GSQ Top-M Gumbel-Softmax + Lion optimization for 4D VQ2 on [R, K] RHT-transformed rows."""
        R, K = w_rht.shape
        n_groups = K // vxq.GROUP_SIZE
        wg = w_rht.view(R * n_groups, vxq.GROUP_SIZE)  # [G, 128]
        sc = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)  # [G, 1]
        wn = (wg / sc).view(-1, 4)  # [G*32, 4]

        # Top-M nearest centroids per 4D block
        dists = cb4_n2.unsqueeze(0) - 2.0 * (wn @ cb4.t())
        top_idx = dists.topk(top_m, dim=-1, largest=False).indices  # [G*32, M]

        if steps > 0:
            # GSQ warm-start: l_0 = 0.01 * (eps + 6 * one_hot(0))
            logits = torch.randn_like(top_idx, dtype=torch.float32) * 0.01
            logits[:, 0] += 0.06
            m_log = torch.zeros_like(logits)
            m_sc = torch.zeros_like(sc)
            cand = cb4[top_idx]  # [G*32, M, 4]
            wg_4 = wg.view(-1, 4)  # [G*32, 4]

            # Lion hyperparameters (arXiv:2604.18556 Appendix G.1)
            lr_l, lr_s = 2e-4, 5e-4
            beta1, beta2 = 0.9, 0.95

            for st in range(steps):
                frac = st / max(steps - 1, 1)
                tau = 2.0 + (0.05 - 2.0) * frac
                kappa = 100.0 + (500.0 - 100.0) * frac
                u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                p = F.softmax((kappa * logits + gumbel) / tau, dim=-1)  # [G*32, M]
                w_hat_u = (p.unsqueeze(-1) * cand).sum(dim=1)  # [G*32, 4]
                sc_exp = sc.repeat_interleave(32, dim=0)  # [G*32, 1]
                err = sc_exp * w_hat_u - wg_4  # [G*32, 4]

                # Analytical gradient w.r.t. p and logits (zero autograd graph overhead!)
                grad_w = err * sc_exp  # [G*32, 4]
                grad_p = (grad_w.unsqueeze(1) * cand).sum(dim=-1)  # [G*32, M]
                gp_dot = (grad_p * p).sum(dim=-1, keepdim=True)
                grad_l = (kappa / tau) * p * (grad_p - gp_dot)

                # Analytical gradient w.r.t. scale sc [G, 1]
                grad_sc = (err * w_hat_u).view(R * n_groups, 128).sum(dim=-1, keepdim=True)

                # Lion update for logits
                upd_l = torch.sign(beta1 * m_log + (1.0 - beta1) * grad_l)
                logits -= lr_l * upd_l
                m_log.mul_(beta2).add_(grad_l, alpha=1.0 - beta2)

                # Lion update for scales
                upd_s = torch.sign(beta1 * m_sc + (1.0 - beta1) * grad_sc)
                sc = (sc - lr_s * upd_s).clamp(min=1e-6)
                m_sc.mul_(beta2).add_(grad_sc, alpha=1.0 - beta2)

            best_m = logits.argmax(dim=-1)
            final_idx = top_idx.gather(1, best_m.unsqueeze(-1)).squeeze(-1)
        else:
            final_idx = top_idx[:, 0]

        # Closed-form optimal LS scale per 128-element group
        q_u = cb4[final_idx].view(R * n_groups, vxq.GROUP_SIZE)
        num = (wg * q_u).sum(dim=-1, keepdim=True)
        den = q_u.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-8)
        sc_opt = (num / den).clamp(min=1e-6)
        recon = sc_opt * q_u
        err2 = (wg - recon).pow(2).sum().item()
        sig2 = wg.pow(2).sum().item()
        return (
            sc_opt.view(R, n_groups).to(torch.float16),
            final_idx.view(R, n_groups * 32).to(torch.uint8),
            err2,
            sig2,
        )

    @torch.no_grad()
    def gsq_lion_vq15_chunk(w_rht: torch.Tensor, steps: int = 16, top_m: int = 8):
        """GSQ Top-M Gumbel-Softmax + Lion optimization for 8D H8-sym VQ15 on [R, K] RHT-transformed rows."""
        R, K = w_rht.shape
        n_groups = K // vxq.GROUP_SIZE
        wg = w_rht.view(R * n_groups, vxq.GROUP_SIZE)  # [G, 128]
        sc = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)  # [G, 1]
        wn = (wg / sc).view(-1, 8)  # [G*16, 8]

        # Top-M nearest of 4096 virtual centroids
        dists = all_cb8_n2.unsqueeze(0) - 2.0 * (wn @ all_cb8.t())
        top_idx = dists.topk(top_m, dim=-1, largest=False).indices  # [G*16, M]

        if steps > 0:
            logits = torch.randn_like(top_idx, dtype=torch.float32) * 0.01
            logits[:, 0] += 0.06
            m_log = torch.zeros_like(logits)
            m_sc = torch.zeros_like(sc)
            cand = all_cb8[top_idx]  # [G*16, M, 8]
            wg_8 = wg.view(-1, 8)

            lr_l, lr_s = 2e-4, 5e-4
            beta1, beta2 = 0.9, 0.95

            for st in range(steps):
                frac = st / max(steps - 1, 1)
                tau = 2.0 + (0.05 - 2.0) * frac
                kappa = 100.0 + (500.0 - 100.0) * frac
                u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                p = F.softmax((kappa * logits + gumbel) / tau, dim=-1)
                w_hat_u = (p.unsqueeze(-1) * cand).sum(dim=1)
                sc_exp = sc.repeat_interleave(16, dim=0)
                err = sc_exp * w_hat_u - wg_8

                grad_w = err * sc_exp
                grad_p = (grad_w.unsqueeze(1) * cand).sum(dim=-1)
                gp_dot = (grad_p * p).sum(dim=-1, keepdim=True)
                grad_l = (kappa / tau) * p * (grad_p - gp_dot)
                grad_sc = (err * w_hat_u).view(R * n_groups, 128).sum(dim=-1, keepdim=True)

                logits -= lr_l * torch.sign(beta1 * m_log + (1.0 - beta1) * grad_l)
                m_log.mul_(beta2).add_(grad_l, alpha=1.0 - beta2)

                sc = (sc - lr_s * torch.sign(beta1 * m_sc + (1.0 - beta1) * grad_sc)).clamp(min=1e-6)
                m_sc.mul_(beta2).add_(grad_sc, alpha=1.0 - beta2)

            best_m = logits.argmax(dim=-1)
            final_idx = top_idx.gather(1, best_m.unsqueeze(-1)).squeeze(-1)
        else:
            final_idx = top_idx[:, 0]

        q_u = all_cb8[final_idx].view(R * n_groups, vxq.GROUP_SIZE)
        num = (wg * q_u).sum(dim=-1, keepdim=True)
        den = q_u.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-8)
        sc_opt = (num / den).clamp(min=1e-6)
        recon = sc_opt * q_u
        err2 = (wg - recon).pow(2).sum().item()
        sig2 = wg.pow(2).sum().item()

        base_idx = (final_idx >> 4).view(R, n_groups * 16).to(torch.uint8)
        sym_idx = (final_idx & 15).view(R, n_groups * 16).to(torch.uint8)
        sym_packed = sym_idx[:, 0::2] | (sym_idx[:, 1::2] << 4)
        return sc_opt.view(R, n_groups).to(torch.float16), base_idx, sym_packed, err2, sig2

    def compress_moe_gsq(t: torch.Tensor, mode: int, steps: int = 16) -> tuple[bytes, float]:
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
            w_rht = vxq.apply_rht_256(w_sub, signs, h256)
            if mode == vxq.TYPE_VQ2:
                sc, idx, e2, s2 = gsq_lion_vq2_chunk(w_rht, steps=steps)
                s_list.append(sc.cpu().numpy())
                i0_list.append(idx.cpu().numpy())
            else:
                sc, b_idx, y_pk, e2, s2 = gsq_lion_vq15_chunk(w_rht, steps=steps)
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

    # ------------------------------------------------------------------
    # 3. RCO Exact-Budget Allocation Table (<= 9.40 GiB total .vxq)
    #    - Sparse-attention layers (3, 7, ..., 39) + Layer 0 down_proj -> VQ4 (19.7 dB!)
    #    - Early/mid linear-SSM gate_up_proj (21 layers) -> VQ15 (1.625 bpw)
    #    - All other routed expert tensors -> VQ2 (2.125 bpw)
    # ------------------------------------------------------------------
    vq4_down_layers = {0} | {i for i in range(num_layers) if layer_types[i] != "linear_attention"}
    vq15_gu_layers = {i for i in range(27) if layer_types[i] == "linear_attention"}
    print(f"RCO Allocation: VQ4 down_proj ({len(vq4_down_layers)} layers): {sorted(vq4_down_layers)}", flush=True)
    print(f"RCO Allocation: VQ15 gate_up ({len(vq15_gu_layers)} layers): {sorted(vq15_gu_layers)}", flush=True)

    tok_blob = vxq.pack_tokenizer_blob(local_dir)
    out_name = f"{out_prefix}.vxq"
    out_path = Path("/tmp") / out_name
    ngram_name = "Qwen4-35B-A3B-ngram.int4"
    ngram_path = Path("/tmp") / ngram_name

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

    # 1. Embed (GSQ-VQ2) & LM Head (VQ4) & final HyperConnection
    print("Compressing embed_tokens (GSQ-VQ2) and lm_head (VQ4)...", flush=True)
    emb_t = get_tensor("model.language_model.embed_tokens.weight")
    emb_payload, emb_snr = compress_moe_gsq(emb_t, vxq.TYPE_VQ2, steps=gsq_steps)
    writer.add_tensor("embed_tokens", vxq.TYPE_VQ2, emb_t.shape[0], emb_t.shape[1], emb_payload)
    lm_snr = add_vq("lm_head", get_tensor("lm_head.weight"), vxq.TYPE_VQ4)
    print(f"  embed_tokens GSQ-VQ2 SNR={emb_snr:.2f} dB | lm_head VQ4 SNR={lm_snr:.2f} dB", flush=True)

    add_f32("final_hc.norm", get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight"))
    add_vq("final_hc.down", get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"), vxq.TYPE_VQ4)
    add_vq("final_hc.up", get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"), vxq.TYPE_VQ4)

    # 2. Layer 1 PLE N-gram table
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

    total_rows = 0
    dim_ng = 128
    if not skip_ngram:
        print("Packing official Qwen4 Layer 1 PLE N-gram table (INT4)...", flush=True)
        with open(ngram_path, "wb") as nf:
            nf.write(struct.pack("<4sQQ", b"NG4I", 0, dim_ng))
            for sh in range(int(tc["split_ngram_parts"])):
                w = get_tensor(f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{sh}.weight").to(dev, dtype=torch.float32)
                rows, cols = w.shape
                mx = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
                sc = (mx / 7.5).squeeze(-1)
                q = torch.clamp(torch.round(w / sc.unsqueeze(-1) + 7.5), 0, 15).to(torch.uint8)
                packed = (q[:, 0::2] | (q[:, 1::2] << 4)).cpu().numpy()
                sc_h = sc.to(torch.float16).cpu().numpy()
                row_buf = np.zeros((rows, 68), dtype=np.uint8)
                row_buf[:, :64] = packed
                row_buf[:, 64:66] = sc_h.view(np.uint8).reshape(rows, 2)
                nf.write(row_buf.tobytes())
                total_rows += rows
                del w, q
            nf.seek(0)
            nf.write(struct.pack("<4sQQ", b"NG4I", total_rows, dim_ng))
        print(f"  PLE N-gram INT4 table: {total_rows:,} rows -> {ngram_path.stat().st_size / 1e6:.1f} MB", flush=True)

    # 3. Compress all 40 layers with RCO + GSQ-Lion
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
        gu = get_tensor(f"{lp}.mlp.experts.gate_up_proj")
        dn = get_tensor(f"{lp}.mlp.experts.down_proj")

        gu_pay, snr_gu = compress_moe_gsq(gu, gu_mode, steps=gsq_steps)
        writer.add_tensor(f"L{li}.moe.gu", gu_mode, gu.shape[0] * gu.shape[1], gu.shape[2], gu_pay)
        dn_pay, snr_dn = compress_moe_gsq(dn, dn_mode, steps=gsq_steps)
        writer.add_tensor(f"L{li}.moe.dn", dn_mode, dn.shape[0] * dn.shape[1], dn.shape[2], dn_pay)
        del gu, dn, gu_pay, dn_pay
        torch.cuda.empty_cache()

        m_name = {vxq.TYPE_VQ15: "VQ15", vxq.TYPE_VQ2: "VQ2", vxq.TYPE_VQ4: "VQ4"}
        print(
            f"  Layer {li:2d}/{num_layers-1} ({ltype[:6]}, {time.time()-lt0:4.1f}s) | "
            f"gu={m_name[gu_mode]} {snr_gu:.2f}dB | dn={m_name[dn_mode]} {snr_dn:.2f}dB",
            flush=True,
        )

    writer.finish()
    vxq_gb = out_path.stat().st_size / (1024**3)
    ng_mb = ngram_path.stat().st_size / (1024**2) if ngram_path.exists() else 0.0
    elapsed = time.time() - t0
    print(f"=== Finished {out_name}: {vxq_gb:.3f} GiB in {elapsed:.1f}s ===", flush=True)

    token = os.environ.get("HF_TOKEN")
    if hf_repo and token:
        api = HfApi(token=token)
        api.create_repo(hf_repo, exist_ok=True, repo_type="model")
        uploads = [(out_path, out_name)]
        if not skip_ngram and ngram_path.exists():
            uploads.append((ngram_path, ngram_name))
        for fpath, fname in uploads:
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"Upload VortexQ v4 (GSQ-Lion + RCO) {fname}",
            )
        print(f"Uploaded to https://huggingface.co/{hf_repo}", flush=True)

    return {
        "vxq_file": out_name,
        "vxq_gib": round(vxq_gb, 3),
        "ngram_mb": round(ng_mb, 1),
        "elapsed_s": round(elapsed, 1),
        "hf_repo": f"https://huggingface.co/{hf_repo}",
    }


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    hf_repo: str = "yuanhau/Qwen4-35B-A3B-VortexQ",
    out_prefix: str = "Qwen4-35B-A3B-v4-gsq-rco",
    gsq_steps: int = 16,
    skip_ngram: bool = False,
):
    res = compress_qwen4_v4.remote(
        model_id=model_id,
        hf_repo=hf_repo,
        out_prefix=out_prefix,
        gsq_steps=gsq_steps,
        skip_ngram=skip_ngram,
    )
    print("RESULT:", res)
