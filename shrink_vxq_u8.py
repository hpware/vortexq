#!/usr/bin/env python3
"""Offline lossless-ish VortexQ .vxq shrinker:
Converts MoE FP16 group scales -> block16 FP16 max + uint8 group scales (qtype |= 8).
Saves ~248 MiB of both disk and GPU VRAM on Qwen4-35B-A3B-v5 at ~55-58 dB SNR.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import numpy as np

HEADER_FMT = "<4s11I2f3I3Q"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
GROUP_SIZE = 128
BLOCK_ROWS = 16

TYPE_VQ15 = 15
TYPE_VQ2 = 2
TYPE_VQ4 = 4
TYPE_U8_BIT = 64


def quantize_scales_u8(s_f16: np.ndarray) -> tuple[bytes, float]:
    """Quantize [rows, n_groups] fp16 scales -> (block16_max_f16 + u8_scales, snr_db)."""
    rows, ng = s_f16.shape
    assert rows % BLOCK_ROWS == 0, f"rows={rows} not divisible by {BLOCK_ROWS}"
    s_f32 = s_f16.astype(np.float32)
    blk = s_f32.reshape(rows // BLOCK_ROWS, BLOCK_ROWS, ng)
    bmax = np.maximum(np.max(blk, axis=(1, 2)), 1e-12).astype(np.float16)
    bmax_f32 = bmax.astype(np.float32)[:, None, None]
    q = np.clip(np.rint((blk / bmax_f32) * 255.0), 0.0, 255.0).astype(np.uint8)
    recon = (q.astype(np.float32) / 255.0) * bmax_f32
    err = blk - recon
    sig_pow = float(np.mean(blk * blk))
    err_pow = float(np.mean(err * err))
    snr = 10.0 * np.log10(max(sig_pow, 1e-20) / max(err_pow, 1e-20))
    return bmax.tobytes() + q.reshape(rows, ng).tobytes(), snr


def shrink_vxq(in_path: str, out_path: str):
    with open(in_path, "rb") as fin:
        hdr_raw = fin.read(HEADER_SIZE)
        hdr = list(struct.unpack(HEADER_FMT, hdr_raw))
        magic = hdr[0]
        if magic not in (b"VXQ1", b"VXQ2"):
            raise ValueError(f"Unsupported magic: {magic!r}")
        cb_off, tok_off, dir_off = hdr[17], hdr[18], hdr[19]

        fin.seek(dir_off)
        dir_len = struct.unpack("<Q", fin.read(8))[0]
        metas = json.loads(fin.read(dir_len).decode("utf-8"))

        # Copy prefix up to first tensor (header + codebook + tokenizer)
        first_off = min(m["offset"] for m in metas)
        fin.seek(0)
        prefix = bytearray(fin.read(first_off))

        new_metas = []
        total_saved = 0
        snrs = []

        with open(out_path, "wb") as fout:
            fout.write(prefix)
            for idx, m in enumerate(metas):
                name = m["name"]
                qt = m["qtype"]
                rows = m["rows"]
                cols = m["cols"]
                off = m["offset"]
                nb = m["nbytes"]

                # Align to 64 bytes
                cur = fout.tell()
                pad = (64 - (cur % 64)) % 64
                if pad:
                    fout.write(b"\x00" * pad)
                new_off = fout.tell()

                is_moe = (".moe.gu" in name or ".moe.dn" in name)
                if is_moe and qt in (TYPE_VQ15, TYPE_VQ2, TYPE_VQ4) and (rows % BLOCK_ROWS == 0):
                    ng = cols // GROUP_SIZE
                    s_bytes = rows * ng * 2
                    fin.seek(off)
                    if qt == TYPE_VQ15:
                        s0 = np.frombuffer(fin.read(s_bytes), dtype=np.float16).reshape(rows, ng)
                        rest = fin.read(nb - s_bytes)
                        s0_pack, snr0 = quantize_scales_u8(s0)
                        snrs.append(snr0)
                        fout.write(s0_pack)
                        fout.write(rest)
                        new_nb = len(s0_pack) + len(rest)
                    elif qt == TYPE_VQ2:
                        s0 = np.frombuffer(fin.read(s_bytes), dtype=np.float16).reshape(rows, ng)
                        rest = fin.read(nb - s_bytes)
                        s0_pack, snr0 = quantize_scales_u8(s0)
                        snrs.append(snr0)
                        fout.write(s0_pack)
                        fout.write(rest)
                        new_nb = len(s0_pack) + len(rest)
                    else:  # TYPE_VQ4: s0, s1, i0, i1
                        s0 = np.frombuffer(fin.read(s_bytes), dtype=np.float16).reshape(rows, ng)
                        s1 = np.frombuffer(fin.read(s_bytes), dtype=np.float16).reshape(rows, ng)
                        rest = fin.read(nb - 2 * s_bytes)
                        s0_pack, snr0 = quantize_scales_u8(s0)
                        s1_pack, snr1 = quantize_scales_u8(s1)
                        snrs.extend([snr0, snr1])
                        fout.write(s0_pack)
                        fout.write(s1_pack)
                        fout.write(rest)
                        new_nb = len(s0_pack) + len(s1_pack) + len(rest)

                    new_qt = qt | TYPE_U8_BIT
                    total_saved += (nb - new_nb)
                    new_metas.append({
                        "name": name, "qtype": new_qt, "rows": rows, "cols": cols,
                        "offset": new_off, "nbytes": new_nb,
                    })
                else:
                    fin.seek(off)
                    rem = nb
                    while rem > 0:
                        chunk = fin.read(min(rem, 16 * 1024 * 1024))
                        fout.write(chunk)
                        rem -= len(chunk)
                    new_metas.append({
                        "name": name, "qtype": qt, "rows": rows, "cols": cols,
                        "offset": new_off, "nbytes": nb,
                    })

            cur = fout.tell()
            pad = (64 - (cur % 64)) % 64
            if pad:
                fout.write(b"\x00" * pad)
            new_dir_off = fout.tell()
            dir_bytes = json.dumps(new_metas).encode("utf-8")
            fout.write(struct.pack("<Q", len(dir_bytes)))
            fout.write(dir_bytes)

            # Patch dir_offset in header
            hdr[19] = new_dir_off
            fout.seek(0)
            fout.write(struct.pack(HEADER_FMT, *hdr))

    in_gib = os.path.getsize(in_path) / (1024 ** 3)
    out_gib = os.path.getsize(out_path) / (1024 ** 3)
    avg_snr = float(np.mean(snrs)) if snrs else 0.0
    min_snr = float(np.min(snrs)) if snrs else 0.0
    print(
        f"[shrink_vxq_u8] {in_gib:.3f} GiB -> {out_gib:.3f} GiB "
        f"(saved {total_saved / (1024**2):.1f} MiB | {len(snrs)} scale tensors | "
        f"avg SNR={avg_snr:.2f} dB, min SNR={min_snr:.2f} dB)"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_vxq")
    ap.add_argument("output_vxq")
    args = ap.parse_args()
    shrink_vxq(args.input_vxq, args.output_vxq)


if __name__ == "__main__":
    main()
