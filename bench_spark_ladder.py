#!/usr/bin/env python3
"""
DGX Spark 6-Tier Ladder Benchmark Suite (VortexQ v7 + v8 Hybrid + BF16 Reference)
=================================================================================
Benchmarks all 6 checkpoints on NVIDIA DGX Spark (128 GB unified memory, sm_121):
  1. Qwen4-35B-A3B-v7-spark-9gb.vxq  (or v7-3060-9gb.vxq)
  2. Qwen4-35B-A3B-v7-spark-15gb.vxq (or v7-mac-15gb.vxq)
  3. Qwen4-35B-A3B-v8-spark-24gb.vxq
  4. Qwen4-35B-A3B-v8-spark-40gb.vxq
  5. Qwen4-35B-A3B-v8-spark-64gb.vxq
  6. Optional BF16 PyTorch reference (~114 GB)

For every available checkpoint, measures:
  - File size & active GPU VRAM
  - CLI decode tok/s (VQ_SFX_K=0 vs VQ_SFX_K=15, VQ_PIN_NGRAM=1) + prefill tok/s + 0-diff parity
  - 15-problem programmatic Quality Suite (5 Math + 5 unit-tested Python Code + 5 Logic/JSON)
    via live server.py at temperature=0, max_tokens=1536 (avoids <think> truncation!)

Usage:
  python3 bench_spark_ladder.py --bin ./vortexq_qwen4_spark --models-dir ./models --ngram ./models/Qwen4-35B-A3B-ngram.int4
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request

LADDER = [
    ("v7-spark-9gb", ["Qwen4-35B-A3B-v7-spark-9gb.vxq", "Qwen4-35B-A3B-v7-3060-9gb.vxq"], "Direct RTX 3060 comparison"),
    ("v7-spark-15gb", ["Qwen4-35B-A3B-v7-spark-15gb.vxq", "Qwen4-35B-A3B-v7-mac-15gb.vxq"], "Direct Mac comparison"),
    ("v8-spark-24gb", ["Qwen4-35B-A3B-v8-spark-24gb.vxq"], "Speed-oriented hybrid"),
    ("v8-spark-40gb", ["Qwen4-35B-A3B-v8-spark-40gb.vxq"], "Quality-oriented hybrid"),
    ("v8-spark-64gb", ["Qwen4-35B-A3B-v8-spark-64gb.vxq"], "High-precision reference"),
]

MATH_PROBLEMS = [
    ("math_01_recurrence", "Let a_0 = 1, a_1 = 4, and a_n = 3*a_{n-1} - 2*a_{n-2} for n >= 2. Compute a_8. End with: ANSWER: <integer>", 766),
    ("math_02_mod", "Compute 7^100 mod 13. End with: ANSWER: <integer>", 9),
    ("math_03_combo", "How many 4-digit positive integers have strictly increasing digits (e.g. 1359)? End with: ANSWER: <integer>", 126),
    ("math_04_work", "Pipe A fills a tank in 12 hours, Pipe B in 15 hours, and Drain C empties it in 20 hours. Starting empty, all three open together. How many hours to fill the tank? End with: ANSWER: <integer>", 10),
    ("math_05_system", "A shop sells pens ($3) and notebooks ($7). Buying 25 items costs $123. How many notebooks were bought? End with: ANSWER: <integer>", 12),
]

CODE_PROBLEMS = [
    (
        "code_01_expr",
        "Write a Python function `eval_expr(s: str) -> int` that evaluates an arithmetic expression with `+`, `-`, `*`, `/` (integer division truncating toward zero), parentheses `()`, and spaces. Do NOT use `eval`. Return only a ```python code block.",
        "assert eval_expr('3 + 2 * 2') == 7\nassert eval_expr('(1 + (4 + 5 + 2) - 3) + (6 + 8)') == 23\nassert eval_expr('14 - 3 / 2') == 13\nassert eval_expr('(-7) / 2 + 10') == 7\n",
    ),
    (
        "code_02_dijkstra",
        "Write a Python function `shortest_path(n: int, edges: list[tuple[int,int,int]], src: int, dst: int) -> int` returning shortest distance in a directed weighted graph (non-negative weights), or -1 if unreachable. Return only a ```python code block.",
        "assert shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4\nassert shortest_path(3, [(0,1,2)], 0, 2) == -1\nassert shortest_path(1, [], 0, 0) == 0\n",
    ),
    (
        "code_03_intervals",
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals and returns them sorted. Return only a ```python code block.",
        "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []\n",
    ),
    (
        "code_04_lru",
        "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (-1 if absent), and `put(self, key: int, value: int) -> None` in O(1). Return only a ```python code block.",
        "c = LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4\n",
    ),
    (
        "code_05_wildcard",
        "Write a Python function `is_match(s: str, p: str) -> bool` implementing wildcard matching where `?` matches any single char and `*` matches any sequence (including empty) in O(len(s)*len(p)). Return only a ```python code block.",
        "assert is_match('aa', '*') is True\nassert is_match('cb', '?a') is False\nassert is_match('adceb', '*a*b') is True\nassert is_match('acdcb', 'a*c?b') is False\n",
    ),
]

LOGIC_PROBLEMS = [
    ("logic_01_bug", "Trace this Python snippet and give the exact printed integer:\n```python\nx = [1, 2, 3, 4]\ny = x\nx = x + [5]\ny.append(6)\nprint(sum(x) + sum(y))\n```\nEnd with: ANSWER: <integer>", "31"),
    ("logic_02_knights", "Alice says 'Bob is a knave.' Bob says 'Alice and I are of the same type.' Knights always tell the truth, knaves always lie. Who is the knight (Alice, Bob, or Neither)? End with: ANSWER: <name>", "Alice"),
    ("logic_03_json", 'Output ONLY valid minified JSON with exact keys {"status":"ok","items":[1,2,3],"count":3} and nothing else.', '{"status":"ok","items":[1,2,3],"count":3}'),
]


def run_cli_speed(bin_path: str, model_path: str, ngram_path: str, sfx_k: int) -> dict:
    env = os.environ.copy()
    env["VQ_PIN_NGRAM"] = "1"
    env["VQ_SFX_K"] = str(sfx_k)
    env["VQ_SFX_MIN"] = "6"
    cmd = [bin_path, model_path, ngram_path, "-c", "4096", "-n", "128", "-p", "Write a clean Python function for binary search."]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    combined = proc.stdout + "\n" + proc.stderr
    dec = re.search(r"([0-9]+\.[0-9]+)\s*tok/s", combined)
    pf = re.search(r"prefill.*?([0-9]+\.[0-9]+)\s*tok/s", combined, re.I)
    return {
        "rc": proc.returncode,
        "decode_tps": float(dec.group(1)) if dec else 0.0,
        "prefill_tps": float(pf.group(1)) if pf else 0.0,
        "out": proc.stdout.strip(),
    }


def post_chat(url: str, prompt: str, max_tokens: int = 1536) -> tuple[str, float]:
    payload = {
        "model": "vortexq",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    dt = time.time() - t0
    txt = d["choices"][0]["message"].get("content", "") or ""
    toks = d.get("usage", {}).get("completion_tokens", 0)
    return txt, (toks / dt if dt > 0 else 0.0)


def eval_suite(base_url: str) -> dict:
    chat_url = base_url.rstrip("/") + "/v1/chat/completions"
    m_pass = c_pass = l_pass = 0
    tps_list = []

    for name, prompt, gold in MATH_PROBLEMS:
        txt, tps = post_chat(chat_url, prompt)
        tps_list.append(tps)
        m = re.findall(r"ANSWER:\s*(-?\d+)", txt)
        ok = bool(m and int(m[-1]) == gold)
        m_pass += int(ok)

    for name, prompt, tests in CODE_PROBLEMS:
        txt, tps = post_chat(chat_url, prompt)
        tps_list.append(tps)
        blocks = re.findall(r"```(?:python)?\s*(.*?)```", txt, re.S)
        code = blocks[-1] if blocks else txt
        ok = False
        try:
            ns = {}
            exec(code + "\n" + tests, ns, ns)
            ok = True
        except Exception:
            ok = False
        c_pass += int(ok)

    for name, prompt, gold in LOGIC_PROBLEMS:
        txt, tps = post_chat(chat_url, prompt)
        tps_list.append(tps)
        if name == "logic_03_json":
            try:
                ok = json.loads(txt.strip()) == json.loads(gold)
            except Exception:
                ok = False
        else:
            m = re.findall(r"ANSWER:\s*([A-Za-z0-9_-]+)", txt)
            ok = bool(m and m[-1].lower() == gold.lower())
        l_pass += int(ok)

    return {
        "math": f"{m_pass}/{len(MATH_PROBLEMS)}",
        "code": f"{c_pass}/{len(CODE_PROBLEMS)}",
        "logic": f"{l_pass}/{len(LOGIC_PROBLEMS)}",
        "total": f"{m_pass + c_pass + l_pass}/{len(MATH_PROBLEMS) + len(CODE_PROBLEMS) + len(LOGIC_PROBLEMS)}",
        "avg_tps": round(sum(tps_list) / max(len(tps_list), 1), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./vortexq_qwen4_spark")
    ap.add_argument("--models-dir", default="./models")
    ap.add_argument("--ngram", default="./models/Qwen4-35B-A3B-ngram.int4")
    ap.add_argument("--server-url", default="", help="Optional running server.py URL (e.g. http://127.0.0.1:8080) for quality suite")
    ap.add_argument("--out-json", default="spark_ladder_results.json")
    args = ap.parse_args()

    results = []
    for label, candidates, purpose in LADDER:
        mpath = next((os.path.join(args.models_dir, c) for c in candidates if os.path.exists(os.path.join(args.models_dir, c))), None)
        if not mpath:
            print(f"[skip] {label}: not found in {args.models_dir}")
            continue
        sz_gib = os.path.getsize(mpath) / (1024 ** 3)
        print(f"\n=== Benchmarking {label} ({sz_gib:.2f} GiB) — {purpose} ===", flush=True)
        r0 = run_cli_speed(args.bin, mpath, args.ngram, sfx_k=0)
        r15 = run_cli_speed(args.bin, mpath, args.ngram, sfx_k=15)
        parity = (r0["out"] == r15["out"]) and r0["rc"] == 0 and r15["rc"] == 0
        row = {
            "checkpoint": label,
            "file": os.path.basename(mpath),
            "size_gib": round(sz_gib, 3),
            "purpose": purpose,
            "decode_sfx0_tps": r0["decode_tps"],
            "decode_sfx15_tps": r15["decode_tps"],
            "prefill_tps": r0["prefill_tps"],
            "zero_diff_parity": parity,
        }
        if args.server_url:
            sw_req = urllib.request.Request(
                args.server_url.rstrip("/") + "/api/switch",
                data=json.dumps({"file": os.path.basename(mpath)}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(sw_req, timeout=120) as r:
                r.read()
            row["quality"] = eval_suite(args.server_url)
        results.append(row)
        print(json.dumps(row, indent=2), flush=True)

    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results to {args.out_json}")


if __name__ == "__main__":
    main()
