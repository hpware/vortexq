#!/usr/bin/env python3
"""VortexQ v2 Turbo — Zero-dependency live HTTP/SSE Demo Server + OpenAI-compatible API.
Keeps vortexq_qwen4 --daemon permanently warm in GPU VRAM (0s reload between requests).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>VortexQ v2 Turbo — Live Qwen4-35B-A3B Demo</title>
<style>
  :root { --bg: #0d1117; --card: #161b22; --sec: #21262d; --fg: #e6edf3; --muted: #8b949e; --border: #30363d; --accent: #3fb950; --blue: #58a6ff; --purple: #d2a8ff; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--fg); font-family: system-ui, -apple-system, sans-serif; min-height: 100vh; display: flex; flex-direction: column; }
  header { padding: 14px 20px; border-bottom: 1px solid var(--border); background: var(--card); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  .title { font-size: 16px; font-weight: 700; }
  .pills { display: flex; gap: 8px; flex-wrap: wrap; font-family: ui-monospace, monospace; font-size: 12px; }
  .pill { background: var(--sec); border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; }
  .pill.ok { border-color: var(--accent); color: var(--accent); }
  main { flex: 1; max-width: 860px; width: 100%; margin: 0 auto; padding: 18px; display: flex; flex-direction: column; gap: 12px; }
  #chat { flex: 1; display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }
  .msg { padding: 12px 14px; border-radius: 10px; border: 1px solid var(--border); white-space: pre-wrap; line-height: 1.5; font-size: 14px; }
  .msg.user { background: #1c2431; border-color: #2d4059; align-self: flex-end; max-width: 85%; }
  .msg.bot { background: var(--card); align-self: stretch; }
  .think { color: var(--purple); font-size: 12.5px; border-left: 2px solid var(--purple); padding-left: 10px; margin-bottom: 8px; }
  .metrics { margin-top: 8px; font-family: ui-monospace, monospace; font-size: 11.5px; color: var(--accent); }
  .composer { display: flex; flex-direction: column; gap: 8px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px; }
  textarea { width: 100%; background: var(--bg); color: var(--fg); border: 1px solid var(--border); border-radius: 8px; padding: 10px; font: inherit; resize: vertical; min-height: 54px; }
  .bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  .bar-left { display: flex; align-items: center; gap: 10px; font-size: 12px; color: var(--muted); }
  button { background: var(--blue); color: #0d1117; border: none; border-radius: 8px; padding: 8px 16px; font-weight: 700; cursor: pointer; font-size: 13px; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  input[type=number] { width: 72px; background: var(--bg); color: var(--fg); border: 1px solid var(--border); border-radius: 6px; padding: 4px 6px; font-family: ui-monospace, monospace; }
</style>
</head>
<body>
<header>
  <div class="title">VortexQ v2 Turbo · Qwen4-35B-A3B-Uncensored</div>
  <div class="pills">
    <span class="pill ok" id="vram-pill">VRAM: loading...</span>
    <span class="pill">Vision + 2×64K INT4 KV</span>
    <span class="pill">1.6 MB Standalone CUDA</span>
  </div>
</header>
<main>
  <div id="chat"></div>
  <div class="composer">
    <textarea id="prompt" placeholder="Ask anything (optional image below)..."></textarea>
    <div class="bar">
      <div class="bar-left">
        <input type="file" id="img" accept="image/*">
        <label>Max tokens: <input type="number" id="maxtok" value="256" min="16" max="2048"></label>
      </div>
      <button id="send" onclick="sendMsg()">Send ↵</button>
    </div>
  </div>
</main>
<script>
fetch('/health').then(r=>r.json()).then(d=>{
  document.getElementById('vram-pill').textContent = `VRAM: ${d.vram_used_gib} / ${d.vram_total_gib} GiB`;
});

async function sendMsg() {
  const promptEl = document.getElementById('prompt');
  const text = promptEl.value.trim();
  if (!text) return;
  const maxTok = parseInt(document.getElementById('maxtok').value || '256', 10);
  const fileInput = document.getElementById('img');
  let imgB64 = null;
  if (fileInput.files.length > 0) {
    const buf = await fileInput.files[0].arrayBuffer();
    const bytes = new Uint8Array(buf);
    let bin = '';
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    imgB64 = btoa(bin);
  }

  const chat = document.getElementById('chat');
  const uDiv = document.createElement('div');
  uDiv.className = 'msg user';
  uDiv.textContent = (imgB64 ? '[Image attached]\\n' : '') + text;
  chat.appendChild(uDiv);

  const bDiv = document.createElement('div');
  bDiv.className = 'msg bot';
  bDiv.innerHTML = '<div class="ans">...</div><div class="metrics">Prefilling...</div>';
  chat.appendChild(bDiv);
  promptEl.value = '';
  fileInput.value = '';
  const btn = document.getElementById('send');
  btn.disabled = true;

  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({prompt: text, max_tokens: maxTok, image_b64: imgB64})
  });
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = '', full = '';
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    buf += dec.decode(value, {stream: true});
    const lines = buf.split('\\n');
    buf = lines.pop();
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;
      const ev = JSON.parse(line.slice(6));
      if (ev.token) {
        full += ev.token;
        const m = full.match(/^<think>([\\s\\S]*?)(?:<\\/think>([\\s\\S]*))?$/);
        if (m) {
          bDiv.querySelector('.ans').innerHTML =
            `<div class="think">${m[1].replace(/</g,'&lt;')}</div><div>${(m[2]||'').replace(/</g,'&lt;')}</div>`;
        } else {
          bDiv.querySelector('.ans').textContent = full;
        }
      } else if (ev.done) {
        const pfTps = ev.pf_ms > 0 ? (ev.prompt_tokens / (ev.pf_ms / 1000)).toFixed(1) : '0';
        const decTps = ev.dec_ms > 0 ? (ev.gen_tokens / (ev.dec_ms / 1000)).toFixed(2) : '0';
        const visStr = ev.vis_ms > 0 ? ` | Vision: ${ev.vis_ms.toFixed(0)} ms` : '';
        bDiv.querySelector('.metrics').textContent =
          `TTFT: ${(ev.pf_ms + ev.vis_ms).toFixed(0)} ms${visStr} | Prefill: ${pfTps} tok/s (${ev.prompt_tokens} tok) | Decode: ${decTps} tok/s (${ev.gen_tokens} tok)`;
      }
    }
  }
  btn.disabled = false;
}
document.getElementById('prompt').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMsg(); }
});
</script>
</body>
</html>
"""


class VortexQDaemon:
    def __init__(self, cmd: list[str]):
        self.lock = threading.Lock()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        ready = self.proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not ready.startswith("READY"):
            err = self.proc.stderr.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"vortexq daemon failed to start: {ready}\n{err}")
        parts = ready.split()
        self.vram_used = float(parts[1]) if len(parts) > 1 else 0.0
        self.vram_total = float(parts[2]) if len(parts) > 2 else 0.0
        print(f"[VortexQ Server] Daemon READY | VRAM: {self.vram_used:.2f} / {self.vram_total:.2f} GiB", flush=True)

    def stream_generate(self, prompt: str, max_tokens: int = 256, img_path: str = "-"):
        pbytes = prompt.encode("utf-8")
        with self.lock:
            hdr = f"{max_tokens}\t{img_path}\t{len(pbytes)}\n".encode("utf-8")
            self.proc.stdin.write(hdr)
            self.proc.stdin.write(pbytes)
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    break
                s = line.decode("utf-8", errors="replace").strip()
                if s.startswith("T "):
                    tok = bytes.fromhex(s[2:]).decode("utf-8", errors="replace")
                    yield {"token": tok}
                elif s.startswith("DONE "):
                    parts = s.split()
                    yield {
                        "done": True,
                        "prompt_tokens": int(parts[1]),
                        "pf_ms": float(parts[2]),
                        "gen_tokens": int(parts[3]),
                        "dec_ms": float(parts[4]),
                        "vis_ms": float(parts[5]),
                    }
                    break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ngram", required=True)
    ap.add_argument("--vision", default="")
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    cmd = [args.bin, args.model, args.ngram, "--slots", str(args.slots), "-c", str(args.ctx), "--daemon"]
    if args.vision:
        cmd += ["--vision", args.vision]

    daemon = VortexQDaemon(cmd)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _json(self, code: int, obj: dict):
            b = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                self._json(200, {
                    "status": "ok",
                    "model": os.path.basename(args.model),
                    "vram_used_gib": daemon.vram_used,
                    "vram_total_gib": daemon.vram_total,
                    "slots": args.slots,
                    "ctx": args.ctx,
                    "vision": bool(args.vision),
                })
            elif self.path == "/" or self.path == "/index.html":
                b = HTML_UI.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if self.path == "/api/chat":
                prompt = body.get("prompt", "")
                max_tok = int(body.get("max_tokens", 256))
                img_b64 = body.get("image_b64")
                tmp_img = None
                img_path = "-"
                if img_b64:
                    fd, tmp_img = tempfile.mkstemp(suffix=".jpg")
                    os.write(fd, base64.b64decode(img_b64))
                    os.close(fd)
                    img_path = tmp_img
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    for ev in daemon.stream_generate(prompt, max_tok, img_path):
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                finally:
                    if tmp_img and os.path.exists(tmp_img):
                        os.unlink(tmp_img)
            elif self.path == "/v1/chat/completions":
                msgs = body.get("messages", [])
                prompt = "\n".join(m.get("content", "") for m in msgs if isinstance(m.get("content"), str))
                max_tok = int(body.get("max_tokens", 256))
                stream = bool(body.get("stream", False))
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for ev in daemon.stream_generate(prompt, max_tok):
                        if "token" in ev:
                            chunk = {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": ev["token"]}}]}
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    parts = []
                    meta = {}
                    for ev in daemon.stream_generate(prompt, max_tok):
                        if "token" in ev:
                            parts.append(ev["token"])
                        elif ev.get("done"):
                            meta = ev
                    self._json(200, {
                        "object": "chat.completion",
                        "model": os.path.basename(args.model),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(parts)}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": meta.get("prompt_tokens", 0),
                            "completion_tokens": meta.get("gen_tokens", 0),
                        },
                        "vortexq_metrics": meta,
                    })
            else:
                self._json(404, {"error": "not found"})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[VortexQ Server] Listening on http://{args.host}:{args.port} (UI: / | Health: /health | API: /v1/chat/completions)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
