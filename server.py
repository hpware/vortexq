#!/usr/bin/env python3
"""VortexQ v2 Turbo — Zero-dependency live HTTP/SSE Demo Server + OpenAI-compatible API.
Keeps vortexq_qwen4 --daemon permanently warm in GPU VRAM (0s reload between requests).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import select
import subprocess
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<title>VortexQ · Qwen4-35B-A3B</title>
<style>
  :root {
    --bg: #0a0c10; --surface: #12161f; --surface2: #1a202c; --border: #262e3d;
    --fg: #edf2f7; --muted: #8b95a5; --accent: #3b82f6; --green: #22c55e; --purple: #a78bfa;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; -webkit-tap-highlight-color: transparent; }
  html, body { height: 100%; background: var(--bg); color: var(--fg); font-family: -apple-system, BlinkMacSystemFont, "Inter", system-ui, sans-serif; }
  .app { display: flex; flex-direction: column; height: 100dvh; max-width: 860px; margin: 0 auto; }

  /* Header */
  header {
    flex-shrink: 0; padding: 12px 16px; padding-top: max(12px, env(safe-area-inset-top));
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    border-bottom: 1px solid var(--border); background: rgba(10, 12, 16, 0.9); backdrop-filter: blur(12px);
  }
  .brand { display: flex; align-items: center; gap: 8px; min-width: 0; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); flex-shrink: 0; }
  .dot.busy { background: #f59e0b; box-shadow: 0 0 8px #f59e0b; animation: pulse 1s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
  .brand-name { font-size: 15px; font-weight: 700; letter-spacing: -0.02em; }
  .brand-sub { font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace; }
  .model-sel {
    background: var(--surface); color: var(--fg); border: 1px solid var(--border);
    border-radius: 8px; padding: 3px 8px; font-size: 12.5px; font-weight: 600;
    font-family: ui-monospace, monospace; max-width: 290px; cursor: pointer; outline: none;
  }
  .model-sel:hover, .model-sel:focus { border-color: var(--accent); }
  .model-sel:disabled { opacity: 0.5; cursor: wait; }
  .sys-pill {
    align-self: center; font-size: 11.5px; color: var(--muted); font-family: ui-monospace, monospace;
    background: var(--surface); border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px;
  }
  .hdr-right { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
  .chip {
    font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted);
    background: var(--surface); border: 1px solid var(--border); padding: 4px 8px; border-radius: 999px;
  }
  .chip.ok { color: var(--green); border-color: rgba(34,197,94,0.35); }
  .ctx-sel {
    background: var(--surface); color: var(--green); border: 1px solid rgba(34,197,94,0.35);
    border-radius: 999px; padding: 3px 8px; font-size: 11px; font-weight: 600;
    font-family: ui-monospace, monospace; cursor: pointer; outline: none;
  }
  .ctx-sel:hover, .ctx-sel:focus { border-color: var(--accent); }
  .ctx-sel:disabled { opacity: 0.5; cursor: wait; }
  .icon-btn {
    background: var(--surface); color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 9px; font-size: 12px; cursor: pointer;
  }
  .icon-btn:hover { color: var(--fg); border-color: #3b465a; }

  /* Chat stream */
  #chat {
    flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 16px;
    scroll-behavior: smooth;
  }
  .empty {
    margin: auto; text-align: center; max-width: 380px; color: var(--muted); padding: 24px 12px;
  }
  .empty h2 { color: var(--fg); font-size: 18px; margin-bottom: 6px; letter-spacing: -0.02em; }
  .empty p { font-size: 13px; line-height: 1.5; margin-bottom: 16px; }
  .quick-chips { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; }
  .qchip {
    background: var(--surface); border: 1px solid var(--border); color: var(--fg);
    padding: 7px 12px; border-radius: 999px; font-size: 12.5px; cursor: pointer;
  }
  .qchip:hover { border-color: var(--accent); }

  .msg { display: flex; flex-direction: column; gap: 6px; animation: fadeIn 0.15s ease; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
  .msg.user { align-items: flex-end; }
  .bubble-user {
    background: var(--accent); color: #fff; padding: 10px 14px; border-radius: 18px 18px 4px 18px;
    max-width: 82%; font-size: 14.5px; line-height: 1.45; white-space: pre-wrap; word-break: break-word;
  }
  .user-img {
    max-width: 220px; max-height: 220px; border-radius: 12px; border: 1px solid var(--border);
    object-fit: cover; display: block;
  }
  .bubble-bot {
    width: 100%; font-size: 14.5px; line-height: 1.6; color: var(--fg);
  }
  .think-box {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    margin-bottom: 10px; overflow: hidden;
  }
  .think-box summary {
    padding: 7px 12px; font-size: 12px; font-weight: 600; color: var(--purple);
    cursor: pointer; user-select: none; list-style: none; display: flex; align-items: center; gap: 6px;
  }
  .think-box summary::-webkit-details-marker { display: none; }
  .think-body {
    padding: 0 12px 10px; font-size: 12.5px; line-height: 1.5; color: var(--muted);
    white-space: pre-wrap; border-top: 1px solid rgba(255,255,255,0.04); padding-top: 8px;
  }
  .ans-md p { margin-bottom: 8px; }
  .ans-md p:last-child { margin-bottom: 0; }
  .ans-md ul, .ans-md ol { margin: 6px 0 8px 20px; }
  .ans-md li { margin-bottom: 4px; }
  .ans-md code {
    font-family: ui-monospace, monospace; font-size: 12.5px; background: var(--surface2);
    padding: 2px 5px; border-radius: 5px;
  }
  .ans-md pre {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; overflow-x: auto; margin: 8px 0;
  }
  .ans-md pre code { background: transparent; padding: 0; }
  .metrics {
    margin-top: 8px; display: inline-flex; flex-wrap: wrap; gap: 10px;
    font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted);
    background: var(--surface); border: 1px solid var(--border); padding: 4px 10px; border-radius: 8px;
  }
  .metrics b { color: var(--green); font-weight: 600; }

  /* Composer */
  .composer-wrap {
    flex-shrink: 0; padding: 10px 14px;
    padding-bottom: max(14px, env(safe-area-inset-bottom));
    background: linear-gradient(180deg, rgba(10,12,16,0) 0%, var(--bg) 24%);
  }
  .composer {
    background: var(--surface); border: 1px solid var(--border); border-radius: 18px;
    padding: 8px 10px; display: flex; flex-direction: column; gap: 6px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.45);
  }
  .composer:focus-within { border-color: #3b82f6; }
  .img-preview-row { display: none; align-items: center; gap: 8px; padding: 2px 4px; }
  .img-preview-row.show { display: flex; }
  .img-thumb { width: 44px; height: 44px; border-radius: 8px; object-fit: cover; border: 1px solid var(--border); }
  .img-rm {
    background: var(--surface2); color: var(--muted); border: 1px solid var(--border);
    border-radius: 999px; width: 22px; height: 22px; font-size: 13px; cursor: pointer;
  }
  .input-row { display: flex; align-items: flex-end; gap: 8px; }
  textarea {
    flex: 1; background: transparent; color: var(--fg); border: none; outline: none;
    font: inherit; font-size: 15px; line-height: 1.4; resize: none; max-height: 140px; padding: 4px 2px;
  }
  textarea::placeholder { color: var(--muted); }
  .attach-btn {
    width: 34px; height: 34px; border-radius: 10px; border: 1px solid var(--border);
    background: var(--surface2); color: var(--fg); font-size: 17px; cursor: pointer;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  .send-btn {
    width: 34px; height: 34px; border-radius: 10px; border: none;
    background: var(--accent); color: #fff; font-size: 16px; font-weight: 700; cursor: pointer;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  .send-btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .toolbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 2px; font-size: 11.5px; color: var(--muted);
  }
  .toggle { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; user-select: none; }
  .toggle input { accent-color: var(--purple); }
  .tok-sel {
    background: transparent; color: var(--muted); border: none; font-family: ui-monospace, monospace;
    font-size: 11.5px; outline: none; cursor: pointer;
  }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <div class="dot" id="status-dot"></div>
      <div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span class="brand-name">VortexQ</span>
          <select class="model-sel" id="model-sel" onchange="onSwitchModel(this)" title="Switch loaded .vxq model">
            <option value="">Loading models...</option>
          </select>
        </div>
        <div class="brand-sub" id="vram-sub">Connecting...</div>
      </div>
    </div>
    <div class="hdr-right">
      <span class="chip ok" id="vis-chip" style="display:none">Vision</span>
      <select class="ctx-sel" id="ctx-sel" onchange="onSwitchCtx(this)" title="Change KV cache context length">
        <option value="1:8192">1×8K</option>
        <option value="1:16384">1×16K</option>
        <option value="1:32768">1×32K</option>
        <option value="1:65536">1×64K</option>
        <option value="2:65536">2×64K</option>
        <option value="1:131072">1×128K</option>
        <option value="1:262144">1×256K</option>
      </select>
      <button class="icon-btn" onclick="clearChat()">Clear</button>
    </div>
  </header>

  <div id="chat">
    <div class="empty" id="empty">
      <h2>Qwen4-35B-A3B on RTX 3060</h2>
      <p>1.625 bpw Hadamard-8 VQ15 · Standalone 1.6 MB CUDA engine · Vision + two 64K INT4 KV contexts in 9.0 GiB VRAM.</p>
      <div class="quick-chips">
        <button class="qchip" onclick="quick('Explain how Mixture-of-Experts works in 3 concise sentences.')">Explain MoE in 3 sentences</button>
        <button class="qchip" onclick="quick('Write a fast Python quicksort in 10 lines.')">Python quicksort</button>
        <button class="qchip" onclick="document.getElementById('img-input').click()">Upload an image 📷</button>
      </div>
    </div>
  </div>

  <div class="composer-wrap">
    <div class="composer">
      <div class="img-preview-row" id="img-row">
        <img class="img-thumb" id="img-thumb" alt="preview">
        <span style="font-size:12px;color:var(--muted);" id="img-name"></span>
        <button class="img-rm" onclick="clearImg()" title="Remove image">×</button>
      </div>
      <div class="input-row">
        <input type="file" id="img-input" accept="image/*" style="display:none" onchange="onPickImg(this)">
        <button class="attach-btn" onclick="document.getElementById('img-input').click()" title="Attach image">＋</button>
        <textarea id="prompt" rows="1" placeholder="Message Qwen4-35B-A3B..."></textarea>
        <button class="send-btn" id="send-btn" onclick="sendMsg()" title="Send">↑</button>
      </div>
      <div class="toolbar">
        <label class="toggle"><input type="checkbox" id="think-toggle" checked> Thinking</label>
        <select class="tok-sel" id="maxtok">
          <option value="512">512 tok</option>
          <option value="1024">1024 tok</option>
          <option value="2048" selected>2048 tok</option>
          <option value="4096">4096 tok</option>
        </select>
      </div>
    </div>
  </div>
</div>

<script>
let pendingImgB64 = null, pendingImgUrl = null;
const promptEl = document.getElementById('prompt');

let currentModelFile = '';
let currentCtxKey = '';

function setCtxSelect(slots, ctx) {
  const sel = document.getElementById('ctx-sel');
  const key = `${slots}:${ctx}`;
  currentCtxKey = key;
  if (![...sel.options].some(o => o.value === key)) {
    const opt = document.createElement('option');
    opt.value = key;
    opt.textContent = `${slots}×${Math.round(ctx / 1024)}K`;
    sel.appendChild(opt);
  }
  sel.value = key;
}

async function refreshHealth() {
  try {
    const d = await fetch('/health').then(r => r.json());
    document.getElementById('vram-sub').textContent = `${d.vram_used_gib} / ${d.vram_total_gib} GiB VRAM · Ready`;
    document.getElementById('vis-chip').style.display = d.vision ? '' : 'none';
    setCtxSelect(d.slots, d.ctx);
    document.getElementById('status-dot').classList.remove('busy');
  } catch {
    document.getElementById('vram-sub').textContent = 'Offline';
  }
}

async function loadModels() {
  try {
    const d = await fetch('/api/models').then(r => r.json());
    const sel = document.getElementById('model-sel');
    sel.innerHTML = '';
    currentModelFile = d.active || '';
    for (const m of (d.models || [])) {
      const opt = document.createElement('option');
      opt.value = m.file;
      const label = m.file.replace(/\.vxq$/i, '');
      opt.textContent = `${label} (${m.size_gib}G)`;
      if (m.file === currentModelFile) opt.selected = true;
      sel.appendChild(opt);
    }
  } catch {}
}

async function applyRuntimeConfig(payload, label) {
  const modelSel = document.getElementById('model-sel');
  const ctxSel = document.getElementById('ctx-sel');
  const btn = document.getElementById('send-btn');
  const dot = document.getElementById('status-dot');
  const sub = document.getElementById('vram-sub');
  modelSel.disabled = true; ctxSel.disabled = true; btn.disabled = true;
  dot.classList.add('busy');
  sub.textContent = `Reloading (${label})...`;
  try {
    const res = await fetch('/api/switch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || 'Switch failed');
    currentModelFile = d.file || currentModelFile;
    if (d.slots && d.ctx) setCtxSelect(d.slots, d.ctx);
    sub.textContent = `${d.vram_used_gib} / ${d.vram_total_gib} GiB VRAM · Ready`;
    const chat = document.getElementById('chat');
    const pill = document.createElement('div');
    pill.className = 'sys-pill';
    pill.textContent = `Switched to ${currentModelFile.replace(/\.vxq$/i, '')} · ${d.slots}×${Math.round(d.ctx / 1024)}K (${d.vram_used_gib} GiB)`;
    chat.appendChild(pill);
    chat.scrollTop = chat.scrollHeight;
  } catch (err) {
    sub.textContent = `Reload failed: ${err.message}`;
    modelSel.value = currentModelFile;
    ctxSel.value = currentCtxKey;
  } finally {
    dot.classList.remove('busy');
    modelSel.disabled = false; ctxSel.disabled = false; btn.disabled = false;
  }
}

async function onSwitchModel(sel) {
  const target = sel.value;
  if (!target || target === currentModelFile) return;
  await applyRuntimeConfig({model: target}, target.replace(/\.vxq$/i, ''));
}

async function onSwitchCtx(sel) {
  const key = sel.value;
  if (!key || key === currentCtxKey) return;
  const [slots, ctx] = key.split(':').map(Number);
  await applyRuntimeConfig({slots, ctx}, `${slots}×${Math.round(ctx / 1024)}K`);
}

refreshHealth();
loadModels();

promptEl.addEventListener('input', () => {
  promptEl.style.height = 'auto';
  promptEl.style.height = Math.min(promptEl.scrollHeight, 140) + 'px';
});
promptEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMsg(); }
});

function quick(t) { promptEl.value = t; sendMsg(); }
function clearChat() {
  document.getElementById('chat').innerHTML = '';
}

async function onPickImg(input) {
  if (!input.files || !input.files.length) return;
  const f = input.files[0];
  const buf = await f.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  pendingImgB64 = btoa(bin);
  pendingImgUrl = URL.createObjectURL(f);
  document.getElementById('img-thumb').src = pendingImgUrl;
  document.getElementById('img-name').textContent = f.name;
  document.getElementById('img-row').classList.add('show');
}
function clearImg() {
  pendingImgB64 = null; pendingImgUrl = null;
  document.getElementById('img-input').value = '';
  document.getElementById('img-row').classList.remove('show');
}

function renderMd(s) {
  let h = s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  h = h.replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>');
  h = h.replace(/`([^`]+)`/g, '<code>$1</code>');
  h = h.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  h = h.replace(/^\s*[-*]\s+(.+)$/gm, '<li>$1</li>');
  h = h.replace(/(<li>.*<\/li>)/gs, '<ul>$1</ul>');
  h = h.replace(/\n\n+/g, '</p><p>');
  return '<p>' + h.replace(/\n/g, '<br>') + '</p>';
}

async function sendMsg() {
  const rawText = promptEl.value.trim();
  if (!rawText && !pendingImgB64) return;
  const empty = document.getElementById('empty');
  if (empty) empty.remove();

  const useThink = document.getElementById('think-toggle').checked;
  const textToSend = useThink ? (rawText || 'Describe this image.') : ((rawText || 'Describe this image.') + ' /no_think');
  const maxTok = parseInt(document.getElementById('maxtok').value, 10);
  const imgB64 = pendingImgB64, imgUrl = pendingImgUrl;
  clearImg();
  promptEl.value = ''; promptEl.style.height = 'auto';

  const chat = document.getElementById('chat');
  const uMsg = document.createElement('div');
  uMsg.className = 'msg user';
  if (imgUrl) {
    const im = document.createElement('img');
    im.className = 'user-img'; im.src = imgUrl;
    uMsg.appendChild(im);
  }
  if (rawText) {
    const b = document.createElement('div');
    b.className = 'bubble-user'; b.textContent = rawText;
    uMsg.appendChild(b);
  }
  chat.appendChild(uMsg);

  const bMsg = document.createElement('div');
  bMsg.className = 'msg bot';
  bMsg.innerHTML = `<div class="bubble-bot"><div class="ans-md" style="color:var(--muted)">Prefilling...</div></div>`;
  chat.appendChild(bMsg);
  chat.scrollTop = chat.scrollHeight;

  const btn = document.getElementById('send-btn');
  btn.disabled = true;

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({prompt: textToSend, max_tokens: maxTok, image_b64: imgB64})
    });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '', full = '';
    const box = bMsg.querySelector('.bubble-bot');

    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.token) {
          full += ev.token;
          const openThink = full.startsWith('<think>');
          const closeIdx = full.indexOf('</think>');
          if (openThink && closeIdx >= 0) {
            const th = full.slice(7, closeIdx).trim();
            const ans = full.slice(closeIdx + 8).trim();
            box.innerHTML = (th ? `<details class="think-box"><summary>💭 Thought process (tap to expand)</summary><div class="think-body">${th.replace(/</g,'&lt;')}</div></details>` : '')
              + `<div class="ans-md">${renderMd(ans)}</div>`;
          } else if (openThink) {
            const th = full.slice(7);
            box.innerHTML = `<details class="think-box" open><summary>💭 Thinking...</summary><div class="think-body">${th.replace(/</g,'&lt;')}</div></details>`;
          } else {
            box.innerHTML = `<div class="ans-md">${renderMd(full)}</div>`;
          }
          chat.scrollTop = chat.scrollHeight;
        } else if (ev.done) {
          const pfTps = ev.pf_ms > 0 ? (ev.prompt_tokens / (ev.pf_ms / 1000)).toFixed(0) : '0';
          const decTps = ev.dec_ms > 0 ? (ev.gen_tokens / (ev.dec_ms / 1000)).toFixed(1) : '0';
          const vis = ev.vis_ms > 0 ? `<span>ViT <b>${ev.vis_ms.toFixed(0)}ms</b></span>` : '';
          const m = document.createElement('div');
          m.className = 'metrics';
          m.innerHTML = `${vis}<span>TTFT <b>${(ev.pf_ms + ev.vis_ms).toFixed(0)}ms</b></span><span>Prefill <b>${pfTps} t/s</b></span><span>Decode <b>${decTps} t/s</b></span>`;
          bMsg.appendChild(m);
          chat.scrollTop = chat.scrollHeight;
        }
      }
    }
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""


class VortexQDaemon:
    def __init__(self, extra_args: list[str], bin_path: str, model_path: str, ngram_path: str, slots: int, ctx: int):
        self.lock = threading.Lock()
        self.extra_args = list(extra_args)
        self.bin_path = bin_path
        self.proc = None
        self.current_model_path = model_path
        self.current_ngram_path = ngram_path
        self.slots = slots
        self.ctx = ctx
        self.vram_used = 0.0
        self.vram_total = 0.0
        self._start_locked(model_path, ngram_path, slots, ctx)

    def _start_locked(self, model_path: str, ngram_path: str, slots: int, ctx: int):
        cmd = [self.bin_path, model_path, ngram_path, "--slots", str(slots), "-c", str(ctx)] + self.extra_args
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        ready = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not ready.startswith("READY"):
            err = proc.stderr.read().decode("utf-8", errors="replace")
            proc.kill()
            raise RuntimeError(f"vortexq daemon failed to start: {ready}\n{err}")
        parts = ready.split()
        self.proc = proc
        self.current_model_path = model_path
        self.current_ngram_path = ngram_path
        self.slots = slots
        self.ctx = ctx
        self.vram_used = float(parts[1]) if len(parts) > 1 else 0.0
        self.vram_total = float(parts[2]) if len(parts) > 2 else 0.0
        print(
            f"[VortexQ Server] Daemon READY ({os.path.basename(model_path)} | {slots}x{ctx // 1024}K) | "
            f"VRAM: {self.vram_used:.2f} / {self.vram_total:.2f} GiB",
            flush=True,
        )

    def _stop_locked(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=3)
                except Exception:
                    pass
            self.proc = None

    def switch_model(self, model_path: str | None = None, ngram_path: str | None = None,
                     slots: int | None = None, ctx: int | None = None):
        with self.lock:
            old_m, old_ng, old_slots, old_ctx = (
                self.current_model_path, self.current_ngram_path, self.slots, self.ctx
            )
            new_m = model_path or old_m
            new_ng = ngram_path or old_ng
            new_slots = slots if slots is not None else old_slots
            new_ctx = ctx if ctx is not None else old_ctx
            self._stop_locked()
            try:
                self._start_locked(new_m, new_ng, new_slots, new_ctx)
            except Exception:
                # Best-effort restore previous config so server stays alive
                self._start_locked(old_m, old_ng, old_slots, old_ctx)
                raise

    def stream_generate(self, prompt: str, max_tokens: int = 1024, img_path: str = "-", keepalive_sec: float = 0.0):
        pbytes = prompt.encode("utf-8")
        if keepalive_sec > 0.0:
            while not self.lock.acquire(timeout=keepalive_sec):
                yield {"ping": True}
        else:
            self.lock.acquire()
        try:
            hdr = f"{max_tokens}\t{img_path}\t{len(pbytes)}\n".encode("utf-8")
            self.proc.stdin.write(hdr)
            self.proc.stdin.write(pbytes)
            self.proc.stdin.flush()
            finished = False
            try:
                while True:
                    if keepalive_sec > 0.0:
                        r, _, _ = select.select([self.proc.stdout], [], [], keepalive_sec)
                        if not r:
                            yield {"ping": True}
                            continue
                    line = self.proc.stdout.readline()
                    if not line:
                        finished = True
                        break
                    s = line.decode("utf-8", errors="replace").strip()
                    if s.startswith("T "):
                        tok = bytes.fromhex(s[2:]).decode("utf-8", errors="replace")
                        yield {"token": tok}
                    elif s.startswith("DONE "):
                        parts = s.split()
                        finished = True
                        yield {
                            "done": True,
                            "prompt_tokens": int(parts[1]),
                            "pf_ms": float(parts[2]),
                            "gen_tokens": int(parts[3]),
                            "dec_ms": float(parts[4]),
                            "vis_ms": float(parts[5]),
                        }
                        break
            finally:
                # If client disconnected mid-stream, drain daemon stdout to DONE so next request stays in sync
                while not finished:
                    line = self.proc.stdout.readline()
                    if not line or line.startswith(b"DONE "):
                        break
        finally:
            self.lock.release()


TOOL_SYSTEM_PROMPT = (
    "\n\n# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n{tools_json}\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{{"name": <function-name>, "arguments": <args-json-object>}}\n'
    "</tool_call>"
)


def _extract_text_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(parts)
    return ""


def format_openai_prompt(messages: list[dict], tools: list[dict] | None = None, enable_thinking: bool = True) -> str:
    sys_parts = []
    rest = []
    for m in messages:
        if m.get("role") == "system":
            sys_parts.append(_extract_text_content(m.get("content", "")))
        else:
            rest.append(m)
    sys_text = "\n\n".join(p for p in sys_parts if p) or "You are a helpful, concise assistant."
    if tools:
        tools_json = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        sys_text += TOOL_SYSTEM_PROMPT.format(tools_json=tools_json)

    chunks = [f"<|im_start|>system\n{sys_text}<|im_end|>\n"]
    i = 0
    while i < len(rest):
        m = rest[i]
        role = m.get("role", "user")
        if role == "tool":
            tool_resps = []
            while i < len(rest) and rest[i].get("role") == "tool":
                c = _extract_text_content(rest[i].get("content", ""))
                tool_resps.append(f"<tool_response>\n{c}\n</tool_response>")
                i += 1
            chunks.append("<|im_start|>user\n" + "\n".join(tool_resps) + "<|im_end|>\n")
            continue
        elif role == "assistant":
            c = _extract_text_content(m.get("content", ""))
            tcs = m.get("tool_calls") or []
            tc_strs = []
            for tc in tcs:
                fn = tc.get("function", {})
                fn_name = fn.get("name", "")
                fn_args = fn.get("arguments", "{}")
                if isinstance(fn_args, str):
                    try:
                        fn_args = json.loads(fn_args)
                    except Exception:
                        pass
                tc_strs.append(
                    "<tool_call>\n" + json.dumps({"name": fn_name, "arguments": fn_args}, ensure_ascii=False) + "\n</tool_call>"
                )
            body = c
            if tc_strs:
                body = (body + "\n" if body else "") + "\n".join(tc_strs)
            chunks.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        else:
            c = _extract_text_content(m.get("content", ""))
            chunks.append(f"<|im_start|>user\n{c}<|im_end|>\n")
        i += 1

    if enable_thinking:
        chunks.append("<|im_start|>assistant\n")
    else:
        chunks.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(chunks)


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def _parse_single_tool_payload(payload: str) -> dict | None:
    payload = payload.strip()
    if not payload:
        return None
    # 1. JSON format: {"name": ..., "arguments": ...}
    if payload.startswith("{"):
        for cand in (payload, re.sub(r'""\s*:', '":', payload)):
            try:
                obj = json.loads(cand)
                name = obj.get("name", "")
                args_val = obj.get("arguments", {})
                args_str = args_val if isinstance(args_val, str) else json.dumps(args_val, ensure_ascii=False)
                if name:
                    return {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    }
            except Exception:
                pass
    # 2. Qwen XML format: <function=name><parameter=k>v</parameter></function>
    fm = _XML_FUNC_RE.search(payload)
    if fm:
        name = fm.group(1).strip()
        args = {}
        for pm in _XML_PARAM_RE.finditer(fm.group(2)):
            k, v = pm.group(1).strip(), pm.group(2).strip()
            try:
                args[k] = json.loads(v)
            except Exception:
                args[k] = v
        return {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }
    return None


def parse_qwen_response(raw_text: str) -> tuple[str, str, list[dict]]:
    reasoning = ""
    rest = raw_text
    m = _THINK_RE.search(rest)
    if m:
        reasoning = m.group(1).strip()
        rest = (rest[:m.start()] + rest[m.end():]).strip()
    elif rest.startswith("<think>"):
        # Model hit max_tokens before closing </think>
        reasoning = rest[7:].strip()
        rest = ""

    tool_calls = []
    # Pass 1: Standard closed <tool_call>...</tool_call> blocks
    for tm in _TOOL_CALL_RE.finditer(rest):
        tc = _parse_single_tool_payload(tm.group(1))
        if tc:
            tool_calls.append(tc)
    if tool_calls:
        rest = _TOOL_CALL_RE.sub("", rest).strip()
    elif "<tool_call>" in rest:
        # Pass 2: Fallback for unclosed <tool_call>\n{...} JSON objects (e.g. if model omits </tool_call>)
        dec = json.JSONDecoder()
        seen = set()
        cleaned_parts = []
        pos = 0
        while True:
            idx = rest.find("<tool_call>", pos)
            if idx < 0:
                cleaned_parts.append(rest[pos:])
                break
            cleaned_parts.append(rest[pos:idx])
            after = idx + len("<tool_call>")
            while after < len(rest) and rest[after] in " \t\r\n":
                after += 1
            if after < len(rest) and rest[after] == "{":
                try:
                    obj, end_idx = dec.raw_decode(rest, after)
                    name = obj.get("name", "") if isinstance(obj, dict) else ""
                    if name:
                        args_val = obj.get("arguments", {})
                        args_str = args_val if isinstance(args_val, str) else json.dumps(args_val, ensure_ascii=False)
                        key = (name, args_str)
                        if key not in seen:
                            seen.add(key)
                            tool_calls.append({
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "type": "function",
                                "function": {"name": name, "arguments": args_str},
                            })
                        pos = end_idx
                        continue
                except Exception:
                    pass
            pos = after
        if tool_calls:
            rest = "".join(cleaned_parts).strip()
    return reasoning, rest, tool_calls


def discover_models(models_dir: str, bin_path: str, default_ngram: str) -> list[dict]:
    if not models_dir or not os.path.isdir(models_dir):
        return []
    is_qwen4_bin = "qwen4" in os.path.basename(bin_path).lower()
    official_ng = os.path.join(models_dir, "Qwen4-35B-A3B-ngram.int4")
    uncensored_ng = os.path.join(models_dir, "Qwen4-35B-A3B-Uncensored-ngram.int4")
    items = []
    for fname in sorted(os.listdir(models_dir)):
        if not fname.endswith(".vxq"):
            continue
        if is_qwen4_bin and "qwen4" not in fname.lower():
            continue
        fpath = os.path.join(models_dir, fname)
        if not os.path.isfile(fpath):
            continue
        if "uncensored" in fname.lower() and os.path.isfile(uncensored_ng):
            ng = uncensored_ng
        elif os.path.isfile(official_ng):
            ng = official_ng
        else:
            ng = default_ngram
        items.append({
            "file": fname,
            "path": fpath,
            "ngram": ng,
            "size_gib": round(os.path.getsize(fpath) / (1024**3), 2),
        })
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ngram", required=True)
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--vision", default="")
    ap.add_argument("--mtp", default="")
    ap.add_argument("--alias", default="")
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    models_dir = args.models_dir or os.path.dirname(os.path.abspath(args.model))
    extra_args = ["--daemon", "--raw"]
    if args.vision:
        extra_args += ["--vision", args.vision]
    if args.mtp:
        extra_args += ["--mtp", args.mtp]

    daemon = VortexQDaemon(extra_args, args.bin, args.model, args.ngram, args.slots, args.ctx)
    active_alias = args.alias

    def current_model_id() -> str:
        cur_file = os.path.basename(daemon.current_model_path)
        if active_alias and cur_file == os.path.basename(args.model):
            return active_alias
        return cur_file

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
                    "model": current_model_id(),
                    "file": os.path.basename(daemon.current_model_path),
                    "vram_used_gib": daemon.vram_used,
                    "vram_total_gib": daemon.vram_total,
                    "slots": daemon.slots,
                    "ctx": daemon.ctx,
                    "vision": bool(args.vision),
                })
            elif self.path == "/api/models":
                models = discover_models(models_dir, args.bin, args.ngram)
                cur_file = os.path.basename(daemon.current_model_path)
                if not any(m["file"] == cur_file for m in models):
                    models.insert(0, {
                        "file": cur_file,
                        "size_gib": round(os.path.getsize(daemon.current_model_path) / (1024**3), 2)
                        if os.path.isfile(daemon.current_model_path) else 0.0,
                    })
                self._json(200, {
                    "active": cur_file,
                    "models": [{"file": m["file"], "size_gib": m["size_gib"]} for m in models],
                })
            elif self.path == "/v1/models":
                self._json(200, {
                    "object": "list",
                    "data": [{
                        "id": current_model_id(),
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "vortexq",
                    }],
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
            if self.path == "/api/switch":
                target_file = os.path.basename(str(body.get("model", "")).strip())
                new_model_path = None
                new_ngram_path = None
                if target_file:
                    models = discover_models(models_dir, args.bin, args.ngram)
                    match = next((m for m in models if m["file"] == target_file), None)
                    if not match:
                        self._json(404, {"error": f"model not found: {target_file}"})
                        return
                    new_model_path, new_ngram_path = match["path"], match["ngram"]

                new_ctx = body.get("ctx")
                if new_ctx is not None:
                    try:
                        new_ctx = int(new_ctx)
                    except (TypeError, ValueError):
                        self._json(400, {"error": "invalid ctx"})
                        return
                    if new_ctx < 2048 or new_ctx > 262144:
                        self._json(400, {"error": "ctx must be between 2048 and 262144"})
                        return

                new_slots = body.get("slots")
                if new_slots is not None:
                    try:
                        new_slots = int(new_slots)
                    except (TypeError, ValueError):
                        self._json(400, {"error": "invalid slots"})
                        return
                    if new_slots < 1 or new_slots > 4:
                        self._json(400, {"error": "slots must be between 1 and 4"})
                        return

                try:
                    daemon.switch_model(new_model_path, new_ngram_path, new_slots, new_ctx)
                    self._json(200, {
                        "status": "ok",
                        "model": current_model_id(),
                        "file": os.path.basename(daemon.current_model_path),
                        "vram_used_gib": daemon.vram_used,
                        "vram_total_gib": daemon.vram_total,
                        "slots": daemon.slots,
                        "ctx": daemon.ctx,
                    })
                except Exception as e:
                    self._json(500, {"error": str(e)})
            elif self.path == "/api/chat":
                raw_user = body.get("prompt", "")
                max_tok = int(body.get("max_tokens", 1024))
                img_b64 = body.get("image_b64")
                tmp_img = None
                img_path = "-"
                if img_b64:
                    fd, tmp_img = tempfile.mkstemp(suffix=".jpg")
                    os.write(fd, base64.b64decode(img_b64))
                    os.close(fd)
                    img_path = tmp_img
                vis_marker = "<|image_pad|>" if img_b64 else ""
                prompt = (
                    "<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n"
                    f"<|im_start|>user\n{vis_marker}{raw_user}<|im_end|>\n"
                    "<|im_start|>assistant\n"
                )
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
                tools = body.get("tools") or None
                ct_kwargs = body.get("chat_template_kwargs") or {}
                enable_thinking = ct_kwargs.get("enable_thinking", True)
                prompt = format_openai_prompt(msgs, tools=tools, enable_thinking=enable_thinking)
                max_tok = int(body.get("max_tokens", body.get("max_completion_tokens", 2048)))
                stream = bool(body.get("stream", False))
                req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    parts = []
                    last_write = time.monotonic()
                    try:
                        for ev in daemon.stream_generate(prompt, max_tok, keepalive_sec=2.0):
                            if ev.get("ping"):
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                last_write = time.monotonic()
                            elif "token" in ev:
                                parts.append(ev["token"])
                                if not tools:
                                    chunk = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": current_model_id(),
                                        "choices": [{"index": 0, "delta": {"content": ev["token"]}, "finish_reason": None}],
                                    }
                                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                                    last_write = time.monotonic()
                                elif time.monotonic() - last_write >= 2.0:
                                    self.wfile.write(b": keepalive\n\n")
                                    self.wfile.flush()
                                    last_write = time.monotonic()
                        if tools:
                            reasoning, content, tool_calls = parse_qwen_response("".join(parts))
                            delta: dict = {"role": "assistant"}
                            if reasoning:
                                delta["reasoning_content"] = reasoning
                            if content:
                                delta["content"] = content
                            if tool_calls:
                                delta["tool_calls"] = [
                                    {"index": idx, **tc} for idx, tc in enumerate(tool_calls)
                                ]
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": current_model_id(),
                                "choices": [{
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": "tool_calls" if tool_calls else "stop",
                                }],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        else:
                            end_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": current_model_id(),
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            }
                            self.wfile.write(f"data: {json.dumps(end_chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    parts = []
                    meta = {}
                    for ev in daemon.stream_generate(prompt, max_tok):
                        if "token" in ev:
                            parts.append(ev["token"])
                        elif ev.get("done"):
                            meta = ev
                    raw_out = "".join(parts)
                    reasoning, content, tool_calls = parse_qwen_response(raw_out)
                    msg: dict = {"role": "assistant", "content": content if content or not tool_calls else None}
                    if reasoning:
                        msg["reasoning_content"] = reasoning
                    if tool_calls:
                        msg["tool_calls"] = tool_calls
                    pt = meta.get("prompt_tokens", 0)
                    ct = meta.get("gen_tokens", 0)
                    self._json(200, {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": current_model_id(),
                        "choices": [{
                            "index": 0,
                            "message": msg,
                            "finish_reason": "tool_calls" if tool_calls else "stop",
                        }],
                        "usage": {
                            "prompt_tokens": pt,
                            "completion_tokens": ct,
                            "total_tokens": pt + ct,
                        },
                        "vortexq_metrics": meta,
                    })
            else:
                self._json(404, {"error": "not found"})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[VortexQ Server] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
