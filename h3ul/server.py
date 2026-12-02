"""H3 UltraLite local HTTP API + web UI (127.0.0.1 only by default).

GET  /                     web UI
GET  /api/status           memory, storage, streaming/traffic, models, current job progress
POST /api/generate         {prompt, width, height, seconds, steps, seed, shift_video, shift_audio, dit_mode}
GET  /api/jobs/<id>        job report
POST /api/cancel           cancel the running job
GET  /api/plan             storage / traffic estimates for each profile
GET  /outputs/<file>       generated MP4 / JSON
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mlx.core as mx
import psutil

from . import streamplan
from .pipeline import Pipeline, Request, models_dir
from .remote import TRAFFIC

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
OUT = ROOT / "outputs"
COMPONENTS = {
    "dit": "minimax_h3_fl2va_turbo_Q3_K_M.gguf",
    "text": "text/text_encoder.safetensors",
    "clipproj": "text/clipproj.safetensors",
    "video_vae": "video_vae_decoder.safetensors",
    "audio_vae": "audio_vae_decoder.safetensors",
}


def dir_size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def swap_used() -> int:
    try:
        s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        used = s.split("used = ")[1].split("M")[0]
        return int(float(used) * 2**20)
    except Exception:
        return 0


class State:
    def __init__(self):
        self.pipe = Pipeline()
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.current: str | None = None

    def run(self, jid: str, req: Request):
        self.jobs[jid]["status"] = "running"
        rep = self.pipe.generate(req, keep_dit=req.dit_mode != "stream")
        self.jobs[jid].update(status="done" if rep.ok else "error", report=asdict(rep))
        self.current = None
        self.pipe.cancel = False


S: State | None = None


def status() -> dict:
    root = models_dir()
    vm = psutil.virtual_memory()
    proc = psutil.Process()
    names = dict(COMPONENTS)
    if (root / "video_vae_decoder_q8.safetensors").exists():
        names["video_vae"] = "video_vae_decoder_q8.safetensors"
    comps = {k: {"path": v, "bytes": dir_size(root / v), "present": (root / v).exists()} for k, v in names.items()}
    fetch = {}
    fp = root / "fetch_progress.json"
    if fp.exists():
        try:
            fetch = json.loads(fp.read_text())
        except Exception:
            fetch = {}
    du = shutil.disk_usage(root)
    return {
        "time": time.time(),
        "memory": {"total": vm.total, "used": vm.total - vm.available, "available": vm.available,
                   "swap_used": swap_used(), "process_rss": proc.memory_info().rss,
                   "mlx_active": mx.get_active_memory(), "mlx_peak": mx.get_peak_memory(),
                   "mlx_cache": mx.get_cache_memory(), "gpu_limit": mx.device_info().get("max_recommended_working_set_size")},
        "storage": {"models_dir": str(root), "components": comps,
                    "models_total": sum(c["bytes"] for c in comps.values()),
                    "staging": dir_size(root / ".staging"), "blockcache": dir_size(root / ".blockcache"),
                    "cond_cache": dir_size(root / ".cond_cache"), "outputs": dir_size(OUT),
                    "disk_free": du.free, "disk_total": du.total},
        "streaming": {"traffic": TRAFFIC.snapshot(), "fetch": fetch},
        "progress": S.pipe.progress if S else {},
        "job": S.current if S else None,
        "ready": all(c["present"] for c in comps.values()),
    }


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/api/status":
            return self._send(200, status())
        if p == "/api/plan":
            return self._send(200, streamplan.profiles(models_dir()))
        if p.startswith("/api/jobs/"):
            j = S.jobs.get(p.rsplit("/", 1)[1])
            return self._send(200 if j else 404, j or {"error": "not found"})
        if p == "/api/jobs":
            return self._send(200, {k: {kk: vv for kk, vv in v.items() if kk != "report"} | {
                "output": (v.get("report") or {}).get("output")} for k, v in S.jobs.items()})
        if p.startswith("/outputs/"):
            f = (OUT / p[len("/outputs/"):]).resolve()
            if OUT.resolve() in f.parents and f.exists():
                ctype = "video/mp4" if f.suffix == ".mp4" else "application/json"
                return self._send(200, f.read_bytes(), ctype)
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/api/generate":
            if S.current:
                return self._send(409, {"error": "a job is already running", "job": S.current})
            st = status()
            if not st["ready"]:
                return self._send(503, {"error": "model components missing", "components": st["storage"]["components"]})
            allowed = {k: body[k] for k in ("prompt", "width", "height", "seconds", "steps", "seed", "shift_video",
                                            "shift_audio", "dit_mode", "cache_thresh") if k in body}
            if not str(allowed.get("prompt", "")).strip():
                return self._send(400, {"error": "prompt required"})
            req = Request(**allowed)
            jid = uuid.uuid4().hex[:10]
            req.out = str(OUT / f"h3ul_{jid}.mp4")
            S.jobs[jid] = {"id": jid, "status": "queued", "request": asdict(req), "created": time.time()}
            S.current = jid
            threading.Thread(target=S.run, args=(jid, req), daemon=True).start()
            return self._send(202, {"id": jid})
        if self.path == "/api/cancel":
            S.pipe.cancel = True
            return self._send(200, {"ok": True})
        return self._send(404, {"error": "not found"})


def main():
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    S = State()
    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f"H3 UltraLite on http://{a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
