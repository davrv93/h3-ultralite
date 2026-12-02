"""End-to-end generation: prompt -> Qwen3-VL-4B + ClipProj -> H3 DiT (GGUF on MLX) -> VAEs -> MP4 with audio.

Phases run one at a time so their weights never coexist in unified memory unless asked to
(``keep_dit``). Every phase reports wall time and memory; every step reports its time.
"""

from __future__ import annotations

import gc
import shutil
import hashlib
import json
import os
import subprocess
import tempfile
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import dit as D
from .remote import TRAFFIC
from .text import PromptEncoder
from .vae import AudioDecoder, VideoDecoder

FPS = 24
AUDIO_LATENT_FPS = 40


def models_dir() -> Path:
    return Path(os.environ.get("H3UL_MODELS", Path(__file__).resolve().parents[1] / "models"))


def align_frames(n: float) -> int:
    """Nearest frame count on H3's 17k+5 grid (22 = 0.92 s, 39 = 1.63 s, 124 = 5.17 s at 24 fps)."""
    k = max(0, round((float(n) - 5) / 17))
    return 17 * k + 5


def latent_t(frames: int) -> int:
    return 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2


def shifted_sigmas(steps: int, shift: float) -> np.ndarray:
    base = np.linspace(1.0, 0.0, steps + 1, dtype=np.float64)
    return shift * base / (1.0 + (shift - 1.0) * base)


@dataclass
class Request:
    prompt: str
    width: int = 256
    height: int = 256
    seconds: float = 1.0
    steps: int = 8
    seed: int = 42
    shift_video: float = 12.0
    shift_audio: float = 3.0
    dit_mode: str = "raw"  # raw | stream | q4
    out: str | None = None
    # Step cache for few-step flow sampling (EasyCache-style rate, weighted by step size): 0 = off.
    # A step reuses the last computed velocities when the estimated relative latent error it adds,
    # accumulated since the last computed step, stays below this value. The estimate is
    # (transformation rate x input drift) x sigma step x ||v||/||x||. The plain EasyCache estimate,
    # without the sigma step, is 0.18-0.30 on every turbo step, so it never skips.
    cache_thresh: float = 0.0
    cache_warmup: int = 2  # always run the DiT on the first N steps and on the last one


@dataclass
class Report:
    request: dict
    frames: int = 0
    latent: list = field(default_factory=list)
    audio_latents: int = 0
    seq_len: int = 0
    text_tokens: int = 0
    phases: dict = field(default_factory=dict)
    step_seconds: list = field(default_factory=list)
    cached_steps: list = field(default_factory=list)
    cache_log: list = field(default_factory=list)
    peak_memory_gib: dict = field(default_factory=dict)
    dit_resident_gib: float = 0.0
    dit_bytes_streamed_gib: float = 0.0
    network_bytes: int = 0
    output: str | None = None
    ok: bool = False
    error: str | None = None


def _norm(a: mx.array) -> float:
    a = a.astype(mx.float32)
    return float(mx.sqrt(mx.sum(a * a)))


def _rel(a: mx.array, b: mx.array) -> float:
    """Relative L2 change ||a - b|| / ||b|| in float32."""
    return _norm(a.astype(mx.float32) - b.astype(mx.float32)) / (_norm(b) + 1e-12)


def _mem() -> dict:
    return {"active_gib": mx.get_active_memory() / 2**30, "peak_gib": mx.get_peak_memory() / 2**30,
            "cache_gib": mx.get_cache_memory() / 2**30}


class Pipeline:
    def __init__(self, root: Path | None = None, dit_file: str | None = None, vae_quant_bits: int | None = 8):
        self.root = Path(root or models_dir())
        self.dit_path = self.root / (dit_file or "minimax_h3_fl2va_turbo_Q3_K_M.gguf")
        self.vae_quant_bits = vae_quant_bits
        self.text = PromptEncoder(self.root / "text")
        self.dit: D.H3DiT | None = None
        self.dit_mode: str | None = None
        self.cond_cache = self.root / ".cond_cache"
        self.cond_cache.mkdir(parents=True, exist_ok=True)
        self.progress = {"phase": "idle"}
        self.progress_file: str | None = None
        self.cache_limit_gib = 1.0
        self.min_free_gib = 6.0
        self.max_swap_gib = 12.0
        self.cancel = False

    # ---------------------------------------------------------------- phases
    def encode_prompt(self, prompt: str) -> mx.array:
        key = hashlib.sha256(("clipproj-v3.1|" + prompt).encode()).hexdigest()[:24]
        f = self.cond_cache / f"{key}.npy"
        if f.exists():
            return mx.array(np.load(f))
        cond = self.text(prompt)
        np.save(f, np.array(cond))
        self.text.unload()
        return cond

    def load_dit(self, mode: str):
        if self.dit is not None and self.dit_mode == mode:
            return
        self.unload_dit()
        self.dit = D.H3DiT(D.WeightStore(self.dit_path, mode=mode))
        self.dit_mode = mode

    def unload_dit(self):
        self.dit = None
        self.dit_mode = None
        gc.collect()
        mx.clear_cache()

    def _guard(self):
        """Stop before the Mac gets into trouble: low disk (swap lives there) or runaway swap."""
        free = shutil.disk_usage(self.root).free
        if free < self.min_free_gib * 2**30:
            raise RuntimeError(f"guard: only {free / 2**30:.1f} GiB free on disk; stopped (checkpoint kept)")
        try:
            out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
            used = float(out.split("used = ")[1].split("M")[0]) / 1024
            if used > self.max_swap_gib:
                raise RuntimeError(f"guard: swap at {used:.1f} GB; stopped (checkpoint kept)")
        except (IndexError, ValueError):
            pass

    def _set(self, **kw):
        self.progress.update(kw, t=time.time())
        if self.progress_file:
            try:
                Path(self.progress_file).write_text(json.dumps(self.progress, default=str))
            except OSError:
                pass

    # ---------------------------------------------------------------- run
    def generate(self, req: Request, keep_dit: bool = False) -> Report:
        rep = Report(request=asdict(req))
        net0 = TRAFFIC.bytes
        mx.reset_peak_memory()
        t_all = time.time()
        try:
            if req.width % 32 or req.height % 32:
                raise ValueError("width and height must be multiples of 32")
            frames = align_frames(req.seconds * FPS)
            lt, lh, lw = latent_t(frames), req.height // 16, req.width // 16
            at = round(frames / FPS * AUDIO_LATENT_FPS)
            rep.frames, rep.latent, rep.audio_latents = frames, [24, lt, lh, lw], at

            self._set(phase="text", step=0, steps=req.steps)
            t0 = time.time()
            cond = self.encode_prompt(req.prompt)
            rep.text_tokens = int(cond.shape[0])
            rep.phases["text_s"] = time.time() - t0
            rep.peak_memory_gib["text"] = _mem()["peak_gib"]

            self._set(phase="load_dit")
            t0 = time.time()
            mx.reset_peak_memory()
            self.load_dit(req.dit_mode)
            self.dit.on_block = lambda i, n: (self._guard(), self._set(block=i + 1, blocks=n))
            rep.dit_resident_gib = self.dit.w.resident_bytes() / 2**30
            rep.phases["dit_load_s"] = time.time() - t0
            text_emb = self.dit.refine_text(cond)
            mx.eval(text_emb)

            layout = D.Layout(int(cond.shape[0]), lt, lh, lw, at)
            rep.seq_len = layout.seq_len
            key = mx.random.key(req.seed)
            kv, ka = mx.random.split(key)
            x_v = mx.random.normal((24, lt, lh, lw), key=kv)
            x_a = mx.random.normal((32, 2, at), key=ka)
            sv = shifted_sigmas(req.steps, req.shift_video)
            sa = shifted_sigmas(req.steps, req.shift_audio)
            mod_cache: dict = {}
            # per-step checkpoints: a hung or killed run resumes from its last finished step
            sig_parts = [req.prompt, req.width, req.height, frames, req.steps, req.seed, req.shift_video,
                         req.shift_audio]
            if req.cache_thresh > 0:  # cached runs differ from full ones; old signatures stay valid
                sig_parts += ["cache", req.cache_thresh, req.cache_warmup]
            sig = hashlib.sha256(json.dumps(sig_parts).encode()).hexdigest()[:16]
            ck_dir = self.root.parent / "runs" / sig
            ck_dir.mkdir(parents=True, exist_ok=True)
            start = 0
            for k in range(req.steps, 0, -1):
                f = ck_dir / f"step_{k:02d}.npz"
                if f.exists():
                    z = np.load(f)
                    x_v, x_a, start = mx.array(z["x_v"]), mx.array(z["x_a"]), k
                    rep.phases["resumed_from_step"] = k
                    break
            mx.set_cache_limit(int(self.cache_limit_gib * 2**30))
            self._set(phase="denoise", step=start, steps=req.steps)
            t0 = time.time()
            read0 = self.dit.w.bytes_read
            cache_on = req.cache_thresh > 0
            prev_in = prev_out = None  # (video, audio) input and output of the last step that ran the DiT
            k_rate = None  # (video, audio) output change per unit of input change between computed steps
            vx = None  # (video, audio) ||v|| / ||x|| at the last computed step
            acc = 0.0  # latent error accumulated by the steps skipped since the last computed one
            for i in range(start, req.steps):
                if self.cancel:
                    raise RuntimeError("cancelled")
                ts = time.time()
                skip, est = False, None
                if cache_on and k_rate is not None and req.cache_warmup <= i < req.steps - 1:
                    ev = k_rate[0] * _rel(x_v, prev_in[0]) * float(sv[i] - sv[i + 1]) * vx[0]
                    ea = k_rate[1] * _rel(x_a, prev_in[1]) * float(sa[i] - sa[i + 1]) * vx[1]
                    est = acc + max(ev, ea)
                    skip = est < req.cache_thresh
                if skip:
                    v, a = prev_out
                    acc = est
                    rep.cached_steps.append(i + 1)
                else:
                    v, a = self.dit(x_v, x_a, text_emb, layout, float(sv[i]), float(sa[i]),
                                    modulation_cache=mod_cache)
                    mx.eval(v, a)
                    if cache_on:
                        if prev_in is not None:
                            k_rate = tuple(_rel(o, po) / max(_rel(x, px), 1e-9) for o, po, x, px in
                                           ((v, prev_out[0], x_v, prev_in[0]), (a, prev_out[1], x_a, prev_in[1])))
                        vx = tuple(_norm(o) / (_norm(x) + 1e-12) for o, x in ((v, x_v), (a, x_a)))
                        prev_in, prev_out, acc = (x_v, x_a), (v, a), 0.0
                if cache_on:
                    rep.cache_log.append({"step": i + 1, "skipped": skip, "est": est,
                                          "k": list(k_rate) if k_rate else None})
                for name, x, vel, s, s2 in (("v", x_v, v, sv[i], sv[i + 1]), ("a", x_a, a, sa[i], sa[i + 1])):
                    den = x.astype(mx.float32) + float(s) * vel
                    r = float(s2 / s)
                    nx = r * x.astype(mx.float32) + (1.0 - r) * den
                    if name == "v":
                        x_v = nx
                    else:
                        x_a = nx
                mx.eval(x_v, x_a)
                np.savez(ck_dir / f"step_{i + 1:02d}.npz", x_v=np.array(x_v), x_a=np.array(x_a))
                rep.step_seconds.append(time.time() - ts)
                self._set(phase="denoise", step=i + 1, steps=req.steps, step_s=rep.step_seconds[-1],
                          cached=skip, preview=None)
            rep.phases["denoise_s"] = time.time() - t0
            rep.dit_bytes_streamed_gib = (self.dit.w.bytes_read - read0) / 2**30
            rep.peak_memory_gib["dit"] = _mem()["peak_gib"]
            if not keep_dit:
                self.unload_dit()

            self._set(phase="decode_video")
            t0 = time.time()
            mx.reset_peak_memory()
            q8 = self.root / "video_vae_decoder_q8.safetensors"
            vd = VideoDecoder(q8 if q8.exists() else self.root / "video_vae_decoder.safetensors",
                              self.root / "video_vae_config.json", quant_bits=self.vae_quant_bits)
            frames_u8 = np.array(vd(x_v))[:frames]
            del vd
            gc.collect()
            mx.clear_cache()
            rep.phases["decode_video_s"] = time.time() - t0
            rep.peak_memory_gib["video_vae"] = _mem()["peak_gib"]

            self._set(phase="decode_audio")
            t0 = time.time()
            mx.reset_peak_memory()
            ad = AudioDecoder(self.root / "audio_vae_decoder.safetensors", self.root / "audio_vae_config.json")
            wav = np.array(ad(x_a))
            sr = ad.sample_rate
            del ad
            gc.collect()
            mx.clear_cache()
            wav = wav[:, : int(round(frames / FPS * sr))]
            rep.phases["decode_audio_s"] = time.time() - t0
            rep.peak_memory_gib["audio_vae"] = _mem()["peak_gib"]

            self._set(phase="mux")
            out = Path(req.out or (self.root.parent / "outputs" / f"h3ul_{int(time.time())}_{req.seed}.mp4"))
            out.parent.mkdir(parents=True, exist_ok=True)
            write_mp4(out, frames_u8, wav, sr)
            rep.output = str(out)
            rep.ok = True
        except Exception as e:  # report, do not crash the server
            rep.error = f"{type(e).__name__}: {e}"
        finally:
            rep.phases["total_s"] = time.time() - t_all
            rep.network_bytes = TRAFFIC.bytes - net0
            self._set(phase="done" if rep.ok else "error", error=rep.error)
        if rep.output:
            Path(rep.output).with_suffix(".json").write_text(json.dumps(asdict(rep), indent=1))
        return rep


def write_mp4(path: Path, frames: np.ndarray, wav: np.ndarray, sr: int, fps: int = FPS):
    with tempfile.TemporaryDirectory() as td:
        wpath = Path(td) / "a.wav"
        pcm = (np.clip(wav.T, -1, 1) * 32767).astype("<i2")
        with wave.open(str(wpath), "wb") as w:
            w.setnchannels(pcm.shape[1])
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())
        f, h, wd, _ = frames.shape
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{wd}x{h}",
               "-r", str(fps), "-i", "-", "-i", str(wpath), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
               "-metadata", "comment=AI-generated with MiniMax H3 (H3 UltraLite, local MLX)", str(path)]
        subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)
