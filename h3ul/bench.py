"""Benchmark matrix: start small (256x256, ~1 s, 4/8 steps) and grow while memory allows.

For each run: storage, network bytes, peak memory per phase, per-step and total time, plus objective
proxies for quality (no reference video exists for a new prompt, so these are sanity measures, not
scores): frame sharpness (Laplacian variance), temporal stability (mean abs frame difference),
audio level and spectral flatness. A contact sheet and a spectrogram PNG are written for inspection.

    python -m h3ul.bench --matrix small
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .pipeline import Pipeline, Request, models_dir

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ("A red fox walks through fresh snow in a pine forest. Medium tracking shot, natural winter light, "
          "realistic fur. Soft crunching footsteps and gentle wind.")
MATRICES = {
    "small": [(256, 256, 1.0, 4), (256, 256, 1.0, 8)],
    "grow": [(384, 384, 1.0, 8), (512, 288, 2.0, 8), (512, 512, 2.0, 8), (640, 384, 3.0, 8), (768, 448, 5.17, 8)],
    "modes": [(256, 256, 1.0, 8)],
}


def read_video(path: Path):
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                                      capture_output=True, text=True).stdout)
    v = next(s for s in probe["streams"] if s["codec_type"] == "video")
    a = next((s for s in probe["streams"] if s["codec_type"] == "audio"), None)
    w, h = int(v["width"]), int(v["height"])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "2", "-ar", "32000", "-"],
                         capture_output=True).stdout
    audio = np.frombuffer(pcm, "<i2").reshape(-1, 2).astype(np.float32) / 32768.0 if pcm else np.zeros((0, 2))
    return frames, audio, {"video": {k: v.get(k) for k in ("codec_name", "width", "height", "nb_frames", "r_frame_rate", "duration")},
                           "audio": {k: a.get(k) for k in ("codec_name", "sample_rate", "channels", "duration")} if a else None}


def quality(frames: np.ndarray, audio: np.ndarray) -> dict:
    g = frames.astype(np.float32).mean(-1)
    lap = (-4 * g[:, 1:-1, 1:-1] + g[:, :-2, 1:-1] + g[:, 2:, 1:-1] + g[:, 1:-1, :-2] + g[:, 1:-1, 2:])
    out = {"sharpness_lapvar": float(lap.var(axis=(1, 2)).mean()),
           "temporal_mad": float(np.abs(np.diff(g, axis=0)).mean()) if len(g) > 1 else 0.0,
           "mean_luma": float(g.mean()), "luma_std": float(g.std())}
    if len(audio):
        mono = audio.mean(1)
        rms = float(np.sqrt((mono ** 2).mean()))
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) + 1e-9
        out.update(audio_rms_dbfs=20 * np.log10(rms + 1e-9), audio_peak=float(np.abs(audio).max()),
                   spectral_flatness=float(np.exp(np.log(spec).mean()) / spec.mean()),
                   stereo_corr=float(np.corrcoef(audio[:, 0], audio[:, 1])[0, 1]) if audio[:, 0].std() > 0 else None)
    return out


def contact_sheet(frames: np.ndarray, path: Path, n: int = 6):
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    sheet = np.concatenate([frames[i] for i in idx], axis=1)
    h, w, _ = sheet.shape
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-",
                    str(path)], input=sheet.tobytes(), check=True)


def spectrogram(mp4: Path, path: Path):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-lavfi", "showspectrumpic=s=800x300:legend=1",
                    str(path)], check=False)


def storage() -> dict:
    root = models_dir()
    files = {p.name: p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")
             and ".staging" not in p.parts and ".blockcache" not in p.parts and ".cond_cache" not in p.parts}
    return {"models_bytes": sum(files.values()), "files": files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="small", choices=list(MATRICES))
    ap.add_argument("--mode", default="raw")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out_dir = ROOT / "bench" / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline()
    results = []
    for w, h, sec, steps in MATRICES[a.matrix]:
        modes = ["raw", "stream", "q4"] if a.matrix == "modes" else [a.mode]
        for mode in modes:
            name = f"{w}x{h}_{sec}s_{steps}st_{mode}"
            req = Request(prompt=a.prompt, width=w, height=h, seconds=sec, steps=steps, seed=a.seed, dit_mode=mode,
                          out=str(out_dir / f"{name}.mp4"))
            print(f"== {name}", flush=True)
            rep = pipe.generate(req, keep_dit=True)
            row = {"name": name, "report": asdict(rep), "storage": storage()}
            if rep.ok:
                frames, audio, meta = read_video(Path(rep.output))
                row["ffprobe"] = meta
                row["quality"] = quality(frames, audio)
                contact_sheet(frames, out_dir / f"{name}_sheet.png")
                spectrogram(Path(rep.output), out_dir / f"{name}_spec.png")
            results.append(row)
            (out_dir / "results.json").write_text(json.dumps(results, indent=1))
            ss = rep.step_seconds
            print(f"   ok={rep.ok} err={rep.error} total={rep.phases.get('total_s', 0):.1f}s "
                  f"step={np.mean(ss) if ss else 0:.2f}s peak={rep.peak_memory_gib}", flush=True)
            if not rep.ok:
                break
    print(out_dir)


if __name__ == "__main__":
    main()
