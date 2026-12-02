"""Selective, resumable component download into an H3 UltraLite model folder.

Every component lists its exact remote files and the tensors taken from each. Whole files are fetched
with parallel HTTP Range requests into a preallocated ``.part`` file (resumable) and verified against
the Hugging Face LFS sha256; partial files take only the tensors named, converted on the fly, so the
full source never lands on disk. A free-space guard stops before the disk gets too full.

    python -m h3ul.fetch plan            # sizes only, nothing downloaded
    python -m h3ul.fetch all [--i2v]     # download
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np

from .remote import BLOCK, TRAFFIC, BlockCache, RemoteFile, RemoteSafetensors, http_range

HF = "https://huggingface.co"
CHRIS = "ChrisColeTech/minimax-h3-turbo-GGUF"
DIT_FILES = {
    "q3": "split/diffusion_models/minimax_h3_fl2va_turbo_Q3_K_M.gguf",
    "q4": "split/diffusion_models/minimax_h3_fl2va_turbo_Q4_K_M.gguf",
}
TE_FILE = "split/text_encoders/qwen3vl_4b_fp8_scaled.safetensors"
VAE_FILE = "split/vae/minimax_h3_video_vae_fp16.safetensors"
AVAE_FILE = "split/vae/minimax_h3_audio_vae_fp32.safetensors"
CLIPPROJ_REPO = "NicoLab28/ClipProj-MiniMax-H3"
QWEN_REPO = "Qwen/Qwen3-VL-4B-Instruct"
TAP = 24
MIN_FREE = 3 * 2**30
STAGING_BYTES = 8 * 2**30
_STAGING = None


def staging() -> BlockCache:
    """Disk-backed block cache so selective downloads resume after an interruption."""
    global _STAGING
    if _STAGING is None:
        _STAGING = BlockCache(models_dir() / ".staging", STAGING_BYTES)
    return _STAGING


def unstage(u: str) -> None:
    st = staging()
    prefix = BlockCache.key(u, 0).split("-")[0]
    with st.lock:
        for k in [k for k in st.lru if k.startswith(prefix)]:
            st.size -= st.lru.pop(k)
            (st.root / k).unlink(missing_ok=True)
    st.flush()


def url(repo, path, rev="main"):
    return f"{HF}/{repo}/resolve/{rev}/{path}"


def models_dir() -> Path:
    return Path(os.environ.get("H3UL_MODELS", Path(__file__).resolve().parents[1] / "models"))


class Progress:
    def __init__(self, path: Path):
        self.path, self.state, self.lock = path, {}, threading.Lock()

    def set(self, comp, **kw):
        with self.lock:
            self.state.setdefault(comp, {}).update(kw, t=time.time())
            self.state["_traffic"] = TRAFFIC.snapshot()
            self.path.write_text(json.dumps(self.state, indent=1))


def free_bytes(p: Path) -> int:
    p.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(p).free


def guard(dest: Path, need: int):
    free = free_bytes(dest)
    if free - need < MIN_FREE:
        raise SystemExit(f"disk guard: {free/2**30:.1f} GiB free, need {need/2**30:.1f} GiB + {MIN_FREE/2**30:.0f} GiB "
                         f"reserve at {dest}. Set H3UL_MODELS to an external SSD or free space.")


def lfs_info(repo: str, path: str) -> dict:
    d = os.path.dirname(path)
    with urllib.request.urlopen(f"{HF}/api/models/{repo}/tree/main/{d}", timeout=60) as r:
        for x in json.load(r):
            if x["path"] == path:
                return x
    raise FileNotFoundError(path)


# ------------------------------------------------------------------ whole file (DiT GGUF)

def fetch_whole(repo: str, path: str, dest: Path, prog: Progress, comp: str, cache: BlockCache | None = None):
    info = lfs_info(repo, path)
    size = info["size"]
    sha = (info.get("lfs") or {}).get("oid")
    if dest.exists() and dest.stat().st_size == size:
        prog.set(comp, status="present", bytes=size, total=size)
        return
    part = dest.with_suffix(dest.suffix + ".part")
    done_file = dest.with_suffix(dest.suffix + ".blocks.json")
    done = set(json.loads(done_file.read_text())) if done_file.exists() and part.exists() else set()
    guard(dest.parent, size - (part.stat().st_size if part.exists() else 0))
    TRAFFIC.budget = TRAFFIC.bytes + int(size * 1.05)
    if not part.exists():
        with open(part, "wb") as f:
            f.truncate(size)
    u = url(repo, path)
    nblocks = (size + BLOCK - 1) // BLOCK
    todo = [b for b in range(nblocks) if b not in done]
    lock = threading.Lock()
    fd = os.open(part, os.O_WRONLY)
    t0 = time.time()

    def one(b):
        start = b * BLOCK
        end = min(size, start + BLOCK) - 1
        data = None
        if cache is not None:  # blocks already read during validation are reused, not re-downloaded
            data = cache.get(BlockCache.key(u, b))
        if data is None:
            data = http_range(u, start, end)
        os.pwrite(fd, data, start)
        with lock:
            done.add(b)
            if len(done) % 16 == 0 or len(done) == nblocks:
                done_file.write_text(json.dumps(sorted(done)))
                got = len(done) * BLOCK
                prog.set(comp, status="downloading", bytes=min(got, size), total=size,
                         mb_s=(TRAFFIC.bytes / max(time.time() - t0, 1e-3)) / 1e6)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, todo))
    os.close(fd)
    done_file.write_text(json.dumps(sorted(done)))
    prog.set(comp, status="verifying", bytes=size, total=size)
    if sha:
        h = hashlib.sha256()
        with open(part, "rb") as f:
            for chunk in iter(lambda: f.read(64 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != sha:
            raise SystemExit(f"sha256 mismatch for {path}: {h.hexdigest()} != {sha} (part file kept)")
    os.replace(part, dest)
    done_file.unlink(missing_ok=True)
    prog.set(comp, status="ok", bytes=size, total=size, sha256=sha)


# ------------------------------------------------------------------ fp8 helpers

def _e4m3_lut() -> np.ndarray:
    v = np.arange(256, dtype=np.uint32)
    s = np.where(v & 0x80, -1.0, 1.0)
    e = (v >> 3) & 0xF
    m = v & 0x7
    val = np.where(e == 0, (m / 8.0) * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e.astype(np.float64) - 7))
    val = s * val
    val[(v & 0x7F) == 0x7F] = np.nan
    return val.astype(np.float32)


E4M3 = _e4m3_lut()

ST_NP = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "U8": np.uint8, "F8_E4M3": np.uint8, "I8": np.int8}


def st_array(st: RemoteSafetensors, name: str) -> np.ndarray:
    t = st.tensors[name]
    a = np.frombuffer(st.raw(name), dtype=ST_NP[t["dtype"]])
    if t["dtype"] == "BF16":
        a = (a.astype(np.uint32) << 16).view(np.float32)
    elif t["dtype"] == "F8_E4M3":
        a = E4M3[a]
    return a.reshape(t["shape"]) if t["shape"] else a.reshape(())


# ------------------------------------------------------------------ text encoder (selective + MLX 8-bit)

def fetch_text(dest: Path, prog: Progress, bits=8, group=64, vision=False):
    out = dest / "text_encoder.safetensors"
    if out.exists():
        prog.set("text", status="present")
        return
    st = RemoteSafetensors(url(CHRIS, TE_FILE), cache=staging())
    keep = []
    for k in st.tensors:
        if k.startswith("model.layers."):
            if int(k.split(".")[2]) < TAP:
                keep.append(k)
        elif k in ("model.embed_tokens.weight",) or (vision and k.startswith("model.visual.")):
            keep.append(k)
    total = sum(st.nbytes(k) for k in keep)
    guard(dest, total)
    TRAFFIC.budget = TRAFFIC.bytes + int(total * 1.05) + (64 << 20)
    tensors, done = {}, 0
    weights = [k for k in keep if not k.endswith(("_scale", ".scale_weight"))]
    for i, k in enumerate(weights):
        if i + 1 < len(weights):
            st.prefetch(weights[i + 1])
        a = st_array(st, k)
        for sk in (k + "_scale", k.rsplit(".", 1)[0] + ".scale_weight"):
            if sk in st.tensors:
                a = a * float(st_array(st, sk))
                done += st.nbytes(sk)
        name = k[len("model."):]
        if a.ndim == 2 and (name.endswith("proj.weight") or name == "embed_tokens.weight"):
            w, s, b = mx.quantize(mx.array(a, dtype=mx.bfloat16), group_size=group, bits=bits)
            base = name[: -len(".weight")]
            tensors[base + ".weight"], tensors[base + ".scales"], tensors[base + ".biases"] = w, s, b
            mx.eval(w, s, b)
        else:
            tensors[name] = mx.array(a, dtype=mx.bfloat16 if a.ndim else mx.float32)
        done += st.nbytes(k)
        prog.set("text", status="downloading", bytes=done, total=total)
        staging().flush()
    mx.save_safetensors(str(out), tensors)
    unstage(st.url)
    cfg = json.loads(urllib.request.urlopen(url(QWEN_REPO, "config.json"), timeout=60).read())
    tc = cfg.get("text_config", cfg)
    meta = {"tap": TAP, "bits": bits, "group": group, "source": f"{CHRIS}/{TE_FILE}",
            "config": {k: tc[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                                         "rms_norm_eps", "rope_theta", "vocab_size")}}
    (dest / "text_meta.json").write_text(json.dumps(meta, indent=1))
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        data = urllib.request.urlopen(url(QWEN_REPO, fn), timeout=120).read()
        TRAFFIC.charge(len(data))
        (dest / fn).write_bytes(data)
    prog.set("text", status="ok", bytes=total, total=total)


def fetch_clipproj(dest: Path, prog: Progress):
    out = dest / "clipproj.safetensors"
    if out.exists():
        prog.set("clipproj", status="present")
        return
    st = RemoteSafetensors(url(CLIPPROJ_REPO, "mmh3-4b-ClipProj-v3.1-mlp.safetensors"), cache=staging())
    total = sum(st.nbytes(k) for k in st.tensors)
    TRAFFIC.budget = TRAFFIC.bytes + int(total * 1.05) + (16 << 20)
    tensors = {}
    for k in st.tensors:
        tensors[k] = mx.array(st_array(st, k), dtype=mx.float16)
        prog.set("clipproj", status="downloading", bytes=sum(st.nbytes(x) for x in tensors), total=total)
    v3 = RemoteSafetensors(url(CLIPPROJ_REPO, "mmh3-4b-ClipProj-v3-mlp.safetensors"))
    if "sink_out" not in tensors and "sink_out" in v3.tensors:
        tensors["sink_out"] = mx.array(st_array(v3, "sink_out"), dtype=mx.float16)
    mx.save_safetensors(str(out), tensors, metadata={k: str(v) for k, v in st.metadata.items()})
    unstage(st.url)
    prog.set("clipproj", status="ok", bytes=total, total=total)


# ------------------------------------------------------------------ VAEs (decoder subsets)

def fetch_subset(comp: str, src: str, out: Path, pick, prog: Progress, dtype=mx.float16):
    if out.exists():
        prog.set(comp, status="present")
        return
    st = RemoteSafetensors(url(CHRIS, src), cache=staging())
    keep = [k for k in st.tensors if pick(k)]
    total = sum(st.nbytes(k) for k in keep)
    guard(out.parent, total)
    TRAFFIC.budget = TRAFFIC.bytes + int(total * 1.05) + (16 << 20)
    tensors, done = {}, 0
    for i, k in enumerate(keep):
        if i + 1 < len(keep):
            st.prefetch(keep[i + 1])
        tensors[k] = mx.array(st_array(st, k), dtype=dtype)
        mx.eval(tensors[k])
        done += st.nbytes(k)
        if i % 8 == 0:
            prog.set(comp, status="downloading", bytes=done, total=total)
            staging().flush()
    mx.save_safetensors(str(out), tensors, metadata={k: str(v) for k, v in st.metadata.items()})
    unstage(st.url)
    prog.set(comp, status="ok", bytes=total, total=total)


def video_vae_pick(i2v: bool):
    return lambda k: (k.startswith(("decoder.", "post_quant_conv.", "latents_")) or
                      (i2v and k.startswith(("encoder.", "quant_conv."))))


def audio_vae_pick(k):
    return k.startswith(("decoder.", "dec_in_proj.", "pre_block.", "latents_"))


def plan(i2v=False) -> list[dict]:
    rows = []
    info = lfs_info(CHRIS, DIT_FILES["q3"])
    rows.append({"component": "dit", "source": f"{CHRIS}/{DIT_FILES['q3']}", "bytes": info["size"]})
    st = RemoteSafetensors(url(CHRIS, TE_FILE))
    te = sum(st.nbytes(k) for k in st.tensors if (k.startswith("model.layers.") and int(k.split(".")[2]) < TAP)
             or k == "model.embed_tokens.weight" or (i2v and k.startswith("model.visual.")))
    rows.append({"component": "text", "source": f"{CHRIS}/{TE_FILE} (layers 0-{TAP-1} + embeddings)", "bytes": te})
    cp = RemoteSafetensors(url(CLIPPROJ_REPO, "mmh3-4b-ClipProj-v3.1-mlp.safetensors"))
    rows.append({"component": "clipproj", "source": f"{CLIPPROJ_REPO}/mmh3-4b-ClipProj-v3.1-mlp.safetensors",
                 "bytes": sum(cp.nbytes(k) for k in cp.tensors)})
    v = RemoteSafetensors(url(CHRIS, VAE_FILE))
    rows.append({"component": "video_vae", "source": f"{CHRIS}/{VAE_FILE} (decoder{' + encoder' if i2v else ''})",
                 "bytes": sum(v.nbytes(k) for k in v.tensors if video_vae_pick(i2v)(k))})
    a = RemoteSafetensors(url(CHRIS, AVAE_FILE))
    rows.append({"component": "audio_vae", "source": f"{CHRIS}/{AVAE_FILE} (decoder)",
                 "bytes": sum(a.nbytes(k) for k in a.tensors if audio_vae_pick(k))})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["plan", "all", "dit", "text", "clipproj", "vae", "audio"])
    ap.add_argument("--i2v", action="store_true")
    ap.add_argument("--dit", default="q3", choices=list(DIT_FILES))
    a = ap.parse_args(argv)
    root = models_dir()
    root.mkdir(parents=True, exist_ok=True)
    prog = Progress(root / "fetch_progress.json")
    if a.what == "plan":
        rows = plan(a.i2v)
        for r in rows:
            print(f"{r['bytes']/2**30:8.3f} GiB  {r['component']:10s} {r['source']}")
        tot = sum(r["bytes"] for r in rows)
        print(f"{tot/2**30:8.3f} GiB  total traffic; free at {root}: {free_bytes(root)/2**30:.1f} GiB")
        return
    cache = BlockCache(root / ".blockcache", 1 << 30)
    steps = ["dit", "text", "clipproj", "vae", "audio"] if a.what == "all" else [a.what]
    for s in steps:
        t0 = time.time()
        if s == "dit":
            fetch_whole(CHRIS, DIT_FILES[a.dit], root / Path(DIT_FILES[a.dit]).name, prog, "dit", cache)
        elif s == "text":
            fetch_text(root / "text", prog, vision=a.i2v)
        elif s == "clipproj":
            fetch_clipproj(root / "text", prog)
        elif s == "vae":
            fetch_subset("video_vae", VAE_FILE, root / "video_vae_decoder.safetensors", video_vae_pick(a.i2v), prog)
        elif s == "audio":
            fetch_subset("audio_vae", AVAE_FILE, root / "audio_vae_decoder.safetensors", audio_vae_pick, prog)
        print(f"[{s}] done in {time.time()-t0:.0f}s, traffic so far {TRAFFIC.bytes/2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
