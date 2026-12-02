"""Stage 0: validate numerics on one DiT block before the big download (~0.2 GiB of traffic).

1. Parse the remote turbo GGUF header, read block 0 tensors by HTTP Range (through the block cache).
2. Dequantize Q3_K on the GPU with MLX and compare bit-for-bit with gguf-py's numpy reference.
3. Compare sample rows against the official BF16 checkpoint to pin orientation and the
   q/k/v and value/gate ordering of the fused ComfyUI tensors.
"""

import json
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from gguf.quants import dequantize as gg_dequantize
from gguf.constants import GGMLQuantizationType as GQ

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from h3ul import gguf as G  # noqa: E402
from h3ul.remote import TRAFFIC, BlockCache, RemoteFile, http_range  # noqa: E402

GGUF_URL = ("https://huggingface.co/ChrisColeTech/minimax-h3-turbo-GGUF/resolve/main/"
            "split/diffusion_models/minimax_h3_fl2va_turbo_Q3_K_M.gguf")
OFFICIAL = "https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/12253298adb81e36757eabebb81d2ba1c0cc70cc/transformer/"
TENSORS_JSON = Path(sys.argv[1]) if len(sys.argv) > 1 else None

TRAFFIC.budget = int(0.35 * 2**30)
cache = BlockCache(ROOT / "models" / ".blockcache", 1 << 30)
rf = RemoteFile(GGUF_URL, cache=cache)
t0 = time.time()
hdr = G.parse_header(G._BufferedReadFn(lambda off, n: rf.read(off, min(n, rf.size - off)), chunk=4 << 20))
T = hdr["tensors"]
print(f"header: {len(T)} tensors, data_start={hdr['data_start']}, {time.time()-t0:.1f}s")

names = [k for k in T if k.startswith("blocks.0.")] + ["adaln_t_table", "rope.inv_freq"]
raw = {}
for k in names:
    t = T[k]
    rf.prefetch(t["offset"], t["nbytes"])
for k in names:
    t = T[k]
    raw[k] = rf.read(t["offset"], t["nbytes"])
    print(f"  {k:42s} {t['type']:5s} {t['shape']} {t['nbytes']/2**20:8.2f} MiB")
cache.flush()

# 2. MLX vs gguf-py
qtype = {"Q3_K": GQ.Q3_K, "Q4_K": GQ.Q4_K, "F16": GQ.F16, "F32": GQ.F32}
worst = 0.0
deq = {}
for k in names:
    t = T[k]
    a = np.frombuffer(raw[k], dtype=np.uint8)
    ref = gg_dequantize(a, qtype[t["type"]]).reshape(t["shape"]).astype(np.float32)
    got = np.array(G.dequantize(mx.array(a), t["type"], t["shape"], dtype=mx.float32))
    err = float(np.max(np.abs(ref - got)))
    worst = max(worst, err)
    deq[k] = ref
print(f"MLX dequant vs gguf-py: max abs diff = {worst:.3e}")

print("rope.inv_freq:", np.round(deq["rope.inv_freq"].ravel(), 6).tolist())
expect = 1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32))
print("  matches 1/theta^(2i/32):", bool(np.allclose(deq["rope.inv_freq"].ravel(), expect, rtol=1e-5)))
for k in names:
    if k.endswith("input_scale"):
        print(f"  {k} = {deq[k].ravel().tolist()}")
tab = deq["adaln_t_table"]
print("adaln_t_table", tab.shape, "row0", np.round(tab[0], 4).tolist(), "row1024", np.round(tab[-1], 4).tolist())

# 3. official rows
off = json.loads(TENSORS_JSON.read_text())


def official_rows(name, rows):
    t = off[name]
    shape = t["shape"]
    a, _ = t["data_offsets"]
    url = OFFICIAL + t["url"]
    base = 8 + t["hl"] + a
    out = []
    for r in rows:
        start = base + r * shape[1] * 2
        b = http_range(url, start, start + shape[1] * 2 - 1)
        u = np.frombuffer(b, dtype=np.uint16).astype(np.uint32) << 16
        out.append(u.view(np.float32))
    return np.stack(out)


def cos(a, b):
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))


checks = [
    ("blocks.0.attn.qkv_proj.weight", 0, "transformer_blocks.0.attn.to_q.weight", 0),
    ("blocks.0.attn.qkv_proj.weight", 7168, "transformer_blocks.0.attn.to_k.weight", 0),
    ("blocks.0.attn.qkv_proj.weight", 14336, "transformer_blocks.0.attn.to_v.weight", 0),
    ("blocks.0.attn.out_proj.weight", 0, "transformer_blocks.0.attn.to_out.0.weight", 0),
    ("blocks.0.mlp.fc1.weight", 0, "transformer_blocks.0.ff.net.0.proj.weight", 0),
    ("blocks.0.mlp.fc1.weight", 14336, "transformer_blocks.0.ff.net.0.proj.weight", 14336),
    ("blocks.0.mlp.fc2.weight", 0, "transformer_blocks.0.ff.net.2.weight", 0),
]
print("row cosine GGUF(turbo, Q3_K) vs official BF16 (same row / mismatched row):")
for gname, goff, oname, ooff in checks:
    rows = [ooff + i for i in (0, 1, 777)]
    o = official_rows(oname, rows)
    g = deq[gname][[goff + i for i in (0, 1, 777)]]
    same = np.mean([cos(g[i], o[i]) for i in range(3)])
    mism = np.mean([cos(g[i], o[(i + 1) % 3]) for i in range(3)])
    print(f"  {gname:34s}[{goff:5d}+] vs {oname:45s} same={same:.4f} mismatched={mism:.4f}")
print("traffic:", TRAFFIC.snapshot(), "cache:", cache.stats())
