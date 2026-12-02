"""MiniMax H3 audio-video DiT in MLX, reading a pruned ("curve-form" AdaLN) GGUF directly.

Ported from ComfyUI's ``comfy/ldm/minimax/model.py`` (MiniMaxH3Model) for the text-to-video/audio
and first-frame (FL2VA) paths. Weight names are the GGUF/ComfyUI ones, so no conversion is needed.

Weight residency modes (``WeightStore``):
  - ``raw``    : quantized GGUF bytes held in unified memory, dequantized on the GPU per block per step.
  - ``stream`` : bytes paged from the mmap'd GGUF per block per step (SSD streaming, lowest RAM).
  - ``q4``     : weights re-quantized once to MLX 4-bit (group 64) and kept resident (fastest matmuls).
"""

from __future__ import annotations

import math
import time

import mlx.core as mx
import numpy as np
from mlx import nn

from . import gguf as G

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
VISUAL_COND_TIMESTEP = 0.999
AUDIO_COND_TIMESTEP = 1.0
SEG_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "cond_audio": 2}
HIDDEN, HEADS, HEAD_DIM, FFN = 5376, 56, 128, 14336
EPS = 1e-5


# ------------------------------------------------------------------ weights

class WeightStore:
    def __init__(self, path, mode: str = "raw", dtype=mx.bfloat16, q_bits: int = 4, q_group: int = 64):
        self.f = G.GGUFFile(path)
        self.mode = mode
        self.dtype = dtype
        self.q_bits, self.q_group = q_bits, q_group
        self.small: dict[str, mx.array] = {}
        self.raw: dict[str, mx.array] = {}
        self.quant: dict[str, tuple] = {}
        self.bytes_read = 0
        self.dequant_seconds = 0.0
        T = self.f.tensors
        bad = {t["type"] for t in T.values()} - G.SUPPORTED
        if bad:
            raise NotImplementedError(f"unsupported GGUF types in {path}: {bad}")
        self.curve = "adaln_t_table" in T
        if not self.curve:
            raise NotImplementedError("only pruned (curve-form AdaLN) GGUF DiTs are supported")
        for name, t in T.items():
            big = t["type"] not in ("F32", "F16", "BF16") or t["nbytes"] > (64 << 20)
            if not big or not name.startswith(("blocks.", "token_refiner.")):
                if name.endswith("adaln_proj.linear.weight") or name == "adaln_t_table" or name.endswith(".bias") \
                        or "norm" in name or name.startswith(("video_patch_proj", "audio_patch_proj", "final_layer")) \
                        or name == "rope.inv_freq":
                    self.small[name] = G.dequantize(self.f.array_u8(name), t["type"], t["shape"], dtype=mx.float32)
        mx.eval(list(self.small.values()))
        self.big_names = [n for n, t in T.items() if n not in self.small and not n.endswith("input_scale")]
        if mode == "raw":
            for n in self.big_names:
                self.raw[n] = self.f.array_u8(n)
                mx.eval(self.raw[n])
        elif mode == "q4":
            for n in self.big_names:
                t = T[n]
                w = G.dequantize_fast(self.f.array_u8(n), t["type"], t["shape"], dtype=mx.bfloat16)
                self.quant[n] = mx.quantize(w, group_size=q_group, bits=q_bits)
                mx.eval(self.quant[n])
                del w
        elif mode != "stream":
            raise ValueError(mode)

    def resident_bytes(self) -> int:
        n = sum(a.nbytes for a in self.small.values()) + sum(a.nbytes for a in self.raw.values())
        n += sum(sum(x.nbytes for x in q) for q in self.quant.values())
        return n

    def prefetch(self, names):
        if self.mode == "stream":
            for n in names:
                self.f.advise_willneed(n)

    def linear(self, name: str, x: mx.array) -> mx.array:
        """y = x @ W.T for a big quantized weight, honoring the residency mode."""
        if name in self.quant:
            w, s, b = self.quant[name]
            return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=self.q_group, bits=self.q_bits)
        t = self.f.tensors[name]
        if name in self.raw:
            raw = self.raw[name]
        else:  # stream from the mmap'd file
            raw = self.f.array_u8(name)
            self.bytes_read += t["nbytes"]
        w = G.dequantize_fast(raw, t["type"], t["shape"], dtype=self.dtype)
        return x @ w.T

    def get(self, name: str) -> mx.array:
        if name in self.small:
            return self.small[name]
        t = self.f.tensors[name]
        return G.dequantize(self.f.array_u8(name), t["type"], t["shape"], dtype=self.dtype)


# ------------------------------------------------------------------ layout (positions, segments)

def _axis_from_sqrt_area(dim, patch, sqrt_area):
    ratio = dim / sqrt_area
    n = dim // patch
    return (np.arange(n, dtype=np.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def _frame_grid(h, w):
    area = math.sqrt(h * w)
    hh, ww = np.meshgrid(_axis_from_sqrt_area(h, 2, area), _axis_from_sqrt_area(w, 2, area), indexing="ij")
    return np.stack([hh.reshape(-1), ww.reshape(-1)], axis=-1), _axis_from_sqrt_area(w, 2, area)


def _video_t_grid(n, origin):
    spans = np.array([FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)], dtype=np.float64)
    return float(origin) + np.concatenate([[0.0], np.cumsum(spans)[:-1]])


def _audio_grid(cursor, t, w_low, w_high):
    g = np.zeros((t * 2, 3), dtype=np.float64)
    g[:, 0] = np.tile(cursor + np.arange(t, dtype=np.float64), 2)
    g[:t, 2] = w_low
    g[t:, 2] = w_high
    return g


def _video_grid(vt, frame, cursor):
    g = np.empty((vt, frame.shape[0], 3), dtype=np.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


class Layout:
    """[text | cond video rows | audio | video], positions as in ComfyUI's PackedLayout."""

    def __init__(self, text_len, latent_t, lat_h, lat_w, audio_t, cond_latent_t=0):
        frame, w_grid = _frame_grid(lat_h, lat_w)
        self.frame_rows = frame.shape[0]
        segs, pos = [("text", text_len)], []
        g = np.zeros((text_len, 3))
        g[:, 0] = np.arange(text_len)
        pos.append(g)
        cursor = float(text_len)
        if cond_latent_t:
            n = cond_latent_t * self.frame_rows
            segs.append(("cond", n))
            pos.append(_video_grid(cond_latent_t, frame, cursor + FRAME_RESCALE * 0))
        segs.append(("audio", audio_t * 2))
        pos.append(_audio_grid(cursor, audio_t, float(w_grid[0]), float(w_grid[-1])))
        segs.append(("video", latent_t * self.frame_rows))
        pos.append(_video_grid(latent_t, frame, cursor))
        self.positions = np.concatenate(pos)
        self.segments, off = [], 0
        for kind, n in segs:
            self.segments.append((off, off + n, kind))
            off += n
        self.seq_len = off

    def seg(self, kind):
        return next(s for s in self.segments if s[2] == kind)


def patchify_video(latent):  # [C, T, H, W] -> [T*h*w, C*1*2*2]
    c, t, h2, w2 = latent.shape
    x = latent.reshape(c, t, 1, h2 // 2, 2, w2 // 2, 2)
    x = x.transpose(1, 3, 5, 0, 2, 4, 6)  # t h w c r p q
    return x.reshape(t * (h2 // 2) * (w2 // 2), c * 4)


def unpatchify_video(rows, t, h, w, c=24):
    x = rows.reshape(t, h, w, c, 1, 2, 2)
    x = x.transpose(3, 0, 4, 1, 5, 2, 6)  # c t r h p w q
    return x.reshape(c, t, h * 2, w * 2)


def pack_audio(latent):  # [32, 2, T] -> [2*T, 32] channel-major
    return latent.transpose(1, 2, 0).reshape(-1, latent.shape[0])


def unpack_audio(rows, ch=2):
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).transpose(2, 0, 1)


# ------------------------------------------------------------------ model

def rms_norm(x, w, eps=EPS):
    return mx.fast.rms_norm(x, w.astype(x.dtype) if w is not None else None, eps)


def rope_cos_sin(positions: np.ndarray, inv_freq: mx.array):
    pos = mx.array(positions.astype(np.float32))
    per = pos[:, :, None] * inv_freq.reshape(1, 1, -1)  # S,3,16
    half = per.reshape(pos.shape[0], -1)  # S,48 (t,h,w)
    ang = mx.concatenate([half, half], axis=-1)  # S,96
    return mx.cos(ang), mx.sin(ang)


def apply_rope(x, cos, sin):  # x: S,H,D ; rotate first 96 dims, split-half
    rd = cos.shape[-1]
    r, p = x[..., :rd], x[..., rd:]
    c = cos[:, None, :].astype(x.dtype)
    s = sin[:, None, :].astype(x.dtype)
    half = rd // 2
    rot = mx.concatenate([-r[..., half:], r[..., :half]], axis=-1)
    return mx.concatenate([r * c + rot * s, p], axis=-1)


class H3DiT:
    def __init__(self, store):
        self.w = store
        self.dtype = store.dtype
        self.num_blocks = sum(1 for n in store.f.tensors if n.startswith("blocks.") and n.endswith(".norm1.weight"))
        self.refiner_blocks = sum(1 for n in store.f.tensors
                                  if n.startswith("token_refiner.blocks.") and n.endswith(".norm1.weight"))
        self.layer_seconds: list[float] = []
        self.mlp_chunk_rows = 8192
        self.clear_cache_per_block = store.mode == "stream"

    # attention + mlp shared by DiT and refiner blocks
    def _attn(self, p, x, rope):
        s = x.shape[0]
        qkv = self.w.linear(p + "attn.qkv_proj.weight", x)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = rms_norm(q.reshape(s, HEADS, HEAD_DIM), self.w.get(p + "attn.q_norm.weight"))
        k = rms_norm(k.reshape(s, HEADS, HEAD_DIM), self.w.get(p + "attn.k_norm.weight"))
        v = v.reshape(s, HEADS, HEAD_DIM)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        o = mx.fast.scaled_dot_product_attention(
            q.transpose(1, 0, 2)[None], k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None],
            scale=1.0 / math.sqrt(HEAD_DIM))
        o = o[0].transpose(1, 0, 2).reshape(s, HEADS * HEAD_DIM)
        return self.w.linear(p + "attn.out_proj.weight", o)

    def _mlp(self, p, x):
        # ComfyUI's fused fc1 is [gate ; value] (validated against the official ff.net.0.proj rows:
        # GGUF rows 0.. match official rows 14336.., cosine 0.988), i.e. silu(first half) * second half.
        rows = self.mlp_chunk_rows
        if rows and x.shape[0] > rows:  # long sequences: bound the [S, 28672] fc1 activation
            outs = []
            for a0 in range(0, x.shape[0], rows):
                outs.append(self._mlp_rows(p, x[a0:a0 + rows]))
                mx.eval(outs[-1])
            return mx.concatenate(outs, axis=0)
        return self._mlp_rows(p, x)

    def _mlp_rows(self, p, x):
        h = self.w.linear(p + "mlp.fc1.weight", x)
        g, a = mx.split(h, 2, axis=-1)
        return self.w.linear(p + "mlp.fc2.weight", nn.silu(g) * a)

    def refine_text(self, text_states: mx.array) -> mx.array:
        """[L, 5120] Qwen-space states -> [L, 5376] refined embeddings (timestep independent)."""
        x = text_states.astype(self.dtype)
        x = self.w.linear("condition_proj.weight", x) + self.w.get("condition_proj.bias").astype(self.dtype)
        for i in range(self.refiner_blocks):
            p = f"token_refiner.blocks.{i}."
            x = x + self._attn(p, rms_norm(x, self.w.get(p + "norm1.weight")), None)
            x = x + self._mlp(p, rms_norm(x, self.w.get(p + "norm2.weight")))
            mx.eval(x)
        return rms_norm(x, self.w.get("token_refiner.final_norm.weight"))

    def _t_emb(self, unique_t):
        table = self.w.get("adaln_t_table")  # [1025, 8]
        t = mx.clip(mx.array(unique_t, dtype=mx.float32), 0.0, 1.0)
        pos = t * (table.shape[0] - 1)
        i0 = mx.minimum(mx.floor(pos).astype(mx.int32), table.shape[0] - 2)
        frac = (pos - i0.astype(mx.float32))[:, None]
        return table[i0] * (1 - frac) + table[i0 + 1] * frac  # [M, 8]

    def modulation(self, i, t_emb):
        """Per-block AdaLN rows [M*3, 6*H] (no SiLU in curve form)."""
        p = f"blocks.{i}.adaln_proj.linear."
        m = t_emb @ self.w.get(p + "weight").T + self.w.get(p + "bias")
        return m.reshape(-1, 6 * HIDDEN)

    def __call__(self, video_x, audio_x, text_emb, layout: Layout, sigma_v: float, sigma_a: float,
                 cond_rows=None, modulation_cache=None):
        """video_x [24,T,H,W], audio_x [32,2,Ta], text_emb [L,5376] refined. Returns data-ward velocities."""
        dt = self.dtype
        t_v, t_a = 1.0 - sigma_v, 1.0 - sigma_a
        seg_t = {"text": t_v, "video": t_v, "audio": t_a, "cond": max(t_v, VISUAL_COND_TIMESTEP)}
        unique_t = sorted({seg_t[k] for _, _, k in layout.segments} | {t_v, t_a})
        t_row = {t: i for i, t in enumerate(unique_t)}
        row_idx = np.zeros(layout.seq_len, dtype=np.int32)
        for a, b, kind in layout.segments:
            row_idx[a:b] = t_row[seg_t[kind]] * 3 + SEG_TAG[kind]
        row_idx = mx.array(row_idx)

        video_rows = patchify_video(video_x.astype(mx.float32))
        if cond_rows is not None:
            video_rows = mx.concatenate([cond_rows.astype(mx.float32), video_rows], axis=0)
        v_emb = (video_rows @ self.w.get("video_patch_proj.weight").T + self.w.get("video_patch_proj.bias")).astype(dt)
        a_emb = (pack_audio(audio_x.astype(mx.float32)) @ self.w.get("audio_patch_proj.weight").T
                 + self.w.get("audio_patch_proj.bias")).astype(dt)
        parts = [text_emb.astype(dt)]
        if cond_rows is not None:
            parts.append(v_emb[: cond_rows.shape[0]])
        parts += [a_emb, v_emb[(cond_rows.shape[0] if cond_rows is not None else 0):]]
        h = mx.concatenate(parts, axis=0)

        rope = rope_cos_sin(layout.positions, self.w.get("rope.inv_freq"))
        t_emb = self._t_emb(unique_t)
        self.layer_seconds = []
        for i in range(self.num_blocks):
            t0 = time.perf_counter()
            p = f"blocks.{i}."
            if i + 1 < self.num_blocks:
                self.w.prefetch([f"blocks.{i+1}.{s}" for s in ("attn.qkv_proj.weight", "attn.out_proj.weight",
                                                               "mlp.fc1.weight", "mlp.fc2.weight")])
            key = (i, tuple(unique_t))
            mod = modulation_cache.get(key) if modulation_cache is not None else None
            if mod is None:
                mod = self.modulation(i, t_emb)
                if modulation_cache is not None:
                    modulation_cache[key] = mod
            rows = mx.take(mod, row_idx, axis=0).astype(dt)  # [S, 6H]
            sh1, sc1, g1, sh2, sc2, g2 = mx.split(rows, 6, axis=-1)
            hn = rms_norm(h, self.w.get(p + "norm1.weight")) * (1 + sc1) + sh1
            h = h + g1 * self._attn(p, hn, rope)
            hn = rms_norm(h, self.w.get(p + "norm2.weight")) * (1 + sc2) + sh2
            h = h + g2 * self._mlp(p, hn)
            mx.eval(h)
            if self.clear_cache_per_block:
                mx.clear_cache()
            self.layer_seconds.append(time.perf_counter() - t0)
            if getattr(self, "on_block", None):
                self.on_block(i, self.num_blocks)

        fl = t_emb @ self.w.get("final_layer.adaln_proj.linear.weight").T + self.w.get("final_layer.adaln_proj.linear.bias")
        shift, scale = mx.split(fl, 2, axis=-1)
        out = []
        for kind, head, tv in (("video", "video_out", t_v), ("audio", "audio_out", t_a)):
            a, b, _ = layout.seg(kind)
            r = t_row[tv]
            x = (rms_norm(h[a:b], self.w.get("final_layer.norm.weight")).astype(mx.float32) * (1 + scale[r])
                 + shift[r])
            wname = f"final_layer.{head}.weight"
            y = x @ self.w.get(wname).astype(mx.float32).T + self.w.get(f"final_layer.{head}.bias")
            out.append(y)
        lt, lh, lw = video_x.shape[1], video_x.shape[2], video_x.shape[3]
        v = unpatchify_video(out[0], lt, lh // 2, lw // 2)
        a = unpack_audio(out[1])
        return v, a
