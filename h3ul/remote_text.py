"""Experimental: run the Qwen3-VL-4B text layers straight from the remote fp8 safetensors.

Layer-by-layer streaming over HTTP Range with an on-disk LRU block cache (2/4/8 GB), asynchronous
prefetch of layer i+1 while layer i computes (double buffering), and fp8 -> bf16 dequantization on
demand. Nothing of the encoder is stored except what the cache keeps. Before running, the bytes that
are not already cached are counted and the run is refused if they exceed the budget.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from .fetch import CHRIS, TAP, TE_FILE, st_array, url
from .remote import BLOCK, TRAFFIC, BlockCache, RemoteSafetensors

LAYER_KEYS = ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
              "self_attn.k_norm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
              "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
              "mlp.down_proj.weight")


class RemoteQwenTap:
    def __init__(self, cache_dir: Path, cache_gb: float, cfg: dict):
        self.cache = BlockCache(cache_dir, int(cache_gb * 1e9))
        self.st = RemoteSafetensors(url(CHRIS, TE_FILE), cache=self.cache)
        self.cfg = cfg

    def _names(self, i):
        out = []
        for k in LAYER_KEYS:
            n = f"model.layers.{i}.{k}"
            out.append(n)
            if n + "_scale" in self.st.tensors:
                out.append(n + "_scale")
        return out

    def uncached_bytes(self) -> int:
        """Bytes a full encode would fetch now (blocks not in the cache)."""
        need = set()
        names = ["model.embed_tokens.weight"] + [n for i in range(TAP) for n in self._names(i)]
        for n in names:
            a, b = self.st.tensors[n]["data_offsets"]
            s, e = self.st.data_start + a, self.st.data_start + b
            for blk in range(s // BLOCK, (e - 1) // BLOCK + 1):
                if BlockCache.key(self.st.url, blk) not in self.cache.lru:
                    need.add(blk)
        return len(need) * BLOCK

    def _layer(self, i):
        W = {}
        for k in LAYER_KEYS:
            n = f"model.layers.{i}.{k}"
            a = st_array(self.st, n)
            if n + "_scale" in self.st.tensors:
                a = a * float(st_array(self.st, n + "_scale"))
            W[k] = mx.array(a, dtype=mx.bfloat16)
        return W

    def _prefetch(self, i):
        if i < TAP:
            for n in self._names(i):
                self.st.prefetch(n)

    def __call__(self, ids: list[int], budget_bytes: int) -> tuple[mx.array, dict]:
        need = self.uncached_bytes()
        if need > budget_bytes:
            raise RuntimeError(f"remote text encode needs {need/2**30:.2f} GiB of new traffic "
                               f"(budget {budget_bytes/2**30:.2f} GiB); refused")
        t0, net0 = time.time(), TRAFFIC.bytes
        c = self.cfg
        hd, nh, nkv, eps = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"], c["rms_norm_eps"]
        S = len(ids)
        # only the embedding rows that the prompt uses are read (per-row Range reads)
        t = self.st.tensors["model.embed_tokens.weight"]
        hid = t["shape"][1]
        rows = []
        for tok in ids:
            off = self.st.data_start + t["data_offsets"][0] + tok * hid * 2
            u = np.frombuffer(self.st.file.read(off, hid * 2), np.uint16).astype(np.uint32) << 16
            rows.append(u.view(np.float32))
        x = mx.array(np.stack(rows), dtype=mx.bfloat16)
        inv = 1.0 / (c["rope_theta"] ** (mx.arange(0, hd, 2, dtype=mx.float32) / hd))
        ang = mx.arange(S, dtype=mx.float32)[:, None] * inv[None]
        cos = mx.concatenate([mx.cos(ang)] * 2, axis=-1)[:, None, :]
        sin = mx.concatenate([mx.sin(ang)] * 2, axis=-1)[:, None, :]

        def rope(v):
            h = hd // 2
            r = mx.concatenate([-v[..., h:], v[..., :h]], axis=-1)
            return (v.astype(mx.float32) * cos + r.astype(mx.float32) * sin).astype(v.dtype)

        mask = mx.triu(mx.full((S, S), -1e9, dtype=mx.float32), k=1).astype(mx.bfloat16)
        self._prefetch(0)
        layer_s = []
        for i in range(TAP):
            ts = time.time()
            W = self._layer(i)
            self._prefetch(i + 1)  # double buffering: next layer downloads while this one computes
            h = mx.fast.rms_norm(x, W["input_layernorm.weight"], eps)
            q = (h @ W["self_attn.q_proj.weight"].T).reshape(S, nh, hd)
            k = (h @ W["self_attn.k_proj.weight"].T).reshape(S, nkv, hd)
            v = (h @ W["self_attn.v_proj.weight"].T).reshape(S, nkv, hd)
            q = rope(mx.fast.rms_norm(q, W["self_attn.q_norm.weight"], eps))
            k = rope(mx.fast.rms_norm(k, W["self_attn.k_norm.weight"], eps))
            o = mx.fast.scaled_dot_product_attention(q.transpose(1, 0, 2)[None], k.transpose(1, 0, 2)[None],
                                                     v.transpose(1, 0, 2)[None], scale=1 / math.sqrt(hd), mask=mask)
            x = x + o[0].transpose(1, 0, 2).reshape(S, nh * hd) @ W["self_attn.o_proj.weight"].T
            h = mx.fast.rms_norm(x, W["post_attention_layernorm.weight"], eps)
            x = x + (nn.silu(h @ W["mlp.gate_proj.weight"].T) * (h @ W["mlp.up_proj.weight"].T)) @ W["mlp.down_proj.weight"].T
            mx.eval(x)
            del W
            layer_s.append(time.time() - ts)
        self.cache.flush()
        return x, {"seconds": time.time() - t0, "network_bytes": TRAFFIC.bytes - net0, "layer_seconds": layer_s,
                   "cache": self.cache.stats(), "estimated_new_bytes": need}
