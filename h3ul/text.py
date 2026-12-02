"""Prompt conditioning: Qwen3-VL-4B text layers (MLX) + ClipProj into the 32B's 5120-d space.

H3 tokenization is raw prompt text, no chat template, no special tokens (ComfyUI text_encoders/minimax.py).
ClipProj (github.com/nicolab28/ComfyUI-ClipProj, MIT) reads the 4B's hidden state *before* layer ``tap``
(24 of 36, no final norm) and maps it: cond = mlp((h - mean_in) / std_in) * std_out + mean_out, then
replaces token 0 (attention sink) with the measured ``sink_out`` vector.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
from mlx import nn
from tokenizers import Tokenizer


class QuantLinear:
    def __init__(self, w, s, b, bits, group):
        self.w, self.s, self.b, self.bits, self.group = w, s, b, bits, group

    def __call__(self, x):
        return mx.quantized_matmul(x, self.w, self.s, self.b, transpose=True, group_size=self.group, bits=self.bits)


class Qwen3TextTap:
    """Qwen3-VL text stack truncated at ``tap`` layers; returns the pre-layer-``tap`` hidden state."""

    def __init__(self, pkg: Path):
        meta = json.loads((pkg / "text_meta.json").read_text())
        self.cfg = meta["config"]
        self.tap = int(meta["tap"])
        self.bits, self.group = int(meta["bits"]), int(meta["group"])
        W = mx.load(str(pkg / "text_encoder.safetensors"))
        self.W = W
        g = lambda n: W[n]  # noqa: E731
        self.layers = []
        for i in range(self.tap):
            p = f"layers.{i}."
            L = {"ln1": g(p + "input_layernorm.weight"), "ln2": g(p + "post_attention_layernorm.weight"),
                 "qn": g(p + "self_attn.q_norm.weight"), "kn": g(p + "self_attn.k_norm.weight")}
            for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                      "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                L[n] = QuantLinear(g(p + n + ".weight"), g(p + n + ".scales"), g(p + n + ".biases"),
                                   self.bits, self.group)
            self.layers.append(L)
        self.emb = (g("embed_tokens.weight"), g("embed_tokens.scales"), g("embed_tokens.biases"))

    def embed(self, ids: mx.array) -> mx.array:
        w, s, b = (mx.take(a, ids, axis=0) for a in self.emb)
        return mx.dequantize(w, s, b, group_size=self.group, bits=self.bits).astype(mx.bfloat16)

    def __call__(self, ids: list[int]) -> mx.array:
        c = self.cfg
        hd, nh, nkv, eps = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"], c["rms_norm_eps"]
        S = len(ids)
        x = self.embed(mx.array(ids, dtype=mx.int32))
        inv = 1.0 / (c["rope_theta"] ** (mx.arange(0, hd, 2, dtype=mx.float32) / hd))
        ang = mx.arange(S, dtype=mx.float32)[:, None] * inv[None]
        cos = mx.concatenate([mx.cos(ang)] * 2, axis=-1)[:, None, :]
        sin = mx.concatenate([mx.sin(ang)] * 2, axis=-1)[:, None, :]

        def rope(t):
            h = hd // 2
            rot = mx.concatenate([-t[..., h:], t[..., :h]], axis=-1)
            return (t.astype(mx.float32) * cos + rot.astype(mx.float32) * sin).astype(t.dtype)

        mask = mx.triu(mx.full((S, S), -1e9, dtype=mx.float32), k=1).astype(mx.bfloat16)
        for L in self.layers:
            h = mx.fast.rms_norm(x, L["ln1"].astype(x.dtype), eps)
            q = L["self_attn.q_proj"](h).reshape(S, nh, hd)
            k = L["self_attn.k_proj"](h).reshape(S, nkv, hd)
            v = L["self_attn.v_proj"](h).reshape(S, nkv, hd)
            q = rope(mx.fast.rms_norm(q, L["qn"].astype(q.dtype), eps))
            k = rope(mx.fast.rms_norm(k, L["kn"].astype(k.dtype), eps))
            o = mx.fast.scaled_dot_product_attention(
                q.transpose(1, 0, 2)[None], k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None],
                scale=1.0 / math.sqrt(hd), mask=mask)
            x = x + L["self_attn.o_proj"](o[0].transpose(1, 0, 2).reshape(S, nh * hd))
            h = mx.fast.rms_norm(x, L["ln2"].astype(x.dtype), eps)
            x = x + L["mlp.down_proj"](nn.silu(L["mlp.gate_proj"](h)) * L["mlp.up_proj"](h))
            mx.eval(x)
        return x  # [S, 2560], hidden state entering layer `tap`


class ClipProj:
    def __init__(self, path: Path):
        P = mx.load(str(path))
        self.P = {k: v for k, v in P.items()}
        self.layers = sorted({int(k.split(".")[1]) for k in P if k.startswith("mlp.")})

    def __call__(self, h: mx.array) -> mx.array:
        P = self.P
        h = h.astype(mx.float32)
        xn = (h - P["mean_in"].astype(mx.float32)) / P["std_in"].astype(mx.float32)
        y = xn @ P["W"].astype(mx.float32) if "W" in P else None
        if self.layers:
            td = P[f"mlp.{self.layers[0]}.weight"].dtype
            r = xn.astype(td)
            for n, i in enumerate(self.layers):
                r = r @ P[f"mlp.{i}.weight"].T + P[f"mlp.{i}.bias"]
                if n < len(self.layers) - 1:
                    r = nn.gelu(r)
            r = r.astype(mx.float32)
            y = r if y is None else y + r
        cond = y * P["std_out"].astype(mx.float32) + P["mean_out"].astype(mx.float32)
        if "sink_out" in P and cond.shape[0] > 0:
            cond = mx.concatenate([P["sink_out"].astype(mx.float32).reshape(1, -1), cond[1:]], axis=0)
        return cond


class PromptEncoder:
    def __init__(self, pkg: Path):
        self.pkg = Path(pkg)
        self.tok = None
        self.model = None
        self.proj = None

    def load(self):
        if self.model is None:
            self.model = Qwen3TextTap(self.pkg)
            self.proj = ClipProj(self.pkg / "clipproj.safetensors")

    def unload(self):
        self.model = self.proj = None
        mx.clear_cache()

    def tokenize(self, prompt: str) -> list[int]:
        if self.tok is None:
            self.tok = Tokenizer.from_file(str(self.pkg / "tokenizer.json"))
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        return ids or [151643]

    def __call__(self, prompt: str) -> mx.array:
        self.load()
        h = self.model(self.tokenize(prompt))
        cond = self.proj(h)
        mx.eval(cond)
        return cond  # [L, 5120] float32
