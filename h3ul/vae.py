"""Video and audio VAE decoders (MLX implementations vendored from mlx-gen, MIT) fed with ComfyUI-named
weights. Name/layout translation was validated row by row against the official diffusers checkpoint:

- video ``attn.to_qkv`` is interleaved per head: [32 heads, (q, k, v), 64] rows;
- video ``ff.w1`` is [gate ; value] while diffusers' SwiGLU is [value ; gate];
- audio convs arrive with torch weight-norm already folded.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from .mlxgen.h3_audio_vae import H3AudioVAE
from .mlxgen.h3_video_vae import H3VideoVAE

PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


def _kwargs(cls, config: dict) -> dict:
    names = cls.__init__.__code__.co_varnames[1:cls.__init__.__code__.co_argcount]
    kw = {k: config[k] for k in names if k in config}
    for k, v in list(kw.items()):
        if isinstance(v, list) and k not in ("latents_mean", "latents_std"):
            kw[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v)
    return kw


def _strip(module: nn.Module, names):
    for n in names:
        module[n] = nn.Module()  # drop encoder-side submodules before their lazy init is ever evaluated


def video_state_from_comfy(w: dict[str, mx.array], heads: int = 32, head_dim: int = 64) -> dict[str, mx.array]:
    out = {}
    for k, v in w.items():
        if k.startswith("decoder.mask_token") or k.startswith(("encoder.", "quant_conv.", "latents_")):
            continue
        if k.startswith("decoder.x_embedder."):
            out[k.replace("x_embedder", "proj_in")] = v
        elif ".attn.to_qkv." in k:
            base = k.split(".attn.to_qkv.")[0] + ".attn."
            kind = k.rsplit(".", 1)[1]
            t = v.reshape(heads, 3, head_dim, *v.shape[1:])
            for i, n in enumerate(("to_q", "to_k", "to_v")):
                out[f"{base}{n}.{kind}"] = t[:, i].reshape(heads * head_dim, *v.shape[1:])
        elif ".attn.to_out." in k:
            out[k.replace(".attn.to_out.", ".attn.to_out.0.")] = v
        elif ".ff.w1." in k:
            gate, value = mx.split(v, 2, axis=0)
            out[k.replace(".ff.w1.", ".ff.net.0.proj.")] = mx.concatenate([value, gate], axis=0)
        elif ".ff.w2." in k:
            out[k.replace(".ff.w2.", ".ff.net.2.")] = v
        elif v.ndim == 5:
            out[k] = v.transpose(0, 2, 3, 4, 1)
        else:
            out[k] = v
    return out


def audio_state_from_comfy(w: dict[str, mx.array]) -> dict[str, mx.array]:
    out = {}
    for k, v in w.items():
        if not k.startswith(("decoder.", "dec_in_proj.")):
            continue
        if v.ndim == 3 and k.endswith(".weight") and "filter" not in k:
            v = v.transpose(1, 2, 0) if k.startswith("decoder.ups.") else v.transpose(0, 2, 1)
        out[k] = v
    return out


def _quant_pred(path, m):
    return isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0 and "transformer_blocks" in path


def compact_video_decoder(src: Path, config_path: Path, dst: Path, bits: int = 8) -> dict:
    """Write the decoder already mapped and with its transformer linears quantized (storage reduction)."""
    vd = VideoDecoder(src, config_path, dtype=mx.bfloat16, quant_bits=bits)
    flat = dict(tree_flatten(vd.vae.decoder.parameters()))
    out = {f"decoder.{k}": v for k, v in flat.items()}
    out.update({f"post_quant_conv.{k}": v for k, v in tree_flatten(vd.vae.post_quant_conv.parameters())})
    mx.save_safetensors(str(dst), out)
    Path(dst).with_suffix(".json").write_text(json.dumps({"bits": bits, "group": 64, "source": str(src)}))
    return {"bytes": Path(dst).stat().st_size, "tensors": len(out)}


class VideoDecoder:
    def __init__(self, weights_path: Path, config_path: Path, dtype=mx.bfloat16, quant_bits: int | None = None,
                 tile: int = 256):
        cfg = json.loads(Path(config_path).read_text())
        self.vae = H3VideoVAE(**_kwargs(H3VideoVAE, cfg))
        _strip(self.vae, ["encoder", "quant_conv"])
        w = mx.load(str(weights_path))
        prequant = any(k.endswith(".scales") for k in w)
        if prequant:  # compact file written by compact_video_decoder(): already mapped and 8-bit
            bits = int(json.loads(Path(weights_path).with_suffix(".json").read_text())["bits"])
            nn.quantize(self.vae.decoder, group_size=64, bits=bits, class_predicate=_quant_pred)
            st = {k: (v.astype(dtype) if v.dtype in (mx.float16, mx.float32) and not k.endswith((".scales", ".biases"))
                      else v) for k, v in w.items()}
            self.vae.update(tree_unflatten(list(st.items())))
        else:
            st = {k: v.astype(dtype) for k, v in video_state_from_comfy(w).items()}
            del w
            self.vae.update(tree_unflatten(list(st.items())))
            if quant_bits:
                nn.quantize(self.vae.decoder, group_size=64, bits=quant_bits, class_predicate=_quant_pred)
        self.vae.tile_sample_min_height = self.vae.tile_sample_min_width = tile
        mx.eval(self.vae.decoder.parameters(), self.vae.post_quant_conv.parameters())
        self.mean = mx.array(cfg["latents_mean"], dtype=mx.float32).reshape(1, -1, 1, 1, 1)
        self.std = mx.array(cfg["latents_std"], dtype=mx.float32).reshape(1, -1, 1, 1, 1)
        self.dtype = dtype

    def nbytes(self) -> int:
        return sum(v.nbytes for _, v in tree_flatten(self.vae.decoder.parameters()))

    def __call__(self, latents: mx.array) -> mx.array:
        """Normalized [24, T, H, W] latents -> uint8 frames [F, H*16, W*16, 3]."""
        z = latents[None].astype(mx.float32) * self.std + self.mean
        px = self.vae.decode(z.astype(self.dtype)).astype(mx.float32)  # (1, 3, F, H, W)
        px = px * mx.array(PIXEL_STD).reshape(1, 3, 1, 1, 1) + mx.array(PIXEL_MEAN).reshape(1, 3, 1, 1, 1)
        px = mx.clip(px * 255.0 + 0.5, 0, 255).astype(mx.uint8)[0].transpose(1, 2, 3, 0)
        mx.eval(px)
        return px


class AudioDecoder:
    def __init__(self, weights_path: Path, config_path: Path):
        cfg = json.loads(Path(config_path).read_text())
        self.vae = H3AudioVAE(**_kwargs(H3AudioVAE, cfg))
        _strip(self.vae, ["encoder", "pre_block", "mean_proj", "logs_proj"])
        w = mx.load(str(weights_path))
        st = {k: v.astype(mx.float32) for k, v in audio_state_from_comfy(w).items()}
        self.vae.update(tree_unflatten(list(st.items())))
        mx.eval(self.vae.decoder.parameters(), self.vae.dec_in_proj.parameters())
        self.mean = mx.array(cfg["latents_mean"], dtype=mx.float32).reshape(1, -1, 1)
        self.std = mx.array(cfg["latents_std"], dtype=mx.float32).reshape(1, -1, 1)
        self.sample_rate = int(cfg.get("sampling_rate", 32000))

    def __call__(self, latents: mx.array) -> mx.array:
        """[32, 2, Ta] latents -> stereo waveform [2, samples] in [-1, 1]."""
        z = latents.transpose(1, 0, 2).astype(mx.float32) * self.std + self.mean  # (2, 32, Ta)
        wav = self.vae.decode(z)[:, 0, :]
        mx.eval(wav)
        return wav
