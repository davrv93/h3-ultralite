"""Shape/flow test of the MLX DiT with tiny synthetic weights (no download needed)."""
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h3ul import dit as D

D.HIDDEN, D.HEADS, D.HEAD_DIM, D.FFN = 64, 2, 128, 96
H, I = D.HIDDEN, D.HEADS * D.HEAD_DIM

class FakeStore:
    dtype = mx.float32
    bytes_read = 0
    def __init__(self, nblocks=3):
        rnd = lambda *s: mx.random.normal(s) * 0.05
        T = {"adaln_t_table": rnd(1025, 8), "rope.inv_freq": mx.array(1.0 / (10000 ** (np.arange(0, 32, 2) / 32)), dtype=mx.float32),
             "video_patch_proj.weight": rnd(H, 96), "video_patch_proj.bias": rnd(H), "audio_patch_proj.weight": rnd(H, 32),
             "audio_patch_proj.bias": rnd(H), "condition_proj.weight": rnd(H, 5120), "condition_proj.bias": rnd(H),
             "token_refiner.final_norm.weight": mx.ones(H), "final_layer.norm.weight": mx.ones(H),
             "final_layer.adaln_proj.linear.weight": rnd(2 * H, 8), "final_layer.adaln_proj.linear.bias": rnd(2 * H),
             "final_layer.video_out.weight": rnd(96, H), "final_layer.video_out.bias": rnd(96),
             "final_layer.audio_out.weight": rnd(32, H), "final_layer.audio_out.bias": rnd(32)}
        for pre, n in (("blocks", nblocks), ("token_refiner.blocks", 2)):
            for i in range(n):
                p = f"{pre}.{i}."
                T.update({p + "norm1.weight": mx.ones(H), p + "norm2.weight": mx.ones(H), p + "attn.q_norm.weight": mx.ones(D.HEAD_DIM),
                          p + "attn.k_norm.weight": mx.ones(D.HEAD_DIM), p + "attn.qkv_proj.weight": rnd(3 * I, H),
                          p + "attn.out_proj.weight": rnd(H, I), p + "mlp.fc1.weight": rnd(2 * D.FFN, H), p + "mlp.fc2.weight": rnd(H, D.FFN)})
                if pre == "blocks":
                    T[p + "adaln_proj.linear.weight"] = rnd(18 * H, 8); T[p + "adaln_proj.linear.bias"] = rnd(18 * H)
        self.T = T
        self.f = type("F", (), {"tensors": {k: None for k in T}})()
    def get(self, n): return self.T[n]
    def linear(self, n, x): return x @ self.T[n].T
    def prefetch(self, names): pass

m = D.H3DiT(FakeStore())
L = 7
text = m.refine_text(mx.random.normal((L, 5120)))
lay = D.Layout(L, 7, 16, 16, 37)
v, a = m(mx.random.normal((24, 7, 16, 16)), mx.random.normal((32, 2, 37)), text, lay, 0.9, 0.7, modulation_cache={})
mx.eval(v, a)
print("seq", lay.seq_len, "segments", lay.segments, "video", v.shape, "audio", a.shape)
assert v.shape == (24, 7, 16, 16) and a.shape == (32, 2, 37)
# round trips
x = mx.random.normal((24, 7, 16, 16)); assert mx.allclose(D.unpatchify_video(D.patchify_video(x), 7, 8, 8), x)
y = mx.random.normal((32, 2, 37)); assert mx.allclose(D.unpack_audio(D.pack_audio(y)), y)
print("positions sample:", lay.positions[[0, L, L + 37, L + 74, L + 74 + 64]].tolist())
print("OK")
