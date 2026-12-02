"""GGUF reading (local mmap or remote Range) and on-GPU dequantization with MLX.

Supported tensor types: F32, F16, BF16, Q8_0, Q4_K, Q3_K. The K-quant kernels follow ggml's layouts
(validated against gguf-py's numpy reference in tests/test_gguf.py).

GGUF stores a 2-D tensor with ``ne = [ne0, ne1]``; in row-major terms it is ``[ne1, ne0]`` and blocks
run along ``ne0``. For a Linear layer that is ``[out_features, in_features]``, the MLX/PyTorch layout.
"""

from __future__ import annotations

import mmap
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 19: "IQ1_S", 29: "IQ1_M", 30: "BF16"}
# type -> (elements per block, bytes per block)
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q2_K": (256, 84),
         "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210)}
SUPPORTED = {"F32", "F16", "BF16", "Q8_0", "Q3_K", "Q4_K"}


class _Reader:
    def __init__(self, read_fn):
        self.read_fn, self.pos = read_fn, 0

    def rd(self, n):
        b = self.read_fn(self.pos, n)
        self.pos += n
        return b

    def u32(self):
        return struct.unpack("<I", self.rd(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.rd(8))[0]

    def s(self):
        return self.rd(self.u64()).decode("utf-8", "replace")

    def val(self, t):
        f = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if t in f:
            return struct.unpack(f[t], self.rd(struct.calcsize(f[t])))[0]
        if t == 8:
            return self.s()
        if t == 9:
            et, n = self.u32(), self.u64()
            return [self.val(et) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {t}")


def parse_header(read_fn) -> dict:
    """``read_fn(offset, n) -> bytes``. Returns metadata, tensor infos and absolute data offsets."""
    r = _Reader(read_fn)
    if r.rd(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version, n_tensors, n_kv = r.u32(), r.u64(), r.u64()
    meta = {}
    for _ in range(n_kv):
        k = r.s()
        meta[k] = r.val(r.u32())
    infos = []
    for _ in range(n_tensors):
        name = r.s()
        nd = r.u32()
        ne = [r.u64() for _ in range(nd)]
        typ = TYPES.get(r.u32(), "?")
        off = r.u64()
        infos.append((name, ne, typ, off))
    align = int(meta.get("general.alignment", 32))
    data_start = (r.pos + align - 1) // align * align
    tensors = {}
    for name, ne, typ, off in infos:
        n_el = 1
        for d in ne:
            n_el *= d
        be, bb = BLOCK.get(typ, (1, 0))
        tensors[name] = {"ne": ne, "type": typ, "offset": data_start + off, "nbytes": n_el // be * bb,
                         "shape": list(reversed(ne))}
    return {"version": version, "meta": meta, "tensors": tensors, "data_start": data_start}


class _BufferedReadFn:
    """Turns a ranged reader into a sequential-friendly one for header parsing (few large reads)."""

    def __init__(self, raw_read, chunk=8 << 20):
        self.raw_read, self.chunk, self.buf, self.base = raw_read, chunk, b"", 0

    def __call__(self, off, n):
        while off + n > self.base + len(self.buf):
            self.buf += self.raw_read(self.base + len(self.buf), self.chunk)
        return self.buf[off - self.base: off - self.base + n]


class GGUFFile:
    """Local GGUF opened with mmap: tensor bytes are paged in lazily (SSD streaming)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.fh = open(self.path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.header = parse_header(lambda off, n: self.mm[off:off + n])
        self.tensors = self.header["tensors"]

    def raw(self, name: str) -> memoryview:
        t = self.tensors[name]
        return memoryview(self.mm)[t["offset"]: t["offset"] + t["nbytes"]]

    def array_u8(self, name: str) -> mx.array:
        return mx.array(np.frombuffer(self.raw(name), dtype=np.uint8))

    def advise_willneed(self, name: str) -> None:
        t = self.tensors[name]
        try:
            page = mmap.PAGESIZE
            start = t["offset"] // page * page
            self.mm.madvise(mmap.MADV_WILLNEED, start, t["offset"] + t["nbytes"] - start)
        except (AttributeError, ValueError, OSError):
            pass


# ---------------------------------------------------------------- dequantization (MLX, on GPU)

def _u8_shift(x: mx.array, shifts, shape) -> mx.array:
    return mx.right_shift(x, mx.array(shifts, dtype=mx.uint8).reshape(shape))


def dequant_q3_k(raw: mx.array, n_el: int, dtype=mx.bfloat16) -> mx.array:
    nb = n_el // 256
    b = raw.reshape(nb, 110)
    hmask, qs, sc, d = b[:, :32], b[:, 32:96], b[:, 96:108], b[:, 108:110]
    d = mx.view(d, mx.float16).astype(mx.float32).reshape(nb, 1)
    lsc = _u8_shift(sc[:, :8].reshape(nb, 1, 8), [0, 4], (1, 2, 1)).reshape(nb, 16)
    hsc = _u8_shift(sc[:, 8:].reshape(nb, 1, 4), [0, 2, 4, 6], (1, 4, 1)).reshape(nb, 16)
    scales = mx.bitwise_or(mx.bitwise_and(lsc, 0x0F), mx.left_shift(mx.bitwise_and(hsc, 0x03), 4))
    scales = scales.astype(mx.float32) - 32.0
    dl = (d * scales).reshape(nb, 16, 1)
    ql = _u8_shift(qs.reshape(nb, 2, 1, 32), [0, 2, 4, 6], (1, 1, 4, 1))
    ql = mx.bitwise_and(ql.reshape(nb, 16, 16), 3).astype(mx.float32)
    qh = _u8_shift(hmask.reshape(nb, 1, 1, 32), list(range(8)), (1, 1, 8, 1))
    qh = mx.bitwise_and(qh.reshape(nb, 16, 16), 1).astype(mx.float32)
    q = ql - (1.0 - qh) * 4.0
    return (dl * q).reshape(n_el).astype(dtype)


def dequant_q4_k(raw: mx.array, n_el: int, dtype=mx.bfloat16) -> mx.array:
    nb = n_el // 256
    b = raw.reshape(nb, 144)
    d = mx.view(b[:, 0:2], mx.float16).astype(mx.float32).reshape(nb, 1)
    dmin = mx.view(b[:, 2:4], mx.float16).astype(mx.float32).reshape(nb, 1)
    s = b[:, 4:16]
    qs = b[:, 16:144]
    # get_scale_min_k4: j<4 -> sc=q[j]&63, m=q[j+4]&63 ; j>=4 -> sc=(q[j+4]&15)|((q[j-4]>>6)<<4), m=(q[j+4]>>4)|((q[j]>>6)<<4)
    s0, s1, s2 = s[:, 0:4], s[:, 4:8], s[:, 8:12]
    sc_lo = mx.bitwise_and(s0, 63)
    m_lo = mx.bitwise_and(s1, 63)
    sc_hi = mx.bitwise_or(mx.bitwise_and(s2, 15), mx.left_shift(mx.right_shift(s0, 6), 4))
    m_hi = mx.bitwise_or(mx.right_shift(s2, 4), mx.left_shift(mx.right_shift(s1, 6), 4))
    sc = mx.concatenate([sc_lo, sc_hi], axis=1).astype(mx.float32)  # (nb, 8)
    mn = mx.concatenate([m_lo, m_hi], axis=1).astype(mx.float32)
    dl = (d * sc).reshape(nb, 8, 1)
    ml = (dmin * mn).reshape(nb, 8, 1)
    q = qs.reshape(nb, 4, 1, 32)
    q = mx.concatenate([mx.bitwise_and(q, 15), mx.right_shift(q, 4)], axis=2)  # (nb, 4, 2, 32)
    q = q.reshape(nb, 8, 32).astype(mx.float32)
    return (dl * q - ml).reshape(n_el).astype(dtype)


def dequant_q8_0(raw: mx.array, n_el: int, dtype=mx.bfloat16) -> mx.array:
    nb = n_el // 32
    b = raw.reshape(nb, 34)
    d = mx.view(b[:, 0:2], mx.float16).astype(mx.float32)
    q = mx.view(b[:, 2:34], mx.int8).astype(mx.float32)
    return (d * q).reshape(n_el).astype(dtype)


def dequantize(raw: mx.array, typ: str, shape: list[int], dtype=mx.bfloat16) -> mx.array:
    n_el = 1
    for d in shape:
        n_el *= d
    if typ == "Q3_K":
        out = dequant_q3_k(raw, n_el, dtype)
    elif typ == "Q4_K":
        out = dequant_q4_k(raw, n_el, dtype)
    elif typ == "Q8_0":
        out = dequant_q8_0(raw, n_el, dtype)
    elif typ == "F16":
        out = mx.view(raw, mx.float16).astype(dtype)
    elif typ == "BF16":
        out = mx.view(raw, mx.bfloat16).astype(dtype)
    elif typ == "F32":
        out = mx.view(raw, mx.float32).astype(dtype)
    else:
        raise NotImplementedError(f"GGUF type {typ} is not supported (supported: {sorted(SUPPORTED)})")
    return out.reshape(shape)


# ---------------------------------------------------------------- fused Metal kernels

_Q3K_SRC = """
    uint e = thread_position_in_grid.x;
    if (e >= n_el) return;
    uint b = e >> 8;
    uint i = e & 255;
    uint h = i >> 7, j = (i & 127) >> 5, s = (i & 31) >> 4, l = i & 15;
    const device uint8_t* blk = raw + b * 110;
    uint low2 = (blk[32 + 32 * h + 16 * s + l] >> (2 * j)) & 3;
    uint hbit = (blk[16 * s + l] >> (4 * h + j)) & 1;
    float q = float(low2) - (hbit ? 0.0f : 4.0f);
    uint is = 8 * h + 2 * j + s;
    uint lsc = (blk[96 + (is & 7)] >> (4 * (is >> 3))) & 15;
    uint hsc = (blk[104 + (is & 3)] >> (2 * (is >> 2))) & 3;
    float sc = float(int(lsc | (hsc << 4)) - 32);
    half d = as_type<half>(ushort(ushort(blk[108]) | (ushort(blk[109]) << 8)));
    out[e] = T(float(d) * sc * q);
"""

_Q4K_SRC = """
    uint e = thread_position_in_grid.x;
    if (e >= n_el) return;
    uint b = e >> 8;
    uint i = e & 255;
    const device uint8_t* blk = raw + b * 144;
    half d = as_type<half>(ushort(ushort(blk[0]) | (ushort(blk[1]) << 8)));
    half dmin = as_type<half>(ushort(ushort(blk[2]) | (ushort(blk[3]) << 8)));
    const device uint8_t* s = blk + 4;
    uint j = i >> 6, hi = (i >> 5) & 1, l = i & 31;
    uint sb = 2 * j + hi;
    uint sc, mn;
    if (sb < 4) { sc = s[sb] & 63; mn = s[sb + 4] & 63; }
    else { sc = (s[sb + 4] & 15) | ((s[sb - 4] >> 6) << 4); mn = (s[sb + 4] >> 4) | ((s[sb] >> 6) << 4); }
    uint q = blk[16 + 32 * j + l];
    q = hi ? (q >> 4) : (q & 15);
    out[e] = T(float(d) * float(sc) * float(q) - float(dmin) * float(mn));
"""

_KERNELS = {}


def _kernel(kind):
    if kind not in _KERNELS:
        src = _Q3K_SRC if kind == "Q3_K" else _Q4K_SRC
        _KERNELS[kind] = mx.fast.metal_kernel(name=f"dequant_{kind.lower()}", input_names=["raw", "n_el"],
                                              output_names=["out"], source=src)
    return _KERNELS[kind]


def dequantize_fast(raw: mx.array, typ: str, shape: list[int], dtype=mx.bfloat16) -> mx.array:
    """One fused Metal kernel per tensor for Q3_K/Q4_K; other types fall back to ``dequantize``."""
    if typ not in ("Q3_K", "Q4_K"):
        return dequantize(raw, typ, shape, dtype)
    n_el = 1
    for d in shape:
        n_el *= d
    out = _kernel(typ)(inputs=[raw, mx.array(n_el, dtype=mx.uint32)], template=[("T", dtype)],
                       grid=(n_el, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(n_el,)], output_dtypes=[dtype])[0]
    return out.reshape(shape)
