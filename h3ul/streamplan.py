"""Storage / RAM / network estimates for each profile, computed before anything runs.

Network figures assume the link speed measured by ``measure_link`` (or the last measured value) and
count every byte a run would request. Cyclic re-reads (the DiT is read once per step) are modeled for
two cache policies: plain LRU (thrashes when the cache is smaller than the cycle) and pinned (the first
``cache`` bytes stay resident and only the remainder is fetched again each pass).
"""

from __future__ import annotations

import time
from pathlib import Path

GiB = 2**30
# exact byte counts from the remote headers (h3ul.fetch plan)
SIZES = {
    "dit_q3": 8.124 * GiB, "dit_q4": 10.606 * GiB, "dit_q2_unsloth": 6.262 * GiB, "dit_iq1": 3.784 * GiB,
    "text_fp8_tap24": 2.981 * GiB, "text_mlx8": 2.75 * GiB, "clipproj": 0.469 * GiB,
    "vae_dec_fp16": 4.514 * GiB, "vae_dec_q8": 2.45 * GiB, "audio_dec": 0.145 * GiB,
}
DEFAULT_LINK_MB_S = 6.5


def cyclic_traffic(size: float, passes: int, cache: float, policy: str = "pinned") -> float:
    if passes <= 0:
        return 0.0
    if cache >= size:
        return size
    if policy == "lru":
        return size * passes
    return size + (size - cache) * (passes - 1)


def measure_link(url: str, nbytes: int = 8 << 20) -> float:
    from .remote import http_range
    t = time.time()
    http_range(url, 0, nbytes - 1)
    return nbytes / (time.time() - t) / 1e6


def profiles(models: Path | None = None, link_mb_s: float = DEFAULT_LINK_MB_S, steps: int = 8,
             cache_gb: tuple = (2, 4, 8)) -> dict:
    s = SIZES
    link = link_mb_s * 1e6
    out = {"link_mb_s": link_mb_s, "steps": steps, "profiles": []}

    def add(name, target, persistent, traffic_first, traffic_next, note):
        out["profiles"].append({
            "name": name, "target": target, "persistent_gib": persistent / GiB,
            "traffic_first_run_gib": traffic_first / GiB, "traffic_per_new_prompt_gib": traffic_next / GiB,
            "network_minutes_first": traffic_first / link / 60, "network_minutes_next": traffic_next / link / 60,
            "note": note})

    add("Estándar", "<20 GB", s["dit_q4"] + s["text_mlx8"] + s["clipproj"] + s["vae_dec_fp16"] + s["audio_dec"],
        s["dit_q4"] + s["text_fp8_tap24"] + s["clipproj"] + s["vae_dec_fp16"] + 0.29 * GiB, 0,
        "DiT Q4_K_M (lossless to MLX 4-bit g32); everything local after one download")
    add("Avanzado (instalado)", "<15 GB",
        s["dit_q3"] + s["text_mlx8"] + s["clipproj"] + s["vae_dec_q8"] + s["audio_dec"],
        s["dit_q3"] + s["text_fp8_tap24"] + s["clipproj"] + s["vae_dec_fp16"] + 0.29 * GiB, 0,
        "DiT Q3_K_M dequantized per block on the GPU; VAE decoder linears 8-bit")
    for c in cache_gb:
        cache = c * 1e9
        txt = cyclic_traffic(s["text_fp8_tap24"], 2, cache, "lru") - (s["text_fp8_tap24"] if cache < s["text_fp8_tap24"] else 0)
        per_prompt = (s["text_fp8_tap24"] if cache < s["text_fp8_tap24"] else 0) + \
                     (s["vae_dec_fp16"] if cache < s["text_fp8_tap24"] + s["vae_dec_fp16"] else 0)
        add(f"Experimental streaming (caché {c} GB)", "<10 GB",
            s["dit_q3"] + s["clipproj"] + s["audio_dec"] + cache,
            s["text_fp8_tap24"] + s["vae_dec_fp16"], per_prompt,
            "text encoder and video VAE read layer by layer over HTTP Range through the block cache; "
            f"DiT local. {'Cache holds both: later runs are free.' if per_prompt == 0 else 'Cache too small to hold them: each new prompt re-downloads.'}")
        del txt
    for c in cache_gb:
        cache = c * 1e9
        t = cyclic_traffic(s["dit_q3"], steps, cache, "pinned")
        add(f"DiT remoto por pasos (caché {c} GB, no recomendado)", "<10 GB", s["clipproj"] + s["audio_dec"] + cache, t, t,
            "the DiT is re-read every step; only the pinned part of the cache is reused")
    return out


if __name__ == "__main__":
    import json
    import sys
    link = float(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LINK_MB_S
    for p in profiles(link_mb_s=link)["profiles"]:
        print(f"{p['name']:52s} disco {p['persistent_gib']:6.2f} GiB | 1ª vez {p['traffic_first_run_gib']:6.2f} GiB "
              f"({p['network_minutes_first']:6.1f} min) | por prompt nuevo {p['traffic_per_new_prompt_gib']:6.2f} GiB "
              f"({p['network_minutes_next']:6.1f} min)")
