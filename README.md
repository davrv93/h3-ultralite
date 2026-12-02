# H3 UltraLite

Local MiniMax H3 (video + synchronized stereo audio) on Apple Silicon with MLX/Metal, built to stay
under 15 GB of model storage on a 24 GB M4 Pro. No CUDA, no paid APIs.


## Para alumnos de JMD Learning: instalar con la cuantización del curso

Necesitas una **Mac con chip Apple (M1 o más nuevo) y 16 GB de memoria o más**, unos **15 GB libres** y ffmpeg
(`brew install ffmpeg`). En lugar de bajar 16,4 GB de originales y convertirlos, descargas la cuantización ya hecha
(lector de texto en 8 bits, ClipProj, decodificador de video en 8 bits y decodificador de audio) desde la release
[`cuantizado-v1`](https://github.com/davrv93/h3-ultralite/releases/tag/cuantizado-v1), más el DiT desde Hugging Face.

```bash
git clone https://github.com/davrv93/h3-ultralite.git && cd h3-ultralite
curl -LsSf https://astral.sh/uv/install.sh | sh          # instala uv (si no lo tienes)
~/.local/bin/uv venv --python 3.12 .venv && ~/.local/bin/uv pip install --python .venv -r requirements.txt
./scripts/bajar_cuantizado.sh                              # ~6 GB de la release + 8,1 GB del DiT; se puede reanudar
.venv/bin/python -m h3ul.server --port 8790                # abre http://127.0.0.1:8790
```

Los pesos tienen sus propias licencias (ver `LICENSE`): MiniMax H3 Community License para H3, Apache-2.0 para
Qwen3-VL-4B. Al publicar videos hechos con H3, indica que fueron generados con IA.

## How it gets small

| Part | Source (Hugging Face) | What is taken | Stored |
|---|---|---|---|
| DiT, pruned, LightX2V Turbo 8-step baked in | `ChrisColeTech/minimax-h3-turbo-GGUF` `minimax_h3_fl2va_turbo_Q3_K_M.gguf` | whole file | 8.12 GiB GGUF, read in place |
| Text: Qwen3-VL-4B layers 0–23 + embeddings | same repo, `qwen3vl_4b_fp8_scaled.safetensors` | only the tensors ClipProj needs (tap 24) | MLX 8-bit |
| ClipProj v3.1-mlp (4B → 32B space) | `NicoLab28/ClipProj-MiniMax-H3` | whole file + `sink_out` from v3 | 0.47 GiB |
| Video VAE decoder | same repo, `minimax_h3_video_vae_fp16.safetensors` | decoder only | fp16 (8-bit in RAM) |
| Audio VAE decoder | same repo, `minimax_h3_audio_vae_fp32.safetensors` | decoder only | fp16 |

- The GGUF is never converted: `h3ul/gguf.py` dequantizes Q3_K/Q4_K blocks on the GPU (bit-exact with
  gguf-py) right before each block's matmuls, so storage = the GGUF and RAM ≈ the GGUF.
- AdaLN is the pruned "curve" form: a 1025×8 timestep table and rank-8 projections replace ~26 GB of
  BF16 AdaLN weights.
- Selective downloads read safetensors/GGUF headers over HTTP Range and fetch only the needed tensors.

## Verified against the official checkpoint (row-level cosine)

- DiT `qkv_proj` = [q; k; v] contiguous; `fc1` = [gate; value] (official `ff.net.0.proj` is [value; gate]).
- Video VAE `to_qkv` interleaved per head (32 × [q, k, v] × 64); `ff.w1` = [gate; value].
- `rope.inv_freq` = 1/10000^(2i/32); `input_scale` tensors are activation scales, unused here.

## Use

```bash
./scripts/descargar.sh                          # resumable download (sizes: python -m h3ul.fetch plan)
.venv/bin/python -m h3ul.server --port 8790     # UI + API on http://127.0.0.1:8790
.venv/bin/python -m h3ul.bench --matrix small   # 256x256, ~1 s, 4 and 8 steps
.venv/bin/python -m h3ul.streamplan 6.5         # storage / traffic per profile at a link speed (MB/s)
```

API: `POST /api/generate {prompt,width,height,seconds,steps,seed,dit_mode}` → `{id}`;
`GET /api/jobs/<id>`; `GET /api/status`; `GET /api/plan`; `GET /outputs/<file>.mp4`.

Set `H3UL_MODELS=/Volumes/SSD/h3` to keep the models on an external disk.

## Licenses

Code here: MIT. `h3ul/mlxgen/` is vendored from lpalbou/mlx-gen (MIT, see `LICENSE.mlx-gen`).
DiT/layout/sampling logic follows ComfyUI's `comfy/ldm/minimax` (GPL-3.0 reference, re-implemented).
ClipProj math from nicolab28/ComfyUI-ClipProj (MIT). Model weights: MiniMax H3 Community License;
Qwen3-VL-4B: Apache-2.0. Disclose AI-generated output when publishing (the MP4 carries a comment tag).
