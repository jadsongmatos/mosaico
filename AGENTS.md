# AGENTS.md — mosaico

## Run

```bash
conda run -n mosaico python photomosaic.py
```

Requires the `mosaico` conda env (Python 3.11). No other entrypoints.

## Setup (one-time)

```bash
conda create -n mosaico python=3.11 -y
conda run -n mosaico pip install pillow numpy torch torchvision transformers tqdm pillow-heif
```

PyTorch must be installed with CUDA support (the script auto-detects GPU). First run downloads `facebook/dinov2-large` (~1.3 GB) from Hugging Face.

## Project structure

- `photomosaic.py` — single-file pipeline, all logic lives here
- `alvo.jpg` (or `.png`/`.jpeg`) — target image, auto-detected by `find_target()`
- `paleta/` — tile images (supports `.jpg`, `.png`, `.heic`, `.webp`, `.bmp`, `.tiff`)
- `mosaic_output.png` — output (~60-75 MB)

## Key design decisions (easy to break)

- **Palette images are center-cropped, never stretched.** `center_crop()` scales to cover the target aspect ratio then crops the center. Do NOT change to `resize()` — that distorts proportions.
- **Piece selection uses greedy global algorithm**, not row-major order. It picks the best (cell, palette) pair across ALL free cells each step. Row-major ordering creates visible top-to-bottom banding patterns.
- **Reuse penalty is multiplicative**: each use halves the weight (`REUSE_PENALTY=0.5`). With 1512 cells and ~219 palette images, the penalty may feel weak (max reuse ~100×). Lower `REUSE_PENALTY` (e.g. 0.3) for more diversity.
- **Color weight (0.55) > semantic weight (0.45)**. CIE-Lab color distance + DINOv2 cosine similarity. Adjust `WEIGHT_COLOR`/`WEIGHT_SEMANTIC` to trade color fidelity for structural matching.

## Tuning constants (all in `photomosaic.py` top section)

| Constant | Default | Effect |
|---|---|---|
| `GRID_COLS` / `GRID_ROWS` | 42 / 36 | Total pieces = 1512. Changing these requires updating `PIECE_W`/`PIECE_H` so grid × piece ≥ mosaic size |
| `PIECE_W` / `PIECE_H` | 140 / 229 | Must satisfy: COLS×W ≥ 5870, ROWS×H ≥ 8232 |
| `WEIGHT_COLOR` | 0.55 | Increase for better color matching |
| `WEIGHT_SEMANTIC` | 0.45 | Increase for better structural/visual matching |
| `REUSE_PENALTY` | 0.5 | Lower = stronger diversity enforcement |
| `DINO_MODEL_ID` | `facebook/dinov2-large` | Can swap to `facebook/dinov2-giant` (slower, better) |

## Gotchas

- `pillow-heif` is optional but required for `.HEIC`/`.HEIF` files in `paleta/`. Without it, HEIC files are silently skipped with a warning.
- The DINOv2 model name `facebook/dinov3-vit7b16-pretrain-lvd1689m` does not exist on Hugging Face Hub. The correct equivalent is `facebook/dinov2-large`.
- Output PNG is saved with `optimize=False` for speed. The file is large (~60-75 MB) due to 5870×8232 resolution.
- GPU memory: the model is deleted after embedding extraction (`del dino_model` + `torch.cuda.empty_cache()`) to free VRAM for the mosaic assembly step.
