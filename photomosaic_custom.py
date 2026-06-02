#!/usr/bin/env python3
"""
photomosaic_custom.py — Photomosaico com Parâmetros Customizáveis
================================================================
Versão que permite criar mosaicos com controle preciso sobre:
- Tamanho das peças (em relação à imagem alvo)
- Número total de peças

Encaixe exato: a grade é ajustada para que GRID_COLS divida MOSAIC_W
e GRID_ROWS divida MOSAIC_H, garantindo que o mosaico final tenha
exatamente a resolução da imagem alvo — sem crop, sem perda de bordas.

Requisitos:
pip install pillow numpy torch torchvision transformers tqdm pillow-heif

Estrutura de arquivos esperada:
alvo.png ou alvo.jpg — imagem alvo (define resolução de saída)
paleta/ — imagens usadas como peças

Saída:
mosaic_custom.png — photomosaico na resolução exata do alvo

Uso:
python photomosaic_custom.py                      # padrão: peças ~1% do alvo
python photomosaic_custom.py --piece-scale 0.02   # peças 2% do alvo
python photomosaic_custom.py --num-pieces 5000     # ~5000 peças (ajustado ao divisor mais próximo)
python photomosaic_custom.py --piece-scale 0.01 --num-pieces 10000  # num-pieces tem precedência

Exemplos (para alvo 1600×1200):
--piece-scale 0.01: grade 100×100, peças 16×12 px = 10.000 peças (exato)
--piece-scale 0.02: grade 50×50, peças 32×24 px = 2.500 peças (exato)
--num-pieces 5000:  grade 64×75, peças 25×16 px = 4.800 peças (4% desvio)
"""

import os
import math
import warnings
from pathlib import Path
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

warnings.filterwarnings("ignore")

# Registra suporte a HEIC/HEIF no Pillow
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_AVAILABLE = True
except ImportError:
    HEIC_AVAILABLE = False

# Modelo DINOv2 do Hugging Face
DINO_MODEL_ID = "facebook/dinov2-large"

# Ponderação entre similaridade de cor (LAB) e semântica (DINOv2)
WEIGHT_COLOR = 0.55
WEIGHT_SEMANTIC = 0.45

# Fator de penalidade por reutilização (multiplicado ao peso a cada uso)
REUSE_PENALTY = 0.5

# Tamanho do batch para extração de embeddings
EMBED_BATCH = 16

# Dispositivo PyTorch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# UTILITÁRIOS DE COR
# ─────────────────────────────────────────────────────────────────────────────
def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Converte array RGB [0,255] → CIE-Lab usando transformação linear."""
    # Normaliza para [0,1] e aplica correção gama sRGB
    rgb_lin = rgb.astype(np.float32) / 255.0
    mask = rgb_lin > 0.04045
    rgb_lin = np.where(mask, ((rgb_lin + 0.055) / 1.055) ** 2.4, rgb_lin / 12.92)

    # sRGB → XYZ (D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float32)
    xyz = rgb_lin @ M.T  # shape (..., 3)

    # Normaliza pelo iluminante D65
    xyz /= np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)

    # XYZ → Lab
    eps = 0.008856
    kappa = 903.3
    fx = np.where(xyz > eps, xyz ** (1.0 / 3.0), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * fx[..., 1] - 16.0
    a = 500.0 * (fx[..., 0] - fx[..., 1])
    b = 200.0 * (fx[..., 1] - fx[..., 2])
    return np.stack([L, a, b], axis=-1)


def mean_lab(img_rgb: np.ndarray) -> np.ndarray:
    """Retorna a cor média CIE-Lab de uma imagem RGB."""
    lab = rgb_to_lab(img_rgb.reshape(-1, 3))
    return lab.mean(axis=0)


def color_distance(a: np.ndarray, b_matrix: np.ndarray) -> np.ndarray:
    """Distância Euclidiana CIE-Lab entre um vetor `a` e N vetores `b_matrix`."""
    diff = b_matrix - a  # (N, 3)
    dist = np.linalg.norm(diff, axis=1)
    # CIE-Lab: distância máxima ≈ sqrt(100² + 128² + 128²) ≈ 200
    return np.clip(dist / 200.0, 0.0, 1.0)


def nearest_divisor(n: int, target: int) -> int:
    """Retorna o divisor de `n` mais próximo de `target`.

    Garante que n % resultado == 0, permitindo encaixe exato
    (GRID_COLS * PIECE_W == MOSAIC_W sem necessidade de crop).
    """
    target = max(1, min(target, n))
    best = 1
    best_dist = abs(target - 1)
    for d in range(2, n + 1):
        if d * d > n:
            break
        if n % d == 0:
            for cand in (d, n // d):
                dist = abs(target - cand)
                if dist < best_dist:
                    best_dist = dist
                    best = cand
                    if dist == 0:
                        return best
    return best


def center_crop(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Redimensiona mantendo proporção e recorta o centro no tamanho alvo."""
    w, h = img.size
    target_ratio = target_w / target_h
    img_ratio = w / h
    # Escala para cobrir todo o retângulo alvo
    if img_ratio > target_ratio:
        new_h = target_h
        new_w = int(target_h * img_ratio)
    else:
        new_w = target_w
        new_h = int(target_w / img_ratio)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    # Recorta o centro
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return img.crop((left, top, left + target_w, top + target_h))


# ─────────────────────────────────────────────────────────────────────────────
# CARREGAMENTO E PRÉ-PROCESSAMENTO DA PALETA
# ─────────────────────────────────────────────────────────────────────────────
def load_palette(palette_dir: str) -> tuple[list[str], list[np.ndarray]]:
    """Carrega todos os arquivos de imagem em `palette_dir`."""
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
    if HEIC_AVAILABLE:
        supported |= {".heic", ".heif"}
    else:
        print("  [AVISO] pillow-heif não instalado — arquivos .HEIC serão ignorados")
    paths = [
        str(p) for p in sorted(Path(palette_dir).iterdir())
        if p.suffix.lower() in supported
    ]
    if not paths:
        raise FileNotFoundError(f"Nenhuma imagem encontrada em '{palette_dir}'")

    images = []
    print(f"[1/5] Carregando {len(paths)} imagens da paleta...")
    for p in tqdm(paths, unit="img"):
        img = Image.open(p).convert("RGB")
        # Center-crop: mantém proporção original, corta excesso
        img = center_crop(img, PIECE_W, PIECE_H)
        images.append(np.array(img, dtype=np.uint8))

    return paths, images


def compute_palette_colors(images: list[np.ndarray]) -> np.ndarray:
    """Calcula cor média CIE-Lab para cada imagem da paleta."""
    print("[2/5] Calculando cores médias da paleta (CIE-Lab)...")
    return np.stack([mean_lab(img) for img in tqdm(images, unit="img")])


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDINGS DINOv2
# ─────────────────────────────────────────────────────────────────────────────
def load_dino_model() -> tuple:
    """Carrega o processador e modelo DINOv2 do Hugging Face."""
    print(f"[3/5] Carregando modelo DINOv2 ({DINO_MODEL_ID})...")
    processor = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    model = AutoModel.from_pretrained(DINO_MODEL_ID).to(DEVICE)
    model.eval()
    return processor, model


@torch.no_grad()
def extract_embeddings(
    images_pil: list[Image.Image],
    processor,
    model,
    batch_size: int = EMBED_BATCH,
    desc: str = "embeddings",
) -> np.ndarray:
    """Extrai embeddings CLS do DINOv2 para uma lista de imagens PIL."""
    all_embs = []
    for i in tqdm(range(0, len(images_pil), batch_size), desc=desc, unit="batch"):
        batch = images_pil[i : i + batch_size]
        inputs = processor(images=batch, return_tensors="pt").to(DEVICE)
        outputs = model(**inputs)
        # Token CLS — representação global da imagem
        cls_tokens = outputs.last_hidden_state[:, 0, :]  # (B, D)
        # L2-normaliza para que o produto interno seja cosseno
        cls_tokens = F.normalize(cls_tokens, dim=-1)
        all_embs.append(cls_tokens.cpu().numpy())
    return np.concatenate(all_embs, axis=0)  # (N, D)


def compute_palette_embeddings(
    images: list[np.ndarray], processor, model
) -> np.ndarray:
    """Extrai embeddings DINOv2 para todas as imagens da paleta."""
    pil_list = [Image.fromarray(img) for img in images]
    return extract_embeddings(pil_list, processor, model, desc="paleta embeddings")


# ─────────────────────────────────────────────────────────────────────────────
# PREPARAÇÃO DA IMAGEM ALVO
# ─────────────────────────────────────────────────────────────────────────────
def prepare_target(target_path: str) -> np.ndarray:
    """Redimensiona a imagem alvo para a grade (GRID_COLS × GRID_ROWS)."""
    img = Image.open(target_path).convert("RGB")
    # Reduz para o tamanho exato da grade — cada pixel vira uma peça
    img_small = img.resize((GRID_COLS, GRID_ROWS), Image.LANCZOS)
    arr = np.array(img_small, dtype=np.uint8)
    print(
        f"    Imagem alvo reduzida para grade {GRID_COLS}×{GRID_ROWS} "
        f"(cada pixel → peça de {PIECE_W}×{PIECE_H} px)"
    )
    return arr  # shape (GRID_ROWS, GRID_COLS, 3)


def prepare_target_patches(target_path: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Além do alvo reduzido para cor, extrai patches na escala original
    correspondentes a cada célula da grade, para embedding semântico."""
    img = Image.open(target_path).convert("RGB")
    W, H = img.size

    # Tamanho de cada região da imagem original que corresponde a uma peça
    cell_w = W / GRID_COLS
    cell_h = H / GRID_ROWS

    patches = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            x0 = int(col * cell_w)
            y0 = int(row * cell_h)
            x1 = int((col + 1) * cell_w)
            y1 = int((row + 1) * cell_h)
            patch = center_crop(img.crop((x0, y0, x1, y1)), PIECE_W, PIECE_H)
            patches.append(patch)
    return patches  # lista de PIL images, length = GRID_ROWS * GRID_COLS


# ─────────────────────────────────────────────────────────────────────────────
# SELEÇÃO DE PEÇAS — COMBINANDO COR + SEMÂNTICA + PESO DINÂMICO
# ─────────────────────────────────────────────────────────────────────────────
def select_pieces(
    target_small: np.ndarray,  # (GRID_ROWS, GRID_COLS, 3) — cores da grade
    target_patch_embs: np.ndarray,  # (GRID_ROWS*GRID_COLS, D) — embeddings patches
    palette_colors: np.ndarray,  # (N, 3) — cores médias paleta
    palette_embs: np.ndarray,  # (N, D) — embeddings paleta
) -> np.ndarray:
    """Seleção com penalidade global + ordem aleatória.

    Para alta densidade (30K+ células), o algoritmo guloso global O(n²)
    seria inviável. Em vez disso, pré-computa a matriz de scores
    (células × paleta) e itera em ordem aleatória, mantendo a penalidade
    global. Ordem aleatória evita o bandeamento visual do row-major.
    """
    N = len(palette_colors)
    n_cells = GRID_ROWS * GRID_COLS

    # ── Pré-computa score base para todas as células ───────────────────────
    print("  Pré-computando scores de cor...")
    all_target_colors = np.stack([
        mean_lab(target_small[r, c].reshape(1, 3))
        for r in range(GRID_ROWS) for c in range(GRID_COLS)
    ])  # (n_cells, 3)
    diff_c = all_target_colors[:, np.newaxis, :] - palette_colors[np.newaxis, :, :]
    dist_color = np.linalg.norm(diff_c, axis=2) / 200.0  # (n_cells, N)

    print("  Pré-computando scores semânticos...")
    cos_sim_all = target_patch_embs @ palette_embs.T  # (n_cells, N)
    dist_semantic = 1.0 - cos_sim_all  # (n_cells, N)

    base_score = WEIGHT_COLOR * dist_color + WEIGHT_SEMANTIC * dist_semantic
    del all_target_colors, diff_c, dist_color, cos_sim_all, dist_semantic

    # ── Seleção em ordem aleatória com penalidade global ──────────────────
    weights = np.ones(N, dtype=np.float32)
    penalty = np.zeros(N, dtype=np.float32)
    selected = np.empty(n_cells, dtype=np.int32)

    cell_order = np.random.permutation(n_cells)

    print("[4/5] Selecionando peças (ordem aleatória + penalidade global)...")
    for cell_idx in tqdm(cell_order, unit="célula"):
        effective = base_score[cell_idx] + penalty
        best = int(np.argmin(effective))
        selected[cell_idx] = best
        weights[best] *= REUSE_PENALTY
        penalty[best] = 1.0 - weights[best]

    return selected


# ─────────────────────────────────────────────────────────────────────────────
# MONTAGEM DO MOSAICO
# ─────────────────────────────────────────────────────────────────────────────
def assemble_mosaic(
    selected: np.ndarray,  # (n_cells,)
    palette_images: list[np.ndarray],
) -> Image.Image:
    """Monta o mosaico final colando cada peça na posição correta."""
    # Canvas ligeiramente maior que o alvo (múltiplo exato da grade)
    canvas = Image.new("RGB", (MOSAIC_W, MOSAIC_H))

    print("[5/5] Montando mosaico final...")
    for idx in tqdm(range(len(selected)), unit="peça"):
        row = idx // GRID_COLS
        col = idx % GRID_COLS
        x = col * PIECE_W
        y = row * PIECE_H
        piece = Image.fromarray(palette_images[selected[idx]])
        canvas.paste(piece, (x, y))

    return canvas


# ─────────────────────────────────────────────────────────────────────────────
# FUNÇÃO DE BUSCA DE ALVO
# ─────────────────────────────────────────────────────────────────────────────
def find_target(target_dir: str = ".") -> str:
    """Procura alvo.png ou alvo.jpg no diretório especificado."""
    for name in ("alvo.png", "alvo.jpg", "alvo.jpeg"):
        path = os.path.join(target_dir, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Nenhuma imagem alvo encontrada (alvo.png ou alvo.jpg) "
        f"em '{os.path.abspath(target_dir)}'"
    )


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────
def main():
    global MOSAIC_W, MOSAIC_H, PIECE_W, PIECE_H, GRID_COLS, GRID_ROWS

    parser = argparse.ArgumentParser(
        description='Gerador de Photomosaico de Alta Densidade com Parâmetros Customizáveis'
    )
    parser.add_argument(
        '--piece-scale', 
        type=float, 
        default=0.01,
        help='Fração do tamanho da imagem alvo para cada dimensão da peça (padrão: 0.01 = 1%)'
    )
    parser.add_argument(
        '--num-pieces', 
        type=int, 
        default=None,
        help='Número exato de peças (sobrescreve --piece-scale se fornecido)'
    )
    args = parser.parse_args()

    target_path = find_target()
    palette_dir = "paleta"
    output_path = "mosaic_custom.png"

    # ── Lê resolução da imagem alvo → define dimensões dinâmicas ────────
    img = Image.open(target_path)
    MOSAIC_W, MOSAIC_H = img.size

    # Determina o tamanho das peças baseado nos argumentos
    if args.num_pieces is not None:
        target_area = MOSAIC_W * MOSAIC_H
        piece_area = target_area / args.num_pieces
        piece_width = math.sqrt(piece_area * MOSAIC_W / MOSAIC_H)
        piece_height = math.sqrt(piece_area * MOSAIC_H / MOSAIC_W)
        ideal_cols = max(1, round(MOSAIC_W / piece_width))
        ideal_rows = max(1, round(MOSAIC_H / piece_height))
        GRID_COLS = nearest_divisor(MOSAIC_W, ideal_cols)
        GRID_ROWS = nearest_divisor(MOSAIC_H, ideal_rows)
        PIECE_W = MOSAIC_W // GRID_COLS
        PIECE_H = MOSAIC_H // GRID_ROWS
        actual_pieces = GRID_COLS * GRID_ROWS
    else:
        piece_w_ideal = max(2, round(MOSAIC_W * args.piece_scale))
        piece_h_ideal = max(2, round(MOSAIC_H * args.piece_scale))
        ideal_cols = max(1, round(MOSAIC_W / piece_w_ideal))
        ideal_rows = max(1, round(MOSAIC_H / piece_h_ideal))
        GRID_COLS = nearest_divisor(MOSAIC_W, ideal_cols)
        GRID_ROWS = nearest_divisor(MOSAIC_H, ideal_rows)
        PIECE_W = MOSAIC_W // GRID_COLS
        PIECE_H = MOSAIC_H // GRID_ROWS
        actual_pieces = GRID_COLS * GRID_ROWS

    print("=" * 70)
    print(" PHOTOMOSAIC CUSTOM — DINOv2 + CIE-Lab (encaixe exato)")
    print(f" Alvo: {MOSAIC_W}×{MOSAIC_H} px")
    if args.num_pieces is not None:
        print(f" Peças solicitadas: {args.num_pieces:,}")
        print(f" Peças reais: {actual_pieces:,}")
        print(f" Tamanho da peça: {PIECE_W}×{PIECE_H} px")
    else:
        print(f" Escala da peça: {args.piece_scale:.1%} do alvo em cada eixo")
        print(f" Tamanho da peça: {PIECE_W}×{PIECE_H} px")
        print(f" Grade: {GRID_COLS}×{GRID_ROWS} = {actual_pieces:,} peças")
    print(f" Grade: {GRID_COLS}×{GRID_ROWS} = {actual_pieces:,} peças")
    print(f" Encaixe: {GRID_COLS}×{PIECE_W}={GRID_COLS*PIECE_W}×{GRID_ROWS*PIECE_H}={GRID_ROWS*PIECE_H} px (exato)")
    print(f" Pesos: cor={WEIGHT_COLOR} semântica={WEIGHT_SEMANTIC}")
    print(f" Dispositivo: {DEVICE.upper()}")
    print("=" * 70)

    # ── 1. Carrega paleta ──────────────────────────────────────────────────
    palette_paths, palette_images = load_palette(palette_dir)
    print(f"    {len(palette_images)} imagens carregadas e redimensionadas.\n")

    # ── 2. Cores médias da paleta ──────────────────────────────────────────
    palette_colors = compute_palette_colors(palette_images)
    print()

    # ── 3. Carrega DINOv2 e extrai embeddings ─────────────────────────────
    processor, dino_model = load_dino_model()
    print()

    palette_embs = compute_palette_embeddings(palette_images, processor, dino_model)
    print(f"    Embeddings da paleta: shape={palette_embs.shape}\n")

    # ── 4. Prepara imagem alvo ─────────────────────────────────────────────
    print("[4a/5] Preparando imagem alvo...")
    target_small = prepare_target(target_path)  # grade de cores
    target_patches = prepare_target_patches(target_path)   # patches para DINOv2

    print("[4b/5] Extraindo embeddings dos patches do alvo...")
    target_patch_embs = extract_embeddings(
        target_patches, processor, dino_model, desc="patches alvo"
    )
    print(f"    Embeddings dos patches: shape={target_patch_embs.shape}\n")

    # Libera modelo da GPU para poupar memória durante a montagem
    del dino_model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # ── 5. Seleciona peças ─────────────────────────────────────────────────
    selected = select_pieces(
        target_small, target_patch_embs, palette_colors, palette_embs
    )
    unique, counts = np.unique(selected, return_counts=True)
    print(f"\n    Peças únicas utilizadas: {len(unique)}/{len(palette_images)}")
    print(f"    Uso máximo de uma peça:  {counts.max()}×")
    print(f"    Uso médio por peça usada: {counts.mean():.1f}×\n")

    # ── 6. Monta e salva ───────────────────────────────────────────────────
    mosaic = assemble_mosaic(selected, palette_images)

    print(f"\n Salvando '{output_path}'  ({mosaic.size[0]}×{mosaic.size[1]} px)...")
    mosaic.save(output_path, optimize=False)
    size_mb = os.path.getsize(output_path) / 1_048_576
    print(f" Concluído! Arquivo: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()