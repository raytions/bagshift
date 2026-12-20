"""Self-contained offline loader for the CAMELYON16 test_065 qualitative case assets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image

import style_medima as S

CASE = Path(__file__).resolve().parent / "case_assets"
_DATA = json.loads((CASE / "test_065_case_data.json").read_text(encoding="utf-8"))

SPAN: float = float(_DATA["span"])
ZBOX: tuple[float, float, float] = tuple(float(v) for v in _DATA["zbox"])
EXTENT: tuple[float, float, float, float] = tuple(float(v) for v in _DATA["extent"])
LESION_C: np.ndarray = np.asarray(_DATA["lesion_center"], dtype=float)
TXY: np.ndarray = np.asarray(_DATA["txy"], dtype=float)

TUMOR: np.ndarray = np.zeros(int(_DATA["num_patches"]), dtype=bool)
TUMOR[np.asarray(_DATA["tumor_indices"], dtype=int)] = True

SEL: dict[str, np.ndarray] = {
    k: np.asarray(v, dtype=int) for k, v in _DATA["selections"].items()
}


def rgb(name: str) -> np.ndarray:
    return np.asarray(Image.open(CASE / name).convert("RGB"), dtype=float) / 255.0


def with_lesion(img: np.ndarray, layer: str, opacity: float = 1.0) -> np.ndarray:
    alpha = np.asarray(Image.open(CASE / layer), dtype=float)[..., 3:] / 255.0 * opacity
    return img * (1.0 - alpha) + np.asarray(to_rgb(S.LESION)) * alpha


def grey(img: np.ndarray, lift: float = 0.45, paper: float = 0.9) -> np.ndarray:
    """Desaturated, lightened tissue on a white background so colored selections stand out."""
    g = np.clip(img @ np.array([0.299, 0.587, 0.114]) / paper, 0.0, 1.0)
    g = lift + (1.0 - lift) * g
    return np.repeat(g[..., None], 3, axis=2)


THUMB: np.ndarray = rgb("test_065_thumb.jpg")
ZOOM: np.ndarray = rgb("test_065_zoom.jpg")


def zoom_crop(img: np.ndarray, half: float) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Square crop of the lesion zoom image centered on the annotated tumor."""
    x0, y0, side = ZBOX
    k = img.shape[0] / side
    cx, cy = (LESION_C[0] - x0) * k, (LESION_C[1] - y0) * k
    r = half * k
    return img[int(cy - r):int(cy + r), int(cx - r):int(cx + r)], (
        LESION_C[0] - half,
        LESION_C[1] - half,
        2.0 * half,
    )


ASPECT: float = (EXTENT[3] - EXTENT[2]) / (EXTENT[1] - EXTENT[0])
