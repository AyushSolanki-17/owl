"""Shared synthetic in-memory fixtures for zero-download local tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def synthetic_normal_image() -> Image.Image:
    """Deterministic 1024x1024 RGB image resembling a clean metallic surface."""
    size = 1024
    x = np.linspace(40, 210, size, dtype=np.float32)
    y = np.linspace(50, 190, size, dtype=np.float32)
    base = (0.6 * x[None, :] + 0.4 * y[:, None]).clip(0, 255).astype(np.uint8)
    rgb = np.stack([base, base, (base * 0.98).astype(np.uint8)], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


@pytest.fixture
def synthetic_macro_mask() -> np.ndarray:
    """1024x1024 mask with a 200x200 defect (>2% image area)."""
    mask = np.zeros((1024, 1024), dtype=np.uint8)
    mask[100:300, 200:400] = 255
    return mask


@pytest.fixture
def synthetic_subtle_mask() -> np.ndarray:
    """1024x1024 mask with a 100x100 defect (0.5%-2% image area)."""
    mask = np.zeros((1024, 1024), dtype=np.uint8)
    mask[400:500, 400:500] = 255
    return mask


@pytest.fixture
def synthetic_micro_mask() -> np.ndarray:
    """1024x1024 mask with a 40x10 micro-scratch (<0.5% image area)."""
    mask = np.zeros((1024, 1024), dtype=np.uint8)
    mask[512:522, 600:640] = 255
    return mask


@pytest.fixture
def synthetic_multi_component_mask() -> np.ndarray:
    """1024x1024 mask with two close patches (merged at dilation_px=15) and one far patch."""
    mask = np.zeros((1024, 1024), dtype=np.uint8)
    # Pair separated by 10 px horizontally -> merges when dilation_px=15.
    mask[100:120, 100:120] = 255
    mask[100:120, 130:150] = 255
    # Far isolated patch.
    mask[700:740, 800:850] = 255
    return mask


@pytest.fixture
def synthetic_mvtec_tree(tmp_path: Path) -> Path:
    """Tiny MVTec-style directory tree with in-memory 64x64 synthetic PNGs."""
    root = tmp_path / "mvtec_mock"
    cat = root / "screw"
    (cat / "train" / "good").mkdir(parents=True)
    (cat / "test" / "good").mkdir(parents=True)
    (cat / "test" / "scratch_head").mkdir(parents=True)
    (cat / "ground_truth" / "scratch_head").mkdir(parents=True)

    arr_good = np.full((64, 64, 3), 120, dtype=np.uint8)
    arr_good[0:32, :] = 140
    Image.fromarray(arr_good, mode="RGB").save(cat / "train" / "good" / "000.png")

    arr_test_ok = np.full((64, 64, 3), 125, dtype=np.uint8)
    arr_test_ok[:, 0:32] = 100
    Image.fromarray(arr_test_ok, mode="RGB").save(cat / "test" / "good" / "000.png")

    arr_anom = arr_test_ok.copy()
    arr_anom[16:24, 20:36] = 255
    Image.fromarray(arr_anom, mode="RGB").save(cat / "test" / "scratch_head" / "001.png")

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:24, 20:36] = 255
    Image.fromarray(mask, mode="L").save(cat / "ground_truth" / "scratch_head" / "001_mask.png")
    return root
