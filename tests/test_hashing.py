"""Unit tests for SHA-256 and 64-bit dHash utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from owl.common.hashing import (
    dhash64_file,
    dhash64_image,
    hamming_distance_hex,
    sha256_bytes,
    sha256_file,
)


def _gradient_image(size: int = 128, shift: int = 0) -> Image.Image:
    x = np.linspace(0, 255, size, dtype=np.float32)
    y = np.linspace(0, 255, size, dtype=np.float32)
    grid = ((x[None, :] + y[:, None]) * 0.5 + shift).clip(0, 255).astype(np.uint8)
    rgb = np.stack([grid, grid, grid], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def test_sha256_bytes_and_file(tmp_path: Path) -> None:
    payload = b"owl-industrial-inspection"
    expected = sha256_bytes(payload)
    assert len(expected) == 64

    file_path = tmp_path / "sample.bin"
    file_path.write_bytes(payload)
    assert sha256_file(file_path) == expected


def test_dhash64_exact_and_near_duplicate(tmp_path: Path) -> None:
    img = _gradient_image(size=256)
    h1 = dhash64_image(img)
    assert len(h1) == 16
    assert int(h1, 16) >= 0

    # Downscaled copy should be identical or within Hamming distance <= 4.
    resized = img.resize((64, 64), resample=Image.Resampling.BILINEAR)
    h2 = dhash64_image(resized)
    assert hamming_distance_hex(h1, h2) <= 4

    # Inverted image should differ strongly from the original.
    inv = Image.fromarray(255 - np.asarray(img), mode="RGB")
    h_inv = dhash64_image(inv)
    assert hamming_distance_hex(h1, h_inv) > 20

    img_path = tmp_path / "grad.png"
    img.save(img_path)
    assert dhash64_file(img_path) == h1


def test_hamming_distance_edge_cases() -> None:
    assert hamming_distance_hex("0000000000000000", "0000000000000000") == 0
    assert hamming_distance_hex("0000000000000000", "000000000000000f") == 4
    with pytest.raises(ValueError, match="Hash length mismatch"):
        hamming_distance_hex("abcd", "abcdef")
