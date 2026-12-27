"""SHA-256 and 64-bit perceptual difference hashing (dHash) utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

_CHUNK_SIZE = 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    """Return lowercase 64-character SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return lowercase 64-character SHA-256 hex digest of a file, streamed in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def dhash64_image(image: Image.Image) -> str:
    """Compute a 64-bit horizontal difference hash (dHash) as a 16-char lowercase hex string."""
    gray = image.convert("L").resize((9, 8), resample=Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = (pixels[:, 1:] > pixels[:, :-1]).reshape(-1)
    value = 0
    for bit in diff:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def dhash64_file(path: str | Path) -> str:
    """Open an image file and return its 64-bit dHash hex string."""
    with Image.open(path) as img:
        return dhash64_image(img)


def hamming_distance_hex(hash_a: str, hash_b: str) -> int:
    """Compute bit-level Hamming distance between two equal-length hex hash strings."""
    if len(hash_a) != len(hash_b):
        raise ValueError(
            f"Hash length mismatch: len(hash_a)={len(hash_a)} != len(hash_b)={len(hash_b)}"
        )
    xor_val = int(hash_a, 16) ^ int(hash_b, 16)
    return xor_val.bit_count()
