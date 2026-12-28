"""Binary pixel-mask utilities for defect area ratio and normalized bounding boxes."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from owl.data.schemas import BoundingBoxNorm


def _to_binary_mask(mask: np.ndarray) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D binary mask array, got shape {mask.shape}")
    if mask.size == 0:
        raise ValueError("Mask array must be non-empty")
    return mask > 0


def compute_defect_area_ratio(mask: np.ndarray) -> float:
    """Return the fraction of pixels > 0 in a 2D ground-truth binary mask."""
    binary = _to_binary_mask(mask)
    return float(np.count_nonzero(binary)) / float(binary.size)


def extract_bboxes_norm(
    mask: np.ndarray,
    *,
    dilation_px: int = 15,
    min_area_px: int = 1,
) -> list[BoundingBoxNorm]:
    """Extract normalized [0, 1] bounding boxes from connected components of a binary mask.

    Following ADR/Q6, components within ``dilation_px`` pixels are merged by binary
    dilation before labeling, and each returned box is clamped tightly to the
    un-dilated foreground pixels belonging to that merged component.
    """
    binary = _to_binary_mask(mask)
    if not np.any(binary):
        return []

    height, width = binary.shape
    radius = max(1, dilation_px // 2) if dilation_px > 0 else 0

    # Work on the foreground window only: defects are usually tiny, so this is far cheaper
    # than dilating the full image. Padding by the radius keeps the result identical.
    rows = np.flatnonzero(binary.any(axis=1))
    cols = np.flatnonzero(binary.any(axis=0))
    y0, y1 = max(0, rows[0] - radius), min(height, rows[-1] + radius + 1)
    x0, x1 = max(0, cols[0] - radius), min(width, cols[-1] + radius + 1)
    binary = binary[y0:y1, x0:x1]

    if radius > 0:
        struct = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
        grouped = ndimage.binary_dilation(binary, structure=struct)
    else:
        grouped = binary

    labeled, num_features = ndimage.label(grouped, structure=np.ones((3, 3), dtype=int))
    boxes: list[BoundingBoxNorm] = []
    for comp_id in range(1, num_features + 1):
        # Measure tight bounds and area on the original un-dilated foreground pixels.
        comp_mask = binary & (labeled == comp_id)
        area = int(np.count_nonzero(comp_mask))
        if area < min_area_px:
            continue
        ys, xs = np.nonzero(comp_mask)
        ys, xs = ys + y0, xs + x0
        x_min = float(xs.min()) / float(width)
        y_min = float(ys.min()) / float(height)
        x_max = float(xs.max() + 1) / float(width)
        y_max = float(ys.max() + 1) / float(height)
        boxes.append(
            BoundingBoxNorm(
                x_min=min(max(x_min, 0.0), 1.0),
                y_min=min(max(y_min, 0.0), 1.0),
                x_max=min(max(x_max, 0.0), 1.0),
                y_max=min(max(y_max, 0.0), 1.0),
            )
        )

    boxes.sort(key=lambda b: (b.y_min, b.x_min, b.y_max, b.x_max))
    return boxes
