"""Tests for synthetic fixtures, connected-component bbox extraction, and defect_area_ratio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from owl.data.adapters import MVTecAdapter
from owl.data.masks import compute_defect_area_ratio, extract_bboxes_norm
from owl.data.schemas import MACRO_AREA_THRESHOLD, MICRO_AREA_THRESHOLD


def test_defect_area_ratio_buckets(
    synthetic_macro_mask: np.ndarray,
    synthetic_subtle_mask: np.ndarray,
    synthetic_micro_mask: np.ndarray,
) -> None:
    empty = np.zeros((1024, 1024), dtype=np.uint8)
    assert compute_defect_area_ratio(empty) == 0.0

    macro = compute_defect_area_ratio(synthetic_macro_mask)
    subtle = compute_defect_area_ratio(synthetic_subtle_mask)
    micro = compute_defect_area_ratio(synthetic_micro_mask)

    assert macro == pytest.approx(40_000 / (1024 * 1024))
    assert subtle == pytest.approx(10_000 / (1024 * 1024))
    assert micro == pytest.approx(400 / (1024 * 1024))

    assert macro > MACRO_AREA_THRESHOLD
    assert MICRO_AREA_THRESHOLD <= subtle <= MACRO_AREA_THRESHOLD
    assert 0.0 < micro < MICRO_AREA_THRESHOLD


def test_extract_bboxes_norm_single_and_empty(synthetic_macro_mask: np.ndarray) -> None:
    empty = np.zeros((64, 64), dtype=np.uint8)
    assert extract_bboxes_norm(empty) == []

    boxes = extract_bboxes_norm(synthetic_macro_mask, dilation_px=15)
    assert len(boxes) == 1
    b = boxes[0]
    assert b.x_min == pytest.approx(200 / 1024)
    assert b.y_min == pytest.approx(100 / 1024)
    assert b.x_max == pytest.approx(400 / 1024)
    assert b.y_max == pytest.approx(300 / 1024)


def test_extract_bboxes_norm_dilation_merging(synthetic_multi_component_mask: np.ndarray) -> None:
    merged = extract_bboxes_norm(synthetic_multi_component_mask, dilation_px=15)
    assert len(merged) == 2
    # Merged box keeps tight un-dilated bounds around [100..150, 100..120].
    assert merged[0].x_min == pytest.approx(100 / 1024)
    assert merged[0].x_max == pytest.approx(150 / 1024)
    assert merged[0].y_min == pytest.approx(100 / 1024)
    assert merged[0].y_max == pytest.approx(120 / 1024)
    # Isolated box around [800..850, 700..740].
    assert merged[1].x_min == pytest.approx(800 / 1024)
    assert merged[1].x_max == pytest.approx(850 / 1024)

    # Without dilation, all three components stay separate.
    unmerged = extract_bboxes_norm(synthetic_multi_component_mask, dilation_px=0)
    assert len(unmerged) == 3


def test_extract_bboxes_norm_min_area_filter(synthetic_micro_mask: np.ndarray) -> None:
    assert len(extract_bboxes_norm(synthetic_micro_mask, min_area_px=100)) == 1
    assert extract_bboxes_norm(synthetic_micro_mask, min_area_px=500) == []


def test_mvtec_adapter_on_synthetic_tree(
    synthetic_normal_image: Image.Image,
    synthetic_mvtec_tree: Path,
) -> None:
    assert synthetic_normal_image.size == (1024, 1024)
    records = MVTecAdapter().build_records(synthetic_mvtec_tree)
    assert len(records) == 2

    normal = next(r for r in records if not r.is_anomalous)
    anom = next(r for r in records if r.is_anomalous)
    assert normal.canonical_defect_type == "none"
    assert normal.reference_image_relpaths == ["screw/train/good/000.png"]
    assert anom.canonical_defect_type == "surface_scratch_crack"
    assert anom.defect_area_ratio == pytest.approx((8 * 16) / (64 * 64))
    assert len(anom.gt_bboxes_norm) == 1
    assert anom.mask_relpath == "screw/ground_truth/scratch_head/001_mask.png"


def test_extract_bboxes_norm_keeps_position_near_edges() -> None:
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[0:2, 0:3] = 255
    mask[97:100, 190:200] = 1
    boxes = [(b.x_min, b.y_min, b.x_max, b.y_max) for b in extract_bboxes_norm(mask)]
    assert boxes == [(0.0, 0.0, 0.015, 0.02), (0.95, 0.97, 1.0, 1.0)]
