"""Unit tests for OWL unified dataset Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from owl.data.schemas import BoundingBoxNorm, UnifiedSampleRecord


def _valid_record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "sample_id": "realiad1024__pcb__OK_0001_C1",
        "source_dataset": "realiad_1024",
        "license_spdx": "CC-BY-NC-SA-4.0",
        "split_role": "train",
        "category": "pcb",
        "view_id": "C1",
        "image_relpath": "pcb/OK/0001_C1.png",
        "image_sha256": "a" * 64,
        "image_phash64": "0123456789abcdef",
        "width": 1024,
        "height": 1024,
        "is_anomalous": False,
        "canonical_defect_type": "none",
        "defect_area_ratio": 0.0,
        "gt_bboxes_norm": [],
        "reference_image_relpaths": ["pcb/OK/ref_01.png"],
    }
    base.update(overrides)
    return base


def test_bounding_box_valid_and_invalid() -> None:
    box = BoundingBoxNorm(x_min=0.1, y_min=0.2, x_max=0.5, y_max=0.8)
    assert box.x_max > box.x_min

    with pytest.raises(ValidationError):
        BoundingBoxNorm(x_min=0.5, y_min=0.2, x_max=0.5, y_max=0.8)
    with pytest.raises(ValidationError):
        BoundingBoxNorm(x_min=0.1, y_min=0.8, x_max=0.5, y_max=0.2)
    with pytest.raises(ValidationError):
        BoundingBoxNorm(x_min=-0.1, y_min=0.0, x_max=0.5, y_max=0.5)


def test_normal_record_invariants() -> None:
    rec = UnifiedSampleRecord.model_validate(_valid_record())
    assert rec.defect_size_bucket == "normal"

    with pytest.raises(ValidationError):
        UnifiedSampleRecord.model_validate(
            _valid_record(canonical_defect_type="surface_scratch_crack")
        )
    with pytest.raises(ValidationError):
        UnifiedSampleRecord.model_validate(_valid_record(defect_area_ratio=0.01))
    with pytest.raises(ValidationError):
        UnifiedSampleRecord.model_validate(
            _valid_record(
                gt_bboxes_norm=[BoundingBoxNorm(x_min=0.1, y_min=0.1, x_max=0.2, y_max=0.2)]
            )
        )


def test_anomalous_record_buckets() -> None:
    micro = UnifiedSampleRecord.model_validate(
        _valid_record(
            is_anomalous=True,
            canonical_defect_type="surface_scratch_crack",
            defect_area_ratio=0.002,
            gt_bboxes_norm=[BoundingBoxNorm(x_min=0.1, y_min=0.1, x_max=0.15, y_max=0.14)],
        )
    )
    subtle = UnifiedSampleRecord.model_validate(
        _valid_record(
            is_anomalous=True,
            canonical_defect_type="deformation_dent_bent",
            defect_area_ratio=0.01,
        )
    )
    macro = UnifiedSampleRecord.model_validate(
        _valid_record(
            is_anomalous=True,
            canonical_defect_type="missing_or_misplaced_part",
            defect_area_ratio=0.05,
        )
    )
    assert micro.defect_size_bucket == "micro"
    assert subtle.defect_size_bucket == "subtle"
    assert macro.defect_size_bucket == "macro"

    with pytest.raises(ValidationError):
        UnifiedSampleRecord.model_validate(
            _valid_record(is_anomalous=True, canonical_defect_type="none")
        )


def test_anomalous_record_without_mask_is_unknown_bucket() -> None:
    unmasked = UnifiedSampleRecord.model_validate(
        _valid_record(
            is_anomalous=True,
            canonical_defect_type="surface_scratch_crack",
            mask_relpath=None,
            defect_area_ratio=0.0,
        )
    )
    assert unmasked.defect_size_bucket == "unknown"


def test_rejects_bad_hashes_extra_fields_and_excess_refs() -> None:
    with pytest.raises(ValidationError):
        UnifiedSampleRecord.model_validate(_valid_record(image_sha256="not-a-sha256"))
    with pytest.raises(ValidationError):
        UnifiedSampleRecord.model_validate(_valid_record(image_phash64="1234"))
    with pytest.raises(ValidationError):
        UnifiedSampleRecord.model_validate(_valid_record(extra_field="boom"))
    with pytest.raises(ValidationError):
        UnifiedSampleRecord.model_validate(
            _valid_record(reference_image_relpaths=["a.png", "b.png", "c.png", "d.png"])
        )
