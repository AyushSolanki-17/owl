"""Pydantic schemas for OWL unified dataset manifests and annotations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DefectTaxonomy = Literal[
    "surface_scratch_crack",  # cracks, scratches, cuts, abrasions
    "deformation_dent_bent",  # bent pins/wires, dents, warping
    "contamination_stain_rust",  # oil, glue, rust, foreign particles, discoloration
    "missing_or_misplaced_part",  # missing component, broken off piece, logical misplacement
    "hole_puncture_void",  # pinholes, voids, punctures
    "other_structural_anomaly",  # valid defect outside standard buckets
    "none",  # normal / defect-free
    "unspecified_anomaly",  # anomalous sample where source dataset provides only binary label
]

SourceDataset = Literal["realiad_1024", "mvtec_ad", "visa", "mpdd", "mmad"]

SplitRole = Literal["cloud_smoke", "train", "val_calib", "test_in_domain", "test_external"]

# Which split of the *source* dataset an image came from. "train" marks normal reference images,
# which must never be scored as evaluation samples.
SourceSplit = Literal["train", "test"]

DefectSizeBucket = Literal["normal", "unknown", "micro", "subtle", "macro"]

# Area ratio thresholds for stratified defect-size evaluation.
MICRO_AREA_THRESHOLD = 0.005
MACRO_AREA_THRESHOLD = 0.02


class BoundingBoxNorm(BaseModel):
    """Normalized [0.0, 1.0] box (x_min, y_min, x_max, y_max) aligned with Qwen3-VL."""

    model_config = ConfigDict(frozen=True)

    x_min: float = Field(ge=0.0, le=1.0)
    y_min: float = Field(ge=0.0, le=1.0)
    x_max: float = Field(ge=0.0, le=1.0)
    y_max: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_non_empty(self) -> BoundingBoxNorm:
        if self.x_max <= self.x_min:
            raise ValueError(f"x_max ({self.x_max}) must be greater than x_min ({self.x_min})")
        if self.y_max <= self.y_min:
            raise ValueError(f"y_max ({self.y_max}) must be greater than y_min ({self.y_min})")
        return self


class UnifiedSampleRecord(BaseModel):
    """Canonical manifest record shared across all 5 shortlisted datasets."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    source_dataset: SourceDataset
    license_spdx: str = Field(min_length=1)
    split_role: SplitRole
    source_split: SourceSplit = "test"
    category: str = Field(min_length=1)
    view_id: str | None = None
    image_relpath: str = Field(min_length=1)
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    image_phash64: str = Field(pattern=r"^[0-9a-f]{16}$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    is_anomalous: bool
    raw_defect_label: str | None = None
    canonical_defect_type: DefectTaxonomy
    mask_relpath: str | None = None
    gt_bboxes_norm: list[BoundingBoxNorm] = Field(default_factory=list)
    defect_area_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    reference_image_relpaths: list[str] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def _validate_label_consistency(self) -> UnifiedSampleRecord:
        if not self.is_anomalous:
            if self.canonical_defect_type != "none":
                raise ValueError(
                    "Normal sample must have canonical_defect_type='none', "
                    f"got '{self.canonical_defect_type}'"
                )
            if self.defect_area_ratio > 0.0:
                raise ValueError(
                    f"Normal sample must have defect_area_ratio=0.0, got {self.defect_area_ratio}"
                )
            if self.gt_bboxes_norm:
                raise ValueError("Normal sample must not carry ground-truth defect bounding boxes")
        elif self.canonical_defect_type == "none":
            raise ValueError("Anomalous sample cannot have canonical_defect_type='none'")
        return self

    @property
    def defect_size_bucket(self) -> DefectSizeBucket:
        """Bucket defects into macro (>2%), subtle (0.5%-2%), micro (<0.5%), or unknown."""
        if not self.is_anomalous:
            return "normal"
        if self.defect_area_ratio <= 0.0:
            return "unknown"
        if self.defect_area_ratio < MICRO_AREA_THRESHOLD:
            return "micro"
        if self.defect_area_ratio <= MACRO_AREA_THRESHOLD:
            return "subtle"
        return "macro"
