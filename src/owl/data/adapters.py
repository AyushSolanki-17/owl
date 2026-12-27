"""Dataset manifest adapters for Real-IAD-1024, MVTec AD, VisA, MPDD, and MMAD.

Adapters only read files on disk when explicitly invoked (on cloud runners or
with tiny synthetic pytest directories). No adapter downloads data.
"""

from __future__ import annotations

import csv
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Final

import numpy as np
import yaml
from PIL import Image

from owl.common.hashing import dhash64_file, sha256_file
from owl.data.masks import compute_defect_area_ratio, extract_bboxes_norm
from owl.data.schemas import (
    DefectTaxonomy,
    SourceDataset,
    SplitRole,
    UnifiedSampleRecord,
)

DEFAULT_REALIAD_SPLITS_PATH: Final[Path] = (
    Path(__file__).resolve().parents[3] / "configs" / "splits" / "realiad_splits.yaml"
)


def load_realiad_splits(path: Path = DEFAULT_REALIAD_SPLITS_PATH) -> dict[str, tuple[str, ...]]:
    """Load and validate Real-IAD-1024 category partitions from YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {path}")
    required = ("cloud_smoke", "train", "val_calib", "test_in_domain")
    splits: dict[str, tuple[str, ...]] = {}
    for key in required:
        vals = raw.get(key)
        if not isinstance(vals, list) or not all(isinstance(v, str) and v for v in vals):
            raise ValueError(f"Split '{key}' in {path} must be a list of non-empty strings")
        splits[key] = tuple(vals)

    train_set = set(splits["train"])
    smoke_set = set(splits["cloud_smoke"])
    val_set = set(splits["val_calib"])
    test_set = set(splits["test_in_domain"])
    if not smoke_set.issubset(train_set):
        raise ValueError(f"cloud_smoke must be a subset of train in {path}")
    if not train_set.isdisjoint(val_set):
        raise ValueError(f"train and val_calib overlap in {path}")
    if not train_set.isdisjoint(test_set):
        raise ValueError(f"train and test_in_domain overlap in {path}")
    if not val_set.isdisjoint(test_set):
        raise ValueError(f"val_calib and test_in_domain overlap in {path}")
    return splits


_REALIAD_SPLITS: Final[dict[str, tuple[str, ...]]] = load_realiad_splits()
REALIAD_CLOUD_SMOKE_CATEGORIES: Final[tuple[str, ...]] = _REALIAD_SPLITS["cloud_smoke"]
REALIAD_TRAIN_CATEGORIES: Final[tuple[str, ...]] = _REALIAD_SPLITS["train"]
REALIAD_VAL_CALIB_CATEGORIES: Final[tuple[str, ...]] = _REALIAD_SPLITS["val_calib"]
REALIAD_TEST_UNSEEN_CATEGORIES: Final[tuple[str, ...]] = _REALIAD_SPLITS["test_in_domain"]

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Exact Real-IAD defect codes from official documentation (realiad4ad.github.io/Real-IAD):
# AK=pit, BX=deformation, CH=abrasion, HS=scratch, PS=damage, QS=missing parts,
# YW=foreign objects, ZW=contamination.
_REALIAD_CODE_MAP: Final[dict[str, DefectTaxonomy]] = {
    "ak": "hole_puncture_void",
    "bx": "deformation_dent_bent",
    "ch": "surface_scratch_crack",
    "hs": "surface_scratch_crack",
    "ps": "other_structural_anomaly",
    "qs": "missing_or_misplaced_part",
    "yw": "contamination_stain_rust",
    "zw": "contamination_stain_rust",
}

# Token-boundary word mapping preserving original label in raw_defect_label.
_DEFECT_WORD_MAP: Final[dict[str, DefectTaxonomy]] = {
    # surface_scratch_crack
    "scratch": "surface_scratch_crack",
    "scratches": "surface_scratch_crack",
    "crack": "surface_scratch_crack",
    "cracks": "surface_scratch_crack",
    "cut": "surface_scratch_crack",
    "abrasion": "surface_scratch_crack",
    "scuff": "surface_scratch_crack",
    # deformation_dent_bent
    "bent": "deformation_dent_bent",
    "dent": "deformation_dent_bent",
    "dents": "deformation_dent_bent",
    "deform": "deformation_dent_bent",
    "deformation": "deformation_dent_bent",
    "warp": "deformation_dent_bent",
    "warped": "deformation_dent_bent",
    "bulge": "deformation_dent_bent",
    # contamination_stain_rust
    "stain": "contamination_stain_rust",
    "stains": "contamination_stain_rust",
    "rust": "contamination_stain_rust",
    "oil": "contamination_stain_rust",
    "glue": "contamination_stain_rust",
    "contamination": "contamination_stain_rust",
    "contaminant": "contamination_stain_rust",
    "foreign": "contamination_stain_rust",
    "discoloration": "contamination_stain_rust",
    "color": "contamination_stain_rust",
    "dirty": "contamination_stain_rust",
    # missing_or_misplaced_part
    "missing": "missing_or_misplaced_part",
    "misplaced": "missing_or_misplaced_part",
    "misplacement": "missing_or_misplaced_part",
    "broken": "missing_or_misplaced_part",
    "lack": "missing_or_misplaced_part",
    # hole_puncture_void
    "hole": "hole_puncture_void",
    "holes": "hole_puncture_void",
    "pinhole": "hole_puncture_void",
    "puncture": "hole_puncture_void",
    "void": "hole_puncture_void",
    "pit": "hole_puncture_void",
    "pits": "hole_puncture_void",
}


def map_defect_taxonomy(raw_label: str | None, *, is_anomalous: bool) -> DefectTaxonomy:
    """Map a dataset-specific defect label onto OWL's canonical DefectTaxonomy."""
    if not is_anomalous:
        return "none"
    if not raw_label:
        return "unspecified_anomaly"
    normalized = raw_label.strip().lower()
    if normalized in {"good", "ok", "normal", "none"}:
        return "none"
    if normalized in _REALIAD_CODE_MAP:
        return _REALIAD_CODE_MAP[normalized]
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", normalized) if tok]
    for tok in tokens:
        if tok in _DEFECT_WORD_MAP:
            return _DEFECT_WORD_MAP[tok]
    return "other_structural_anomaly"


def _build_record(
    *,
    sample_id: str,
    source_dataset: SourceDataset,
    license_spdx: str,
    split_role: SplitRole,
    category: str,
    root: Path,
    image_path: Path,
    is_anomalous: bool,
    raw_defect_label: str | None,
    mask_path: Path | None = None,
    view_id: str | None = None,
    reference_image_relpaths: list[str] | None = None,
) -> UnifiedSampleRecord:
    with Image.open(image_path) as img:
        width, height = img.size

    mask_relpath: str | None = None
    defect_area_ratio = 0.0
    bboxes = []
    if is_anomalous and mask_path is not None:
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask for {sample_id}: {mask_path}")
        mask_relpath = mask_path.relative_to(root).as_posix()
        with Image.open(mask_path) as mask_img:
            mask_arr = np.asarray(mask_img.convert("L"))
        defect_area_ratio = compute_defect_area_ratio(mask_arr)
        bboxes = extract_bboxes_norm(mask_arr)

    return UnifiedSampleRecord(
        sample_id=sample_id,
        source_dataset=source_dataset,
        license_spdx=license_spdx,
        split_role=split_role,
        category=category,
        view_id=view_id,
        image_relpath=image_path.relative_to(root).as_posix(),
        image_sha256=sha256_file(image_path),
        image_phash64=dhash64_file(image_path),
        width=width,
        height=height,
        is_anomalous=is_anomalous,
        raw_defect_label=raw_defect_label,
        canonical_defect_type=map_defect_taxonomy(raw_defect_label, is_anomalous=is_anomalous),
        mask_relpath=mask_relpath,
        gt_bboxes_norm=bboxes,
        defect_area_ratio=defect_area_ratio,
        reference_image_relpaths=(reference_image_relpaths or [])[:3],
    )


def _realiad_split_role(category: str) -> SplitRole | None:
    if category in REALIAD_TRAIN_CATEGORIES:
        return "train"
    if category in REALIAD_VAL_CALIB_CATEGORIES:
        return "val_calib"
    if category in REALIAD_TEST_UNSEEN_CATEGORIES:
        return "test_in_domain"
    return None


class DatasetAdapter(ABC):
    """Abstract manifest builder for a single dataset root directory."""

    source_dataset: SourceDataset
    license_spdx: str = "CC-BY-NC-SA-4.0"

    @abstractmethod
    def build_records(self, root: Path) -> list[UnifiedSampleRecord]:
        """Scan a local dataset directory and emit validated manifest records."""


class _MVTecStyleAdapter(DatasetAdapter):
    """Shared adapter for MVTec AD and MPDD folder layouts."""

    def build_records(self, root: Path) -> list[UnifiedSampleRecord]:
        records: list[UnifiedSampleRecord] = []
        for cat_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            category = cat_dir.name
            good_train = cat_dir / "train" / "good"
            ref_paths = (
                [
                    p.relative_to(root).as_posix()
                    for p in sorted(good_train.iterdir())
                    if p.suffix.lower() in _IMAGE_EXTS
                ][:3]
                if good_train.is_dir()
                else []
            )
            test_dir = cat_dir / "test"
            if not test_dir.is_dir():
                continue
            gt_dir = cat_dir / "ground_truth"
            for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
                raw_label = defect_dir.name
                is_anomalous = raw_label != "good"
                for img_path in sorted(defect_dir.iterdir()):
                    if img_path.suffix.lower() not in _IMAGE_EXTS:
                        continue
                    mask_path: Path | None = None
                    if is_anomalous:
                        candidate = gt_dir / raw_label / f"{img_path.stem}_mask.png"
                        if not candidate.is_file():
                            raise FileNotFoundError(
                                f"Missing mask for {self.source_dataset} {category}/"
                                f"{raw_label}/{img_path.name}: {candidate}"
                            )
                        mask_path = candidate
                    sample_id = f"{self.source_dataset}__{category}__{raw_label}__{img_path.stem}"
                    records.append(
                        _build_record(
                            sample_id=sample_id,
                            source_dataset=self.source_dataset,
                            license_spdx=self.license_spdx,
                            split_role="test_external",
                            category=category,
                            root=root,
                            image_path=img_path,
                            is_anomalous=is_anomalous,
                            raw_defect_label=None if not is_anomalous else raw_label,
                            mask_path=mask_path,
                            reference_image_relpaths=ref_paths,
                        )
                    )
        return records


class MVTecAdapter(_MVTecStyleAdapter):
    """Adapter for MVTec AD official test split."""

    source_dataset: SourceDataset = "mvtec_ad"


class MPDDAdapter(_MVTecStyleAdapter):
    """Adapter for MPDD official test split (uses MVTec-compatible directory layout)."""

    source_dataset: SourceDataset = "mpdd"


class VisAAdapter(DatasetAdapter):
    """Adapter for VisA using split_csv/1cls.csv."""

    source_dataset: SourceDataset = "visa"

    def build_records(self, root: Path) -> list[UnifiedSampleRecord]:
        csv_path = root / "split_csv" / "1cls.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"VisA split CSV not found: {csv_path}")

        refs_by_cat: dict[str, list[str]] = {}
        rows: list[dict[str, str]] = []
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                rows.append(row)
                if row["split"] == "train" and row["label"] == "normal":
                    cat = row["object"]
                    if len(refs_by_cat.setdefault(cat, [])) < 3:
                        refs_by_cat[cat].append(row["image"])

        records: list[UnifiedSampleRecord] = []
        for row in rows:
            if row["split"] != "test":
                continue
            category = row["object"]
            is_anomalous = row["label"] != "normal"
            img_path = root / row["image"]
            mask_rel = (row.get("mask") or "").strip()
            if is_anomalous and not mask_rel:
                raise FileNotFoundError(
                    f"Missing mask path in VisA CSV for anomalous sample: {row['image']}"
                )
            mask_path = (root / mask_rel) if is_anomalous else None
            stem = img_path.stem
            label_tag = "anomaly" if is_anomalous else "normal"
            sample_id = f"visa__{category}__{label_tag}__{stem}"
            records.append(
                _build_record(
                    sample_id=sample_id,
                    source_dataset=self.source_dataset,
                    license_spdx=self.license_spdx,
                    split_role="test_external",
                    category=category,
                    root=root,
                    image_path=img_path,
                    is_anomalous=is_anomalous,
                    raw_defect_label=row["label"] if is_anomalous else None,
                    mask_path=mask_path,
                    reference_image_relpaths=refs_by_cat.get(category, []),
                )
            )
        return records


class RealIADAdapter(DatasetAdapter):
    """Adapter for Real-IAD-1024 JSON metadata layout (realiad_jsons/<category>.json)."""

    source_dataset: SourceDataset = "realiad_1024"

    def build_records(self, root: Path) -> list[UnifiedSampleRecord]:
        json_dir = root / "realiad_jsons"
        if not json_dir.is_dir():
            raise FileNotFoundError(
                f"Real-IAD JSON metadata directory not found: {json_dir}. "
                "Verify exact archive layout on cloud SSD before running manifest build."
            )

        records: list[UnifiedSampleRecord] = []
        for meta_file in sorted(json_dir.glob("*.json")):
            category = meta_file.stem
            split_role = _realiad_split_role(category)
            if split_role is None:
                continue
            payload = json.loads(meta_file.read_text(encoding="utf-8"))
            train_entries = payload.get("train", [])
            refs = [
                e["image_path"]
                for e in train_entries
                if e.get("anomaly_class") == "OK" and "image_path" in e
            ][:3]

            for entry in payload.get("test", []):
                img_rel = entry["image_path"]
                img_path = root / img_rel
                raw_cls = entry.get("anomaly_class", "OK")
                is_anomalous = raw_cls != "OK"
                mask_rel = (entry.get("mask_path") or "").strip()
                if is_anomalous and not mask_rel:
                    raise FileNotFoundError(
                        f"Missing mask path in Real-IAD metadata for anomalous sample: {img_rel}"
                    )
                mask_path = (root / mask_rel) if is_anomalous else None
                view_id = entry.get("view_id")
                stem = Path(img_rel).stem
                sample_id = f"realiad1024__{category}__{raw_cls}__{stem}"
                records.append(
                    _build_record(
                        sample_id=sample_id,
                        source_dataset=self.source_dataset,
                        license_spdx=self.license_spdx,
                        split_role=split_role,
                        category=category,
                        root=root,
                        image_path=img_path,
                        is_anomalous=is_anomalous,
                        raw_defect_label=raw_cls if is_anomalous else None,
                        mask_path=mask_path,
                        view_id=view_id,
                        reference_image_relpaths=refs,
                    )
                )
        return records


class MMADAdapter(DatasetAdapter):
    """Adapter for MMAD VQA-only JSON manifest (mmad.json)."""

    source_dataset: SourceDataset = "mmad"

    def build_records(self, root: Path) -> list[UnifiedSampleRecord]:
        meta_path = root / "mmad.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"MMAD manifest JSON not found: {meta_path}")

        data = json.loads(meta_path.read_text(encoding="utf-8"))
        records: list[UnifiedSampleRecord] = []
        for idx, (img_rel, entry) in enumerate(sorted(data.items())):
            img_path = root / img_rel
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing MMAD image: {img_path}")
            parts = Path(img_rel).parts
            category = parts[1] if len(parts) > 1 else "unknown"
            raw_label = entry.get("defect_name")
            is_anomalous = bool(entry.get("is_anomalous", raw_label not in (None, "good", "OK")))
            records.append(
                _build_record(
                    sample_id=f"mmad__{category}__{idx:05d}",
                    source_dataset=self.source_dataset,
                    license_spdx=self.license_spdx,
                    split_role="test_external",
                    category=category,
                    root=root,
                    image_path=img_path,
                    is_anomalous=is_anomalous,
                    raw_defect_label=raw_label if is_anomalous else None,
                    mask_path=None,
                )
            )
        return records


ADAPTERS: Final[dict[SourceDataset, type[DatasetAdapter]]] = {
    "realiad_1024": RealIADAdapter,
    "mvtec_ad": MVTecAdapter,
    "visa": VisAAdapter,
    "mpdd": MPDDAdapter,
    "mmad": MMADAdapter,
}
