"""Dataset manifest adapters for Real-IAD-1024, MVTec AD, VisA, MPDD, and MMAD.

Adapters only read files on disk when explicitly invoked (on cloud runners or
with tiny synthetic pytest directories). No adapter downloads data.
"""

from __future__ import annotations

import csv
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Collection
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml
from PIL import Image

from owl.common.hashing import dhash64_file, sha256_file
from owl.data.masks import compute_defect_area_ratio, extract_bboxes_norm
from owl.data.schemas import (
    DefectTaxonomy,
    SourceDataset,
    SourceSplit,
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
    # VisA and MMAD only say that a defect exists, not which kind.
    if normalized in {"anomaly", "bad"}:
        return "unspecified_anomaly"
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
    source_split: SourceSplit = "test",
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
        source_split=source_split,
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


def _build_from_spec(spec: dict[str, Any]) -> UnifiedSampleRecord:
    return _build_record(**spec)


def build_from_specs(
    specs: list[dict[str, Any]], *, workers: int = 1, limit: int | None = None
) -> list[UnifiedSampleRecord]:
    """Hash and measure every spec, in order. `limit` keeps an evenly spaced subset."""
    if limit is not None and len(specs) > limit:
        specs = [specs[i * len(specs) // limit] for i in range(limit)]
    if workers <= 1:
        return [_build_from_spec(s) for s in specs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_build_from_spec, specs, chunksize=16))


def _realiad_split_role(category: str) -> SplitRole | None:
    if category in REALIAD_TRAIN_CATEGORIES:
        return "train"
    if category in REALIAD_VAL_CALIB_CATEGORIES:
        return "val_calib"
    if category in REALIAD_TEST_UNSEEN_CATEGORIES:
        return "test_in_domain"
    return None


def _realiad_view_id(image_path: str) -> str:
    """Return the camera view ("C1".."C5") encoded in a Real-IAD file name."""
    match = re.search(r"_(C[1-5])_", Path(image_path).name)
    if match is None:
        raise ValueError(f"No camera view in Real-IAD file name: {image_path}")
    return match.group(1)


class DatasetAdapter(ABC):
    """Abstract manifest builder for a single dataset root directory."""

    source_dataset: SourceDataset
    license_spdx: str = "CC-BY-NC-SA-4.0"

    @abstractmethod
    def iter_specs(self, root: Path) -> list[dict[str, Any]]:
        """Scan a dataset directory and list the evaluation samples to build."""

    def build_records(
        self, root: Path, *, workers: int = 1, limit: int | None = None
    ) -> list[UnifiedSampleRecord]:
        """Scan a dataset directory and emit validated manifest records."""
        return build_from_specs(self.iter_specs(root), workers=workers, limit=limit)


class _MVTecStyleAdapter(DatasetAdapter):
    """Shared adapter for MVTec AD and MPDD folder layouts."""

    def iter_specs(self, root: Path) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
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
                    specs.append(
                        dict(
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
        return specs


class MVTecAdapter(_MVTecStyleAdapter):
    """Adapter for MVTec AD official test split."""

    source_dataset: SourceDataset = "mvtec_ad"


class MPDDAdapter(_MVTecStyleAdapter):
    """Adapter for MPDD official test split (uses MVTec-compatible directory layout)."""

    source_dataset: SourceDataset = "mpdd"


class VisAAdapter(DatasetAdapter):
    """Adapter for VisA using split_csv/1cls.csv."""

    source_dataset: SourceDataset = "visa"

    def iter_specs(self, root: Path) -> list[dict[str, Any]]:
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

        specs: list[dict[str, Any]] = []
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
            specs.append(
                dict(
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
        return specs


class RealIADAdapter(DatasetAdapter):
    """Adapter for Real-IAD-1024.

    Expected layout: `realiad_jsons/<category>.json` next to `<category>/{OK,NG}/...`.
    Paths in the JSON are relative to its `meta.prefix` (`"<category>/"`). A view of a defective
    part in which the defect cannot be seen is officially labelled `OK` and has no mask.
    """

    source_dataset: SourceDataset = "realiad_1024"

    def __init__(self, categories: Collection[str] | None = None) -> None:
        self.categories = None if categories is None else frozenset(categories)

    def iter_specs(self, root: Path) -> list[dict[str, Any]]:
        return self._specs(root, "test")

    def build_reference_records(
        self, root: Path, *, workers: int = 1, limit: int | None = None
    ) -> list[UnifiedSampleRecord]:
        """Records for the official `train` normals (reference pool, never evaluation samples)."""
        return build_from_specs(self._specs(root, "train"), workers=workers, limit=limit)

    def _specs(self, root: Path, source_split: SourceSplit) -> list[dict[str, Any]]:
        json_dir = root / "realiad_jsons"
        if not json_dir.is_dir():
            raise FileNotFoundError(f"Real-IAD JSON metadata directory not found: {json_dir}")

        specs: list[dict[str, Any]] = []
        for meta_file in sorted(json_dir.glob("*.json")):
            category = meta_file.stem
            split_role = _realiad_split_role(category)
            if split_role is None:
                continue
            if self.categories is not None and category not in self.categories:
                continue
            payload = json.loads(meta_file.read_text(encoding="utf-8"))
            prefix = payload["meta"]["prefix"]

            refs_by_view: dict[str | None, list[str]] = {}
            for entry in payload["train"]:
                if entry["anomaly_class"] != "OK":
                    raise ValueError(f"Real-IAD train entry is not normal: {entry['image_path']}")
                view_refs = refs_by_view.setdefault(_realiad_view_id(entry["image_path"]), [])
                if len(view_refs) < 3:
                    view_refs.append(prefix + entry["image_path"])

            for entry in payload[source_split]:
                img_rel = prefix + entry["image_path"]
                raw_cls = entry["anomaly_class"]
                is_anomalous = raw_cls != "OK"
                mask_rel = entry.get("mask_path")
                if is_anomalous and not mask_rel:
                    raise FileNotFoundError(
                        f"Missing mask path in Real-IAD metadata for anomalous sample: {img_rel}"
                    )
                view_id = _realiad_view_id(img_rel)
                specs.append(
                    dict(
                        sample_id=f"realiad1024__{category}__{raw_cls}__{Path(img_rel).stem}",
                        source_dataset=self.source_dataset,
                        license_spdx=self.license_spdx,
                        split_role=split_role,
                        source_split=source_split,
                        category=category,
                        root=root,
                        image_path=root / img_rel,
                        is_anomalous=is_anomalous,
                        raw_defect_label=raw_cls if is_anomalous else None,
                        mask_path=(root / (prefix + mask_rel)) if is_anomalous else None,
                        view_id=view_id,
                        reference_image_relpaths=(
                            refs_by_view.get(view_id, []) if source_split == "test" else []
                        ),
                    )
                )
        return specs


class MMADAdapter(DatasetAdapter):
    """Adapter for MMAD VQA-only JSON manifest (mmad.json).

    MMAD has no explicit label field. The query's parent folder is the label, and defective
    queries also carry a `mask_path`; the two must agree.
    """

    source_dataset: SourceDataset = "mmad"

    def iter_specs(self, root: Path) -> list[dict[str, Any]]:
        meta_path = root / "mmad.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"MMAD manifest JSON not found: {meta_path}")

        data = json.loads(meta_path.read_text(encoding="utf-8"))
        specs: list[dict[str, Any]] = []
        for idx, (img_rel, entry) in enumerate(sorted(data.items())):
            img_path = root / img_rel
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing MMAD image: {img_path}")
            category = Path(img_rel).parts[1]
            raw_label = img_path.parent.name
            is_anomalous = raw_label != "good"
            if is_anomalous != bool(entry.get("mask_path")):
                raise ValueError(f"MMAD folder label and mask_path disagree: {img_rel}")
            specs.append(
                dict(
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
        return specs


ADAPTERS: Final[dict[SourceDataset, type[DatasetAdapter]]] = {
    "realiad_1024": RealIADAdapter,
    "mvtec_ad": MVTecAdapter,
    "visa": VisAAdapter,
    "mpdd": MPDDAdapter,
    "mmad": MMADAdapter,
}
