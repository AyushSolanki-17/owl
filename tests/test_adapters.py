"""Unit tests for dataset adapters, category splits, and cloud_fetch macOS guard."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from owl.data.adapters import (
    ADAPTERS,
    REALIAD_CLOUD_SMOKE_CATEGORIES,
    REALIAD_TEST_UNSEEN_CATEGORIES,
    REALIAD_TRAIN_CATEGORIES,
    REALIAD_VAL_CALIB_CATEGORIES,
    map_defect_taxonomy,
)

_FETCH_PATH = Path(__file__).resolve().parents[1] / "scripts" / "data" / "cloud_fetch.py"
_SPEC = importlib.util.spec_from_file_location("cloud_fetch", _FETCH_PATH)
assert _SPEC is not None and _SPEC.loader is not None
cloud_fetch = importlib.util.module_from_spec(_SPEC)
sys.modules["cloud_fetch"] = cloud_fetch
_SPEC.loader.exec_module(cloud_fetch)


def test_realiad_category_partitions_are_disjoint() -> None:
    train = set(REALIAD_TRAIN_CATEGORIES)
    val = set(REALIAD_VAL_CALIB_CATEGORIES)
    test = set(REALIAD_TEST_UNSEEN_CATEGORIES)
    smoke = set(REALIAD_CLOUD_SMOKE_CATEGORIES)

    assert len(REALIAD_TRAIN_CATEGORIES) == 15
    assert len(REALIAD_VAL_CALIB_CATEGORIES) == 2
    assert len(REALIAD_TEST_UNSEEN_CATEGORIES) == 5
    assert smoke.issubset(train)
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert set(ADAPTERS) == {"realiad_1024", "mvtec_ad", "visa", "mpdd", "mmad"}


def test_defect_taxonomy_mapping() -> None:
    assert map_defect_taxonomy("good", is_anomalous=False) == "none"
    assert map_defect_taxonomy(None, is_anomalous=True) == "unspecified_anomaly"
    assert map_defect_taxonomy("scratch_small", is_anomalous=True) == "surface_scratch_crack"
    assert map_defect_taxonomy("bent_wire", is_anomalous=True) == "deformation_dent_bent"
    assert map_defect_taxonomy("oil_stain", is_anomalous=True) == "contamination_stain_rust"
    assert map_defect_taxonomy("missing_cable", is_anomalous=True) == "missing_or_misplaced_part"
    assert map_defect_taxonomy("pinhole", is_anomalous=True) == "hole_puncture_void"
    assert map_defect_taxonomy("weird_defect", is_anomalous=True) == "other_structural_anomaly"


def test_cloud_fetch_refuses_macos_without_force() -> None:
    with pytest.raises(RuntimeError, match="Refusing to download bulk datasets on macOS"):
        cloud_fetch.check_platform_allowed("darwin", force=False)

    # Allowed on Linux or when explicitly forced.
    cloud_fetch.check_platform_allowed("linux", force=False)
    cloud_fetch.check_platform_allowed("darwin", force=True)

    # Dry-run succeeds even on macOS and prints the 3 smoke categories when requested.
    assert cloud_fetch.main(["--datasets", "realiad_1024", "--smoke-only", "--dry-run"]) == 0
    if sys.platform == "darwin":
        assert cloud_fetch.main(["--datasets", "mvtec_ad"]) == 2
