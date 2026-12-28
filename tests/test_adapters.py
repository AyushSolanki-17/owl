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
    MMADAdapter,
    MPDDAdapter,
    MVTecAdapter,
    RealIADAdapter,
    VisAAdapter,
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
    assert map_defect_taxonomy("bad", is_anomalous=True) == "unspecified_anomaly"
    assert map_defect_taxonomy("anomaly", is_anomalous=True) == "unspecified_anomaly"
    assert map_defect_taxonomy("weird_defect", is_anomalous=True) == "other_structural_anomaly"
    # Substring false positives must not match unrelated codes/words.
    assert map_defect_taxonomy("leak", is_anomalous=True) == "other_structural_anomaly"
    assert map_defect_taxonomy("foil", is_anomalous=True) == "other_structural_anomaly"
    # Exact Real-IAD defect codes (official dataset documentation).
    assert map_defect_taxonomy("AK", is_anomalous=True) == "hole_puncture_void"
    assert map_defect_taxonomy("BX", is_anomalous=True) == "deformation_dent_bent"
    assert map_defect_taxonomy("CH", is_anomalous=True) == "surface_scratch_crack"
    assert map_defect_taxonomy("HS", is_anomalous=True) == "surface_scratch_crack"
    assert map_defect_taxonomy("PS", is_anomalous=True) == "other_structural_anomaly"
    assert map_defect_taxonomy("QS", is_anomalous=True) == "missing_or_misplaced_part"
    assert map_defect_taxonomy("YW", is_anomalous=True) == "contamination_stain_rust"
    assert map_defect_taxonomy("ZW", is_anomalous=True) == "contamination_stain_rust"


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


def test_adapters_raise_on_missing_expected_mask(
    synthetic_mvtec_tree: Path,
    tmp_path: Path,
) -> None:
    import json

    import numpy as np
    from PIL import Image

    # MVTec: remove mask file for anomalous sample.
    mask_file = (
        synthetic_mvtec_tree / "screw" / "ground_truth" / "scratch_head" / "001_mask.png"
    )
    mask_file.unlink()
    with pytest.raises(FileNotFoundError, match="Missing mask"):
        MVTecAdapter().build_records(synthetic_mvtec_tree)

    # MPDD shares MVTec-style layout and must also raise.
    with pytest.raises(FileNotFoundError, match="Missing mask"):
        MPDDAdapter().build_records(synthetic_mvtec_tree)

    # VisA: anomalous row missing mask file.
    visa_root = tmp_path / "visa_mock"
    (visa_root / "split_csv").mkdir(parents=True)
    (visa_root / "pcb1" / "Data" / "Images" / "Anomaly").mkdir(parents=True)
    img_path = visa_root / "pcb1" / "Data" / "Images" / "Anomaly" / "000.JPG"
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(img_path)
    (visa_root / "split_csv" / "1cls.csv").write_text(
        "object,split,label,image,mask\n"
        "pcb1,test,anomaly,pcb1/Data/Images/Anomaly/000.JPG,pcb1/Data/Masks/Anomaly/000.png\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Missing mask"):
        VisAAdapter().build_records(visa_root)

    # Real-IAD: anomalous entry with missing mask file.
    realiad_root = tmp_path / "realiad_mock"
    (realiad_root / "realiad_jsons").mkdir(parents=True)
    (realiad_root / "pcb" / "NG").mkdir(parents=True)
    img_p = realiad_root / "pcb" / "NG" / "pcb_0001_NG_HS_C1_2023.jpg"
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(img_p)
    (realiad_root / "realiad_jsons" / "pcb.json").write_text(
        json.dumps(
            {
                "meta": {"prefix": "pcb/"},
                "train": [],
                "test": [
                    {
                        "anomaly_class": "HS",
                        "image_path": "NG/pcb_0001_NG_HS_C1_2023.jpg",
                        "mask_path": "NG/pcb_0001_NG_HS_C1_2023.png",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Missing mask"):
        RealIADAdapter().build_records(realiad_root)


def test_mmad_adapter_raises_on_missing_image(tmp_path: Path) -> None:
    import json

    mmad_root = tmp_path / "mmad_mock"
    mmad_root.mkdir()
    (mmad_root / "mmad.json").write_text(
        json.dumps({"DS-MVTec/screw/test/good/000.png": {"is_anomalous": False}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Missing MMAD image"):
        MMADAdapter().build_records(mmad_root)
