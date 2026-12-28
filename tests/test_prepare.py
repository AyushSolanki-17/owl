"""Tests for real dataset layouts, download/extract logic, preparation and the Kaggle notebook.

Layouts mirror the real archives (checked against samples on 2026-12-28); images are synthetic.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from owl.data.adapters import MMADAdapter, RealIADAdapter

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


prepare = _load("prepare_manifests", "scripts/data/prepare_manifests.py")
run_prepare = _load("run_prepare", "scripts/kaggle/run_prepare.py")
cloud_fetch = prepare.cloud_fetch


def _image(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 256, (8, 9, 3), dtype=np.uint8)
    Image.fromarray(pixels).resize((72, 64), Image.Resampling.NEAREST).save(path)


def _mask(path: Path) -> None:
    mask = np.zeros((64, 72), dtype=np.uint8)
    mask[10:14, 20:30] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(path)


def _realiad_category(root: Path, category: str, seed: int) -> None:
    """Real layout: JSON paths relative to `<category>/`, and a hidden-defect view marked OK."""

    def entry(path: str, cls: str = "OK", mask: str | None = None) -> dict[str, object]:
        nonlocal seed
        seed += 1
        _image(root / category / path, seed)
        if mask:
            _mask(root / category / mask)
        return {"category": category, "anomaly_class": cls, "image_path": path, "mask_path": mask}

    ng = f"NG/HS/S0001/{category}__0001_NG_HS"
    payload = {
        "meta": {"prefix": f"{category}/", "normal_class": "OK", "pre_transform": False},
        "train": [
            entry(f"OK/S000{s}/{category}_000{s}_OK_C{v}_2023.jpg") for s in (4, 5) for v in (1, 2)
        ],
        "test": [
            entry(f"OK/S0001/{category}_0001_OK_C1_2023.jpg"),
            entry(f"{ng}_C1_2023.jpg", "HS", f"{ng}_C1_2023.png"),
            entry(f"{ng}_C2_2023.jpg"),
        ],
    }
    (root / "realiad_jsons").mkdir(parents=True, exist_ok=True)
    (root / "realiad_jsons" / f"{category}.json").write_text(json.dumps(payload))


def test_realiad_real_layout(tmp_path: Path) -> None:
    _realiad_category(tmp_path, "audiojack", 0)
    records = RealIADAdapter().build_records(tmp_path)

    assert [r.is_anomalous for r in records] == [False, True, False]
    assert [r.view_id for r in records] == ["C1", "C1", "C2"]
    assert records[1].mask_relpath == "audiojack/NG/HS/S0001/audiojack__0001_NG_HS_C1_2023.png"
    assert len(records[1].gt_bboxes_norm) == 1
    # References are train normals taken from the same camera view.
    assert records[2].reference_image_relpaths == [
        "audiojack/OK/S0004/audiojack_0004_OK_C2_2023.jpg",
        "audiojack/OK/S0005/audiojack_0005_OK_C2_2023.jpg",
    ]
    assert {r.source_split for r in records} == {"test"}

    refs = RealIADAdapter().build_reference_records(tmp_path)
    assert len(refs) == 4
    assert {r.source_split for r in refs} == {"train"}
    assert RealIADAdapter(categories=["pcb"]).build_records(tmp_path) == []


def test_mmad_labels_come_from_folder(tmp_path: Path) -> None:
    good, bad = "VisA/pcb1/test/good/0.JPG", "VisA/pcb1/test/bad/0.JPG"
    _image(tmp_path / good, 1)
    _image(tmp_path / bad, 2)
    data = {good: {"mask_path": ""}, bad: {"mask_path": "ground_truth/bad/0.png"}}
    (tmp_path / "mmad.json").write_text(json.dumps(data))
    labels = {r.image_relpath: r.is_anomalous for r in MMADAdapter().build_records(tmp_path)}
    assert labels == {good: False, bad: True}

    data[bad]["mask_path"] = ""
    (tmp_path / "mmad.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="disagree"):
        MMADAdapter().build_records(tmp_path)


def test_extract_images_skips_junk_and_reports_missing(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name in ("A/x.png", "A/y.JPG", "A/x.txt", "__MACOSX/A/._x.png"):
            zf.writestr(name, b"0")
    assert cloud_fetch.extract_images(archive, tmp_path / "all") == 2
    assert cloud_fetch.extract_images(archive, tmp_path / "one", only={"A/x.png"}) == 1
    assert not (tmp_path / "one" / "A" / "y.JPG").exists()
    with pytest.raises(FileNotFoundError, match="missing in a.zip"):
        cloud_fetch.extract_images(archive, tmp_path / "bad", only={"A/z.png"})


@pytest.fixture
def fake_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Serve zipped synthetic Real-IAD categories in place of Hugging Face."""
    source = tmp_path / "source"
    for i, category in enumerate(("audiojack", "sim_card_set", "tape")):
        _realiad_category(source, category, 100 * (i + 1))
    calls: list[str] = []

    def fake(repo: str, revision: str, filename: str, downloads: Path) -> Path:
        calls.append(filename)
        target = downloads / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        folder = Path(filename).stem
        with zipfile.ZipFile(target, "w") as zf:
            for path in sorted((source / folder).rglob("*")):
                zf.write(path, path.relative_to(source))
        return target

    monkeypatch.setattr(cloud_fetch, "_hf_file", fake)
    return calls


def test_prepare_fetches_audits_cleans_up_and_resumes(tmp_path: Path, fake_hub: list[str]) -> None:
    data, out = tmp_path / "data", tmp_path / "out"
    units = [f"realiad_1024__{c}" for c in ("audiojack", "sim_card_set", "tape")]
    args = ["--data-dir", str(data), "--out", str(out), "--workers", "2", "--force", "--units"]
    assert prepare.main([*args, *units[:2]]) == 0
    assert not (data / "realiad_1024" / "audiojack").exists()
    assert not list((data / "_downloads").rglob("audiojack.zip"))

    fake_hub.clear()
    assert prepare.main([*args, *units]) == 0
    assert "realiad_1024/audiojack.zip" not in fake_hub  # Finished units are not fetched again.
    index = json.loads((out / "index.json").read_text())
    assert index["audit_passed"] is True
    assert index["complete"] is False
    assert index["records_by_split"] == {
        f"{role}/{split}": n
        for role in ("train", "val_calib", "test_in_domain")
        for split, n in (("test", 3), ("train", 4))
    }


def test_prepare_saves_everything_when_audit_fails(tmp_path: Path) -> None:
    root = tmp_path / "realiad_1024"
    _realiad_category(root, "audiojack", 5)
    _realiad_category(root, "tape", 5)  # Same seeds, so the images are identical.
    units = ["realiad_1024__audiojack", "realiad_1024__tape"]
    out = tmp_path / "out"
    args = ["--data-dir", str(tmp_path), "--out", str(out), "--workers", "1", "--no-fetch"]
    assert prepare.main([*args, "--units", *units]) == 3
    report = json.loads((out / "audit_report.json").read_text())
    assert report["violation_counts"]["sha256_collision"] == 7
    assert (root / "audiojack").is_dir()  # --no-fetch never deletes the caller's files.


def test_prepare_refuses_macos_and_checks_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prepare.sys, "platform", "darwin")
    assert prepare.main(["--smoke"]) == 2
    with pytest.raises(ValueError, match="expected"):
        prepare.check_counts("mvtec_ad", [])


@pytest.fixture
def fake_kaggle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stand-in for kagglehub that stores uploaded datasets in a folder."""
    remote = tmp_path / "remote"

    def upload(handle: str, folder: str, version_notes: str = "") -> None:
        target = remote / handle.split("/")[1]
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(folder, target)

    def download(handle: str) -> str:
        target = remote / handle.split("/")[1]
        if not target.exists():
            raise FileNotFoundError(handle)
        return str(target)

    hub = types.SimpleNamespace(
        whoami=lambda verbose=True: {"username": "tester"},
        dataset_upload=upload,
        dataset_download=download,
    )
    monkeypatch.setitem(sys.modules, "kagglehub", hub)
    monkeypatch.setattr(run_prepare, "code_version", lambda: "v1")
    return remote


def test_kaggle_run_saves_then_restores_only_same_code(
    tmp_path: Path, fake_kaggle: Path, monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    data, work = tmp_path / "temp" / "data", tmp_path / "work"
    _realiad_category(data / "realiad_1024", "audiojack", 100)
    _realiad_category(data / "realiad_1024", "tape", 200)
    units = ["realiad_1024__audiojack", "realiad_1024__tape"]
    args = ["--data-dir", str(data), "--out-root", str(work), "--no-fetch", "--units", *units]

    assert run_prepare.main(args) == 0
    assert (fake_kaggle / run_prepare.DATASET_SLUG / "index.json").is_file()
    assert (work / "owl_prepared.zip").is_file()

    shutil.rmtree(work)  # The session died: finished parts come back from the dataset.
    assert run_prepare.main(args) == 0
    output = capfd.readouterr().out
    assert "Restored 2 finished parts" in output
    assert output.count("[skip]") == 2

    shutil.rmtree(work)
    monkeypatch.setattr(run_prepare, "code_version", lambda: "v2")
    assert run_prepare.main(args) == 0
    output = capfd.readouterr().out
    assert "different code" in output
    assert "[skip]" not in output


def test_kaggle_run_refuses_when_results_cannot_be_saved(
    tmp_path: Path, fake_kaggle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("unauthenticated")

    monkeypatch.setattr(sys.modules["kagglehub"], "dataset_upload", broken)
    args = ["--data-dir", str(tmp_path / "temp" / "data"), "--out-root", str(tmp_path / "work")]
    assert run_prepare.main(args) == 1
    assert not (tmp_path / "work").exists()


def test_notebooks_have_no_outputs() -> None:
    notebooks = list((ROOT / "notebooks").glob("*.ipynb"))
    assert notebooks
    for path in notebooks:
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        assert all(not c.get("outputs") and not c.get("execution_count") for c in cells)
