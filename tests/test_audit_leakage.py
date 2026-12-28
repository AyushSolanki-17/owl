"""Unit tests for scripts/data/audit_leakage.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from owl.common.hashing import hamming_distance_hex
from owl.data.schemas import UnifiedSampleRecord

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "data" / "audit_leakage.py"
_SPEC = importlib.util.spec_from_file_location("audit_leakage", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
audit_leakage = importlib.util.module_from_spec(_SPEC)
sys.modules["audit_leakage"] = audit_leakage
_SPEC.loader.exec_module(audit_leakage)


def _rec(
    sample_id: str,
    *,
    source_dataset: str = "realiad_1024",
    split_role: str = "train",
    category: str = "pcb",
    sha256: str = "a" * 64,
    phash64: str = "0000000000000000",
) -> UnifiedSampleRecord:
    return UnifiedSampleRecord(
        sample_id=sample_id,
        source_dataset=source_dataset,  # type: ignore[arg-type]
        license_spdx="CC-BY-NC-SA-4.0",
        split_role=split_role,  # type: ignore[arg-type]
        category=category,
        image_relpath=f"{category}/{sample_id}.png",
        image_sha256=sha256,
        image_phash64=phash64,
        width=1024,
        height=1024,
        is_anomalous=False,
        canonical_defect_type="none",
    )


def test_clean_split_passes() -> None:
    records = [
        _rec("tr_1", sha256="1" * 64, phash64="0000000000000000"),
        _rec(
            "ev_1",
            source_dataset="mvtec_ad",
            split_role="test_external",
            sha256="2" * 64,
            phash64="ffffffffffffffff",
        ),
    ]
    report = audit_leakage.audit_records(records, max_hamming=4)
    assert report.passed
    assert report.violations == []


def test_detects_sha256_and_dhash_collisions() -> None:
    records = [
        _rec("tr_exact", sha256="a" * 64, phash64="0000000000000000"),
        _rec("tr_near", sha256="b" * 64, phash64="1111111111111110"),
        _rec(
            "ev_exact",
            source_dataset="mvtec_ad",
            split_role="test_external",
            sha256="a" * 64,
            phash64="0000000000000000",
        ),
        _rec(
            "ev_near",
            source_dataset="visa",
            split_role="test_external",
            sha256="c" * 64,
            # Hamming distance 1 from tr_near.
            phash64="1111111111111111",
        ),
    ]
    report = audit_leakage.audit_records(records, max_hamming=4)
    assert not report.passed
    kinds = {v.kind for v in report.violations}
    assert "sha256_collision" in kinds
    assert "dhash_near_duplicate" in kinds


def test_detects_realiad_category_mismatch() -> None:
    records = [
        _rec("bad_train_cat", category="tape", split_role="train", sha256="1" * 64),
        _rec(
            "bad_smoke_cat",
            category="button_battery",
            split_role="cloud_smoke",
            sha256="2" * 64,
            phash64="2222222222222222",
        ),
        _rec(
            "bad_test_cat",
            category="pcb",
            split_role="test_in_domain",
            sha256="3" * 64,
            phash64="3333333333333333",
        ),
    ]
    report = audit_leakage.audit_records(records, max_hamming=4)
    assert not report.passed
    domain_violations = [v for v in report.violations if v.kind == "domain_isolation"]
    assert {v.sample_id_a for v in domain_violations} >= {
        "bad_train_cat",
        "bad_smoke_cat",
        "bad_test_cat",
    }


def test_detects_val_calib_source_dataset_violation() -> None:
    records = [
        _rec("tr_1", sha256="1" * 64, phash64="0000000000000000"),
        _rec(
            "bad_calib_visa",
            source_dataset="visa",
            split_role="val_calib",
            category="sim_card_set",
            sha256="2" * 64,
            phash64="ffffffffffffffff",
        ),
        _rec(
            "ok_calib",
            source_dataset="realiad_1024",
            split_role="val_calib",
            category="switch",
            sha256="3" * 64,
            phash64="aaaaaaaaaaaaaaaa",
        ),
    ]
    report = audit_leakage.audit_records(records, max_hamming=4)
    assert not report.passed
    domain_ids = {v.sample_id_a for v in report.violations if v.kind == "domain_isolation"}
    assert "bad_calib_visa" in domain_ids
    assert "ok_calib" not in domain_ids


def test_detects_val_calib_vs_test_overlap() -> None:
    records = [
        _rec("tr_1", sha256="1" * 64, phash64="0000000000000000"),
        _rec(
            "calib_exact",
            split_role="val_calib",
            category="sim_card_set",
            sha256="2" * 64,
            phash64="2222222222222222",
        ),
        _rec(
            "calib_near",
            split_role="val_calib",
            category="switch",
            sha256="3" * 64,
            phash64="4444444444444440",
        ),
        _rec(
            "test_exact",
            source_dataset="mvtec_ad",
            split_role="test_external",
            category="screw",
            sha256="2" * 64,
            phash64="2222222222222222",
        ),
        _rec(
            "test_near",
            split_role="test_in_domain",
            category="tape",
            sha256="4" * 64,
            phash64="4444444444444441",
        ),
    ]
    report = audit_leakage.audit_records(records, max_hamming=4)
    assert not report.passed
    assert report.val_calib_records == 2
    assert report.test_records == 2
    pairs = {(v.kind, v.sample_id_a, v.sample_id_b) for v in report.violations}
    assert ("sha256_collision", "calib_exact", "test_exact") in pairs
    assert ("dhash_near_duplicate", "calib_near", "test_near") in pairs


def test_empty_sides_fail_unless_allowed() -> None:
    only_train = [_rec("tr_1", sha256="1" * 64, phash64="0000000000000000")]
    only_eval = [
        _rec(
            "ev_1",
            source_dataset="mvtec_ad",
            split_role="test_external",
            category="screw",
            sha256="2" * 64,
            phash64="ffffffffffffffff",
        )
    ]

    rep_train = audit_leakage.audit_records(only_train)
    assert not rep_train.passed
    assert any(v.kind == "empty_split" for v in rep_train.violations)

    rep_eval = audit_leakage.audit_records(only_eval)
    assert not rep_eval.passed
    assert any(v.kind == "empty_split" for v in rep_eval.violations)

    assert audit_leakage.audit_records(only_train, allow_empty=True).passed
    assert audit_leakage.audit_records(only_eval, allow_empty=True).passed


def test_detects_domain_isolation_violation_and_duplicate_id() -> None:
    records = [
        _rec("bad_train", source_dataset="mvtec_ad", split_role="train", sha256="1" * 64),
        _rec("dup_id", sha256="2" * 64, phash64="0000000000000000"),
        _rec("dup_id", split_role="val_calib", sha256="3" * 64, phash64="ffffffffffffffff"),
    ]
    report = audit_leakage.audit_records(records, max_hamming=4)
    assert not report.passed
    kinds = {v.kind for v in report.violations}
    assert "domain_isolation" in kinds
    assert "duplicate_sample_id" in kinds


def test_cli_exit_codes_and_report(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    report_path = tmp_path / "report.json"

    clean = [
        _rec("tr_1", sha256="1" * 64, phash64="0000000000000000"),
        _rec(
            "ev_1",
            source_dataset="mpdd",
            split_role="test_external",
            sha256="2" * 64,
            phash64="aaaaaaaaaaaaaaaa",
        ),
    ]
    manifest.write_text("\n".join(r.model_dump_json() for r in clean) + "\n", encoding="utf-8")
    assert audit_leakage.main(["--manifests", str(manifest), "--report", str(report_path)]) == 0
    assert json.loads(report_path.read_text(encoding="utf-8"))["violations"] == []

    dirty = [
        _rec("tr_1", sha256="1" * 64, phash64="0000000000000000"),
        _rec(
            "ev_1",
            source_dataset="mpdd",
            split_role="test_external",
            sha256="1" * 64,
            phash64="0000000000000000",
        ),
    ]
    manifest.write_text("\n".join(r.model_dump_json() for r in dirty) + "\n", encoding="utf-8")
    assert audit_leakage.main(["--manifests", str(manifest)]) == 1


@pytest.mark.parametrize("numpy_1x", [False, True])
def test_vectorized_audit_matches_brute_force(
    numpy_1x: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if numpy_1x:
        monkeypatch.delattr(np, "bitwise_count", raising=False)
    monkeypatch.setattr(audit_leakage, "_CHUNK_PAIRS", 100)  # Force several chunks.
    monkeypatch.setattr(audit_leakage, "MAX_STORED_PER_KIND", 5)
    rng = np.random.default_rng(42)
    base = int(rng.integers(0, 2**63))
    hashes = []
    for _ in range(60):
        flips = rng.choice(64, size=int(rng.integers(0, 9)), replace=False)
        hashes.append(f"{base ^ sum(1 << int(b) for b in flips):016x}")
    records = [
        _rec(
            f"r{i}",
            split_role="train" if i < 35 else "test_in_domain",
            category="pcb" if i < 35 else "tape",
            sha256=f"{i:064x}",
            phash64=h,
        )
        for i, h in enumerate(hashes)
    ]
    expected = sum(hamming_distance_hex(a, b) <= 4 for a in hashes[:35] for b in hashes[35:])
    assert expected > 5
    report = audit_leakage.audit_records(records)
    assert report.violation_counts == {"dhash_near_duplicate": expected}
    assert len(report.violations) == 5  # Details are capped; the count is not.
    assert not report.passed
