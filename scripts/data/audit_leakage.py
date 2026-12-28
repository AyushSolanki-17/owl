#!/usr/bin/env python3
"""Cross-split leakage auditor for OWL dataset manifests.

Checks ADR-002 domain isolation, duplicate sample IDs, exact SHA-256 collisions,
and 64-bit dHash near-duplicate collisions (Hamming distance <= 4 by default)
between training splits (train, cloud_smoke) and validation/test splits
(val_calib, test_in_domain, test_external).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from owl.data.adapters import (
    REALIAD_CLOUD_SMOKE_CATEGORIES,
    REALIAD_TEST_UNSEEN_CATEGORIES,
    REALIAD_TRAIN_CATEGORIES,
    REALIAD_VAL_CALIB_CATEGORIES,
)
from owl.data.schemas import UnifiedSampleRecord

TRAIN_ROLES = frozenset({"train", "cloud_smoke"})
VAL_CALIB_ROLES = frozenset({"val_calib"})
TEST_ROLES = frozenset({"test_in_domain", "test_external"})
ALLOWED_TRAIN_DATASETS = frozenset({"realiad_1024"})
REALIAD_ROLE_CATEGORIES: dict[str, frozenset[str]] = {
    "cloud_smoke": frozenset(REALIAD_CLOUD_SMOKE_CATEGORIES),
    "train": frozenset(REALIAD_TRAIN_CATEGORIES),
    "val_calib": frozenset(REALIAD_VAL_CALIB_CATEGORIES),
    "test_in_domain": frozenset(REALIAD_TEST_UNSEEN_CATEGORIES),
}

# Keep reports readable and bounded; `violation_counts` always holds the full totals.
MAX_STORED_PER_KIND = 1000
_CHUNK_PAIRS = 20_000_000

ViolationKind = Literal[
    "domain_isolation",
    "duplicate_sample_id",
    "sha256_collision",
    "dhash_near_duplicate",
    "empty_split",
]


class LeakageViolation(BaseModel):
    """Single cross-split or domain-isolation violation."""

    kind: ViolationKind
    sample_id_a: str
    sample_id_b: str | None = None
    detail: str
    hamming_distance: int | None = None


class LeakageReport(BaseModel):
    """Structured audit report produced by audit_records."""

    total_records: int
    train_records: int
    val_calib_records: int
    test_records: int
    max_hamming: int
    violation_counts: dict[str, int] = Field(default_factory=dict)
    violations: list[LeakageViolation] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.violation_counts


def _popcount64(values: np.ndarray) -> np.ndarray:
    """Count set bits in a uint64 array (works on NumPy 1.x, which lacks bitwise_count)."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    v = values - ((values >> np.uint64(1)) & np.uint64(0x5555555555555555))
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((v * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


def _check_cross_group_collisions(
    group_a: Sequence[UnifiedSampleRecord],
    group_b: Sequence[UnifiedSampleRecord],
    *,
    max_hamming: int,
) -> tuple[list[LeakageViolation], Counter[str]]:
    """Compare every pair across two groups by SHA-256 and dHash64.

    Every collision is counted; details are kept for the first MAX_STORED_PER_KIND of each kind.
    """
    violations: list[LeakageViolation] = []
    counts: Counter[str] = Counter()
    if not group_a or not group_b:
        return violations, counts

    by_sha_a: dict[str, list[UnifiedSampleRecord]] = {}
    for rec in group_a:
        by_sha_a.setdefault(rec.image_sha256, []).append(rec)
    for rec_b in group_b:
        for rec_a in by_sha_a.get(rec_b.image_sha256, []):
            counts["sha256_collision"] += 1
            if counts["sha256_collision"] <= MAX_STORED_PER_KIND:
                violations.append(
                    LeakageViolation(
                        kind="sha256_collision",
                        sample_id_a=rec_a.sample_id,
                        sample_id_b=rec_b.sample_id,
                        detail=(
                            f"Exact SHA-256 match between {rec_a.split_role} "
                            f"({rec_a.source_dataset}) and {rec_b.split_role} "
                            f"({rec_b.source_dataset})"
                        ),
                        hamming_distance=0,
                    )
                )

    hashes_a = np.array([int(r.image_phash64, 16) for r in group_a], dtype=np.uint64)
    hashes_b = np.array([int(r.image_phash64, 16) for r in group_b], dtype=np.uint64)
    step = max(1, _CHUNK_PAIRS // len(group_a))
    for start in range(0, len(group_b), step):
        chunk = hashes_b[start : start + step]
        dist = _popcount64(chunk[:, None] ^ hashes_a[None, :])
        for off_b, idx_a in np.argwhere(dist <= max_hamming):
            rec_a, rec_b = group_a[idx_a], group_b[start + off_b]
            if rec_a.image_sha256 == rec_b.image_sha256:
                continue  # Already reported as an exact match.
            counts["dhash_near_duplicate"] += 1
            if counts["dhash_near_duplicate"] > MAX_STORED_PER_KIND:
                continue
            distance = int(dist[off_b, idx_a])
            violations.append(
                LeakageViolation(
                    kind="dhash_near_duplicate",
                    sample_id_a=rec_a.sample_id,
                    sample_id_b=rec_b.sample_id,
                    detail=(
                        f"dHash64 Hamming distance {distance} <= {max_hamming} between "
                        f"{rec_a.split_role} ({rec_a.source_dataset}) and "
                        f"{rec_b.split_role} ({rec_b.source_dataset})"
                    ),
                    hamming_distance=distance,
                )
            )
    return violations, counts


def audit_records(
    records: Iterable[UnifiedSampleRecord],
    max_hamming: int = 4,
    *,
    allow_empty: bool = False,
) -> LeakageReport:
    """Audit manifest records for domain-isolation and cross-split hash collisions."""
    items = list(records)
    counts: Counter[str] = Counter()
    train_items = [r for r in items if r.split_role in TRAIN_ROLES]
    val_calib_items = [r for r in items if r.split_role in VAL_CALIB_ROLES]
    test_items = [r for r in items if r.split_role in TEST_ROLES]

    violations: list[LeakageViolation] = []

    # 0. Guard against empty training or evaluation sides unless explicitly allowed.
    if not allow_empty:
        if not train_items:
            violations.append(
                LeakageViolation(
                    kind="empty_split",
                    sample_id_a="<train>",
                    detail="No training records (train/cloud_smoke) found in manifest",
                )
            )
        if not val_calib_items and not test_items:
            violations.append(
                LeakageViolation(
                    kind="empty_split",
                    sample_id_a="<eval>",
                    detail=(
                        "No evaluation records (val_calib/test_in_domain/test_external) "
                        "found in manifest"
                    ),
                )
            )

    # 1. Duplicate sample_id detection across the whole manifest.
    seen_ids: dict[str, UnifiedSampleRecord] = {}
    for rec in items:
        if rec.sample_id in seen_ids:
            violations.append(
                LeakageViolation(
                    kind="duplicate_sample_id",
                    sample_id_a=seen_ids[rec.sample_id].sample_id,
                    sample_id_b=rec.sample_id,
                    detail=(
                        f"Duplicate sample_id '{rec.sample_id}' across "
                        f"'{seen_ids[rec.sample_id].split_role}' and '{rec.split_role}'"
                    ),
                )
            )
        else:
            seen_ids[rec.sample_id] = rec

    # 2. Strict training/calibration domain and Real-IAD category isolation (ADR-002).
    for rec in items:
        if rec.split_role == "val_calib" and rec.source_dataset not in ALLOWED_TRAIN_DATASETS:
            violations.append(
                LeakageViolation(
                    kind="domain_isolation",
                    sample_id_a=rec.sample_id,
                    detail=(
                        f"Disallowed source_dataset '{rec.source_dataset}' in "
                        f"calibration split 'val_calib' (only realiad_1024 allowed)"
                    ),
                )
            )
        if rec.source_dataset == "realiad_1024":
            allowed_cats = REALIAD_ROLE_CATEGORIES.get(rec.split_role)
            if allowed_cats is None or rec.category not in allowed_cats:
                violations.append(
                    LeakageViolation(
                        kind="domain_isolation",
                        sample_id_a=rec.sample_id,
                        detail=(
                            f"Real-IAD category '{rec.category}' is not allowed in "
                            f"split '{rec.split_role}'"
                        ),
                    )
                )

    for rec in train_items:
        if rec.source_dataset not in ALLOWED_TRAIN_DATASETS:
            violations.append(
                LeakageViolation(
                    kind="domain_isolation",
                    sample_id_a=rec.sample_id,
                    detail=(
                        f"Disallowed source_dataset '{rec.source_dataset}' in "
                        f"training split '{rec.split_role}'"
                    ),
                )
            )

    # 3. Cross-group SHA-256 and dHash64 collisions:
    #    train <-> val_calib, train <-> test, and val_calib <-> test.
    counts.update(v.kind for v in violations)
    for group_a, group_b in (
        (train_items, val_calib_items),
        (train_items, test_items),
        (val_calib_items, test_items),
    ):
        found, found_counts = _check_cross_group_collisions(
            group_a, group_b, max_hamming=max_hamming
        )
        violations.extend(found)
        counts.update(found_counts)

    stored: list[LeakageViolation] = []
    stored_counts: Counter[str] = Counter()
    for violation in violations:
        if stored_counts[violation.kind] < MAX_STORED_PER_KIND:
            stored_counts[violation.kind] += 1
            stored.append(violation)

    return LeakageReport(
        total_records=len(items),
        train_records=len(train_items),
        val_calib_records=len(val_calib_items),
        test_records=len(test_items),
        max_hamming=max_hamming,
        violation_counts=dict(counts),
        violations=stored,
    )


def load_manifests(paths: Sequence[Path]) -> list[UnifiedSampleRecord]:
    """Load and validate JSONL manifest files into UnifiedSampleRecord instances."""
    records: list[UnifiedSampleRecord] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                    records.append(UnifiedSampleRecord.model_validate(payload))
                except Exception as exc:
                    raise ValueError(f"{path}:{lineno}: invalid manifest record: {exc}") from exc
    return records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit OWL manifests for cross-split leakage.")
    parser.add_argument(
        "--manifests",
        nargs="+",
        type=Path,
        required=True,
        help="One or more JSONL manifest files to audit together.",
    )
    parser.add_argument(
        "--max-hamming",
        type=int,
        default=4,
        help="Flag dHash64 pairs with Hamming distance <= this threshold (default: 4).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path to write the JSON audit report.",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Allow manifests with no training records or no evaluation records.",
    )
    args = parser.parse_args(argv)

    records = load_manifests(args.manifests)
    report = audit_records(records, max_hamming=args.max_hamming, allow_empty=args.allow_empty)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if report.passed:
        print(
            f"AUDIT PASSED: {report.total_records} records "
            f"({report.train_records} train, {report.val_calib_records} val_calib, "
            f"{report.test_records} test), 0 violations."
        )
        return 0

    print(
        f"AUDIT FAILED: {sum(report.violation_counts.values())} violation(s) "
        f"{report.violation_counts} across {report.total_records} records.",
        file=sys.stderr,
    )
    for v in report.violations[:20]:
        print(f"  - [{v.kind}] {v.sample_id_a} <-> {v.sample_id_b}: {v.detail}",
              file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
