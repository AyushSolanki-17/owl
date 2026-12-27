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
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from owl.common.hashing import hamming_distance_hex
from owl.data.adapters import (
    REALIAD_CLOUD_SMOKE_CATEGORIES,
    REALIAD_TEST_UNSEEN_CATEGORIES,
    REALIAD_TRAIN_CATEGORIES,
    REALIAD_VAL_CALIB_CATEGORIES,
)
from owl.data.schemas import UnifiedSampleRecord

TRAIN_ROLES = frozenset({"train", "cloud_smoke"})
EVAL_ROLES = frozenset({"val_calib", "test_in_domain", "test_external"})
ALLOWED_TRAIN_DATASETS = frozenset({"realiad_1024"})
REALIAD_ROLE_CATEGORIES: dict[str, frozenset[str]] = {
    "cloud_smoke": frozenset(REALIAD_CLOUD_SMOKE_CATEGORIES),
    "train": frozenset(REALIAD_TRAIN_CATEGORIES),
    "val_calib": frozenset(REALIAD_VAL_CALIB_CATEGORIES),
    "test_in_domain": frozenset(REALIAD_TEST_UNSEEN_CATEGORIES),
}

ViolationKind = Literal[
    "domain_isolation",
    "duplicate_sample_id",
    "sha256_collision",
    "dhash_near_duplicate",
]


class LeakageViolation(BaseModel):
    """Single cross-split or domain-isolation violation."""

    kind: ViolationKind
    train_sample_id: str
    other_sample_id: str | None = None
    detail: str
    hamming_distance: int | None = None


class LeakageReport(BaseModel):
    """Structured audit report produced by audit_records."""

    total_records: int
    train_records: int
    eval_records: int
    max_hamming: int
    violations: list[LeakageViolation] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0


def audit_records(
    records: Iterable[UnifiedSampleRecord],
    max_hamming: int = 4,
) -> LeakageReport:
    """Audit manifest records for domain-isolation and cross-split hash collisions."""
    items = list(records)
    train_items = [r for r in items if r.split_role in TRAIN_ROLES]
    eval_items = [r for r in items if r.split_role in EVAL_ROLES]

    violations: list[LeakageViolation] = []

    # 1. Duplicate sample_id detection across the whole manifest.
    seen_ids: dict[str, UnifiedSampleRecord] = {}
    for rec in items:
        if rec.sample_id in seen_ids:
            violations.append(
                LeakageViolation(
                    kind="duplicate_sample_id",
                    train_sample_id=seen_ids[rec.sample_id].sample_id,
                    other_sample_id=rec.sample_id,
                    detail=(
                        f"Duplicate sample_id '{rec.sample_id}' across "
                        f"'{seen_ids[rec.sample_id].split_role}' and '{rec.split_role}'"
                    ),
                )
            )
        else:
            seen_ids[rec.sample_id] = rec

    # 2. Strict training domain and Real-IAD category isolation (ADR-002).
    train_by_sha: dict[str, list[UnifiedSampleRecord]] = {}
    for rec in items:
        if rec.split_role == "val_calib" and rec.source_dataset not in ALLOWED_TRAIN_DATASETS:
            violations.append(
                LeakageViolation(
                    kind="domain_isolation",
                    train_sample_id=rec.sample_id,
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
                        train_sample_id=rec.sample_id,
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
                    train_sample_id=rec.sample_id,
                    detail=(
                        f"Disallowed source_dataset '{rec.source_dataset}' in "
                        f"training split '{rec.split_role}'"
                    ),
                )
            )
        train_by_sha.setdefault(rec.image_sha256, []).append(rec)

    # 3. Exact SHA-256 and perceptual dHash64 collisions against eval/val splits.
    for ev in eval_items:
        sha_matches = train_by_sha.get(ev.image_sha256, [])
        exact_pairs: set[str] = set()
        for tr in sha_matches:
            exact_pairs.add(tr.sample_id)
            violations.append(
                LeakageViolation(
                    kind="sha256_collision",
                    train_sample_id=tr.sample_id,
                    other_sample_id=ev.sample_id,
                    detail=(
                        f"Exact SHA-256 match between {tr.split_role} ({tr.source_dataset}) "
                        f"and {ev.split_role} ({ev.source_dataset})"
                    ),
                    hamming_distance=0,
                )
            )

        for tr in train_items:
            if tr.sample_id in exact_pairs:
                continue
            dist = hamming_distance_hex(tr.image_phash64, ev.image_phash64)
            if dist <= max_hamming:
                violations.append(
                    LeakageViolation(
                        kind="dhash_near_duplicate",
                        train_sample_id=tr.sample_id,
                        other_sample_id=ev.sample_id,
                        detail=(
                            f"dHash64 Hamming distance {dist} <= {max_hamming} between "
                            f"{tr.split_role} ({tr.source_dataset}) and "
                            f"{ev.split_role} ({ev.source_dataset})"
                        ),
                        hamming_distance=dist,
                    )
                )

    return LeakageReport(
        total_records=len(items),
        train_records=len(train_items),
        eval_records=len(eval_items),
        max_hamming=max_hamming,
        violations=violations,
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
    args = parser.parse_args(argv)

    records = load_manifests(args.manifests)
    report = audit_records(records, max_hamming=args.max_hamming)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if report.passed:
        print(
            f"AUDIT PASSED: {report.total_records} records "
            f"({report.train_records} train, {report.eval_records} eval), 0 violations."
        )
        return 0

    print(
        f"AUDIT FAILED: {len(report.violations)} violation(s) across "
        f"{report.total_records} records.",
        file=sys.stderr,
    )
    for v in report.violations[:20]:
        print(f"  - [{v.kind}] {v.train_sample_id} <-> {v.other_sample_id}: {v.detail}",
              file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
