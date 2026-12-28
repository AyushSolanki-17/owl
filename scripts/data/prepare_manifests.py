#!/usr/bin/env python3
"""Step 1D: fetch every dataset on a cloud CPU, build manifests and run the leakage audit.

Works one unit (a Real-IAD category or a benchmark) at a time and deletes its images afterwards,
so peak disk stays small. A finished unit is skipped on rerun. Outputs in --out:

    manifests/<unit>.jsonl             evaluation / training samples
    reference/realiad_1024__<c>.jsonl  official train normals (never scored)
    audit_report.json, index.json

Exit codes: 0 ok, 2 refused on macOS, 3 finished and saved, but the leakage audit failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Final

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit_leakage  # noqa: E402
import cloud_fetch  # noqa: E402

from owl.data.adapters import (  # noqa: E402
    ADAPTERS,
    DEFAULT_REALIAD_SPLITS_PATH,
    RealIADAdapter,
)
from owl.data.schemas import UnifiedSampleRecord  # noqa: E402

BENCHMARKS: Final = ("mvtec_ad", "visa", "mpdd", "mmad")
# (samples, anomalous) in the official test splits. MMAD counts come from the pinned mmad.json.
EXPECTED: Final[dict[str, tuple[int, int]]] = {
    "mvtec_ad": (1725, 1258),
    "visa": (2162, 1200),
    "mpdd": (458, 282),
    "mmad": (8366, 5076),
}
SMOKE_UNITS: Final = ("realiad_1024__audiojack", "mpdd")
SMOKE_LIMIT: Final = 24


def all_units() -> list[str]:
    cats = cloud_fetch.realiad_categories()
    return [f"realiad_1024__{c}" for c in cats] + list(BENCHMARKS)


def write_jsonl(path: Path, records: Sequence[UnifiedSampleRecord]) -> None:
    """Write atomically, so an interrupted run never leaves a half-written manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
    tmp.replace(path)


def check_counts(name: str, records: Sequence[UnifiedSampleRecord]) -> None:
    got = (len(records), sum(r.is_anomalous for r in records))
    if name in EXPECTED and got != EXPECTED[name]:
        raise ValueError(f"{name}: got (samples, anomalous)={got}, expected {EXPECTED[name]}")


def process_unit(
    unit: str,
    data_dir: Path,
    out: Path,
    *,
    workers: int,
    limit: int | None,
    fetch: bool,
    keep_raw: bool,
) -> None:
    manifest = out / "manifests" / f"{unit}.jsonl"
    if manifest.is_file():
        print(f"[skip] {unit}: manifest already exists", flush=True)
        return
    name, _, category = unit.partition("__")
    start = time.time()
    if fetch:
        root = cloud_fetch.fetch(name, data_dir, category=category or None)
    else:
        root = cloud_fetch.dataset_root(name, data_dir)
    fetched = time.time()

    if name == "realiad_1024":
        adapter = RealIADAdapter(categories=[category])
        write_jsonl(
            out / "reference" / f"{unit}.jsonl",
            adapter.build_reference_records(root, workers=workers, limit=limit),
        )
    else:
        adapter = ADAPTERS[name]()
    records = adapter.build_records(root, workers=workers, limit=limit)
    if not records:
        raise ValueError(f"{unit}: no samples found in {root}")
    if limit is None and fetch:
        check_counts(name, records)
    write_jsonl(manifest, records)  # Last: its presence marks the unit as finished.

    if fetch and not keep_raw:
        raw = root / category if category else data_dir / name
        if raw.is_symlink():
            raw.unlink()
        else:
            shutil.rmtree(raw)
        (data_dir / f".done_{unit}").unlink()
    print(
        f"[done] {unit}: {len(records)} samples, "
        f"{sum(r.is_anomalous for r in records)} anomalous | "
        f"fetch {fetched - start:.0f}s, build {time.time() - fetched:.0f}s | "
        f"{shutil.disk_usage(data_dir).free / 1e9:.0f} GB free",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("/kaggle/temp/data"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/owl_prepared"))
    parser.add_argument("--units", nargs="+", choices=all_units(), default=None)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--git-sha", default="unknown")
    parser.add_argument("--smoke", action="store_true", help="Tiny subset, same code path.")
    parser.add_argument("--no-fetch", action="store_true", help="Use files already in --data-dir.")
    parser.add_argument("--keep-raw", action="store_true", help="Do not delete images afterwards.")
    parser.add_argument("--force", action="store_true", help="Override the macOS refusal.")
    args = parser.parse_args(argv)

    if not args.no_fetch:
        try:
            cloud_fetch.check_platform_allowed(sys.platform, force=args.force)
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    units = args.units or (list(SMOKE_UNITS) if args.smoke else all_units())
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for unit in units:
        process_unit(
            unit,
            args.data_dir,
            args.out,
            workers=args.workers,
            limit=SMOKE_LIMIT if args.smoke else None,
            fetch=not args.no_fetch,
            keep_raw=args.keep_raw,
        )

    paths = sorted(args.out.glob("manifests/*.jsonl")) + sorted(args.out.glob("reference/*.jsonl"))
    records = audit_leakage.load_manifests(paths)
    print(f"Auditing {len(records)} records...", flush=True)
    report = audit_leakage.audit_records(records)
    (args.out / "audit_report.json").write_text(report.model_dump_json(indent=2) + "\n")

    index = {
        "git_sha": args.git_sha,
        "smoke": args.smoke,
        "complete": all((args.out / "manifests" / f"{u}.jsonl").is_file() for u in all_units()),
        "seed": 42,
        "splits_sha256": hashlib.sha256(DEFAULT_REALIAD_SPLITS_PATH.read_bytes()).hexdigest(),
        "sources": cloud_fetch.DATASET_SOURCES,
        "hardware": {"machine": platform.machine(), "cpus": os.cpu_count()},
        "python": platform.python_version(),
        "records_by_split": dict(Counter(f"{r.split_role}/{r.source_split}" for r in records)),
        "defect_sizes": dict(Counter(r.defect_size_bucket for r in records)),
        "audit_passed": report.passed,
        "audit_violation_counts": report.violation_counts,
        "files": {
            p.relative_to(args.out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    }
    (args.out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps({k: v for k, v in index.items() if k != "files"}, indent=2))
    if not report.passed:
        print("AUDIT FAILED. Everything is saved; read audit_report.json before using it.")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
