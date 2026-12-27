#!/usr/bin/env python3
"""Cloud-only dataset fetch guard for OWL.

Refuses to download bulk industrial datasets on macOS (sys.platform == "darwin")
unless --force is explicitly provided, protecting the zero-local-storage rule
(ADR-008 / ADR-009).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from owl.data.adapters import (
    REALIAD_CLOUD_SMOKE_CATEGORIES,
    REALIAD_TEST_UNSEEN_CATEGORIES,
    REALIAD_TRAIN_CATEGORIES,
    REALIAD_VAL_CALIB_CATEGORIES,
)

DATASET_SOURCES: Final[dict[str, str]] = {
    "realiad_1024": "hf://Real-IAD/Real-IAD (realiad_1024/<category>.zip)",
    "mvtec_ad": "https://www.mvtec.com/company/research/datasets/mvtec-ad",
    "visa": "s3://amazon-visual-anomaly/ (or hf://BrachioLab/visa)",
    "mpdd": "https://github.com/stepanje/MPDD",
    "mmad": "https://github.com/jam-cc/MMAD (hf://jiang-cc/MMAD)",
}


def check_platform_allowed(platform: str, *, force: bool = False) -> None:
    """Raise RuntimeError when attempting bulk downloads on macOS without --force."""
    if platform == "darwin" and not force:
        raise RuntimeError(
            "Refusing to download bulk datasets on macOS (zero-local-storage rule, ADR-008/009). "
            "Run this script on Kaggle (/kaggle/temp/data) or Colab (/content/data), "
            "or pass --force only if you explicitly intend to override."
        )


def describe_fetch_plan(datasets: Sequence[str], dest: Path, *, smoke_only: bool = False) -> str:
    """Return a human-readable fetch plan without touching the network or disk."""
    lines = [f"Destination: {dest}"]
    for name in datasets:
        lines.append(f"- {name}: {DATASET_SOURCES[name]}")
        if name == "realiad_1024":
            cats = (
                REALIAD_CLOUD_SMOKE_CATEGORIES
                if smoke_only
                else (
                    REALIAD_TRAIN_CATEGORIES
                    + REALIAD_VAL_CALIB_CATEGORIES
                    + REALIAD_TEST_UNSEEN_CATEGORIES
                )
            )
            lines.append(f"  Categories ({len(cats)}): {', '.join(cats)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cloud-only OWL dataset fetcher.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(DATASET_SOURCES),
        required=True,
        help="Datasets to fetch onto cloud ephemeral SSD.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("/kaggle/temp/data"),
        help="Target ephemeral SSD directory (default: /kaggle/temp/data).",
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="For realiad_1024, restrict plan to the 3 cloud_smoke categories.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the fetch plan without executing any downloads.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Override the macOS zero-local-storage safety refusal.",
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        print(describe_fetch_plan(args.datasets, args.dest, smoke_only=args.smoke_only))
        return 0

    try:
        check_platform_allowed(sys.platform, force=args.force)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(describe_fetch_plan(args.datasets, args.dest, smoke_only=args.smoke_only))
    print(
        "NOTE: Actual cloud archive download commands live in scripts/kaggle/ and scripts/colab/ "
        "runbooks (wired in M1).",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
