#!/usr/bin/env python3
"""Cloud-only dataset fetcher for OWL.

Refuses to download bulk industrial datasets on macOS (sys.platform == "darwin")
unless --force is explicitly provided, protecting the zero-local-storage rule
(ADR-008 / ADR-009).

Every source is pinned. Each finished unit leaves a `.done_<unit>` marker, so a rerun skips it.
Real-IAD needs a Hugging Face token (HF_TOKEN) whose account accepted the dataset agreement.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Final

from owl.data.adapters import (
    REALIAD_CLOUD_SMOKE_CATEGORIES,
    REALIAD_TEST_UNSEEN_CATEGORIES,
    REALIAD_TRAIN_CATEGORIES,
    REALIAD_VAL_CALIB_CATEGORIES,
)

REALIAD_REPO: Final = "Real-IAD/Real-IAD"
REALIAD_REVISION: Final = "6713deac4c5fb286c2139b2d674258a25af5ddde"
MMAD_REPO: Final = "jiang-cc/MMAD"
MMAD_REVISION: Final = "13e5c0e403fb9c9a09babfab20027bc03736fb97"
VISA_URL: Final = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
VISA_BYTES: Final = 1_929_840_640
# The official MPDD link is a SharePoint folder that scripts cannot fetch, so a Kaggle mirror is
# used. Its file counts match the paper (888 train, 458 test).
MPDD_KAGGLE: Final = "lephonghao/metal-parts-defect-detection-dataset-mpdd/versions/1"

DATASET_SOURCES: Final[dict[str, str]] = {
    "realiad_1024": f"hf://{REALIAD_REPO}@{REALIAD_REVISION[:12]} (realiad_1024/<category>.zip)",
    "mvtec_ad": f"hf://{MMAD_REPO}@{MMAD_REVISION[:12]} (MVTec-AD.zip)",
    "visa": VISA_URL,
    "mpdd": f"kaggle://{MPDD_KAGGLE}",
    "mmad": f"hf://{MMAD_REPO}@{MMAD_REVISION[:12]} (query images of all 5 archives)",
}
MMAD_ARCHIVES: Final = ("DS-MVTec", "MVTec-AD", "VisA", "MVTec-LOCO", "GoodsAD")
_IMAGE_SUFFIXES: Final = (".png", ".jpg", ".jpeg", ".bmp")


def dataset_root(name: str, dest: Path) -> Path:
    """Directory that the dataset's adapter expects as its root."""
    return dest / "mvtec_ad" / "MVTec-AD" if name == "mvtec_ad" else dest / name


def extract_images(
    archive: Path, dest: Path, *, only: Collection[str] | None = None
) -> int:
    """Extract image members of a zip (all of them, or exactly `only`). Returns the count."""
    with zipfile.ZipFile(archive) as zf:
        names = [
            n
            for n in zf.namelist()
            if n.lower().endswith(_IMAGE_SUFFIXES) and not n.startswith("__MACOSX/")
        ]
        if only is not None:
            missing = set(only) - set(names)
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} file(s) missing in {archive.name}, e.g. {min(missing)}"
                )
            names = [n for n in names if n in only]
        for name in names:
            zf.extract(name, dest)
    return len(names)


def _hf_file(repo: str, revision: str, filename: str, downloads: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo, filename, repo_type="dataset", revision=revision, local_dir=downloads
        )
    )


def _fetch_realiad(category: str, dest: Path, downloads: Path) -> None:
    root = dest / "realiad_1024"
    if not (root / "realiad_jsons" / f"{category}.json").is_file():
        jsons = _hf_file(REALIAD_REPO, REALIAD_REVISION, "realiad_jsons.zip", downloads)
        with zipfile.ZipFile(jsons) as zf:
            for name in zf.namelist():
                if name.startswith("realiad_jsons/") and name.endswith(".json"):
                    zf.extract(name, root)
    archive = _hf_file(
        REALIAD_REPO, REALIAD_REVISION, f"realiad_1024/{category}.zip", downloads
    )
    extract_images(archive, root)
    archive.unlink()


def _fetch_mvtec(dest: Path, downloads: Path) -> None:
    archive = _hf_file(MMAD_REPO, MMAD_REVISION, "MVTec-AD.zip", downloads)
    extract_images(archive, dest / "mvtec_ad")
    archive.unlink()


def _fetch_mmad(dest: Path, downloads: Path) -> None:
    root = dest / "mmad"
    root.mkdir(parents=True, exist_ok=True)
    meta = _hf_file(MMAD_REPO, MMAD_REVISION, "mmad.json", downloads)
    queries = json.loads(meta.read_text(encoding="utf-8"))
    for name in MMAD_ARCHIVES:
        wanted = {q for q in queries if q.startswith(f"{name}/")}
        archive = _hf_file(MMAD_REPO, MMAD_REVISION, f"{name}.zip", downloads)
        extract_images(archive, root, only=wanted)
        archive.unlink()
    shutil.copyfile(meta, root / "mmad.json")


def _fetch_visa(dest: Path, downloads: Path) -> None:
    archive = downloads / "visa.tar"
    downloads.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(VISA_URL, timeout=60) as resp, archive.open("wb") as out:
        shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)
    if archive.stat().st_size != VISA_BYTES:
        raise OSError(f"VisA download is {archive.stat().st_size} bytes, expected {VISA_BYTES}")
    with tarfile.open(archive) as tf:
        tf.extractall(dest / "visa", filter="data")
    archive.unlink()


def _fetch_mpdd(dest: Path) -> None:
    import kagglehub

    source = Path(kagglehub.dataset_download(MPDD_KAGGLE)) / "MPDD"
    if not source.is_dir():
        raise FileNotFoundError(f"MPDD folder not found in mirror: {source}")
    link = dest / "mpdd"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(source, target_is_directory=True)


def fetch(name: str, dest: Path, *, category: str | None = None) -> Path:
    """Download and extract one dataset (or one Real-IAD category); return its adapter root."""
    unit = name if category is None else f"{name}__{category}"
    marker = dest / f".done_{unit}"
    if not marker.exists():
        dest.mkdir(parents=True, exist_ok=True)
        downloads = dest / "_downloads"
        if name == "realiad_1024":
            if category is None:
                raise ValueError("Real-IAD is fetched one category at a time")
            _fetch_realiad(category, dest, downloads)
        elif name == "mvtec_ad":
            _fetch_mvtec(dest, downloads)
        elif name == "mmad":
            _fetch_mmad(dest, downloads)
        elif name == "visa":
            _fetch_visa(dest, downloads)
        elif name == "mpdd":
            _fetch_mpdd(dest)
        else:
            raise ValueError(f"Unknown dataset: {name}")
        marker.touch()
    return dataset_root(name, dest)


def realiad_categories(*, smoke_only: bool = False) -> tuple[str, ...]:
    if smoke_only:
        return REALIAD_CLOUD_SMOKE_CATEGORIES
    return REALIAD_TRAIN_CATEGORIES + REALIAD_VAL_CALIB_CATEGORIES + REALIAD_TEST_UNSEEN_CATEGORIES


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
            cats = realiad_categories(smoke_only=smoke_only)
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
    for name in args.datasets:
        if name == "realiad_1024":
            for category in realiad_categories(smoke_only=args.smoke_only):
                print(f"Fetched {category}: {fetch(name, args.dest, category=category)}")
        else:
            print(f"Fetched {name}: {fetch(name, args.dest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
