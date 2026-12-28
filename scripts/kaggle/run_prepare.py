#!/usr/bin/env python3
"""Run step 1D on Kaggle and keep its results in a private Kaggle Dataset.

Called by notebooks/01_prepare_data.ipynb. Checks that saving works before any long run, restores
the finished parts of an earlier run made by the same code, saves every 30 minutes and at the end.

Exit codes: 0 ok, 1 failed, 3 finished and saved, but the leakage audit failed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[2]
DATASET_SLUG: Final = "owl-1d-prepared"
PROBE_SLUG: Final = "owl-save-test"
SAVE_EVERY_S: Final = 30 * 60
TIME_CAP_S: Final = 5 * 3600


def code_version() -> str:
    """Last commit that changed the data code, so docs-only commits keep earlier results valid."""
    paths = ["src/owl/common", "src/owl/data", "scripts/data", "configs/splits"]
    return subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", *paths],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip


def _handle(slug: str) -> str:
    import kagglehub

    return f"{kagglehub.whoami(verbose=False)['username']}/{slug}"


def save(folder: Path, slug: str, notes: str) -> None:
    """Upload a folder as a new version of a dataset (kagglehub creates datasets as private)."""
    import kagglehub

    kagglehub.dataset_upload(_handle(slug), str(folder), version_notes=notes)
    print(f"Saved to private dataset '{slug}' ({notes})", flush=True)


def can_save(work: Path) -> bool:
    probe = work / "owl_probe"
    probe.mkdir(parents=True, exist_ok=True)
    (probe / "probe.txt").write_text("OWL save test. Safe to delete.\n")
    try:
        save(probe, PROBE_SLUG, "save test")
    except Exception as exc:
        print(f"CANNOT SAVE TO A KAGGLE DATASET: {type(exc).__name__}: {str(exc)[:300]}")
        print("Fix: create a token at kaggle.com/settings and add it as secret KAGGLE_API_TOKEN.")
        return False
    return True


def restore(out: Path, version: str) -> None:
    """Bring back finished parts of an earlier session, unless different code made them."""
    import kagglehub

    try:
        old = Path(kagglehub.dataset_download(_handle(DATASET_SLUG)))
    except Exception as exc:
        print(f"No earlier results to restore ({type(exc).__name__})")
        return
    stamp = old / "code_version.txt"
    if stamp.is_file() and stamp.read_text().strip() == version:
        shutil.copytree(old, out, dirs_exist_ok=True)
        print(f"Restored {len(list(out.glob('manifests/*.jsonl')))} finished parts")
    else:
        print("Earlier results came from different code, so everything is rebuilt")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="Tiny subset, results not kept.")
    parser.add_argument("--data-dir", type=Path, default=Path("/kaggle/temp/data"))
    parser.add_argument("--out-root", type=Path, default=Path("/kaggle/working"))
    args, extra = parser.parse_known_args(argv)  # Unknown flags go to prepare_manifests.py.

    version = code_version()
    out = args.out_root / ("owl_smoke" if args.smoke else "owl_prepared")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    print(f"code {version[:12]} | {shutil.disk_usage(args.data_dir).free / 1e9:.0f} GB free")

    saving = can_save(args.data_dir.parent)
    if not saving and not args.smoke:
        print("Refusing the long run, because its results could not be saved.")
        return 1

    stamp = out / "code_version.txt"
    if stamp.is_file() and stamp.read_text().strip() != version:
        shutil.rmtree(out)  # Left by older code in this same session.
    if not args.smoke and not (out / "manifests").exists():
        restore(out, version)
    out.mkdir(parents=True, exist_ok=True)
    stamp.write_text(version + "\n")

    command = [
        sys.executable, str(ROOT / "scripts" / "data" / "prepare_manifests.py"),
        "--data-dir", str(args.data_dir), "--out", str(out), "--git-sha", version, *extra,
    ]  # fmt: skip
    if args.smoke:
        command.append("--smoke")
    python_path = [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, python_path)))

    start = last_save = time.monotonic()
    job = subprocess.Popen(command, env=env)
    while True:
        try:
            code = job.wait(timeout=5)
            break
        except subprocess.TimeoutExpired:
            now = time.monotonic()
        if now - start > TIME_CAP_S:
            job.kill()
            print("Stopped at the 5 hour cap. Finished parts are kept.")
        elif not args.smoke and now - last_save > SAVE_EVERY_S and (out / "manifests").exists():
            last_save = now
            try:
                save(out, DATASET_SLUG, "partial")
            except Exception as exc:
                print(f"Partial save failed: {type(exc).__name__}: {str(exc)[:200]}")

    if not args.smoke and (out / "manifests").exists():
        shutil.make_archive(str(out), "zip", out)  # Second copy, in the notebook's Output panel.
        save(out, DATASET_SLUG, f"code {version[:12]}, exit {code}")
    if code == 3:
        print("Finished, but the LEAKAGE AUDIT FAILED. Read audit_report.json before using this.")
        return 3
    if code != 0:
        print(f"FAILED with exit code {code}. See the messages above.")
        return 1
    if args.smoke:
        print("SMOKE OK" if saving else "SMOKE OK, but saving does not work yet (see above)")
    else:
        print("ALL DONE, audit passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
