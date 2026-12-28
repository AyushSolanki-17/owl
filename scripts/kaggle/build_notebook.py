#!/usr/bin/env python3
"""Pack the current code into a standalone Kaggle notebook for step 1D (data preparation).

Usage: uv run python scripts/kaggle/build_notebook.py
Writes dist/kaggle/owl-1d-prepare-data.ipynb (ignored by git; rebuild it instead of editing it).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "dist" / "kaggle" / "owl-1d-prepare-data.ipynb"
PACKED = (
    "configs/splits/realiad_splits.yaml",
    "src/owl/__init__.py",
    "src/owl/common/__init__.py",
    "src/owl/common/hashing.py",
    "src/owl/data/__init__.py",
    "src/owl/data/adapters.py",
    "src/owl/data/masks.py",
    "src/owl/data/schemas.py",
    "scripts/data/audit_leakage.py",
    "scripts/data/cloud_fetch.py",
    "scripts/data/prepare_manifests.py",
)

INTRO = """# OWL step 1D: prepare and audit the datasets

Runs on **CPU** (no GPU quota). Before running, in the right-hand panel / menus:

1. **Accelerator: None**, **Internet: On**
2. **Add-ons > Secrets**: tick `HF_TOKEN` (an account that accepted the Real-IAD agreement)
3. Optional: tick `KAGGLE_API_TOKEN`, used only if Kaggle's built-in sign-in cannot save the dataset

Run once with `SMOKE = True`. If it ends with `SMOKE OK`, set `SMOKE = False` and run all again.
Real results are saved to a **private** Kaggle Dataset, so they survive the session. If the
session dies, just run all again: finished parts are restored and skipped.
"""

SETUP = """SMOKE = True   # first run: True. Then set to False for the real run.
DATASET_SLUG = "owl-1d-prepared"

import os, shutil, subprocess, sys
from pathlib import Path

CODE = Path("/kaggle/working/owl_code")
DATA = Path("/kaggle/temp/data")
OUT = Path("/kaggle/working/" + ("owl_smoke" if SMOKE else "owl_prepared"))

from kaggle_secrets import UserSecretsClient
def secret(name):
    try:
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None

token = secret("HF_TOKEN")
assert token, "HF_TOKEN not found: Add-ons > Secrets > tick HF_TOKEN"
os.environ["HF_TOKEN"] = token
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
if secret("KAGGLE_API_TOKEN"):
    os.environ["KAGGLE_API_TOKEN"] = secret("KAGGLE_API_TOKEN")

from huggingface_hub import HfApi
HfApi().auth_check("Real-IAD/Real-IAD", repo_type="dataset")
DATA.mkdir(parents=True, exist_ok=True)
print("Real-IAD access OK | Python", sys.version.split()[0], "| CPUs", os.cpu_count(),
      "| free GB", shutil.disk_usage(DATA).free // 10**9)
"""

SAVE = """import kagglehub

def save(folder, slug, notes):
    user = kagglehub.whoami(verbose=False)["username"]
    kagglehub.dataset_upload(f"{user}/{slug}", str(folder), version_notes=notes)
    print(f"Saved to private dataset {user}/{slug}")

# Prove that saving works BEFORE the long run, using a tiny throwaway file.
probe = Path("/kaggle/temp/owl_probe"); probe.mkdir(parents=True, exist_ok=True)
(probe / "probe.txt").write_text("OWL save test. Safe to delete.")
try:
    save(probe, "owl-save-test", "save test")
    CAN_SAVE = True
except Exception as e:
    CAN_SAVE = False
    print("CANNOT SAVE TO A KAGGLE DATASET:", type(e).__name__, str(e)[:300])
    print("Fix: kaggle.com/settings > create an API token, add it as secret KAGGLE_API_TOKEN.")
assert CAN_SAVE or SMOKE, "Refusing the long run, because its results could not be saved."

# Restore finished parts of an earlier real run.
if not SMOKE and not (OUT / "manifests").exists():
    try:
        user = kagglehub.whoami(verbose=False)["username"]
        old = Path(kagglehub.dataset_download(f"{user}/{DATASET_SLUG}"))
    except Exception as e:
        print("No earlier results to restore:", type(e).__name__)
    else:
        stamp = old / "code_version.txt"
        if stamp.is_file() and stamp.read_text() == GIT_SHA:
            shutil.copytree(old, OUT, dirs_exist_ok=True)
            print("Restored", len(list((OUT / "manifests").glob("*.jsonl"))), "finished parts")
        else:
            print("Earlier results came from different code, so everything is rebuilt.")
"""

RUN = """import time
stamp = OUT / "code_version.txt"
if stamp.is_file() and stamp.read_text() != GIT_SHA:
    shutil.rmtree(OUT)   # made by older code in this same session
OUT.mkdir(parents=True, exist_ok=True)
stamp.write_text(GIT_SHA)
path = os.pathsep.join(filter(None, [str(CODE / "src"), os.environ.get("PYTHONPATH")]))
env = dict(os.environ, PYTHONPATH=path, PYTHONUNBUFFERED="1")
cmd = [sys.executable, str(CODE / "scripts/data/prepare_manifests.py"),
       "--data-dir", str(DATA), "--out", str(OUT), "--git-sha", GIT_SHA]
if SMOKE:
    cmd.append("--smoke")

# Long run: save every 30 minutes, so a dead session loses little.
job = subprocess.Popen(cmd, env=env)
last, start, LIMIT = time.time(), time.time(), 5 * 3600
while job.poll() is None:
    time.sleep(5)
    if time.time() - start > LIMIT:
        job.kill()
        print("Stopped at the 5 hour cap. Finished parts are kept.")
    if not SMOKE and time.time() - last > 1800 and (OUT / "manifests").exists():
        try:
            save(OUT, DATASET_SLUG, "partial")
        except Exception as e:
            print("Partial save failed:", type(e).__name__, str(e)[:200])
        last = time.time()
code = job.returncode
print("exit code", code)
"""

FINISH = """if OUT.exists():
    shutil.make_archive(str(OUT), "zip", OUT)   # second copy, downloadable from the Output panel
if not SMOKE and (OUT / "manifests").exists():
    save(OUT, DATASET_SLUG, f"git {GIT_SHA} exit {code}")

if code == 0:
    print("SMOKE OK" if SMOKE else "ALL DONE, audit passed")
elif code == 3:
    print("Finished and saved, but the LEAKAGE AUDIT FAILED. Send audit_report.json back.")
else:
    raise RuntimeError(f"Failed with exit code {code}. Send the output of the cell above.")
if SMOKE and not CAN_SAVE:
    print("BUT saving to a Kaggle Dataset does not work yet: see the save cell.")
"""


def _cell(kind: str, source: str) -> dict[str, Any]:
    cell: dict[str, Any] = {
        "cell_type": kind,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if kind == "code":
        cell |= {"execution_count": None, "outputs": []}
    return cell


def build(git_sha: str) -> dict[str, Any]:
    cells = [_cell("markdown", INTRO), _cell("code", SETUP + f'GIT_SHA = "{git_sha}"\n')]
    folders = sorted({str(Path(f).parent) for f in PACKED})
    cells.append(
        _cell("code", f"for d in {folders!r}:\n    (CODE / d).mkdir(parents=True, exist_ok=True)")
    )
    for name in PACKED:
        text = (ROOT / name).read_text(encoding="utf-8")
        cells.append(_cell("code", f"%%writefile /kaggle/working/owl_code/{name}\n{text}"))
    cells += [_cell("code", SAVE), _cell("code", RUN), _cell("code", FINISH)]
    for i, cell in enumerate(cells):
        cell["id"] = f"owl-{i:02d}"
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def git_sha() -> str:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    dirty = "-dirty" if run("status", "--porcelain", "--", *PACKED) else ""
    return run("rev-parse", "--short=12", "HEAD") + dirty


def main() -> int:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    sha = git_sha()
    OUTPUT.write_text(json.dumps(build(sha), indent=1) + "\n", encoding="utf-8")
    print(f"{OUTPUT.relative_to(ROOT)} (git {sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
