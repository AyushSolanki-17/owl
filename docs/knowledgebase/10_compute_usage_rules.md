# 10 — Compute Usage Rules (Mandatory)

These rules bind every agent and human launching cloud compute. `05` says what each milestone needs; this file says how to run it without waste. Where they differ on *how* to run, this file wins.

## 1. Tier ladder: use the lowest tier that can do the job

| Tier | Environment | Cost | Use for | Never use for |
| :--- | :--- | :--- | :--- | :--- |
| 0 | Local Mac | Free | Code, `pytest`, `ruff`, mock dry-runs, plots and tables from small JSONs | Datasets, model weights |
| 1 | Kaggle CPU (first choice), Colab CPU | Kaggle: no GPU quota. Colab: check `colab usage` | Downloading, unzipping, hashing, leakage audit, manifests, connected components, DPO pair building from existing rollouts, metric aggregation | Model inference or training |
| 2 | Kaggle `T4 x2` | Weekly GPU quota | GPU smoke tests, `AdaCLIP` tuning and caching, baselines, trajectory synthesis, evaluation, AWQ benchmark, demo | CPU-only work |
| 3 | Colab `A100` | Paid compute units | `bfloat16` SFT, DPO and GRPO only | Debugging, installs, downloads, preprocessing, evaluation, demos |

Before any launch, answer: **can a lower tier do this?** If yes, use it.

**Kaggle CPU is the default for all non-GPU cloud work.** It does not draw on the weekly GPU quota, but it is not limitless: sessions are capped at about 12 hours, with limited RAM and about 20 GB of saved output (check current values in the notebook editor). Push it without `--accelerator`, with `enable_gpu` set to `false` in `kernel-metadata.json`, and still with `-t`. Use Colab CPU only if Kaggle cannot do the job.

CPU and GPU sessions do not share a disk. Data prepared on Tier 1 must be saved as a private Kaggle Dataset (or to Drive) before a GPU job can read it. Do that once and reuse it.

Using another GPU type (`L4`, `G4`, `H100`, Colab `T4`) needs the Human Guide's approval.

## 2. Pre-flight gate: all must pass before a GPU launch

1. `uv run pytest` and `uv run ruff check src tests scripts app` pass.
2. A mock-model dry-run of the same script passes locally.
3. The script has been smoke-tested on Kaggle (tiny subset, a few steps, `<= 10 min`). Training scripts must also save and resume a checkpoint in this test.
4. Inputs already exist (dataset, cache, adapter). Missing inputs are built on Tier 0 or 1 first.
5. Quota checked: `kaggle quota` or `colab usage`.
6. No session is already running: `colab sessions`, `kaggle kernels status <kernel>`.
7. A launch line is stated: platform, job, expected time, hard cap, expected cost, output file.

## 3. Approval

| Launch | Approval |
| :--- | :--- |
| Tier 0, Kaggle CPU | None |
| Kaggle GPU, `<= 10 min` smoke test | None, but report it |
| Kaggle GPU, longer | Ask first |
| Any Colab GPU session | Ask first, every time |

Approval covers one launch. A retry needs new approval.

## 4. No idle sessions

- **Batch only.** Jobs run as scripts and exit by themselves. No GPU notebook or REPL for writing or debugging code.
- **Colab default:** `colab run --gpu <GPU> script.py`, which releases the VM when the script finishes.
- `--keep`, `colab new --gpu`, `colab repl`, `colab ssh` and `colab url` on a GPU need approval. If used, `colab stop -s <name>` in the same work block.
- **After every Colab job**, success or failure: run `colab sessions`. Stop anything this job left running. Report that it was checked.
- `colab stop --all` only if the Human Guide asks, since it can kill their own sessions.
- **Kaggle:** always `kaggle kernels push -t <seconds> --accelerator NvidiaTeslaT4` (`T4 x2`). Never push a GPU kernel without `-t`.
- Never add keep-alive loops, `sleep` padding or anything that defeats idle shutdown.

## 5. Time caps and stop conditions

- **Hard cap** = `1.25 x` the expected time. On Kaggle set it with `-t`. On Colab wrap the work inside the script (`subprocess.run(..., timeout=...)`), because `--timeout` on `colab run`/`exec` only limits silence, not total run time.
- Long jobs must print progress often enough to stay within that `--timeout`, or set it explicitly.
- Stop the job at once on: `NaN`/diverging loss, reward collapse, out-of-memory loop, wrong GPU type, schema or leakage failure, or no progress for 10 minutes.
- Print `nvidia-smi` first. Exit if the GPU is not the one requested.
- **One automatic retry is not allowed.** Read the log, fix the cause, reproduce on a lower tier, then ask again.

## 6. Make every GPU minute count

- Checkpoint every `100–150` steps to Drive; shard outputs as resumable JSONL. Resume, never restart.
- On `T4 x2`, run two shard workers. One idle GPU is wasted quota.
- Reuse the `AdaCLIP` cache; never recompute heatmaps that exist.
- Save outputs to persistent storage **before** the script exits.
- Change one thing per paid run, and do not repeat a run whose result already exists for the same git SHA and config hash.

## 7. Budget and ledger

Colab unit budgets per job, from `05`:

| Job | Budget (CUs) | Stop and ask at |
| :--- | :--- | :--- |
| `M3b` SFT | ~31 | 39 |
| `M4a` DPO | ~22 | 27 |
| `M4b` GRPO | ~68 | 85 |

Keep at least 40 CUs in reserve. Crossing that line needs explicit approval.

Append one row per GPU launch to `results/compute_ledger.csv`, including failures:

```
date,platform,gpu,job,git_sha,expected_min,actual_min,cu_or_quota_used,outcome,session_closed
```

## 8. Persistent storage for large outputs

Session disks are wiped. Anything worth keeping goes to remote storage, never to the Mac.

| What | Where | How |
| :--- | :--- | :--- |
| Prepared data, `AdaCLIP` cache, trajectory JSONL | Private Kaggle Dataset | `kaggle datasets create` / `version` |
| LoRA adapters, merged and AWQ weights | Private Kaggle Model (final), Drive (copy of finals) | `kaggle models variations versions create` |
| Colab training checkpoints | Google Drive, `MyDrive/owl_runs/` | `colab drivemount -s <session>` |
| Metrics, ledger, small traces (`< 5 MB`) | Git, under `results/` | Commit |

Rules:
- **Private only.** Never pass `-u`/`--public`. Publishing data or weights needs the Human Guide's approval and a license check.
- Upload only what is costly to recreate. Do not re-upload raw datasets that can be fetched again.
- Keep the last 2 checkpoints per run while training; keep only the final and best after it. Ask before deleting anything else.
- Check free space before a long run, and confirm the upload succeeded before the session ends.
- Never write tokens into scripts, notebooks, logs or uploaded files.
- **Drive needs a live session.** `drivemount` cannot be used with one-shot `colab run`, so checkpointed training uses `colab new` → `drivemount` → `exec` → `stop`. This is the approved exception to section 4: the launch request must say so, and `colab stop` runs even if the job fails.
