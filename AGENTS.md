# AGENTS.md — Operating Manual for AI Coding Agents on Project OWL

You are working on **OWL** (*Active Multimodal Visual Inspection & Cross-Modal Verification*), a research-grade open-source industrial anomaly inspection framework. The maintainer ("Human Guide" in these docs) sets direction and approves cloud runs.

Before writing or modifying any code, read:
1. [`docs/knowledgebase/00_index.md`](docs/knowledgebase/00_index.md) — Shortlisted stack, core thesis, and scope guardrails.
2. [`docs/knowledgebase/05_compute_and_hardware_budget.md`](docs/knowledgebase/05_compute_and_hardware_budget.md) — Zero-local-storage Mac rule + Kaggle `2x T4` / Colab Pro `A100` split.
3. [`docs/knowledgebase/07_execution_plan_and_runbooks.md`](docs/knowledgebase/07_execution_plan_and_runbooks.md) — Current milestone (`M0`–`M5`), target repo layout, and exit gates.
4. [`docs/knowledgebase/08_decision_log_and_qa.md`](docs/knowledgebase/08_decision_log_and_qa.md) — Accepted ADRs (`ADR-001`..`ADR-010`). Do not silently override an accepted ADR without recording evidence and asking the Human Guide.

---

## 1. Scope & Calibration Rules (Read Carefully)

- **Preserve Research & Engineering Depth:** Never dumb OWL down into a single-notebook toy classifier or skip critical baselines (`AdaCLIP-Only B0`, `Passive VLM B1/B2`, `Deterministic Heuristic Cascade B3`). Keep mathematical rigor intact (mask-grounded multi-turn SFT, clean Trajectory-DPO, Accuracy-Gated Multi-Turn GRPO, Deterministic Cross-Modal Verifier, and Bayes asymmetric selective abstention).
- **Zero Product / SaaS Bloat:** Do **not** build auth systems, databases, Docker/Kubernetes microservice meshes, React/Next.js SPAs, background queues, or multi-dataset scraping frameworks beyond our 5 shortlisted datasets. `app/studio.py` must stay a crisp, single-module Gradio 5 inspection & trace studio (`<350` lines).
- **One Milestone at a Time:** Work strictly through milestones `M0` $\rightarrow$ `M1` $\rightarrow$ `M2` $\rightarrow$ `M3` $\rightarrow$ `M4` $\rightarrow$ `M5`. Never advance to `M(k+1)` until every automated check and exit criterion for `Gate k` passes.

---

## 2. Verified Hardware & Three-Tier Compute Guardrails

1. **Local Mac = THIN CONTROL PLANE ONLY:**
   - **ZERO Local Datasets & ZERO Local Model Weights (`ADR-009`):** Never download industrial datasets (`Real-IAD`, `MVTec AD`, `VisA`, `MPDD`, `MMAD`) or multi-gigabyte model weights (`Qwen3-VL`, `AdaCLIP`, `torch` CUDA/MLX weights) onto this Mac!
   - Keep total local repo + `.venv` footprint **`< 350 MB`** (lightweight pure-Python tooling only: `pydantic`, `pytest`, `ruff`, `numpy`, `pillow`, `scikit-learn`, `pyyaml`, `matplotlib`).
   - All local tests (`uv run pytest`) run purely on **in-memory synthetic RGB/mask fixtures (`<1 MB`)** in `< 10 seconds`.
   - `app/studio.py` supports two modes: **Live GPU Mode** (hosted on Kaggle `T4` / Colab via `demo.launch(share=True)`) and **Local Zero-Weight Trace-Replay Mode** (renders exported JSON traces + `<15 MB` sample crops locally on Mac without loading VLM weights).
2. **Python Runtime Pin (`ADR-008`):** Do not use the system Python. Always initialize and run lightweight local tooling inside **`uv` with Python `3.12`**:
   ```bash
   uv python pin 3.12
   uv sync --extra dev
   uv run pytest
   uv run ruff check src tests scripts app
   ```
3. **Cloud Tier A — Kaggle `GPU T4 x2` (`2x 16 GB VRAM`, `45 hrs/week` FREE via Colab Pro link, `0` Compute Units burned):**
   - Linking a paid Colab subscription in Kaggle (`File > Link to Colab`) raises the free Kaggle GPU quota from `30h/wk` to **`45h/wk`** without spending Colab Compute Units.
   - Because `T4 x2` exposes **two independent `16 GB` GPUs** (`cuda:0` and `cuda:1`, no NVLink pooling), Kaggle scripts (`scripts/kaggle/`) must shard data-parallel workloads cleanly across `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1` (two parallel worker processes) to double throughput!
   - **Assigned Workloads:** `M1` (`AdaCLIP` prompt tuning + float16 heatmap caching + `B0`/`B1` baselines), `M2` (`B3` Heuristic Cascade eval), `M3-prep` (mask-grounded SFT rationale generation), and `M5` (5-benchmark frozen evaluations, **4-bit `AWQ` single-`T4` constrained-edge latency/VRAM benchmarking**, and live Gradio demo hosting).
4. **Cloud Tier B — Google Colab Pro (`1x NVIDIA A100 40GB/80GB`, `~200` Monthly Compute Units on Colab Pro):**
   - Preserve Compute Units exclusively for **`bfloat16` LoRA Policy Training** (`~9.8 hrs` total $\approx 115\text{–}125$ Compute Units, leaving a `>35%` safety reserve):
     - `M3-train`: `Qwen3-VL-4B` & `2B` LoRA SFT (`~2.5 hrs`),
     - `M4-train`: Rollout sampling + `Trajectory-DPO` (`~1.8 hrs`) + `Multi-Turn Accuracy-Gated GRPO` (`~5.5 hrs`, peak VRAM `<= 31 GB` via `vLLM` colocate `--sleep_level 1` + cached `AdaCLIP` maps).
5. **Honest Constrained-Hardware Reporting (`ADR-009`):** Report physically measured constrained-deployment metrics (`latency`, `tok/s`, `peak VRAM < 4.8 GB`, `accuracy retention`) for **`4-bit AWQ` (`W4A16`) on a single `16 GB NVIDIA T4` (`70W` industrial edge-server envelope)** vs. `BF16 A100`. Never fabricate Jetson/Android numbers.

---

### Compute Usage Rules (Mandatory)
Read [`docs/knowledgebase/10_compute_usage_rules.md`](docs/knowledgebase/10_compute_usage_rules.md) before launching any cloud job. In short:
- Use the lowest tier that can do the job: Mac → cloud CPU → Kaggle `T4 x2` → Colab `A100`.
- Ask before any Colab GPU session and before any Kaggle GPU job over 10 minutes.
- Batch jobs only, each with a hard time cap. No idle or interactive GPU sessions.
- After every job, confirm the session is closed and log it in `results/compute_ledger.csv`.

---

## 3. Non-Negotiable Scientific & Data-Hygiene Invariants

Violating any of these invalidates our experimental claims and must be blocked by automated unit tests:

1. **Strict Training Domain Isolation (`ADR-002`):**
   - Model training (`AdaCLIP` prompt tuning, `SFT`, `Trajectory-DPO`, `GRPO`) may **only** read from the `15` designated `Real-IAD-1024` training categories (`configs/splits/realiad_splits.yaml`).
   - Hyperparameter and verifier-threshold calibration may **only** read from the `2` `Real-IAD-1024` `val_calib` categories (`sim_card_set`, `switch`).
   - **NEVER** train or tune thresholds on `MVTec AD`, `VisA`, `MPDD`, `MMAD`, `AD-PL`, or the `5` held-out `Real-IAD` test categories.
2. **Specialist Checkpoint Provenance (`ADR-003`):**
   - **NEVER** download or evaluate `AdaCLIP`'s public `pretrained_all.pth` or VisA/MVTec-tuned prompt weights on external benchmarks! `src/owl/specialist/` must verify a JSON sidecar (`provenance.json`) proving prompt weights were trained exclusively on our `15` `Real-IAD` training categories.
3. **Zero Ground-Truth Leakage in Environment (`src/owl/env/`):**
   - The inspection environment (`InspectionEnv`) must **never** accept or store `is_anomalous`, `mask_relpath`, `gt_bboxes_norm`, or `raw_defect_label` in its runtime episode state. `compare_reference` may fetch normal images **only** from `train/good` reference pools.
4. **Pixel & Token Budget Enforcement:**
   - Global Turn-0 view capped at `512x512` (`<= 324` visual tokens); `crop_zoom` crops `1:1` native pixels from the `1024x1024` buffer capped at `448x448` (`<= 256` visual tokens); `T_max = 3` tool actions + `1` `submit_verdict` turn.
5. **Zero Fabricated Metrics:**
   - Never hardcode placeholder benchmark accuracy numbers into markdown tables, plots, or paper drafts. Every reported metric must be generated by `scripts/export/generate_paper_tables_figs.py` from real evaluation JSONs in `results/`.

---

## 4. Code Quality & Architecture Standards

- **Strict Schemas Everywhere:** Use `pydantic>=2.7` for manifests, tool calls, tool observations, verifier outputs, episode traces, and benchmark summaries. Fail fast on malformed JSON.
- **Configuration Over Magic Constants:** Keep category splits, cost matrices ($C_{\text{FN}}=10.0, C_{\text{FP}}=1.0, C_{\text{abstain}}=0.35$), reward weights, and `ms-swift` training flags in `configs/` YAML files. Log exact git SHA, config hash, random seed (`seed=42`), and hardware metadata in every `results/*.json` artifact.
- **Fast Zero-Download Local Tests:** `uv run pytest` must finish in **`< 10 seconds`** locally on Mac CPU using tiny in-memory synthetic RGB/mask fixtures, covering:
  - SHA256 & 64-bit `dHash` cross-split collision detection,
  - Mask-to-connected-component `BoundingBoxNorm` extraction and `defect_area_ratio`,
  - `crop_zoom` coordinate clamping & native-pixel magnification math,
  - Deterministic Cross-Modal Verifier spatial IoU, contradiction flags, and Bayes selective decision bands,
  - Accuracy-Gated GRPO reward edge cases (verifying lazy `normal` guess on anomaly yields `-2.0` and `0` tool-saving credit!).

---

## 5. Agent $\leftrightarrow$ Human Guide Cloud GPU Handoff Protocol (`Kaggle T4 x2` & `Colab A100`)

Agents may launch jobs with the `kaggle` and `colab` CLIs under the rules in `10_compute_usage_rules.md`. The notebook handoff below is the fallback when the CLI cannot do the job.

Whenever a milestone requires cloud GPU execution:
1. **Verify Locally on Synthetic Fixtures First:** Run `uv run pytest` and a synthetic mock-model dry-run locally so syntax, imports, schemas, and CLI flags are 100% proven before touching Kaggle or Colab.
2. **Emit Self-Contained Idempotent Cloud Runners (`scripts/kaggle/mX_*.sh` or `scripts/colab/mX_*.sh`):**
   - Selectively download only required `Real-IAD-1024` category zips / test benchmarks into cloud ephemeral SSD (`/kaggle/temp/data` or `/content/data` — never onto the local Mac!),
   - Run `audit_leakage.py` pre-flight check,
   - On Kaggle `T4 x2`, automatically spawn 2 shard workers (`CUDA_VISIBLE_DEVICES=0` and `1`) for eval/caching/synthesis jobs and respect the 12-hour session cap via resumable JSONL shard checkpoints,
   - On Colab `A100`, mount `/content/drive/MyDrive/owl_runs/` and checkpoint every `100–150` steps with `--resume_from_checkpoint`,
   - Package compact outputs (`results/mX_*.json` `< 5 MB` for git sync; LoRA adapters `~180 MB` stored on Drive / private Kaggle Dataset, never downloaded to Mac).
3. **Clear Human Handoff Prompt:** Output a concise 5-bullet handoff block specifying:
   - Target platform (`Kaggle T4 x2` vs. `Colab A100`),
   - Exact 3 shell lines to paste into a notebook cell,
   - Expected runtime & quota cost (`0 CUs` on Kaggle vs. estimated CUs on Colab),
   - Exact lightweight JSON file (`< 5 MB`) to drop back into local `results/` for the next milestone.

---

## 6. Working With Multiple Agents (Claude Code, Antigravity, others)

This file is the single source of rules for every agent. The repo, not chat history, carries the context.

**Start of a session**
0. `*.local.md` files are private and ignored by git. If `docs/STATUS.local.md` is missing, create it.
1. Read this file, then [`docs/STATUS.local.md`](docs/STATUS.local.md). Open only the knowledgebase files the current task needs.
2. Check `git status`. Do not overwrite or revert uncommitted work you did not make.

**While working**
- One agent in this working tree at a time, and one agent launching cloud jobs at a time.
- Stay inside the current milestone and task. Record anything else in `docs/STATUS.local.md`.
- Cloud quota is shared with the Human Guide's other projects. Never stop or change a session or kernel this project did not start.

**Definition of done** (all required before saying a task is done)
- `uv run pytest` and `uv run ruff check src tests scripts app` pass, and the output was read.
- New behaviour has a test. A bug fix has a test that failed before the fix.
- Never skip, delete or loosen a test to make it pass.
- Anything not run or not verified is stated as such.

**Before GPU code runs**
- Pin exact versions of cloud dependencies. Check library flags and APIs against the docs for that version, not from memory.
- Scripts have a `--smoke` mode that runs the same code path on a tiny subset, including save and resume.
- Scripts that train or run for over an hour are reviewed by a second agent or a fresh session before launch.

**Marking progress** in [`docs/knowledgebase/plan_flow.html`](docs/knowledgebase/plan_flow.html)
- As soon as a step is complete, add `data-done="YYYY-MM-DD"` to its `<div class="step">`. Change nothing else; the page styles and counts it.
- Complete means its output exists and was verified under the definition of done. Code written but not run on its target tier is not done.
- A step only the Human Guide can do is marked after a check confirms it or they say so.
- Add the same attribute to a `gate-box` only when every step in that phase is done and the gate's criteria pass.
- If later work breaks a done step, remove the attribute and note why in `docs/STATUS.local.md`.

**End of a session**
- Update `docs/STATUS.local.md`: what changed, what was verified, what is next, and any open cloud session.

---

## 7. Git and Privacy

- **Conventional Commits only:** `type(scope): summary` with `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `ci`, `perf` or `build`. One logical change per commit. The body says why, so the history carries context.
- Commit after each verified unit of work, on a branch, not on `main`. **Never push without the Human Guide asking.**
- Write every tracked file as if the repo were public: no credentials, email addresses, absolute home paths, account names, balances or personal notes. Put those in `*.local.md`, which git ignores.
- Never commit datasets, weights, run logs or notebook outputs.
- Enable the guard once per clone: `git config core.hooksPath .githooks`. Do not bypass it with `--no-verify`.

