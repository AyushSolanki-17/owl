# 07 — Fast-Track Agentic Execution Plan & Dual-Cloud Runbooks

## 1. Execution Philosophy & Three-Tier Division of Labor

OWL is scoped for **rapid, high-discipline completion across 6 sequential milestones (`M0`–`M5`)** while keeping the local Mac completely free of dataset archives and model weights (`< 350 MB` total local footprint):
- **Local Mac (`Thin Control Plane`):** AI coding agents author all modules (`src/owl/`), run fast unit tests on in-memory synthetic fixtures (`pytest < 10s`), generate cloud runner scripts, compile plots/tables from `<5 MB` synced JSONs, and write the manuscript.
- **Kaggle `GPU T4 x2` (`45 hrs/week` FREE via Colab Pro link, `0` Colab Compute Units burned):** Handles all data downloading into ephemeral `/kaggle/temp`, `AdaCLIP` prompt tuning + float16 caching, trajectory rationale generation, baseline sweeps (`B0`, `B1`, `B3`), 5-benchmark final evaluations (`2x` parallel `T4` workers), `4-bit AWQ` constrained single-`T4` benchmarking, and live Gradio `share=True` demo hosting.
- **Google Colab Pro (`1x A100 40GB`, `~121` of `~200` monthly Compute Units):** Reserved strictly for `bfloat16` LoRA optimization (`Stage-1 SFT`, `Stage-2 Trajectory-DPO`, `Stage-3 Accuracy-Gated GRPO`).

```mermaid
flowchart LR
    M0["M0: Repo Scaffold &<br/>Synthetic Data Core<br/>(Local Mac · 0 GB)"] --> M1["M1: Clean AdaCLIP Cache &<br/>B0/B1 Baselines<br/>(Kaggle 2x T4 · 0 CUs)"]
    M1 --> M2["M2: 3-Tool Env, Verifier &<br/>Heuristic Cascade B3<br/>(Mac Tests + Kaggle 2x T4)"]
    M2 --> M3["M3: SFT Synth (Kaggle 2x T4)<br/>+ LoRA SFT (Colab A100)<br/>(~31 CUs)"]
    M3 --> M4["M4: Trajectory-DPO vs.<br/>Accuracy-Gated GRPO<br/>(Colab A100 · ~90 CUs)"]
    M4 --> M5["M5: 5-Benchmark Eval, 4-Bit AWQ<br/>T4 Edge, Studio & Paper<br/>(Kaggle 2x T4 · 0 CUs)"]
```

---

## 2. Target Repository Blueprint

```text
owl/
├── AGENTS.md                        # Master instructions & zero-Mac-storage guardrails for AI agents
├── CLAUDE.md                        # Agent entrypoint pointer to AGENTS.md
├── README.md                        # Project overview & quickstart
├── LICENSE                          # Apache-2.0 (code)
├── pyproject.toml                   # Split extras: [dev] lightweight Mac (<200MB) vs [gpu] cloud runners
├── configs/
│   ├── splits/                      # Deterministic Real-IAD category lists & MMAD-1400 manifest
│   ├── training/                    # ms-swift YAML/CLI configs (sft_4b, sft_2b, dpo_4b, grpo_4b)
│   └── evaluation/                  # Benchmark & cost-matrix configs (fn10_fp1_abs035.yaml)
├── docs/
│   └── knowledgebase/               # 00_index.md .. 10_compute_usage_rules.md + overview.html
├── src/
│   └── owl/
│       ├── common/                  # Seeding, logging, hashing (SHA256 + dHash64), cost accounting
│       ├── data/                    # Pydantic schemas, Real-IAD/MVTec/VisA/MPDD/MMAD cloud adapters, auditor
│       ├── specialist/              # Fold-clean AdaCLIP wrapper, hotspot connected-components, cache I/O
│       ├── env/                     # Deterministic 3-tool environment (crop_zoom, query_specialist, compare_reference)
│       ├── policies/                # VLM client (vLLM fp16/bf16/AWQ + mock local client), Heuristic Cascade B3
│       ├── verification/            # Deterministic Cross-Modal Verifier + Isotonic/Logistic risk calibrator
│       ├── training/                # Mask-grounded SFT synthesizer, DPO pair builder, Accuracy-Gated GRPO rewards
│       └── evaluation/              # 6-axis deterministic metric suite, Risk-Coverage curves, bootstrap CIs
├── scripts/
│   ├── data/                        # cloud_fetch.py (blocks execution on Darwin unless --force), audit_leakage.py
│   ├── kaggle/                      # Dual-T4 parallel runners (m1_*, m2_*, m3a_*, m5_*) — 0 Colab CUs!
│   ├── colab/                       # Surgical A100 bf16 trainers (m3b_run_sft.sh, m4_run_dpo_grpo.sh)
│   └── export/                      # generate_paper_tables_figs.py (runs locally on <5 MB results/*.json)
├── app/
│   └── studio.py                    # Gradio 5 Studio: Live GPU mode (Kaggle share=True) + Zero-Weight Mac Replay
├── tests/                           # Pure synthetic in-memory pytest suite (<10s on Mac, 0 external downloads)
├── results/                         # Tracked compact summary JSONs/CSVs & plots (<25 MB total)
└── paper/                           # Paper-ready technical report / LaTeX manuscript & figures
```

---

## 3. Step-by-Step Milestone Runbooks & Verification Gates

### Milestone 0 (`M0`) — Thin Local Scaffold, Schemas & Zero-Leakage Data Core
- **Where it runs:** Local Mac (`< 220 MB` `.venv`, `0` data downloads).
- **Agent Tasks:**
  1. Initialize `pyproject.toml` (`uv python pin 3.12`) separating lightweight local dependencies (`pydantic`, `numpy`, `pillow`, `scikit-learn`, `pyyaml`, `matplotlib`, `pytest`, `ruff`) from `[project.optional-dependencies] gpu = ["torch", "ms-swift", "vllm", ...]`.
  2. Implement `src/owl/data/schemas.py`, `src/owl/common/hashing.py` (`SHA-256` + `64-bit dHash`), dataset manifest adapters (`Real-IAD-1024`, `MVTec AD`, `VisA`, `MPDD`, `MMAD`), and `scripts/data/cloud_fetch.py` (which explicitly refuses to download bulk zips on `sys.platform == "darwin"` so local storage is never polluted!).
  3. Build synthetic in-memory RGB + pixel-mask fixture generators in `tests/conftest.py`.
- **Exit Gate (`Gate 0`):** `uv run pytest` passes `100%` in `<10s` verifying schema validation, connected-component bbox extraction, `defect_area_ratio`, and cross-split hash collision detection; local workspace size `< 300 MB`.

### Milestone 1 (`M1`) — Fold-Clean Specialist (`AdaCLIP`) & Baselines (`B0`, `B1`) on Kaggle `T4 x2`
- **Where it runs:** Local Mac (code + synthetic tests) $\rightarrow$ **Kaggle `GPU T4 x2`** (`~2.8 hrs`, **`0` Colab CUs**).
- **Agent Tasks:**
  1. Implement `src/owl/specialist/adaclip_runner.py` (enforcing `provenance.json` check so `pretrained_all.pth` is banned), hotspot extraction, and float16 anomaly map caching.
  2. Implement `src/owl/evaluation/metrics.py` (all 6 evaluation axes) with synthetic unit tests.
  3. Emit `scripts/kaggle/m1_specialist_and_baselines.sh`: downloads selective `Real-IAD-1024` + external test sets to `/kaggle/temp`, trains `AdaCLIP` prompts on `15` `Real-IAD` train categories (`cuda:0`), parallelizes float16 specialist cache export + `B0` (`AdaCLIP`) & `B1` (`Qwen3-VL-4B-Instruct` `fp16` `vLLM`) across `cuda:0` and `cuda:1`, saves `~240 MB` specialist cache to a private Kaggle Dataset / Drive, and exports `<2 MB` `results/m1_baselines.json`.
- **Exit Gate (`Gate 1`):** `results/m1_baselines.json` committed locally; fold-clean `AdaCLIP` achieves expected zero-shot sanity (`Image-AUROC > 0.80` on `MVTec AD`).

### Milestone 2 (`M2`) — 3-Tool Environment, Cross-Modal Verifier & Heuristic Cascade (`B3`)
- **Where it runs:** Local Mac (mock-VLM unit tests) $\rightarrow$ **Kaggle `GPU T4 x2`** (`~1.5 hrs`, **`0` Colab CUs**).
- **Agent Tasks:**
  1. Implement `src/owl/env/inspection_env.py` (`query_specialist`, `crop_zoom` 1:1 native pixel crop, `compare_reference` isolated `train/good` bank, `submit_verdict`, `T_max=3`).
  2. Implement `src/owl/verification/verifier.py` (spatial grounding check, uninspected hotspot contradiction check, 3-feature calibrator fit on `val_calib`, Bayes rule $C_{\text{FN}}=10, C_{\text{FP}}=1, C_{\text{abstain}}=0.35$).
  3. Implement `src/owl/policies/heuristic_cascade.py` (`B3`) and `scripts/kaggle/m2_eval_heuristic_cascade.sh` (sharded across `T4:0` and `T4:1`).
- **Exit Gate (`Gate 2`):** `tests/test_env.py` and `tests/test_verifier.py` prove zero label/mask leakage; `results/m2_cascade_b3.json` establishes the deterministic non-RL benchmark bar.

### Milestone 3 (`M3`) — Grounded SFT Synthesis (`Kaggle 2x T4`) + Stage-1 LoRA SFT (`Colab A100`)
- **Where it runs:** Synthesis on **Kaggle `T4 x2`** (`~2.2 hrs`, `0 CUs`) $\rightarrow$ Training on **Colab `1x A100`** (`~2.5 hrs`, `~31 CUs`).
- **Agent Tasks:**
  1. Build `src/owl/training/sft_synthesizer.py` (`2,800` 5-archetype trajectories across `15` `Real-IAD` train cats, including `20%` `AdaCLIP` metallic-glare normal traps, filtered at `IoU >= 0.50`) + `Passive-SFT` (`B2`) dataset builder.
  2. Emit `scripts/kaggle/m3a_synthesize_sft.sh` (shards `1,400` prompts per `T4` GPU, outputs `<35 MB` JSONL trajectory archive).
  3. Emit `scripts/colab/m3b_train_sft_a100.sh` (`ms-swift` LoRA `r=16`, `bfloat16` for `Qwen3-VL-4B`, `2B`, and `B2` Passive-SFT, saving `~180 MB` LoRA adapters to Google Drive).
- **Exit Gate (`Gate 3`):** `OWL-4B-SFT` passes `>98%` schema validity on `val_calib` and improves micro-defect recall (`<0.5%` area) over `B1` and `B2`.

### Milestone 4 (`M4`) — Clean Trajectory-DPO vs. Multi-Turn Accuracy-Gated GRPO (`Colab A100`)
- **Where it runs:** **Colab `1x A100`** (`~1.8 hrs` DPO + `~5.5 hrs` GRPO $\approx 90\text{ CUs}$).
- **Agent Tasks:**
  1. Implement `src/owl/training/dpo_builder.py` ($K=6$ Stage-1 rollouts/image $\rightarrow$ `~1,800` high-margin trajectory preference pairs) and `src/owl/training/grpo_rewards.py` (Asymmetric Accuracy-Gated Reward + short `150`-step ungated control).
  2. Validate all reward edge cases locally via `tests/test_rewards.py` (`<2s`).
  3. Emit resumable Drive-backed `scripts/colab/m4_run_dpo_and_grpo_a100.sh` using `vLLM` colocate `--sleep_level 1` and the precomputed `~240 MB` `AdaCLIP` cache (`0 MB` specialist VRAM!).
- **Exit Gate (`Gate 4`):** Checkpoints saved cleanly to Drive without reward collapse; verifier thresholds calibrated strictly on `val_calib` and **frozen**.

### Milestone 5 (`M5`) — 5-Benchmark Eval, `4-Bit AWQ` Single-`T4` Edge Benchmark, Studio & Paper
- **Where it runs:** **Kaggle `GPU T4 x2`** (`~6.0 hrs`, **`0` Colab CUs**) + Local Mac (plots, paper, trace replay).
- **Agent Tasks:**
  1. Emit `scripts/kaggle/m5a_full_eval_and_ablations.sh` running frozen `2x T4` parallel evaluation across `Real-IAD-Unseen`, `MVTec AD`, `VisA`, `MPDD`, and `MMAD-1400` + the 4 core ablations.
  2. Emit `scripts/kaggle/m5b_awq_edge_and_studio.sh`: quantizes merged `OWL-4B` & `2B` to **`4-bit AWQ` (`W4A16`)**, benchmarks single-`T4` (`70W` edge GPU, `<4.8 GB` active VRAM) latency/throughput/accuracy delta, exports a `15 MB` curated 12-case trace bundle for zero-weight local Mac replay, and launches `app/studio.py` with a live `gradio.live` URL for screen-recording!
  3. Run `scripts/export/generate_paper_tables_figs.py` locally on the synced `results/*.json` files and compile `paper/manuscript.md`.
- **Exit Gate (`Gate 5`):** `100%` of tables/figures in `paper/manuscript.md` generated deterministically from `results/*.json`; local Mac disk remains untouched (`< 350 MB` workspace); `pytest` green.
