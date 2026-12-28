# 11 — Agent Tickets

Work queue for the coding agent. `07` says what each milestone is for; this file says exactly what to build next.

**Roles:** the coding agent (Antigravity) implements. The reviewing agent (Claude Code) writes tickets, reviews diffs and checks results. The Human Guide runs Kaggle notebooks by hand and approves GPU runs.

**Rules for every ticket**
- One ticket at a time, on its own branch, in order. Do not start a ticket whose "Needs" are not done.
- `AGENTS.md` section 6 (definition of done) and section 7 (git) always apply. Do not push without being asked.
- Application code lives in `src/` and `scripts/`. Notebooks only hold settings, sign-in, a clone and one command (copy the style of `notebooks/01_prepare_data.ipynb`).
- The Mac never imports `torch`, `vllm` or `kagglehub` at module level. Import them inside functions, so `pytest` runs without them.
- Every long cloud script reuses the pattern in `scripts/kaggle/run_prepare.py`: test saving first, skip finished parts, save every 30 minutes, hard time cap, `--smoke`.
- If a ticket is wrong or unclear, stop and write the question in `docs/STATUS.local.md`. Do not guess on anything that affects results.

| Ticket | What it gives us | Where | Needs | Status |
| :--- | :--- | :--- | :--- | :--- |
| T0 | Clean, audited data index | Kaggle CPU | - | Data saved; audit needs T0b |
| T0b | Tell look-alikes from real copies | Mac, then Kaggle CPU | T0, D4 | **Next** |
| T1 | Scoring code for all models | Mac | T0b | Todo |
| T2 | Heatmap storage and hotspots | Mac | T0b | Todo |
| T3 | AdaCLIP trainer without leakage | Mac | T2 | Todo |
| T4 | VLM baseline client (B1) | Mac | T1 | Todo |
| T5 | M1 Kaggle runner and notebook | Mac, then Kaggle GPU | T1-T4, D1, D2 | Todo |
| T6 | Inspection environment | Mac | Gate 1 | Todo |
| T7 | Verifier and abstention rule | Mac | T6 | Todo |
| T8 | Rule-based agent (B3) | Mac, then Kaggle GPU | T7 | Todo |
| T9+ | SFT, DPO, GRPO, final evaluation | Mixed | Gate 2 | Outline only |

---

## Open decisions (Human Guide)

- **D1, AdaCLIP training size.** The upstream trainer only supports batch size 1. All 15 training categories hold 57,620 labelled images, far too many for the planned 30 minutes. Recommendation: a fixed, seeded subset of about 2,000 images (balanced by category, normal/anomalous and defect size), close to the size of the MVTec test split used upstream.
- **D2, Real-IAD unseen evaluation size.** The 5 test categories hold 18,990 images, about four times MVTec, VisA and MPDD together. Recommendation: score AdaCLIP on all of them, but use a frozen, seeded subset of about 2,000 for every VLM-based method, so all VLM rows in the paper use the same images.
- **D3, visual token numbers.** `03`, `05` and `AGENTS.md` assume one token per 28x28 pixels. The `Qwen3-VL-4B-Instruct` config says patch 16 with merge 2, so it is 32x32: a 512x512 view is 256 tokens (not 324) and a 448x448 crop is 196 (not 256). The pixel caps still hold and the real cost is lower. Recommendation: keep the pixel caps and correct the token numbers in the docs.

- **D4, second duplicate check.** The hygiene rule in `02` fails the audit on any dHash64 distance of 4 or less. On the real data that flags 71,027 pairs of different objects with similar outlines. Recommendation: keep that rule as a first filter, and fail only on pairs that a pixel comparison confirms (T0b).

---

## M0

### T0 — Prepare and audit the data (step 1D)
**In plain words:** download every dataset once, record each image's label, defect boxes and fingerprint, and prove that no training image also appears in a test set.
**Status:** full run finished 2026-12-29. All 26 parts and 123,656 records are saved in the private `owl-1d-prepared` dataset. There are no exact copies across splits, but the look-alike check failed, see T0b. Do not rerun T0.

### T0b — Confirm or clear the flagged look-alikes (`scripts/data/verify_near_duplicates.py`, `notebooks/01b_verify_duplicates.ipynb`)
**In plain words:** the first check compares tiny 9x8 thumbnails, so an eraser "matches" a terminal block. Look at the flagged photos properly and fail only on real copies.
**What we know**
- 71,027 pairs in 23 category pairs; 78% are `eraser ~ terminalblock`. They involve 2,652 training and 2,301 test images (plus 1 training/calibration pair and 19 calibration/test images).
- Eight example pairs (distance 3 or 4) were inspected by eye: all are different objects. Their greyscale 64x64 correlation was 0.68-0.95. Resized and recompressed copies of the same photos scored at least 0.9998.
- The 263 closest pairs (distance 0 or 1) have **not** been inspected.
**Build**
1. Recompute all flagged pairs from the saved manifests, with the same rule (distance 4 or less). The stored report keeps only 1,000, so do not use it as the list. Check the total equals 71,027.
2. Fetch only the units that contain flagged images, using `cloud_fetch.fetch`, one unit at a time. Keep a 64x64 RGB thumbnail of each flagged image, then delete the raw files.
3. For each pair compute the Pearson correlation of the RGB thumbnails. At 0.99 or above: confirmed duplicate. From 0.97 to 0.99: needs human review. Below: cleared. Thresholds go in config and are fixed before the run.
4. Write `duplicate_review.json` (counts, correlation histogram, every confirmed or review pair, manifest hashes) and `closest_pairs.png`, a labelled sheet of the 40 most similar pairs. Upload both as a **separate** private dataset, `owl-1d-duplicate-review`; never overwrite `owl-1d-prepared`.
5. Exit 0 only if nothing is confirmed or awaiting review.
**Rules**
- Do not edit `src/owl/common`, `src/owl/data`, `scripts/data/audit_leakage.py`, `cloud_fetch.py` or `prepare_manifests.py`. A change there makes the saved manifests count as outdated.
- Do not raise or lower thresholds to get a pass.
- Reuse `can_save` and `save` from `scripts/kaggle/run_prepare.py`.
**Tests:** a resized, recompressed copy is confirmed; two different shapes with matching dHash64 are cleared; a pair in the review band blocks the pass; resume works.
**Done when:** the reviewer has read the result and looked at `closest_pairs.png`. Any confirmed copy is removed from the training side in a follow-up ticket. Then step 1D and Gate 0 are marked.

**Also found in T0:** 21 defective Real-IAD images have a completely blank mask. They stay as defective for detection scores (size `unknown`), but T3 and T9 must leave them out of training, and T1 must leave them out of localization scores.

---

## M1 — Specialist and first baselines

### T1 — Metrics (`src/owl/evaluation/metrics.py`, `src/owl/evaluation/schemas.py`)
**In plain words:** one scoring module that every model uses, so results are comparable.
**Build**
1. A pydantic `PredictionRecord`, one JSONL line per image: `sample_id`, `method`, `decision` (`normal` / `anomalous` / `abstain_human_review`), `anomaly_score` (0-1), `bbox_norm` (optional), `defect_type` (optional), `schema_valid`, `tool_calls`, `visual_tokens`, `text_tokens`, `latency_ms`. `extra="forbid"`.
2. Functions for the six axes in `06` section 1. Join predictions to manifests by `sample_id`.
3. A pydantic `BenchmarkSummary` with metrics per dataset and per category, plus git SHA, config hash, seed and hardware.
4. Bootstrap 95% confidence intervals (seed 42) for the headline metrics.
**Rules**
- Fail if any manifest sample has no prediction, is duplicated, or has `source_split="train"`. Never drop samples silently.
- An invalid model answer counts as wrong; it is not skipped.
- Report `None`, not 0, when a metric is undefined (for example AUROC with one class).
- Costs come from `configs/evaluation/fn10_fp1_abs035.yaml`, not constants.
- `unknown` defect sizes (MMAD has no boxes, and 21 Real-IAD masks are blank) are excluded from size-stratified recall, and the excluded count is reported.
- AUPRO and pixel AUROC must stream over images; full maps for a dataset do not fit in memory.
**Tests:** hand-computed small examples for every metric; all-correct, all-wrong, all-abstain and one-class cases; AUROC checked against scikit-learn.

### T2 — Heatmap cache and hotspots (`src/owl/specialist/cache.py`, `hotspots.py`)
**In plain words:** save AdaCLIP's heatmap for each image once, so later steps read it from disk instead of using the GPU again. Then turn a heatmap into a few suspicious boxes.
**Build**
1. Cache I/O: one float16 `.npz` shard per dataset or category, plus an index with `sample_id`, `image_sha256`, `image_score` and map shape. Atomic writes; a finished shard is skipped on rerun.
2. Store the map at low resolution. At 518 px input the patch grid is 37x37, about 2.7 KB per image. Full 518x518 maps would be about 540 KB each, far over the ~240 MB budget.
3. `extract_hotspots(map, top_k)`: threshold by quantile, find connected components, return `bbox_norm`, `peak_score` and `area_ratio` sorted by peak. Reuse `owl.data.masks`. Quantile and `top_k` live in config.
**Rules**
- Loading a cache checks `image_sha256` against the manifest and the checkpoint hash against `provenance.json`; a mismatch is an error.
- No label, mask or ground-truth field may appear in the cache.
**Tests:** float16 round trip; synthetic map with two known peaks; flat map returns no hotspots; resume after an interrupted write; hash mismatch raises.

### T3 — AdaCLIP training without leakage (`src/owl/specialist/adaclip_runner.py`, `provenance.py`)
**In plain words:** train the defect-heatmap model only on our 15 training categories, and leave written proof of that.
**Upstream:** `caoyunkang/AdaCLIP` (MIT), pinned to commit `b762ac40c3f33c77e7e513e48cb436f059d456da`, cloned on Kaggle at run time. Do not copy it into this repo.
**Known traps in the upstream code**
- `train.py` picks the best checkpoint by F1 on `--testing_data`, which is VisA or MVTec by default. **For us that is leakage.** Select only on the `val_calib` categories (`sim_card_set`, `switch`).
- It only supports batch size 1, see D1.
- `requirements.txt` pins torch 1.11, which will not install on current Kaggle. Use Kaggle's torch and list any patch needed in the runner.
- Upstream warns that fp16 training can be unstable. Stop on NaN loss.
- Never download any upstream checkpoint, `pretrained_all.pth` included. The frozen CLIP backbone is the only allowed download.
**Build**
1. A Real-IAD dataset class fed by our manifests, not by upstream's folder scanning.
2. A seeded subset builder for D1 that writes the chosen `sample_id`s to a file.
3. `provenance.json` next to the checkpoint: checkpoint SHA-256, upstream commit, training categories, training `sample_id` file hash, selection categories, seed, our git SHA.
4. `verify_provenance(path)`: raises if the file is missing, the hash differs, any category is outside the 15, or selection used anything but `val_calib`. Every load goes through it.
**Tests (no torch):** provenance accepts a valid file and rejects each violation above; the subset is deterministic, balanced and contains only `train` samples with `source_split="test"` (the split that has defects), and no defective image with a blank mask.

### T4 — VLM client and passive baseline B1 (`src/owl/policies/vlm_client.py`, `passive_vlm.py`)
**In plain words:** show each image to Qwen3-VL once, ask whether it is defective, and record the answer. This is the "no tools" baseline.
**Build**
1. A small `VLMClient` protocol with a vLLM implementation (fp16; the T4 has no bf16) and a scripted mock for tests.
2. One prompt in a config file, asking for the strict JSON in `03` (`submit_verdict`). Parse with pydantic, no repair and no retry.
3. `anomaly_score` from the probability of the decision token, not the model's stated confidence.
4. Token counts from the processor's real output. Test the expected counts from D3 (excluding special tokens).
**Rules:** pin exact `vllm` and `transformers` versions that support Qwen3-VL and check the API in the docs for those versions. Greedy decoding. The prompt may name the category but never the label, defect type or file path (paths contain labels such as `NG/HS`).
**Tests:** mock client end to end; malformed JSON gives `schema_valid=False`; a test that no label or path text reaches the prompt.

### T5 — M1 runner and notebook (`scripts/kaggle/run_m1.py`, `notebooks/02_specialist_and_baselines.ipynb`)
**In plain words:** one Kaggle run that trains AdaCLIP, saves its heatmaps, and scores B0 (AdaCLIP alone) and B1 (VLM alone).
**Steps in the runner**
1. Print `nvidia-smi`; exit unless there are two T4s. Read manifests from `owl-1d-prepared`; refuse to run unless its audit passed.
2. Train AdaCLIP on GPU 0. Save checkpoint and provenance to a private dataset **immediately**.
3. Build the heatmap cache with one worker per GPU. Save it.
4. Run B0 from the cache and B1 on both GPUs, writing resumable JSONL shards.
5. Write `results/m1_baselines.json` (under 2 MB).
**Rules**
- Stages can run separately (`--stage train|cache|b0|b1|report`), so a failure never repeats finished GPU work.
- B0's decision threshold is chosen on `val_calib` only.
- Fetch images with `scripts/data/cloud_fetch.py`. It extracts MMAD query images only.
- MMAD scoring for B1 is binary defect detection here. The 7-subtask questions come in M5.
- Interactive runs may be needed if saved GPU runs stay queued, so every stage must survive a lost session.
**Tests:** mock dry run of all stages on Mac; kill and resume; GPU check rejects a wrong GPU.
**Then:** review, a smoke run of at most 10 minutes, and Human Guide approval before the full run (~2.8 h GPU quota).
**Gate 1:** `results/m1_baselines.json` committed, provenance verified, MVTec image AUROC above 0.80. If it is below, report it; do not tune on MVTec.

---

## M2 — Tools, verifier and the rule-based agent

### T6 — Inspection environment (`src/owl/env/`)
**In plain words:** the "room" the agent works in. It can look at the heatmap, zoom in, or compare with a good part, at most 3 times, and then must answer.
**Build:** the four actions exactly as specified in `03` section 3: `query_specialist` (from the T2 cache), `crop_zoom`, `compare_reference`, `submit_verdict`. Pydantic actions and observations; tool costs from config.
**Rules**
- The environment receives a reduced sample type without `is_anomalous`, `mask_relpath`, `gt_bboxes_norm`, `defect_area_ratio`, `raw_defect_label` or `canonical_defect_type`. `sample_id` and file paths contain label codes (`NG_HS`), so the policy must only ever see an opaque ID.
- References come only from `reference_image_relpaths`. MMAD has none: return `no_reference_available`.
- A `query_specialist` call on a region crops the cached full map. It does not rerun AdaCLIP.
- An invalid action uses up a turn and returns an error observation; it never crashes the episode.
**Tests:** crop maths at borders and size limits; 1:1 pixels (compare arrays); turn limit; determinism; a leakage test that serializes every observation and searches for forbidden fields and codes.

### T7 — Verifier and abstention (`src/owl/verification/`)
**In plain words:** a rule-based checker that catches answers the evidence does not support, and sends risky parts to a human.
**Build:** the checks in `03` section 4.1, a calibrator fitted on `val_calib` only, and the cost rule in section 4.2 with thresholds computed from the cost config.
**Rules:** the calibrator's `fit` raises if given any sample outside `val_calib`. Saved calibrators record the sample IDs' hash.
**Tests:** each flag on and off; thresholds equal 0.035 and 0.65 for the default costs; abstention is impossible when its cost is too high; fitting on other splits raises.

### T8 — Rule-based agent B3 (`src/owl/policies/heuristic_cascade.py`, `scripts/kaggle/run_m2.py`, `notebooks/03_heuristic_cascade.ipynb`)
**In plain words:** a fixed recipe with no learning: if the heatmap score is low, call the part normal; otherwise zoom into the hottest spot and ask the VLM. Our trained agent has to beat this, so make it genuinely strong.
**Build:** the cascade exactly as defined under B3 in `04` (its 0.30 threshold goes in config), using the T6 environment and T7 verifier, with a runner like T5's.
**Tests:** mock end to end; same evaluation samples as B1.
**Gate 2:** leakage tests pass and `results/m2_cascade_b3.json` is committed.

---

## M3 to M5 — outline

Full tickets are written after the gate before them passes, because their details depend on measured results.

| Ticket | In plain words | Main outputs | Where |
| :--- | :--- | :--- | :--- |
| T9 | Generate example inspections, checked against the true defect masks | `sft_synthesizer.py`, 2,800 trajectories | Mac, Kaggle GPU |
| T10 | Teach the model to imitate them (SFT), plus a no-tools control (B2) | LoRA adapters, `m3_sft_val.json` | Colab A100, ~31 CUs |
| T11 | Reward functions and preference pairs, with every loophole tested | `grpo_rewards.py`, `dpo_builder.py` | Mac |
| T12 | Improve the agent from better-vs-worse pairs (DPO) | DPO adapter | Colab A100, ~22 CUs |
| T13 | Improve it by trial and reward (GRPO), with an ungated control | GRPO adapter, `m4_rl_val.json` | Colab A100, ~68 CUs |
| T14 | Calibrate and freeze all thresholds before touching test data | `frozen_thresholds.yaml` | Kaggle CPU |
| T15 | Final scores on 5 benchmarks and 4 ablations | `m5_final.json` | Kaggle GPU |
| T16 | Shrink to 4-bit and measure on one T4 | `m5_awq_edge.json` | Kaggle GPU |
| T17 | Demo app with live and replay modes | `app/studio.py` | Mac, Kaggle GPU |
| T18 | Paper tables and figures generated from result files only | `paper/` | Mac |
