# 06 — Evaluation Framework, Publication Blueprint & Showcase Strategy

## 1. Six-Axis Evaluation Suite (`src/owl/evaluation/`)

All models and baselines emit standardized JSONL episode records evaluated by a single deterministic harness across six orthogonal axes—zero reliance on subjective "LLM-as-a-judge" scoring:

### Axis 1: Anomaly Detection (Forced-Choice Mode, 100% Coverage)
- **Balanced Accuracy (`BalAcc`)** — primary headline classification metric across imbalanced test splits (directly comparable to `IndusAgent` and `MMAD`).
- **Macro F1 & Defect-Recall (`1 - FNR`)** — explicitly tracking **False-Negative Rate (`FNR`)**, the critical failure mode in manufacturing QA.
- **Calibrated Image-Level `AUROC` & `AUPRC`** — computed over the verifier's calibrated anomaly probability $\hat{P}(y=\text{anom} \mid x, \tau)$.

### Axis 2: Spatial Localization & Micro-Defect Sensitivity
- **Bounding-Box `IoU@0.5` Recall & Mean `Box-IoU`** — comparing VLM-submitted `bbox_norm` against ground-truth mask bounding boxes on true anomalies.
- **Mask-Center Hit Rate (`Pointing Game` / `MaskHit`)** — fraction of predicted boxes whose centroid or $>50\%$ intersection falls inside ground-truth defect pixels (essential for hairline cracks where tight polygon masks have thin bounding-box fill).
- **Size-Stratified Recall:** Separate recall reported on **Micro (`<0.5%` image area)**, **Subtle (`0.5%–2.0%`)**, and **Macro (`>2.0%`)** defects.
- *(For `AdaCLIP` / `PatchCore` pixel maps, we also log `Pixel-AUROC` and `AUPRO@30%` to verify specialist calibration).*

### Axis 3: Reasoning & Cross-Modal Evidence Integrity
- **Canonical Defect-Type Accuracy** (on anomalous samples with taxonomy labels) and **`MMAD` 7-Subtask MCQ Accuracy**.
- **Schema Validity Rate (`%`)** — strict Pydantic parse pass rate without fallback retries.
- **Unsupported Spatial Claim Rate (`USCR %`, lower is better)** — percentage of `anomalous` predictions flagged by the Deterministic Verifier for claiming defects in unzoomed, zero-heatmap regions.

### Axis 4: Risk-Sensitive Decision Quality & Selective Abstention
- **Expected Manufacturing Cost per 100 Parts** under $C_{\text{FN}}=10.0,\; C_{\text{FP}}=1.0,\; C_{\text{abstain}}=0.35$.
- **Risk-Coverage Curve & `AURC` (Area Under Risk-Coverage Curve, lower is better)** — plotting selective error rate and selective `FNR` as automated coverage sweeps from `50%` to `100%`.
- **FNR @ 85% Automated Coverage** — concrete operational metric ("If humans review the top 15% highest-risk parts flagged by OWL, what fraction of true defects still slip through?").

### Axis 5: Budget & Constrained-Runtime Efficiency
- **Mean Tool Calls / Episode** and **Mean Visual + Text Tokens / Episode**.
- **Accuracy-vs-Budget Pareto Curve** (`T_max` $\in \{0, 1, 2, 3\}$).
- **Measured Latency (ms/part) & Peak VRAM (GB)** comparing `A100 (BF16 vLLM)` against a constrained **`Single 16 GB NVIDIA T4 (4-bit AWQ, 70W Edge-GPU Profile, <4.8 GB VRAM)`**.

### Axis 6: Generalization Matrix
1. **In-Domain Category-Disjoint:** `15` `Real-IAD` train categories $\rightarrow$ `5` unseen `Real-IAD` categories.
2. **Cross-Dataset Standard Transfer:** `Real-IAD` $\rightarrow$ **`MVTec AD`** (`15` cats) and **`VisA`** (`12` cats).
3. **Specular Glare & Pose Shift Stress Test:** `Real-IAD` $\rightarrow$ **`MPDD`** (`6` metallic part categories).
4. **Multimodal VQA Transfer:** `Real-IAD` $\rightarrow$ **`MMAD`** (`1,400`-item stratified 7-subtask evaluation).

---

## 2. Research Paper Blueprint (Workshop / Conference / Journal Ready)

### 2.1 Candidate Working Title
> ***Look Closer, Verify Twice: Specialist-Guided Multimodal Agents and Risk-Calibrated Policy Optimization for Zero-Shot Industrial Inspection***

### 2.2 Three Crisp Research Questions (No Unbounded Sprawl)
- **RQ1 (Architecture & Micro-Defects):** Does coupling a compact `4B` open VLM with active high-resolution zooming, zero-shot pixel anomaly proposals (`AdaCLIP`), and normal reference comparison outperform single-pass VLMs and specialist-only detectors—particularly on micro-defects (`<0.5%` area) and metallic glare stress tests (`MPDD`)?
- **RQ2 (Training Policy vs. Heuristics):** Under identical zero-leakage `Real-IAD` supervision and fixed token budgets, how do **Trajectory-SFT**, **Trajectory-DPO**, and **Accuracy-Gated Multi-Turn GRPO** compare against a strong **Deterministic Heuristic Cascade**?
- **RQ3 (Verification, Asymmetric Risk & Constrained Edge Quantization):** Does deterministic cross-modal verification reduce unsupported defect hallucinations and false-negative risk under selective abstention, and how well does the resulting policy survive `4-bit AWQ` quantization (`<4.8 GB` VRAM) on a single `70W` `16 GB T4` edge-server GPU?

### 2.3 Core Paper Tables & Figures (Exact 5-Artifact Target)
1. **Table 1 (Main Zero-Shot Cross-Dataset Benchmark):** Rows = `AdaCLIP-Only (B0)`, `Qwen3-VL-4B Zero-Shot (B1)`, `Qwen3-VL-4B Passive-SFT (B2)`, `Heuristic Cascade (B3)`, `OWL-4B (SFT)`, `OWL-4B (SFT+DPO)`, `OWL-4B (SFT+GRPO)`, `OWL-2B (SFT+GRPO)`. Columns = `Real-IAD Unseen`, `MVTec AD`, `VisA`, `MPDD`, `MMAD` (`BalAcc`, `FNR`, `Box-IoU`, `Avg Tokens`).
2. **Table 2 (Tool & Reward Ablation on `VisA` + `MPDD`):** Removing `query_specialist` (blind zoom), removing `crop_zoom` (global + heatmap only), removing `compare_reference`, **Ungated GRPO vs. Accuracy-Gated GRPO** (proving anti-reward-hacking!), and symmetric vs. FN-asymmetric reward.
3. **Figure 2 (Defect-Size Stratified Recall Bar Chart):** Micro (`<0.5%`) vs. Subtle (`0.5–2%`) vs. Macro (`>2%`) recall showing single-pass VLM collapse on micro-defects and active zoom recovery.
4. **Figure 3 (Risk-Coverage & Token-Pareto Dual Plot):** Left: Selective Manufacturing Cost / `FNR` vs. Coverage (`50%–100%`) comparing verbalized VLM confidence against OWL's Deterministic Cross-Modal Verifier. Right: Balanced Accuracy vs. Mean Visual Tokens (`2B` & `4B`, `BF16 A100` vs. `4-bit AWQ Single T4`).
5. **Figure 4 (Qualitative 3-Case Inspection Trace Grid):** (a) Micro PCB solder defect caught via specialist + zoom; (b) `MPDD` bright metallic glare false peak *rejected* after high-res zoom; (c) Borderline occluded defect cleanly routed to `ABSTAIN_HUMAN_REVIEW`.

### 2.4 Claim-to-Evidence Discipline (Publishing Even If RL Is Nuanced)
Never pre-commit to claiming "GRPO beats everything everywhere."
- If `Accuracy-Gated GRPO` improves adaptive tool economy (e.g., `-35%` tokens at higher or equal `BalAcc`) and cuts glare false alarms over `Heuristic Cascade` (`B3`), claim **adaptive resource-aware policy improvement**.
- If `Trajectory-SFT` + `Deterministic Verifier` captures `90%` of the gain and `GRPO` only helps on multi-hotspot / logical cases (`VisA` PCBs), **highlight that finding directly**—practitioners and reviewers strongly value rigorous empirical boundaries showing *when* RL is worth its `6x` training compute over mask-grounded SFT + heuristic cascades.

---

## 3. Demo Blueprint

To make results easy to inspect without building a SaaS frontend, `app/studio.py` (Gradio 5, `<350` lines of clean Python) is designed specifically around **visual explainability**:

1. **The 30-Second Screen-Capture Flow (`app/studio.py` hosted live on Kaggle `T4` `4-bit AWQ` via `share=True`, plus zero-weight Local Trace-Replay mode on Mac):**
   - Left pane: Upload / one-click preset gallery (`MPDD` metallic bracket with specular glare + hidden hairline crack, `VisA` PCB micro-defect, `MVTec` transistor missing lead).
   - Center pane: Animated step-by-step **Inspection Timeline** showing Turn 0 Global View (`256` tokens) $\rightarrow$ `AdaCLIP` contour hotspots (`40 ms`) $\rightarrow$ `crop_zoom` native `1:1` patch (`196` tokens) $\rightarrow$ Cross-Modal Verifier spatial IoU badge (`VERIFIED` vs. `ESCALATE TO HUMAN`).
   - Right pane: Live **Token / Latency / VRAM / Risk Gauge** running in `<4.8 GB` VRAM (`4-bit AWQ`) with `0` proprietary API calls.
