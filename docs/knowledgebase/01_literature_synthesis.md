# 01 — Deep Literature Synthesis & Research Positioning

## 1. Scope & Verification Methodology

Every claim below separates **(a) explicitly reported paper facts**, **(b) verified public repository / HuggingFace artifact status as of late 2026**, and **(c) structural gaps that motivate OWL**. We never treat an unverified paper claim or an unreleased dataset as an available dependency.

---

## 2. Deep Audit of Primary Reference Systems

### 2.1 IAD-R1 — *Reinforcing Consistent Reasoning in Industrial Anomaly Detection*
- **Reference:** `arXiv:2508.09178` (AAAI presentation; Sun Yat-sen University et al.).
- **Public Artifacts:** GitHub `Yanhui-Lee/IAD-R1`; HuggingFace `yanhui01/IAD-R1`.
- **Architecture & Method:**
  - **Single-pass VLM post-training** (tested across small-to-medium open VLMs, down to `0.5B`–`7B` scales).
  - **Stage 1 — Perception Activation SFT (PA-SFT):** Trains on **Expert-AD** (`~5.9K` high-quality Chain-of-Thought QA pairs largely derived from `Real-IAD`) to align anomaly perception with structured `<think>...</think><answer>...</answer>` reasoning.
  - **Stage 2 — Structured Control GRPO (SC-GRPO):** Optimizes multi-dimensional verifiable rewards covering binary anomaly accuracy, coarse spatial location, defect type, and reasoning-to-answer consistency.
- **Evaluated Benchmarks:** `MVTec AD`, `VisA`, `DAGM`, among standard IAD sets.
- **Verified Strengths:** Demonstrates that compact open VLMs trained with SFT + multi-reward GRPO can outperform much larger zero-shot commercial VLMs on industrial classification and CoT consistency.
- **Critical Limitations for Real Inspection:**
  1. **Passive Single-Pass Ceiling:** Inspects only the globally resized image. Hairline cracks, micro-pinholes, or solder bridges spanning `<10 px` at `2048x2048` vanish after global patch tokenization.
  2. **No Specialist Visual Prior:** Ignores fast pixel-level anomaly maps (`AdaCLIP` / `PatchCore`) that excel at subtle texture shifts.
  3. **Forced Prediction:** No calibrated abstention or cross-modal spatial verification when visual evidence is ambiguous.

### 2.2 AgentIAD — *Agentic Industrial Anomaly Detection via Adaptive Memory Augmentation*
- **Reference:** `arXiv:2512.13671` (Miao et al.).
- **Public Artifacts:** Partial dataset/tracking artifacts on HuggingFace (`meksamiao/AgentIAD`); no standalone full-pipeline open-source training repository broadly finalized.
- **Architecture & Method:**
  - Frames inspection as a multi-round MDP with two adaptive memory channels:
    1. *Visual Memory:* **Perceptive Zoomer (PZ)** crops local ROIs for fine-grained reanalysis.
    2. *Retrieved Memory:* **Comparative Retriever (CR)** fetches normal category exemplars; **Web Searcher (WS)** queries external domain knowledge.
  - **Two-Stage Training:** Tool-Aware SFT (bootstrapped with `GPT-4o`-generated trajectories on `MMAD`-linked tasks) followed by Agentic RL combining perception rewards (classification, spatial alignment, defect type) and behavior rewards (tool efficiency).
- **Critical Limitations:**
  1. **Web Search in Manufacturing QA:** `Web Searcher` violates air-gapped industrial deployment constraints, introduces non-deterministic latency/drift, and leaks benchmark metadata via text queries.
  2. **MMAD Contamination Risk:** Generating SFT trajectories directly over `MMAD`-sourced distributions compromises `MMAD` (and its underlying `MVTec`/`VisA` test images) as an independent external benchmark unless strictly split-isolated.
  3. **No Pixel Specialist or Risk-Sensitive Abstention:** Relies solely on VLM visual tokens without cross-checking an independent pixel-level anomaly localizer.

### 2.3 IndusAgent — *Agentic Reinforcement Learning for Cross-Category Industrial Anomaly Detection*
- **Reference:** `arXiv:2605.20682`.
- **Public Artifacts:** **Code and `Indus-CoT` dataset NOT publicly released** as of late 2026 (tracked only via paper and community awesome-lists).
- **Architecture & Method:**
  - Built on **`Qwen3-VL-8B`** with **6 tools**: (1) Dynamic Region Cropping (`Tcrop`), (2) High-frequency Image Enhancement, (3) Spatial Measurement, (4) Within-Image Symmetry Comparison, (5) Texture Analysis, and (6) **External Visual Opinions (`Qwen3-VL-Max`)**—an API call to a proprietary frontier model.
  - **Indus-CoT Corpus:** `3,000` multi-turn trajectories across `26` categories of `Real-IAD`, synthesized via `Qwen3-VL-Max` teacher rollouts with tool execution and annotation filtering.
  - **Accuracy-Gated GRPO:** Conditions auxiliary rewards (localization, defect type, tool-cost Shaping) strictly on **final diagnostic correctness** ($\mathbb{I}[\hat{y} = y]$), retaining only format validity independently. Reports `83.5%` mean balanced accuracy across `MVTec AD`, `VisA`, `MPDD`, `DTD`, and `SDD` vs. `80.5%` for ungated GRPO.
- **Critical Limitations & Opportunities:**
  1. **Closed Frontier Oracle Dependency:** Including `Qwen3-VL-Max` as a callable runtime tool breaks local/open-weight autonomy and blurs whether hard-case gains come from the learned `8B` policy or from offloading hard samples to a giant proprietary model.
  2. **Unreleased Code & Corpus:** Cannot be cloned; any open-source framework must build a clean, reproducible trajectory pipeline from public `Real-IAD` masks.
  3. **Bloated 6-Tool Action Space:** Classical heuristic filters (sharpening, hand-crafted texture stats) often duplicate information already captured by native high-res crops + pretrained CLIP anomaly features while inflating prompt length.
  4. **Reusable Insight:** IndusAgent's **accuracy-gated reward structure** is mathematically sound and worth adapting—and extending to **false-negative-asymmetric risk and calibrated abstention**.

### 2.4 SAGE & AD-PL — *Fact Enhancement and Entropy-Aware Alignment*
- **Reference:** *"SAGE: A Visual Language Model for Anomaly Detection via Fact Enhancement and Entropy-aware Alignment"* (ACM Multimedia).
- **Public Artifacts:** GitHub `github.com/amoreZgx1n/SAGE`, providing links to the **AD-PL** preference dataset (`28,415` QA instances).
- **Architecture & Method:**
  - Combines Self-Guided Fact Enhancement (SFE) with **Entropy-aware DPO (E-DPO)** on `AD-PL`, where each sample includes a test-reference pair, a question, and **4 preference-ranked text responses**.
- **CRITICAL AUDIT FINDING (Why OWL Must NOT Train on Raw `AD-PL`):**
  1. **Severe Benchmark Test-Set Leakage:** `AD-PL` compiles test images directly from `MVTec QA`, `VisA QA`, and `MPDD QA`. Training DPO on `AD-PL` and evaluating on `MVTec AD`, `VisA`, `MPDD`, or `MMAD` leaks test images into model weights.
  2. **Response-Level vs. Trajectory-Level Supervision:** `AD-PL` ranks static single-turn prose explanations, not multi-turn tool-invocation decisions (`zoom` vs. `stop` vs. `abstain`). Relabeling answer preferences as policy preferences is methodologically invalid.

### 2.5 Supporting Foundations: Benchmarks & Specialist Localizers
- **MMAD (`jam-cc/MMAD`, ICLR 2025):** `8,366` images and `39,672` multiple-choice VQA items across 7 industrial subtasks (`MVTec AD`, `DS-MVTec`, `MVTec LOCO AD`, `VisA`, `GoodsAD`). Even `GPT-4o` reaches only `~74.9%` average accuracy, confirming major headroom for active visual reasoning. Crucially, **`MMAD` contains zero `Real-IAD` images**.
- **AnomalyCLIP (`zqhang/AnomalyCLIP`, ICLR 2024, MIT License) & AdaCLIP (`caoyunkang/AdaCLIP`, ECCV 2024, MIT License):** Learn object-agnostic / hybrid visual-textual prompts atop frozen CLIP ViT backbones for **zero-shot cross-category anomaly segmentation**. Inference takes `~35–50 ms` on GPU (`<1.8 GB` VRAM) and outputs dense `[H, W]` pixel anomaly maps without needing target-category normal banks—making them ideal **specialist visual tools** provided prompt weights were not trained on the target evaluation dataset.
- **Visual Tool-Use RL (`VLM-R1`, `Pixel-Reasoner`, `DeepEyes`, 2025–2026):** Establish that cropping/zooming via RL (`GRPO`) unlocks fine-grained visual perception in `3B`–`7B` Qwen-VL models when rewards penalize redundant crops and gate bonuses on answer correctness.

---

## 3. Master Literature Comparison Matrix

| Paper / System | Base Model | Training Data | Eval Datasets | SFT | DPO / Pref | RL / GRPO | Tools / Actions | Verification | Generalisation Protocol | Compute | Public Code & Data Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **IAD-R1** (`2508.09178`) | Open VLMs (`0.5B`–`7B`, Qwen-VL family) | `Expert-AD` (`~5.9K` CoT QA, Real-IAD derived) | `MVTec AD`, `VisA`, `DAGM` | Yes (`PA-SFT`) | No | Yes (`SC-GRPO`, single-turn) | None (passive global image) | Implicit CoT-answer consistency reward | Cross-dataset zero-shot from `Expert-AD` | Multi-GPU standard VLM RL (paper-reported) | **Public** (`Yanhui-Lee/IAD-R1`, HF weights/data) |
| **AgentIAD** (`2512.13671`) | Open MLLM (`7B` class) | GPT-4o teacher trajectories (MMAD-linked) | `MMAD` & standard IAD subsets | Yes (Tool-Aware SFT) | No | Yes (Agentic RL) | `Perceptive Zoomer`, `Comparative Retriever`, `Web Searcher` | Implicit via exemplar comparison | Evaluated on `MMAD` subtasks (overlap risk if split not isolated) | Multi-GPU RL (exact GPU-hrs unreported) | **Partial** (HF `meksamiao/AgentIAD`; full training repo not finalized) |
| **IndusAgent** (`2605.20682`) | `Qwen3-VL-8B` | `Indus-CoT` (`3,000` trajs across `26` Real-IAD cats) | `MVTec AD`, `VisA`, `MPDD`, `DTD`, `SDD` | Yes (on `Indus-CoT`) | No | Yes (Accuracy-Gated `GRPO`) | 6 tools: `crop`, `enhance`, `measure`, `self-compare`, `texture`, **`Qwen3-VL-Max` API** | None explicit; forced binary verdict | Strictly cross-dataset (`Real-IAD` $\rightarrow$ 5 external sets) | Multi-GPU `8B` GRPO + proprietary API cost | **Unreleased** (no public code or `Indus-CoT` repo yet) |
| **SAGE** (ACM MM) | Open VLM (`7B` class) | `AD-PL` (`28,415` 4-way ranked QA pairs) | `MMAD`, `MANTA`, held-out QA splits | Yes + Fact Enhancement | Yes (`E-DPO`, response-level) | No | Static test + reference pair input | Localized fact extraction (SFE), no spatial gate | Mixed; **`AD-PL` shares source test images with MVTec/VisA/MPDD** | Multi-GPU SFT + DPO | **Public** (`amoreZgx1n/SAGE` + `AD-PL` links) |
| **AdaCLIP** (ECCV 2024) | `CLIP ViT-L/14@336px` | Auxiliary prompt tuning (e.g., `VisA` or `MVTec` fold) | Cross-dataset (`MVTec AD`, `VisA`, `MPDD`, `BTAD`, `KSDD2`) | Prompt tuning only | No | No | None (dense pixel heatmap + image score) | None (no semantic diagnosis) | Strict cross-dataset zero-shot (when fold-matched checkpoint used) | Single GPU (`<8 GB` VRAM) | **Public** (`caoyunkang/AdaCLIP`, MIT License) |
| **OWL (Ours — Shortlisted)** | **`Qwen3-VL-4B-Instruct`** (+ `2B` ablation) | Mask-grounded trajectories on **15 `Real-IAD-1024` cats** (`~2.5K–3K` trajs) | **5 unseen `Real-IAD` cats** + zero-shot **`MVTec AD`, `VisA`, `MPDD`, `MMAD`** | **Yes** (LoRA Trajectory SFT) | **Yes** (Clean **Trajectory-DPO** on rollout pairs) | **Yes** (Multi-Turn **Accuracy-Gated GRPO**) | **3 local tools:** `crop_zoom`, `query_specialist` (`AdaCLIP`), `compare_reference` | **Explicit Deterministic Cross-Modal Verifier + Selective Abstention** | **Zero-leakage** category-disjoint & cross-dataset (`0%` MMAD overlap) | **Colab A100** (`~9.8h` train) + **Kaggle `2x T4`** (eval + `4-bit AWQ` edge) | **100% Open-Source** (Apache-2.0 code, reproducible generators) |

---

## 4. Honest Contribution Boundary (Reuse vs. Adaptation vs. Original Study)

To maintain strict scientific integrity and avoid inflated novelty claims:

1. **What We Reuse Directly:**
   - Base multimodal weights (`Qwen3-VL-4B-Instruct` and `Qwen3-VL-2B-Instruct`, Apache-2.0).
   - Frozen zero-shot anomaly localization architecture (`AdaCLIP` / `AnomalyCLIP`, MIT) — re-verifying or re-training its lightweight prompt tokens strictly on our 15 `Real-IAD` training categories so zero external benchmark images ever touch the specialist tool.
   - `ms-swift` + `vLLM` infrastructure for LoRA SFT, DPO, and multi-turn GRPO.
2. **What We Adapt & Simplify:**
   - Adapt `IndusAgent`'s *accuracy-gated multi-turn reward* principle to a **self-contained 4B open model**—eliminating its closed `Qwen3-VL-Max` external API oracle and pruning 6 noisy tools down to 3 orthogonal, high-signal local actions.
   - Replace `SAGE`'s leaked response-level `AD-PL` DPO with **leak-free Trajectory-DPO** constructed from verifiable multi-turn policy rollouts on `Real-IAD`.
3. **What We Newly Contribute & Empirically Test:**
   - **Specialist-Guided Active VLM Inspection Loop:** Combining dense zero-shot CLIP pixel anomaly proposals (`query_specialist`) with native-resolution VLM visual verification (`crop_zoom` + `compare_reference`) so the VLM filters specialist glare/clutter false alarms while the specialist prevents VLM micro-defect misses.
   - **Deterministic Cross-Modal Verification & Asymmetric Selective Abstention:** Formalizing zero-token spatial consistency checks (bbox-heatmap IoU, uninspected-hotspot contradiction flags) and evaluating inspection under manufacturing false-negative risk ($C_{\text{FN}} = 10 C_{\text{FP}}$) via Risk-Coverage curves.
   - **Head-to-Head Controlled Comparison Under Fixed Budgets:** Testing `Zero-Shot VLM`, `Specialist-Only`, `Deterministic Heuristic Cascade`, `Trajectory-SFT`, `SFT + Trajectory-DPO`, and `SFT + Accuracy-Gated GRPO` on identical zero-leakage splits—plus measuring `4-bit AWQ` quantization fidelity and VRAM (`<4.8 GB`) on a constrained `16 GB NVIDIA T4` (`70W` industrial edge-GPU profile).
