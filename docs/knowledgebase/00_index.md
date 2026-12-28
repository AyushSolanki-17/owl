# OWL Knowledgebase — Architecture, Research Synthesis & Execution Blueprint

## 1. Project Identity & Core Thesis

**OWL** (*Open Visual Inspection & Cross-Modal Verification Lab*) is a focused, research-grade multimodal engineering project addressing **budget-aware, risk-calibrated industrial visual inspection**.

### The Engineering & Research Problem
Modern industrial anomaly detection sits across a sharp capability divide:
1. **Zero-shot & unsupervised visual specialists** (`AdaCLIP`, `AnomalyCLIP`, `PatchCore`) produce dense pixel-level anomaly heatmaps in `<50 ms`, transferring well to textural defects, **but** trigger severe false positives under specular metallic glare, dust, illumination shifts, and benign pose variation—and offer zero semantic explanation or logical defect reasoning.
2. **Single-pass Vision-Language Models (VLMs)** (`Qwen3-VL`, `IAD-R1`) offer strong semantic priors and structured reporting, **but** lose micro-defects (`<0.5%` image area) during global patch downsampling and frequently hallucinate plausible-sounding defect rationales unsupported by pixel evidence.
3. **First-generation agentic IAD papers** (`AgentIAD`, `IndusAgent`) demonstrate that multi-turn tool invocation improves zero-shot accuracy, **but** leave critical open problems unresolved:
   - `IndusAgent` relies on an `8B` backbone plus runtime calls to a **closed frontier API (`Qwen3-VL-Max`)** as one of its six tools, and its training code and `Indus-CoT` dataset are unreleased.
   - `AgentIAD` incorporates non-deterministic web search (unusable in air-gapped factory lines) and evaluates without explicit cross-modal spatial verification.
   - Existing preference-tuning corpora (`SAGE` / `AD-PL`) compile test images from `MVTec AD`, `VisA`, and `MPDD` (creating severe benchmark contamination) while supervising static single-turn prose rather than sequential inspection policies.
   - None of these agentic systems model **asymmetric manufacturing risk** ($C_{\text{FN}} \gg C_{\text{FP}}$) through deterministic cross-modal evidence verification and calibrated **selective abstention / human escalation**.

### OWL's Shortlisted Thesis
> **Can a compact, self-contained open VLM (`Qwen3-VL-4B-Instruct`, Apache-2.0) equipped with three deterministic local visual tools (`crop_zoom`, `query_specialist`, `compare_reference`), trained via mask-grounded multi-turn SFT and accuracy-gated policy optimization (`Trajectory-DPO` vs. `Multi-Turn GRPO`), and guarded by a deterministic cross-modal verifier outperform both single-pass VLMs and fixed heuristic cascades across unseen datasets—while retaining practical accuracy at 4-bit quantization on local hardware?**

---

## 2. Shortlisted Stack & Scope Matrix (Anti-Bloat Guardrails)

To keep execution rapid (~10–14 days of agent-driven implementation + ~12–16 single-A100 GPU hours) without sacrificing depth or publication rigor, every layer is shortlisted to its highest-signal components:

| Layer | Shortlisted Choice | Rejected / Deferred Alternatives | Rationale |
| :--- | :--- | :--- | :--- |
| **Primary VLM Backbone** | `Qwen/Qwen3-VL-4B-Instruct` (plus `2B-Instruct` ablation) | `Qwen3-VL-8B` as primary; closed API teachers at runtime | `4B` fits multi-turn LoRA GRPO comfortably on `1x A100 (40GB)` and runs 4-bit `AWQ` (`<4.8 GB` VRAM) on a single `16 GB` Kaggle `T4`. Zero external API dependency. |
| **Specialist Visual Tool** | `AdaCLIP` (or `AnomalyCLIP`) fold-clean zero-shot pixel localizer; `PatchCore` (`anomalib`) as non-VLM baseline | Heavy multi-detector ensembles; SAM-heavy cascades | `AdaCLIP` (MIT license) produces category-agnostic pixel heatmaps & hotspot proposals in `~40 ms` without requiring per-category normal banks on unseen test classes. |
| **Active Tool Space** | **3 orthogonal tools** (`crop_zoom`, `query_specialist`, `compare_reference`) + `submit_verdict` | 6+ overlapping tools (image filters, web search, frontier LLM oracle) | Minimal, deterministic action space makes credit assignment under GRPO tractable and isolates genuine information gain per action. |
| **Verification & Risk** | **Deterministic Cross-Modal Verifier** (bbox-heatmap IoU, zoom-coverage check, contradiction flag) + asymmetric selective abstention | Secondary "LLM Critic" agent | A second LLM critic doubles latency and shares VLM blind spots; deterministic spatial & score verification is exact, zero-token, and non-circular. |
| **Training Corpus (Held-In)** | **`Real-IAD (1024px)`** — 15 training categories (~18 GB cloud ephemeral SSD; `0 GB` on local Mac!) | Raw 507 GB `Real-IAD`; 12-dataset merged soup; contaminated `AD-PL` | Selective per-category `realiad_1024/<cat>.zip` runs entirely on Kaggle/Colab cloud SSD and guarantees **0.0% image overlap** with external benchmarks (`MVTec AD`, `VisA`, `MPDD`, `MMAD`). |
| **External Zero-Shot Eval** | **`MVTec AD`**, **`VisA`**, **`MPDD`** (metallic glare stress test), and **`MMAD`** (reasoning QA) | Unaudited multi-dataset merges; hidden-server-only splits for fast iteration | Covers standard object/texture benchmarks, hard small metallic defects, and multimodal reasoning with zero training-image contamination. |
| **Post-Training Stack** | `ms-swift` (`LoRA` SFT $\rightarrow$ `Trajectory-DPO` $\rightarrow$ `Multi-Turn GRPO` with `vLLM` colocate) | Custom distributed RL trainers from scratch | `ms-swift` natively supports `Qwen3-VL`, multi-turn tool schedulers (`--max_turns 4`), and single-GPU `vLLM` colocate/sleep offloading. |
| **Constrained Edge & Demo** | `4-bit AWQ (W4A16)` on `16 GB T4` (`70W` edge profile) + Gradio 5 Trace Studio (live on Kaggle `T4` + zero-weight trace replay on Mac) | Downloading multi-GB weights/data onto local Mac; unverified Jetson claims | Keeps local Mac disk untouched (`<350 MB`), burns `0` Colab Compute Units via Kaggle `T4 x2` (`45h/wk`), and reports honest industrial edge-server GPU metrics. |

---

## 3. Knowledgebase Map

Read these documents in sequence when onboarding or implementing milestones (or open **[`overview.html`](overview.html)** in a browser for the single-page light-theme visual board):

1. **[`01_literature_synthesis.md`](01_literature_synthesis.md)** — Paper-by-paper audit (`IAD-R1`, `AgentIAD`, `IndusAgent`, `SAGE`/`AD-PL`, `MMAD`, `AdaCLIP`, `AnomalyCLIP`), 12-column comparison table distinguishing paper claims from actual code/data availability, and OWL's exact contribution boundary.
2. **[`02_dataset_strategy_and_hygiene.md`](02_dataset_strategy_and_hygiene.md)** — Complete 12-dataset audit (licenses, sizes, masks, overlap hazards), why `Real-IAD-1024` $\rightarrow$ `{MVTec AD, VisA, MPDD, MMAD}` eliminates benchmark contamination, specialist-checkpoint provenance rules, and the unified Pydantic manifest schema.
3. **[`03_system_architecture_and_flow.md`](03_system_architecture_and_flow.md)** — Trade-off analysis across 5 candidate architectures, end-to-end Mermaid state/sequence flows, deterministic tool I/O contracts, cross-modal verification logic, and asymmetric risk-abstention math.
4. **[`04_post_training_sft_dpo_grpo.md`](04_post_training_sft_dpo_grpo.md)** — Mask-grounded multi-turn trajectory generation (including negative-zoom & glare-trap trajectories), clean `Trajectory-DPO` pair construction, `Accuracy-Gated GRPO` reward formulation, anti-reward-hacking defenses, and mandatory heuristic baselines.
5. **[`05_compute_and_hardware_budget.md`](05_compute_and_hardware_budget.md)** — Zero-local-storage Mac architecture + Dual-Cloud split (**Kaggle `T4 x2` `45h/wk` free via Colab Pro link** + **Colab `A100` `~120 / 200` Compute Units**), exact VRAM/token math, and `4-bit AWQ` `T4` edge benchmarking.
6. **[`06_evaluation_and_publication_blueprint.md`](06_evaluation_and_publication_blueprint.md)** — Six-axis evaluation metrics, main benchmark & ablation tables, risk-coverage curves, claim-to-evidence discipline (handling positive or negative RL findings), paper structure, and technical showcase demo guide.
7. **[`07_execution_plan_and_runbooks.md`](07_execution_plan_and_runbooks.md)** — Fast-track 6-milestone execution plan (`M0`–`M5`), repository module blueprint (`src/owl/...`), exact verification gates, and AI-Agent vs. Human-Guide handoff runbooks.
8. **[`08_decision_log_and_qa.md`](08_decision_log_and_qa.md)** — Formal Architectural Decision Records (`ADR-001` through `ADR-010`) and exhaustive Q&A resolving 18 core research and implementation questions.
9. **[`10_compute_usage_rules.md`](10_compute_usage_rules.md)** — Mandatory rules for cloud CPU/GPU use: tier ladder, pre-flight gate, approvals, session shutdown, time caps, and the compute ledger.
10. **[`11_agent_tickets.md`](11_agent_tickets.md)** — Work queue for the coding agent: one ticket at a time, with plain-language goals, rules, tests and open decisions.
