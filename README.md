# OWL — Active Multimodal Visual Inspection & Cross-Modal Verification

OWL is an open-source research and engineering framework for **budget-aware industrial visual inspection**. It pairs a compact vision-language model (`Qwen3-VL-4B-Instruct` / `2B-Instruct`) with a deterministic active inspection environment—high-resolution region zooming, zero-shot specialist anomaly localization (`AdaCLIP`), and normal exemplar comparison—backed by deterministic cross-modal evidence verification and false-negative-asymmetric selective abstention.

## Core Thesis

Single-pass VLMs miss micro-defects lost during global image downsampling and hallucinate defect rationales, while zero-shot pixel anomaly specialists suffer false alarms on glare, pose shifts, and logical variations without offering semantic diagnosis. Recent agentic inspection frameworks either depend on non-industrial web search or query closed frontier APIs at inference time without spatial verification or calibrated abstention.

OWL investigates a self-contained, open-weight inspection loop:
1. **Active Perceptual Zoom & Specialist Priors:** Dynamically invokes `crop_zoom`, `query_specialist`, and `compare_reference` under explicit visual-token budgets.
2. **Post-Training Policy Comparison:** Controlled empirical comparison of **Trajectory SFT**, **Trajectory-DPO**, **Accuracy-Gated Multi-Turn GRPO**, and **Deterministic Heuristic Cascades** trained strictly on `Real-IAD (1024px)` and evaluated zero-shot on uncontaminated external benchmarks (`MVTec AD`, `VisA`, `MPDD`, and `MMAD`).
3. **Deterministic Cross-Modal Verification & Selective Escalation:** Spatial consistency checks between VLM diagnoses and pixel-level evidence, paired with risk-calibrated human escalation ($C_{\text{FN}} \gg C_{\text{FP}}$).
4. **Constrained Single-GPU Edge Quantization:** 4-bit `AWQ` (`W4A16`) deployment benchmarking on a constrained `16 GB NVIDIA T4` (`70W` industrial edge-server envelope, `<4.8 GB` active VRAM) alongside `BF16 A100` evaluation and an interactive Gradio 5 inspection trace studio.

## Documentation & Agent Runbooks

- **[Visual Executive Overview (`overview.html`)](docs/knowledgebase/overview.html)** — Single-page light-theme visual dashboard of architecture, literature pivots, dataset funnel, and milestone roadmap.
- **[Knowledgebase Index](docs/knowledgebase/00_index.md)** — Complete architecture, literature gap analysis, zero-leakage dataset protocol, SFT/DPO/GRPO designs, compute budgets, and publication blueprint.
- **[Agent Operating Manual (`AGENTS.md`)](AGENTS.md)** — Engineering standards, strict data-hygiene rules, hardware constraints, and milestone execution workflow for AI coding agents.
- **[Execution Plan & Milestone Runbooks](docs/knowledgebase/07_execution_plan_and_runbooks.md)** — Step-by-step build sequence (`M0`–`M5`) with verification gates and Colab GPU handoff specs.
- **[Decision Log & Research Q&A](docs/knowledgebase/08_decision_log_and_qa.md)** — Architectural decision records (ADRs) and deep technical Q&A.

## License Note

Source code in this repository is released under the [**Apache-2.0** license](LICENSE). Underlying industrial benchmark datasets (`Real-IAD`, `MVTec AD`, `VisA`, `MPDD`, `MMAD`) carry **non-commercial research licenses (`CC BY-NC-SA 4.0`)**; dataset files are never redistributed in this repository, and any checkpoints trained on `CC BY-NC-SA 4.0` corpora inherit research-only usage constraints.
