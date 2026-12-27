# CLAUDE.md

Read and strictly follow all rules, zero-local-storage Mac guardrails, cloud compute splits, scientific hygiene invariants, and milestone gates in [`AGENTS.md`](AGENTS.md) and [`docs/knowledgebase/00_index.md`](docs/knowledgebase/00_index.md).

- **Execution Roadmap:** [`docs/knowledgebase/07_execution_plan_and_runbooks.md`](docs/knowledgebase/07_execution_plan_and_runbooks.md) (`M0` $\rightarrow$ `M5`, one milestone at a time).
- **Compute Split:** [`docs/knowledgebase/05_compute_and_hardware_budget.md`](docs/knowledgebase/05_compute_and_hardware_budget.md) — **Mac = Thin Control Plane ONLY (`<350 MB`, ZERO datasets, ZERO model weights)**; **Kaggle `T4 x2` (`45h/wk` via Colab Pro link, `0` CUs)** handles prep/caching/baselines/eval/4-bit-AWQ/live-demo; **Colab `A100` (`~120` of `200` monthly CUs)** handles `bfloat16` LoRA SFT/DPO/GRPO.
- **Compute Usage Rules (mandatory before any cloud launch):** [`docs/knowledgebase/10_compute_usage_rules.md`](docs/knowledgebase/10_compute_usage_rules.md) — lowest tier first, ask before GPU runs, batch only, never leave a session open.
- **Local Runtime:** Always use `uv` with pinned `Python 3.12` (`uv sync --extra dev`), test solely on synthetic in-memory fixtures (`uv run pytest` `<10s`), and run `uv run ruff check` before closing any milestone gate.
