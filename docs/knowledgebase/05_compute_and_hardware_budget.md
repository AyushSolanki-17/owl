# 05 — Compute Feasibility, Token Math & Dual-Cloud Budget (`Kaggle T4 x2` + `Colab Pro`)

## 1. Three-Tier Hardware Strategy (Zero Mac Storage + Dual-Cloud Synergy)

To keep the local Mac completely free of dataset archives, heavy ML wheels, and multi-gigabyte checkpoints while staying comfortably within a single month's **Colab Pro** budget, OWL partitions compute across three explicit tiers:

| Tier | Hardware & Quota | Assigned Role in OWL | Hard Resource Guardrail |
| :--- | :--- | :--- | :--- |
| **Tier 0: Local Mac (Thin Control Plane)** | Developer Mac | **Code, schemas, synthetic unit tests (`pytest`), plotting from `<5 MB` JSONs, manuscript, & zero-weight Trace-Replay UI ONLY.** | **`0 GB` datasets, `0 GB` VLM weights!** Total repo + `.venv` strictly **`< 350 MB`**. |
| **Tier 1: Kaggle `GPU T4 x2` (Workhorse Cloud)** | **`2x NVIDIA T4` (`2 x 16 GB = 32 GB` VRAM, `70W` TDP each)** · **`45 hrs/week` FREE** once linked to Colab Pro (`File > Link to Colab`), burning **`0` Colab Compute Units!** (`12h` max/session) | `AdaCLIP` fold-clean prompt tuning + float16 heatmap caching, mask-grounded SFT trajectory synthesis, baselines (`B0`, `B1`, `B3`), **full 5-benchmark final evaluation**, **4-bit `AWQ` constrained-edge benchmarking**, and live Gradio `share=True` demo hosting. | `T4` cards are two separate `16 GB` PCIe devices (no pooled 32 GB NVLink, no native `bf16` speedups) $\implies$ run **2 parallel `fp16` / `AWQ-4bit` shard workers** (`cuda:0` + `cuda:1`) to double throughput! |
| **Tier 2: Google Colab Pro (`A100` Training Surgical Tier)** | **`1x NVIDIA A100-SXM4 (40 GB / 80 GB)`** · **`~200` Compute Units / month** included in Colab Pro (`~11.5–13 CUs/hr` on `A100`) | **Reserved strictly for `bfloat16` LoRA policy optimization:** Stage-1 LoRA SFT (`4B` & `2B`), Stage-2 `Trajectory-DPO`, and Stage-3 `Multi-Turn Accuracy-Gated GRPO`. | Peak VRAM **`<= 31 GB`** (fits `40 GB` A100 easily); total `A100` burn capped at **`~9.8 hrs` (`~115–125 CUs`)**, leaving **`>35%` monthly CU buffer!** |

### Why Linking Colab Pro to Kaggle Is a Massive Multiplier
Linking a paid Colab Pro subscription inside the Kaggle Notebook editor (`File > Link to Colab`) boosts weekly free Kaggle GPU quota from `30` to **`45 hours/week`** without deducting a single Colab Compute Unit. That lets us shift **100% of preprocessing, specialist training, baseline sweeps, 5-benchmark evaluations, and quantized deployment tests (`~13–15` wall hours)** off paid Colab `A100` units onto free Kaggle `T4 x2`!

---

## 2. Visual Token & VRAM Budget Math (`Qwen3-VL-4B` & `2B`)

### 2.1 Explicit Pixel Budgeting (Bounded Multi-Turn Context)
In `Qwen3-VL`, dynamic resolution produces 1 LLM visual token per $32 \times 32 = 1{,}024\text{ px}^2$ (patch size `16`, spatial merge `2`):
- **Turn-0 Global Overview:** Capped at `512 x 512` (`MAX_PIXELS = 262,144`) $\implies 16 \times 16 = \mathbf{256}$ **visual tokens**.
- **High-Res `crop_zoom` Patch (1:1 native pixels from `1024x1024` buffer):** Capped at `448 x 448` $\implies 14 \times 14 = \mathbf{196}$ **visual tokens**.
- **`compare_reference` Patch:** Capped at `448 x 448` $\implies \mathbf{196}$ **visual tokens**.
- **Text + Tool JSON + `<think>` across 4 turns:** `<= 900` text tokens.
- **Worst-Case 4-Turn Episode Context Length:**
  $$L_{\max} = 256 + 3 \times 196 + 900 = \mathbf{1,744\text{ tokens}} \quad (\le 2,560\text{ hard cap})$$

### 2.2 Peak Memory Across Both Cloud Tiers

| Workload & Precision | Target Hardware | Model Weights | KV-Cache / Activations | Peak VRAM per GPU | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Eval / Synthesis (`Qwen3-VL-4B` `fp16` via `vLLM`)** | **Kaggle `T4 x2`** (1 worker per `16 GB` T4 = `2x` parallel throughput!) | `~8.8 GB` | `~3.8 GB` (`max_model_len=2560`) | **`~13.0 GB` / `16 GB` T4** | Fits each `T4` cleanly (`2x` workers run simultaneously!) |
| **Constrained Edge Eval (`Qwen3-VL-4B-AWQ` 4-bit + live `AdaCLIP`)** | **Single Kaggle `T4` (`16 GB`, `70W`)** | `~2.7 GB` VLM + `~1.3 GB` `AdaCLIP` | `~0.8 GB` | **`~4.8 GB` / `16 GB` T4** | Models an industrial edge-box GPU with `<5 GB` footprint! |
| **LoRA SFT / Trajectory-DPO (`4B`, `bf16`, `r=16`)** | **Colab `1x A100 (40 GB)`** | `~8.8 GB` + `0.6 GB` LoRA/AdamW | `~5.8 GB` | **`~15.5 GB` / `40 GB` A100** | `>24 GB` headroom |
| **Multi-Turn GRPO (`4B`, `G=4`, `vLLM colocate + sleep_level=1`, cached `AdaCLIP`)** | **Colab `1x A100 (40 GB)`** | `~8.8 GB` + `0.6 GB` LoRA (offloaded) | `~14.5 GB` `vLLM` (slept on backward) + `~8.5 GB` grad | **`~27–31 GB` / `40 GB` A100** | `>8 GB` safety margin on `40 GB` A100 |

> **Zero-VRAM Specialist Cache Trick:**
> Once `AdaCLIP` prompts are trained on `15` `Real-IAD` categories on Kaggle (`M1`), we export precomputed float16 anomaly maps + top-5 hotspot JSONs (`~180 MB` compressed artifact saved to a private Kaggle Dataset / Google Drive). During Colab `A100` `DPO` and `GRPO`, `query_specialist("full")` resolves from RAM/disk in `<0.5 ms` and `0 MB` GPU VRAM!

---

## 3. Cloud Storage & Quota Budget Breakdown

### 3.1 Disk Footprint Across Tiers
- **Local Mac:**
  - Source code + configs + Markdown/HTML docs + synthetic unit tests: `< 10 MB`
  - Lightweight `.venv` (`uv` Python 3.12 dev-only packages, **no PyTorch/CUDA/VLM weights**): `~180 MB`
  - Synced `results/*.json` metrics + `12` qualitative trace thumbnails for paper & local replay: `< 25 MB`
  - **Total Local Mac Footprint:** **`~215 MB`**.
- **Cloud Persistent Artifact Bridge (Google Drive / Private Kaggle Dataset):**
  - Precomputed `AdaCLIP` specialist cache (`train` + `eval` sets): `~240 MB`
  - Mask-grounded SFT & DPO JSONL trajectory files: `~35 MB`
  - Fold-clean `AdaCLIP` prompt weights + `6` LoRA adapter checkpoints (`~180 MB` each): `~1.2 GB`
  - **Total Persistent Cloud Storage:** **`~1.5 GB`** (fits effortlessly in free `15 GB` Google Drive + `20 GB` private Kaggle Dataset!).
- **Cloud Ephemeral Runtime SSD (`/kaggle/temp/data` or `/content/data`, auto-cleaned on session end):**
  - Selective `Real-IAD-1024` category zips (`15` train + `2` val + `5` test = `~34 GB`, downloaded on demand in chunks) and external test zips (`MVTec AD` `4.9 GB`, `VisA` `1.8 GB`, `MPDD` `0.6 GB`, `MMAD` `0.5 GB`).

### 3.2 Complete Compute Quota Ledger (`Kaggle Free Hours` vs. `Colab Compute Units`)

| Milestone & Job | Cloud Platform | Wall-Clock Time | Kaggle Quota Used (`45h/wk` pool) | Colab Compute Units Used (`~200/mo` pool) |
| :--- | :--- | :--- | :--- | :--- |
| **`M1`:** Fold-clean `AdaCLIP` prompt tuning + float16 cache + `B0`/`B1` baselines (`2x` shard workers) | **Kaggle `T4 x2`** | `~2.8 hrs` | `2.8 hrs` | **`0 CUs`** |
| **`M2`:** `B3` (`Heuristic Cascade`) full benchmark sweep (`2x` shard workers) | **Kaggle `T4 x2`** | `~1.5 hrs` | `1.5 hrs` | **`0 CUs`** |
| **`M3a`:** Privileged mask-grounded SFT rationale synthesis (`2,800` trajs across `T4:0` + `T4:1`) | **Kaggle `T4 x2`** | `~2.2 hrs` | `2.2 hrs` | **`0 CUs`** |
| **`M3b`:** Stage-1 Trajectory-SFT (`4B` + `2B` + Passive-SFT `B2` LoRA in `bf16`) | **Colab `1x A100`** | `~2.5 hrs` | `0 hrs` | **`~31 CUs`** |
| **`M4a`:** Stage-1 rollout sampling (`K=6 x 1,200`) + Stage-2 `Trajectory-DPO` (`1` epoch `bf16`) | **Colab `1x A100`** | `~1.8 hrs` | `0 hrs` | **`~22 CUs`** |
| **`M4b`:** Stage-3 Multi-Turn Accuracy-Gated `GRPO` (`1,500` prompts, `G=4`, `vLLM` colocate) | **Colab `1x A100`** | `~5.5 hrs` | `0 hrs` | **`~68 CUs`** |
| **`M5a`:** Full 5-benchmark frozen evaluation + 4 ablations (`2x` parallel `T4` workers) | **Kaggle `T4 x2`** | `~4.5 hrs` | `4.5 hrs` | **`0 CUs`** |
| **`M5b`:** Constrained `4-bit AWQ` single-`T4` edge benchmark + live Gradio Studio demo capture | **Kaggle `T4 x2`** | `~1.5 hrs` | `1.5 hrs` | **`0 CUs`** |
| **TOTAL PROJECT COMPUTE** | **Dual-Cloud** | **`~22.3 hrs`** | **`12.5 hrs`** *(only `28%` of 1 week's `45h` free quota!)* | **`~121 CUs`** *(leaves `~79 CUs` buffer for retries!)* |

---

## 4. Constrained Industrial-Edge Evaluation Protocol (`4-bit AWQ` on Single `16 GB T4`)

Replacing local laptop benchmarking with a **single `16 GB NVIDIA T4` (`70W` low-profile PCIe accelerator)** actually mirrors real-world factory QA cabinets (`NVIDIA T4` / `L4` / `RTX A2000` industrial IPCs) far more closely—while consuming **`0 MB` on the local Mac**:
1. Export merged `OWL-4B` and `OWL-2B` checkpoints to **`4-bit AWQ` (`W4A16`)** inside Kaggle (`scripts/kaggle/m5_quantize_and_edge_bench.sh`).
2. Pin execution strictly to **one `T4` (`CUDA_VISIBLE_DEVICES=0`)** hosting **both** live `AdaCLIP` (`fp16`, `~1.3 GB`) and `OWL-4B-AWQ` / `OWL-2B-AWQ` (`vLLM` / `AutoAWQ`).
3. Measure and report physically observed metrics across a standardized `500`-image industrial test stream:
   - Peak allocated & reserved GPU VRAM (`torch.cuda.max_memory_allocated()`, targeting **`< 4.8 GB`** for `4B-AWQ` and **`< 3.4 GB`** for `2B-AWQ`),
   - Cold startup time, per-turn visual prefill latency, decode `tokens/sec`, and end-to-end latency per inspected part (`ms/part`),
   - **Quantization Fidelity Delta** ($\Delta\text{BalAcc}$, $\Delta\text{FNR}$, $\Delta\text{Box-IoU}$, $\Delta\text{AURC}$) comparing `BF16 (A100)` vs. `4-bit AWQ (Single 70W T4)`.
4. Never extrapolate or claim unmeasured Jetson Orin or Android mobile latency numbers.
