# 02 — Dataset Audit, Shortlist & Zero-Leakage Protocol

## 1. Candidate Dataset Inventory & 17-Point Audit Summary

All 12 candidate datasets from the industrial inspection literature were audited against cloud ephemeral SSD budgets (**`0 GB` stored on the local Mac**; Kaggle `T4 x2` & Colab `A100` runtimes handle all dataset downloads in ephemeral `/kaggle/temp` or `/content/data`), licensing terms, annotation richness, and cross-benchmark image contamination.

| Dataset | Official Source / Access | License | Size (Download / Disk) | Images & Categories | Annotations | Test Labels | Contamination / Overlap Risks | Recommended Role in OWL |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Real-IAD (1024px)** | HF `Real-IAD/Real-IAD` (`realiad_1024/<cat>.zip`; auto-approved research agreement) | `CC BY-NC-SA 4.0` | `~53 GB` full (`~1.6 GB`/cat); raw is `~507 GB` (avoid raw!) | `~150K` imgs, `30` objects, 5 camera views each | Image label, defect code, **pixel masks**, multi-view normal refs | Public | Source for `Expert-AD` & `Indus-CoT`, **0% overlap** with `MVTec`, `VisA`, `MPDD`, `MMAD` | **PRIMARY TRAINING POOL** (`15` cats, `~18 GB` on Kaggle/Colab SSD; `0 GB` on Mac!) + **IN-DOMAIN UNSEEN EVAL** (`5` held-out cats) |
| **Real-IAD Variety** | HF `Real-IAD/Real-IAD_Variety` | `CC BY-NC-SA 4.0` | `>80 GB` downsampled / `>500 GB` raw | `198,950` imgs, `160` cats, 28 industries | Image label, pixel masks, multi-view | Public | Extends `Real-IAD` | **DEFERRED (Optional Scale-Up):** Unnecessary for initial 2-week sprint; 15+5 categories of `Real-IAD-1024` already suffice. |
| **MVTec AD** | `mvtec.com` / `anomalib` mirror | `CC BY-NC-SA 4.0` | `~4.9 GB` | `5,354` imgs (`3,629` train normal, `1,725` test), `15` cats (10 obj, 5 tex) | Image label, defect type, **pixel-precise masks**, normal pool | Public | **Included inside `MMAD` & `AD-PL`!** Never train on `MVTec AD`! | **TIER-1 EXTERNAL ZERO-SHOT BENCHMARK** (evaluate official `1,725` test split) |
| **VisA** | AWS Open Data `s3://amazon-visual-anomaly/` / HF `BrachioLab/visa` | `CC BY-NC-SA 4.0` (academic/non-commercial) | `~1.8 GB` | `10,821` imgs (`9,621` normal, `1,200` anom), `12` cats (4 PCBs, 4 multi-instance, 4 aligned) | Image label, defect class, **pixel masks**, normal pool | Public | **Included inside `MMAD`, `AD-PL`, and default `AnomalyCLIP` prompt weights!** | **TIER-1 EXTERNAL ZERO-SHOT BENCHMARK** (official 1-class test split) |
| **MPDD** | GitHub `stepanje/MPDD` | `CC BY-NC-SA 4.0` | `~0.6 GB` | `1,346` imgs (`888` train normal, `458` test), `6` metal part cats, 12 defect types | Image label, **pixel masks**, normal pool | Public | Included in `AD-PL`; **0% overlap** with `Real-IAD` | **TIER-2 HARD STRESS-TEST BENCHMARK** (metallic specular glare & pose shifts!) |
| **MMAD** | GitHub `jam-cc/MMAD` / HF `jiang-cc/MMAD` (ICLR 2025) | Non-commercial (inherits `CC BY-NC-SA 4.0`) | `~6–8 GB` (or references local `MVTec`/`VisA`/`LOCO`/`GoodsAD`) | `8,366` imgs, `39,672` 4-way MCQs across `7` subtasks | Structured VQA (recognition, localization, grading, defect attributes) | Public | Aggregates `MVTec AD`, `DS-MVTec`, `MVTec LOCO`, `VisA`, `GoodsAD` | **TIER-3 MULTIMODAL REASONING BENCHMARK** (`100%` zero-shot when trained exclusively on `Real-IAD`!) |
| **MVTec AD 2** | `mvtec.com` official portal + evaluation server | `CC BY-NC-SA 4.0` | Several GB (8 complex lighting scenarios, `8,004` imgs) | `8,004` imgs, `8` hard scenarios | Public validation masks; **main test ground truth held on private server** | **Hidden (Server)** | Distinct from `MVTec AD 1` | **DEFERRED:** Private server submission slows automated local/Colab iteration; `MPDD` provides immediate local pixel-mask lighting/glare stress tests. |
| **AD-PL (SAGE)** | GitHub `amoreZgx1n/SAGE` | Research-only (inherits `CC BY-NC-SA 4.0`) | Text JSON + source images (`~2 GB`) | `28,415` QA items x 4 ranked responses | Ranked single-turn prose responses | Public | **SEVERE CONTAMINATION:** Built from `MVTec`, `VisA`, `MPDD` test images! | **DO NOT TRAIN ON.** Construct clean `Trajectory-DPO` pairs on `Real-IAD-1024` instead. |
| **Expert-AD** | GitHub `Yanhui-Lee/IAD-R1` | Research-only | `~5.9K` CoT QA records (`Real-IAD` sourced) | `~5,900` single-turn CoT QA samples | Single-turn `<think>` + `<answer>` | Public | Derived from `Real-IAD` (verify category split before mixing!) | **REFERENCE ONLY:** Useful for inspecting CoT phrasing, but lacks multi-turn tool calls; OWL synthesizes native multi-turn trajectories. |
| **KolektorSDD2** | `vicos.si` | `CC BY-NC-SA 4.0` | `~0.5 GB` | `3,335` commutator imgs (`356` defective), `230x630` px | Pixel masks (binary, no sub-class defect taxonomy) | Public | None with `Real-IAD` | **OPTIONAL EXTRA EVAL:** Drop from core loop to keep benchmark table crisp (`MVTec`+`VisA`+`MPDD`+`MMAD` is already 4 benchmarks / 33+ categories). |
| **BTAD** | Public academic archive | Academic / unspecified formal license | `~1.1 GB` | `2,830` imgs across `3` products | Pixel masks | Public | Unclear formal redistribution/derivative license | **EXCLUDED:** Ambiguous formal license + small 3-category scope redundant with `MVTec`/`MPDD`. |
| **DAGM 2007** | Legacy synthetic texture archive | Academic research | `~1.2 GB` | `10` synthetic grayscale texture classes | Weak rough ellipse masks | Public | Synthetic grayscale only | **EXCLUDED:** Coarse ellipse labels distort IoU/pixel-AUROC localization metrics and lack realistic RGB factory cues. |

---

## 2. The Zero-Leakage Dataset Architecture (Why This Design Wins)

A fatal flaw across recent VLM-for-IAD papers is accidental image overlap between instruction/preference datasets (`MMAD`, `AD-PL`, `MultiADS`) and standard test sets (`MVTec AD`, `VisA`, `MPDD`), or hidden leakage through a specialist tool's pretrained prompt weights.

OWL enforces a **Strict Zero-Leakage Partition**:

```mermaid
flowchart LR
    subgraph TrainDomain["Held-In Domain: Real-IAD (1024px)"]
        R_Dev["In-Memory Synthetic Fixtures (<1 MB)<br/>Local Mac Unit Tests (0 GB Downloads)"]
        R_Train["15 Train Categories (~18 GB Cloud SSD)<br/>1. AdaCLIP Prompt Tuning (Kaggle T4)<br/>2. Mask-Grounded Trajectory SFT (Colab A100)<br/>3. Trajectory-DPO & Multi-Turn GRPO (Colab A100)"]
        R_Val["2 Val Categories<br/>Hyperparameter & Threshold Calibration"]
        R_Unseen["5 Held-Out Categories<br/>Tier-0 In-Domain Category-Disjoint Test"]
    end

    subgraph ExternalZeroShot["Strictly Unseen External Benchmarks (0% Image or Category Overlap)"]
        E1["Tier-1A: MVTec AD<br/>15 Cats | 1,725 Test Imgs"]
        E2["Tier-1B: VisA<br/>12 Cats | Official Test Split"]
        E3["Tier-2: MPDD<br/>6 Metal Cats | 458 Test Imgs<br/>(Glare & Pose Stress Test)"]
        E4["Tier-3: MMAD Subset<br/>Stratified 1,400 QA Pairs<br/>(7 Reasoning Subtasks)"]
    end

    R_Train -->|"Trained Policy + Fold-Clean Specialist"| R_Val
    R_Val -->|"Frozen Weights & Frozen Abstention Threshold"| R_Unseen
    R_Val -->|"Frozen Weights & Frozen Abstention Threshold"| E1
    R_Val -->|"Frozen Weights & Frozen Abstention Threshold"| E2
    R_Val -->|"Frozen Weights & Frozen Abstention Threshold"| E3
    R_Val -->|"Frozen Weights & Frozen Abstention Threshold"| E4
```

### Three Non-Negotiable Hygiene Rules
1. **Specialist Prompt Provenance (`AdaCLIP` / `AnomalyCLIP`):**
   - Public `AdaCLIP` / `AnomalyCLIP` repos ship checkpoints like `pretrained_all.pth` or VisA-tuned prompts. **Never load `pretrained_all.pth`!**
   - Instead, we train/use `AdaCLIP`'s lightweight hybrid prompts (`<5M` trainable parameters, `<30 min` on 1 GPU) **exclusively on our 15 `Real-IAD-1024` training categories**. That single precaution makes the entire specialist + VLM pipeline **100% zero-shot** across `MVTec AD`, `VisA`, `MPDD`, and `MMAD`.
2. **Automated SHA-256 & Perceptual Hash (`pHash`) Gate:**
   - Before any training run starts, `scripts/prepare_data/audit_splits.py` computes exact `SHA-256` and `64-bit dHash/pHash` across all manifest images and flags any training image with Hamming distance $\le 4$ against any validation or external test image. An exact SHA-256 match always fails.
   - **Second check (decision D4, 2026-12-30):** dHash also matches different objects with similar outlines, so flagged pairs go to a pixel comparison with thresholds fixed before the run. The gate fails if any pair is confirmed as a copy or still awaits human review.
3. **Reference Pool Isolation:**
   - When `compare_reference` fetches a normal exemplar for a test image in category $c$, it may **only** sample from that dataset's designated `train/good` normal reference bank (e.g., 5 fixed canonical normal seeds per category)—never from `test/good`, and never exposing ground-truth anomaly masks to the agent at inference or RL rollout time.

---

## 3. Exact Category Partition on `Real-IAD (1024px)`

To ensure material, texture, geometry, and defect diversity across splits, the 22 selected categories from `Real-IAD (1024px)` (keeping cloud disk usage at `~32 GB` compressed+extracted, well within Colab A100 disk) are partitioned deterministically:

- **15 Training Categories (`train_pool`, fetched selectively on Kaggle/Colab SSD; `3` marked `*` serve as fast cloud smoke-test shard):**
  `audiojack*`, `bottle_cap*`, `pcb*`, `button_battery`, `end_cap`, `eraser`, `fire_hood`, `mint`, `mounts`, `phone_battery`, `plastic_nut`, `plastic_plug`, `porcelain_doll`, `regulator`, `rolled_strip_base`
- **2 Validation / Calibration Categories (`val_calib` — used for early stopping & risk-abstention threshold $\tau$):**
  `sim_card_set`, `switch`
- **5 In-Domain Category-Disjoint Test Categories (`test_unseen_realiad`):**
  `tape`, `terminalblock`, `toothbrush`, `toy`, `transistor1` *(Note: if comparing category names with `MVTec AD`, `toothbrush` and `transistor1` capture distinct physical SKUs/views in `Real-IAD`, and `pHash` verification confirms zero shared imagery).*

*(Note: All remaining 8 `Real-IAD` categories remain untouched reserve).*

---

## 4. Unified Metadata & Annotation Schema

Different benchmarks encode defects differently (`Real-IAD` uses defect abbreviations like `AK`/`BX`/`CH`/`HS`; `MVTec AD` uses descriptive folders like `crack`, `bent_wire`, `missing_cable`; `MPDD` uses `scratches`, `dent`, `rust`). We **preserve original labels** while mapping onto a clean, explicit Pydantic schema (`src/owl/data/schemas.py`) without fabricating unsupported fields:

```python
from typing import Literal, Optional
from pydantic import BaseModel, Field

DefectTaxonomy = Literal[
    "surface_scratch_crack",     # cracks, scratches, cuts, abrasions
    "deformation_dent_bent",     # bent pins/wires, dents, warping
    "contamination_stain_rust",  # oil, glue, rust, foreign particles, discoloration
    "missing_or_misplaced_part", # missing component, broken off piece, logical misplacement
    "hole_puncture_void",        # pinholes, voids, punctures
    "other_structural_anomaly",  # valid defect outside standard buckets
    "none",                      # normal / defect-free
    "unspecified_anomaly",       # anomalous sample where source dataset provides only binary label
]

class BoundingBoxNorm(BaseModel):
    """Normalized [0.0, 1.0] coordinates (x_min, y_min, x_max, y_max) aligned with Qwen3-VL conventions."""
    x_min: float = Field(ge=0.0, le=1.0)
    y_min: float = Field(ge=0.0, le=1.0)
    x_max: float = Field(ge=0.0, le=1.0)
    y_max: float = Field(ge=0.0, le=1.0)

class UnifiedSampleRecord(BaseModel):
    sample_id: str                       # e.g., "realiad1024__pcb__NG_HS_0042_C1"
    source_dataset: Literal["realiad_1024", "mvtec_ad", "visa", "mpdd", "mmad"]
    license_spdx: str                    # "CC-BY-NC-SA-4.0"
    split_role: Literal["cloud_smoke", "train", "val_calib", "test_in_domain", "test_external"]
    source_split: Literal["train", "test"] = "test"  # "train" = official normal reference image, never scored
    category: str
    view_id: Optional[str] = None        # e.g., "C1".."C5" for Real-IAD multi-view
    image_relpath: str
    image_sha256: str
    image_phash64: str
    width: int
    height: int
    is_anomalous: bool
    raw_defect_label: Optional[str] = None
    canonical_defect_type: DefectTaxonomy
    mask_relpath: Optional[str] = None   # None only for normal images or VQA-only items
    gt_bboxes_norm: list[BoundingBoxNorm] = Field(default_factory=list) # Derived deterministically from connected components of binary pixel mask
    defect_area_ratio: float = 0.0       # Fraction of image pixels >0 in GT mask (enables micro-defect <0.5% stratified analysis!)
    reference_image_relpaths: list[str] = Field(default_factory=list)   # Up to 3 canonical train/good normal exemplars (matched by view_id when available)
```

Look closely at `defect_area_ratio`: storing the exact pixel-mask area fraction in the manifest gives us an effortless, high-impact publication breakdown (**Macro Defects `>2%` area vs. Subtle Defects `0.5%–2%` vs. Micro-Defects `<0.5%` area**)—directly testing whether `crop_zoom` + `query_specialist` unlocks micro-defect detection!
