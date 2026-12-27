# 03 — System Architecture, Inspection Flow & Cross-Modal Verification

## 1. Comparative Trade-Off Analysis of 5 Candidate Architectures

Before freezing the V1 system design, five candidate architectures were evaluated against compute constraints (`1x A100` policy training, `Kaggle 2x T4` parallel eval & single-`T4` `4-bit AWQ` constrained-edge deployment), zero-shot cross-category transfer, localization precision, and failure modes:

| Option | Architecture | Micro-Defect Recall (`<0.5%` area) | Glare / Pose False-Alarm Resistance | Logical / Missing-Part Detection | Inference Cost & Complexity | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Arch 1** | **Single-Pass VLM Only** (`Qwen3-VL-4B` global view) | Low (lost in global patch downsampling) | Medium-High | Medium | `1` VLM call (`~0.4–0.8s` GPU), minimal code | **Baseline B1 only** (cannot resolve hairline surface defects) |
| **Arch 2** | **Fixed VLM + Specialist Cascade** (`AdaCLIP` $\rightarrow$ crop top-1 hotspot $\rightarrow$ VLM) | High when `AdaCLIP` peaks on true defect | Medium (if glare peak outranks subtle defect elsewhere, fixed top-1 crop misses it!) | Low-Medium (`AdaCLIP` often misses logical/missing-part defects) | `1` CLIP pass + `1` VLM pass; deterministic | **Mandatory Heuristic Baseline B3** (strong non-RL benchmark that learned policies must face honestly!) |
| **Arch 3** | **VLM + Normal Reference Retrieval** | Low-Medium (still global resolution unless paired with zoom) | High on aligned views | High (side-by-side structural diff) | `2` images in VLM context (`2x` visual tokens) | Insufficient alone without zoom & pixel localization |
| **Arch 4** | **Pure VLM Tool Agent (Zoom + Ref, No Specialist)** | Medium (VLM must *guess* where to zoom from blurry global view!) | High | High | `1–4` VLM turns | Suffers "blind search" on uniform metal/PCB surfaces where micro-defects are invisible globally |
| **Arch 5** | **OWL Hybrid Active Agent + Deterministic Cross-Modal Verifier** (`Qwen3-VL-4B` + `{crop_zoom, query_specialist, compare_reference}` + Spatial/Risk Verifier) | **High** (`query_specialist` surfaces sub-pixel gradient anomalies; `crop_zoom` inspects native pixels) | **High** (VLM inspects high-res zoom of specialist hotspot & rejects glare/dust) | **High** (`compare_reference` verifies missing/misplaced components even when pixel anomaly score is flat) | Adaptive `1–4` turns (`~1.8` avg turns on easy samples; escalates ambiguous risk) | **SELECTED ARCHITECTURE** |

### Why Arch 5 Beats Both Arch 2 and Arch 4
- Compared to **Arch 4 (Zoom-only VLM agent)**, `query_specialist` gives the agent a `40 ms` full-resolution dense pixel scan (`AdaCLIP`) returning top-3 candidate anomaly bounding boxes—eliminating blind zooming on large PCBs or machined castings.
- Compared to **Arch 2 (Fixed top-1 heuristic cascade)**, an adaptive policy learns **when NOT to call tools** on obvious macro defects or clean parts (saving `50%+` visual tokens), **when to inspect top-2 hotspots or shift to `compare_reference`** for logical anomalies where `AdaCLIP` scores low, and **when to abstain** under conflicting visual evidence.

---

## 2. End-to-End Inspection Flow

```mermaid
flowchart TD
    In["Input Image (1024x1024) + Category Metadata<br/>+ Optional Train-Good Reference Pool"] --> Pre["Global Resize for Turn-0 VLM View<br/>(Capped at 512x512 / ~324 Visual Tokens)<br/>Native 1024x1024 Retained in Environment Buffer"]
    Pre --> Turn["Qwen3-VL-4B Policy Step (t = 0 .. T_max=3)"]

    Turn -->|"Tool Call: query_specialist"| T_Spec["AdaCLIP Zero-Shot Localizer (40 ms)<br/>Returns: global_score, top_k_hotspots (norm bboxes + peak scores),<br/>compact contour overlay thumbnail"]
    Turn -->|"Tool Call: crop_zoom(bbox, pad)"| T_Crop["High-Res Native ROI Extractor<br/>Crops from 1024x1024 buffer at 1:1 native pixels<br/>(Up to 448x448 / ~256 Visual Tokens)"]
    Turn -->|"Tool Call: compare_reference"| T_Ref["Reference Exemplar Fetcher<br/>Retrieves view-matched normal exemplar<br/>from isolated train/good bank"]
    Turn -->|"Terminal Call: submit_verdict"| Sub["Structured Candidate Diagnosis<br/>(verdict, defect_type, bbox_norm, evidence_refs, raw_conf)"]

    T_Spec -->|"Append Structured Observation + Cost"| Turn
    T_Crop -->|"Append High-Res Patch + Cost"| Turn
    T_Ref -->|"Append Normal Reference Image + Cost"| Turn

    Sub --> Ver["Deterministic Cross-Modal Verifier (Zero LLM Tokens)<br/>1. Spatial Alignment Check (Claimed bbox vs Zoomed ROI / Specialist Map)<br/>2. Uninspected High-Peak Contradiction Check<br/>3. Calibrated Asymmetric Risk Score R(y_hat)"]

    Ver -->|"Consistent & Risk <= tau"| OutAuto["Final Automated Report<br/>NORMAL or ANOMALOUS + Overlay + JSON Audit Trace"]
    Ver -->|"Contradiction Flagged OR Risk > tau"| OutEsc["SELECTIVE ABSTENTION<br/>Status: ABSTAIN_HUMAN_REVIEW + Flagged ROI + Reason Code"]
```

---

## 3. Deterministic Tool Environment Contracts (`src/owl/env/`)

Every tool is stateless, deterministic given `(sample_id, action_args)`, hides all ground-truth labels/masks, and logs exact token and latency costs. Maximum episode horizon is strictly capped at **`T_max = 3` tool calls + `1` terminal `submit_verdict` turn** (`4` assistant turns total) to keep latency low and RL rollouts memory-bounded.

### Tool 1: `query_specialist`
- **Arguments:** `{"region": "full" | [x_min, y_min, x_max, y_max]}` (normalized `[0, 1]`, defaults to `"full"`).
- **Execution:** Runs fold-clean `AdaCLIP` (`ViT-L/14@336px`) on the requested image/ROI, extracts connected components above adaptive quantile thresholds from the `[H, W]` anomaly map, and renders a lightweight contour bounding-box overlay (avoiding opaque jet colormaps that obscure underlying surface texture!).
- **Observation Returned to VLM:**
  ```json
  {
    "tool": "query_specialist",
    "anomaly_score": 0.78,
    "calibrated_quantile": 0.91,
    "hotspots": [
      {"id": "hs_1", "bbox_norm": [0.61, 0.22, 0.74, 0.35], "peak_score": 0.84, "area_ratio": 0.0042},
      {"id": "hs_2", "bbox_norm": [0.12, 0.80, 0.19, 0.88], "peak_score": 0.51, "area_ratio": 0.0019}
    ],
    "note": "High pixel anomaly scores may reflect true surface defects OR benign glare/dust; inspect high-res crop if uncertain."
  }
  ```
  *(Optional contour-annotated image token cost: `0` extra image tokens if numeric JSON hotspots suffice, or `~196` tokens if overlay thumbnail enabled—ablation `A2` tests JSON-only vs. visual-overlay feedback!)*
- **Unit Cost in Budget Accounting:** `c_spec = 0.15` normalized cost units.

### Tool 2: `crop_zoom`
- **Arguments:** `{"bbox_norm": [x_min, y_min, x_max, y_max]}` (clamped to minimum `0.12 x 0.12` and maximum `0.55 x 0.55` normalized span so crops represent genuine high-magnification local views).
- **Execution:** Extracts exact native-resolution pixels from the `1024x1024` (or source high-res) image buffer without blurry downsampling, capped at `448x448` (`~256` Qwen3-VL visual tokens).
- **Observation Returned to VLM:** Native-resolution cropped RGB patch + metadata `{"crop_id": "crop_1", "bbox_norm": [...], "effective_magnification": 2.8}`.
- **Unit Cost:** `c_crop = 0.25` normalized cost units (`~256` visual tokens).

### Tool 3: `compare_reference`
- **Arguments:** `{"roi_match": null | [x_min, y_min, x_max, y_max]}`.
- **Execution:** Retrieves 1 canonical normal reference image from the isolated `train/good` reference bank for `(source_dataset, category, view_id)`. If `roi_match` is provided, returns the matched spatial crop of the normal exemplar at `384x384`; otherwise returns the `448x448` global normal exemplar. If no reference bank exists (pure zero-reference mode), returns `{"status": "no_reference_available"}` with zero image token cost.
- **Unit Cost:** `c_ref = 0.25` normalized cost units (`~256` visual tokens).

### Terminal Action: `submit_verdict`
Enforced via strict JSON schema / XML tags `<think>...</think><verdict>{...}</verdict>`:
```json
{
  "decision": "anomalous",
  "defect_type": "surface_scratch_crack",
  "bbox_norm": [0.62, 0.23, 0.73, 0.34],
  "supporting_evidence": ["hs_1", "crop_1"],
  "self_confidence": 0.88,
  "rationale": "High-resolution crop_1 confirms a sharp hairline metallic fracture inside specialist hotspot hs_1 rather than surface specular reflection."
}
```
(`decision` $\in$ `{"normal", "anomalous", "abstain_human_review"}`).

---

## 4. Deterministic Cross-Modal Verifier & Asymmetric Risk Abstention

Never trust raw VLM verbalized confidence (`"self_confidence": 0.88`) alone—VLMs are notoriously overconfident. OWL wraps `submit_verdict` in a **zero-token Deterministic Cross-Modal Verifier (`src/owl/verification/verifier.py`)** computing three objective signals:

### 4.1 Three Deterministic Consistency Checks
1. **Spatial Grounding Check (`S_ground`):**
   If `decision == "anomalous"` with `bbox_norm` $B_{\text{vlm}}$:
   - Did the agent inspect an overlapping `crop_zoom` ($\max_k \text{IoU}(B_{\text{vlm}}, B_{\text{crop},k}) > 0.20$) **OR** does $B_{\text{vlm}}$ overlap a specialist anomaly region ($\text{mean}_{p \in B_{\text{vlm}}} M_{\text{spec}}(p) > \tau_{\text{low}}$) **OR** was `compare_reference` invoked for a logical/missing-part defect?
   - If **none** hold, `unverified_spatial_claim = True` (penalizes hallucinated bounding boxes!).
2. **Uninspected Hotspot Contradiction Check (`S_contra`):**
   If `decision == "normal"`, yet `AdaCLIP` peak score $s_{\text{spec}} > \tau_{\text{high}}$ (calibrated 90th percentile on `val_calib`) at hotspot $B_{\text{hs},1}$, **and** the agent never executed `crop_zoom` overlapping $B_{\text{hs},1}$:
   - `uninspected_hotspot_contradiction = True`.
3. **Token Log-Probability Margin (`p_vlm`):**
   During inference (via PyTorch / `vLLM` `fp16` or `AWQ-4bit`), extract the normalized probability of the decision token (`anomalous` vs. `normal`) and fit a lightweight **3-feature Logistic / Isotonic Calibrator** on `val_calib` (`2` validation categories of `Real-IAD`) combining:
   $$z = \big[p_{\text{vlm}}(\text{anom}),\; s_{\text{spec}},\; \mathbb{I}(\text{spatial\_grounded}),\; \mathbb{I}(\text{contradiction})\big] \;\longrightarrow\; \hat{P}(y = \text{anom} \mid x, \tau)$$

### 4.2 Manufacturing Asymmetric Cost Decision Rule
In industrial quality control, a **False Negative** (shipping a defective part) is far costlier than a **False Positive** or routing an uncertain sample to a human operator. Define the explicit cost matrix:
- $C_{\text{TN}} = C_{\text{TP}} = 0$
- $C_{\text{FP}} = 1.0$ (false scrap / unnecessary re-check)
- $C_{\text{FN}} = 10.0$ (escaped defect penalty; swept across $\{5, 10, 20\}$ in sensitivity plots)
- $C_{\text{abstain}} = 0.35$ (secondary operator triage of a pre-cropped ROI, whereas automated false rejection $C_{\text{FP}} = 1.0$ scraps the part or halts the line)

**Exact Bayes-Optimal Abstention Band:**
Let $p = \hat{P}(y = \text{anom} \mid x, \tau) \in [0, 1]$:
- Expected cost of predicting **`normal`**: $L(\text{normal} \mid p) = p \cdot C_{\text{FN}} = 10.0\,p$
- Expected cost of predicting **`anomalous`**: $L(\text{anomalous} \mid p) = (1 - p) \cdot C_{\text{FP}} = 1.0\,(1 - p)$
- Note that the crossover point where $L(\text{normal}) = L(\text{anomalous})$ is $p^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{1}{11} \approx 0.091$, where expected error cost peaks at $10 \times \frac{1}{11} \approx \mathbf{0.909}$!
- Therefore, for **`abstain_human_review`** to ever be Bayes-optimal over guessing `anomalous` near $p^*$, the cost of human review $C_{\text{abstain}}$ MUST satisfy:
  $$C_{\text{abstain}} < \frac{C_{\text{FP}} \cdot C_{\text{FN}}}{C_{\text{FP}} + C_{\text{FN}}}$$
  For example, in real factory triage where automated rejection (`anomalous`) scraps or halts a line ($C_{\text{FP}} = 1.0$), escaped defects cost $C_{\text{FN}} = 10.0$, and secondary human visual triage of a flagged crop costs **$C_{\text{abstain}} = 0.35$**, Bayes decision theory yields a clean, non-degenerate three-zone rule:
  1. Predict **`normal`** if $p < \frac{C_{\text{abstain}}}{C_{\text{FN}}} = \mathbf{0.035}$ (and `contradiction == False`).
  2. Route to **`abstain_human_review`** if $p \in [\mathbf{0.035}, \mathbf{0.65}]$ **OR** `unverified_spatial_claim == True` **OR** `uninspected_hotspot_contradiction == True`.
  3. Predict **`anomalous`** if $p > 1 - \frac{C_{\text{abstain}}}{C_{\text{FP}}} = \mathbf{0.65}$ (and `spatial_grounded == True`).

Notice how checking the exact Bayes inequality ($C_{\text{abstain}} < \frac{C_{\text{FP}} C_{\text{FN}}}{C_{\text{FP}} + C_{\text{FN}}}$) prevents a classic broken-math mistake where an improperly parameterized abstention threshold is mathematically unreachable!
