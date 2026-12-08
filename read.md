# Project Data & File Reference (`read.md`)

This document provides a complete reference for every dataset, notebook, figure, and experimental result file in the **Group 31 Alzheimer's Diagnosis** workspace (`group31_project_final (3)`).

> **Note:** The original quick-start guide in `README.md` is preserved untouched.

---

## 1. Project Overview

The project investigates **what clinical records add to brain MRI scans for diagnosing Alzheimer's disease** using the **OASIS-1** cross-sectional cohort (`data/oasis_cross-sectional.csv`, 436 sessions across 416 subjects) paired with MRI brain slice images (downloaded in Colab from Kaggle `ninadaithal/imagesoasis`, ~2 GB).

Two core methodological questions are evaluated across two notebooks:
1. **Data Leakage vs. Fair Patient Splitting (Step 0):** How much does a naive slice-level split inflate MRI CNN accuracy by allowing slices from the same patient in both training and test sets, compared to a strict patient-level 5-fold cross-validation split?
2. **Multimodal Value-Add (Steps 1–6):** On a fair patient split (200 patients, 5-fold CV), do clinical record groups improve upon scans alone, and how do they compare to clinical records without scans?

Clinical record features are grouped into three categories:
- **Background:** `M/F` (sex), `Educ` (education), `SES` (socio-economic status)
- **Brain size:** `nWBV` (normalized whole-brain volume), `eTIV` (estimated total intracranial volume)
- **Memory test (label proxy / upper limit):** `MMSE` (Mini-Mental State Examination — closely tied to the `CDR` diagnosis)

---

## 2. Directory & File Inventory

The workspace contains **38 existing files** (39 including this `read.md`) organized across the root directory and four subdirectories:

| Path | Type | Description |
|---|---|---|
| `README.md` | Markdown | Original project overview & Colab execution quick-start guide |
| `read.md` | Markdown | This comprehensive data & file reference |
| `01_clinical_records_baselines.ipynb` | Notebook | Tabular data audit, age confound analysis, feature correlations, and records-only baselines (18 cells) |
| `02_scans_plus_extras_colab.ipynb` | Notebook | Colab pipeline for MRI slice indexing, leakage checks (Step 0), multimodal fusion (Steps 1–6), slice attention, and Grad-CAM/PBAR (28 cells) |
| `results_tabular_3class.csv` | CSV | Notebook 1: 3-class tabular baseline results (13 rows) |
| `results_tabular_binary.csv` | CSV | Notebook 1: Binary tabular baseline results (13 rows) |
| `fig_age_confound.png` | PNG | Notebook 1: Age distribution separating unassessed young subjects from assessed patients |
| `fig_overlap.png` | PNG | Notebook 1: Correlation heatmap of clinical record fields (235 assessed patients) |
| `fig_tabular_3class.png` | PNG | Notebook 1: 3-class tabular model performance chart |
| `fig_tabular_binary.png` | PNG | Notebook 1: Binary tabular model performance chart |
| `fig_tabular_confusion_importance.png` | PNG | Notebook 1: Row-normalized confusion matrix and permutation feature importance |
| `data/oasis_cross-sectional.csv` | CSV | Raw OASIS-1 cross-sectional clinical records (436 rows, 12 columns) |
| `run1_8_epochs/*` | Folder (9 files) | Notebook 2 Run 1 (8 CNN epochs; under-trained CNN) |
| `run2_30_epochs/*` | Folder (9 files) | Notebook 2 Run 2 (30 CNN epochs; gate over-trusted memorized scan features) |
| `run3_final/*` | Folder (9 files) | **Notebook 2 Final Run** (cross-fitted fusion; recommended results to report) |

Each `run*` folder contains the exact same 9 output files:
- `FINAL_TABLE.csv`
- `results_all_models_detail.csv`
- `results_A_leakage.csv`
- `results_C_pbar.csv`
- `results_steps_per_fold.csv`
- `fig_A_leakage.png`
- `fig_final_comparison.png`
- `fig_attention.png`
- `fig_C_gradcam.png`

---

## 3. Raw Clinical Dataset (`data/oasis_cross-sectional.csv`)

- **Rows:** 436 MRI sessions
- **Columns:** 12
- **Subjects:** 416 unique subjects (`MR1`: 416 initial sessions; `MR2`: 20 repeat sessions)
- **ID range:** `OAS1_0001_MR1` to `OAS1_0395_MR2`

### Column Schema & Summary Statistics

| Column | Non-null | Missing | Values / Range | Mean | Notes |
|---|---:|---:|---|---:|---|
| `ID` | 436 | 0 | `OAS1_0001_MR1` – `OAS1_0395_MR2` | — | Session identifier (`<dataset>_<subject>_<visit>`) |
| `M/F` | 436 | 0 | `F`: 268, `M`: 168 | — | Biological sex |
| `Hand` | 436 | 0 | `R`: 436 | — | Handedness (all subjects are right-handed) |
| `Age` | 436 | 0 | 18 – 96 | 51.358 | Age in years (unassessed subjects are younger) |
| `Educ` | 235 | 201 | Levels `1.0`–`5.0` (`1`: 23, `2`: 64, `3`: 47, `4`: 50, `5`: 51) | — | Education level |
| `SES` | 216 | 220 | Levels `1.0`–`5.0` (`1`: 50, `2`: 65, `3`: 49, `4`: 49, `5`: 3) | — | Socio-economic status |
| `MMSE` | 235 | 201 | 14 – 30 | 27.064 | Mini-Mental State Examination score |
| `CDR` | 235 | 201 | `0.0`: 135, `0.5`: 70, `1.0`: 28, `2.0`: 2 | — | Clinical Dementia Rating (target diagnosis label) |
| `eTIV` | 436 | 0 | 1123 – 1992 | 1481.92 | Estimated total intracranial volume |
| `nWBV` | 436 | 0 | 0.644 – 0.893 | 0.792 | Normalized whole-brain volume |
| `ASF` | 436 | 0 | 0.881 – 1.563 | 1.199 | Atlas scaling factor |
| `Delay` | 20 | 416 | 1 – 89 | 20.55 | Days between `MR1` and `MR2` (populated only for `MR2` sessions) |

**Key data note:** Only 235 sessions have clinical assessments (`CDR`, `MMSE`, `Educ`), while 201 younger sessions lack `CDR`/`MMSE`/`Educ` (`N/A` in `Delay` for `MR1` rows and empty strings for unassessed clinical fields).

---

## 4. Notebooks

### `01_clinical_records_baselines.ipynb` (18 cells: 8 markdown, 10 code)
Already executed on the real OASIS-1 data. Structure:
1. **Data status:** Inspects missingness and the 235 assessed vs. 201 unassessed sessions.
2. **A trap in the data: age:** Shows how `Age` separates the unassessed young cohort from the older assessed cohort (`fig_age_confound.png`).
3. **Which record fields overlap?:** Computes correlations across clinical fields (`fig_overlap.png`) and justifies grouping into Background, Brain size, and Memory test; benchmarks 3-class and binary tabular baselines (`results_tabular_3class.csv`, `results_tabular_binary.csv`, `fig_tabular_3class.png`, `fig_tabular_binary.png`).
4. **Where the fair records model goes wrong:** Confusion matrix and permutation feature importance (`fig_tabular_confusion_importance.png`).
5. **What this tells us for Notebook 2:** Summarizes implications for multimodal modeling.

### `02_scans_plus_extras_colab.ipynb` (28 cells: 10 markdown, 18 code)
Designed to run in Google Colab on a T4 GPU:
1. **Get the data:** Downloads ~2 GB of OASIS MRI slice images from Kaggle (`ninadaithal/imagesoasis`) and reads `oasis_cross-sectional.csv`.
2. **Index every slice and join it to the patient's record:** Links image slices to patient IDs and prints integrity counts.
3. **Model and training code:** Defines the slice CNN, attention/gating fusion modules, and 5-fold patient CV loop (with `SMOKE_TEST` option for synthetic debugging).
4. **Step 0 — The cheating model vs. the same model split fairly:** Compares naive slice-level splitting vs. patient-level splitting on both real labels and shuffled random labels (`results_A_leakage.csv`, `fig_A_leakage.png`).
5. **Steps 1–6 — Scans, scans + one group, scans + all, no scans:** Evaluates gated multimodal fusion, simple-average fusion checks, and unimodal reference models (`results_steps_per_fold.csv`, `results_all_models_detail.csv`, `FINAL_TABLE.csv`, `fig_final_comparison.png`).
6. **Slice weights & Grad-CAM:** Inspects Step 1 attention weights over held-out patient slices (`fig_attention.png`) and computes Grad-CAM heatmaps from raw hooks alongside the **PBAR** (brain-interior vs. border attention ratio) metric (`results_C_pbar.csv`, `fig_C_gradcam.png`).

---

## 5. Notebook 1 Outputs (Root CSVs & Figures)

### Tabular Baseline CSVs
Both `results_tabular_3class.csv` and `results_tabular_binary.csv` share the same 8-column schema (`features, model, accuracy, balanced_acc, macro_f1, auc, acc_sd, f1_sd`) and contain **13 model rows** each across five feature sets and three classifiers (`Logistic regression`, `Random forest`, `Gradient boosting`) plus the `Majority class` baseline:

| Feature Set | Model | 3-Class Acc | 3-Class Macro-F1 | 3-Class AUC | Binary Acc | Binary Macro-F1 | Binary AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| `(none)` | Majority class | 0.574 | 0.243 | 0.500 | 0.574 | 0.365 | 0.500 |
| `Background` | Logistic regression | 0.450 | 0.384 | 0.617 | 0.600 | 0.595 | 0.641 |
| `Background` | Random forest | 0.374 | 0.331 | 0.550 | 0.526 | 0.518 | 0.568 |
| `Background` | Gradient boosting | 0.395 | 0.351 | 0.564 | 0.565 | 0.558 | 0.599 |
| `Brain size` | Logistic regression | 0.565 | 0.497 | 0.748 | 0.705 | 0.700 | 0.788 |
| `Brain size` | Random forest | 0.564 | 0.510 | 0.728 | 0.691 | 0.688 | 0.742 |
| `Brain size` | Gradient boosting | 0.546 | 0.491 | 0.714 | 0.674 | 0.670 | 0.748 |
| `Memory test (label proxy)` | Logistic regression | 0.734 | 0.663 | 0.842 | 0.834 | 0.825 | 0.883 |
| `Memory test (label proxy)` | Random forest | 0.691 | 0.633 | 0.819 | 0.826 | 0.817 | 0.880 |
| `Memory test (label proxy)` | Gradient boosting | 0.691 | 0.635 | 0.824 | 0.826 | 0.817 | 0.880 |
| `All three` | Logistic regression | 0.698 | 0.629 | 0.853 | 0.828 | 0.823 | 0.901 |
| `All three` | Random forest | 0.679 | 0.602 | 0.841 | 0.814 | 0.807 | 0.901 |
| `All three` | Gradient boosting | 0.708 | 0.628 | 0.840 | 0.803 | 0.797 | 0.894 |

### Root Figures
- `fig_age_confound.png` — Histogram showing age separation between unassessed young subjects and assessed patients.
- `fig_overlap.png` — Correlation matrix across clinical record fields for the 235 assessed patients.
- `fig_tabular_3class.png` — Comparison of 3-class classification metrics across feature groups and models.
- `fig_tabular_binary.png` — Comparison of binary classification metrics across feature groups and models.
- `fig_tabular_confusion_importance.png` — Row-normalized held-out confusion matrix paired with permutation importance (drop in macro-F1 when shuffled).

---

## 6. Notebook 2 Experimental Runs (`run1_8_epochs/`, `run2_30_epochs/`, `run3_final/`)

Three training iterations were saved from Notebook 2 (200 patients, 5-fold patient CV):
1. **`run1_8_epochs/`** — Initial 8-epoch run; the CNN was under-trained and could not even memorize the naive cheating split (64.5% vs. 61.9% fair split).
2. **`run2_30_epochs/`** — 30-epoch run; exposed patient-identity memorization on the cheating split (76.8% vs. 62.7%), but the multimodal gate over-trusted the scan (66%–76% gate weight) because it trained on patients the CNN had already memorized.
3. **`run3_final/`** — **Final recommended run.** Fixes the fusion over-trust issue via **cross-fitting** so the gate learns on out-of-fold scan predictions.

### Cross-Run Comparison

| Metric / File | `run1_8_epochs` | `run2_30_epochs` | `run3_final` (Recommended) |
|---|---:|---:|---:|
| **Step 0: Naive slice split (real labels)** | 64.5% acc / 0.613 F1 | 76.8% acc / 0.751 F1 | **79.1% acc / 0.778 F1** |
| **Step 0: Patient split (real labels)** | 61.9% acc / 0.549 F1 | 62.7% acc / 0.538 F1 | **62.2% acc / 0.534 F1** |
| **Step 0: Naive slice split (shuffled labels)** | 48.8% acc / 0.481 F1 | 71.7% acc / 0.725 F1 | **74.9% acc / 0.753 F1** |
| **Step 0: Patient split (shuffled labels)** | 40.9% acc / 0.373 F1 | 42.7% acc / 0.384 F1 | **46.0% acc / 0.390 F1** |
| **Step 1: Scans only (patient-level)** | 63.0% acc / 0.52 F1 | 62.5% acc / 0.44 F1 | **54.5% acc / 0.45 F1** |
| **Step 5: Scans + all three (patient-level)** | 65.5% acc / 0.55 F1 | 63.5% acc / 0.45 F1 | **60.5% acc / 0.48 F1** |
| **Step 6: All three, no scans (patient-level)** | 74.5% acc / 0.69 F1 | 74.5% acc / 0.69 F1 | **74.5% acc / 0.69 F1** |
| **Grad-CAM PBAR (Naive vs. Patient CNN median)** | 1.489 vs. 1.449 | 1.246 vs. 1.189 | **1.269 vs. 1.175** |

### Files Inside Each Run Folder

#### 1. `FINAL_TABLE.csv` (7 rows: Steps 0–6)
Summary table of the primary experiment steps (`Step, Trained on, Scored, Accuracy, Macro-F1, What happened`). In **`run3_final/FINAL_TABLE.csv`**:

| Step | Trained on | Scored | Accuracy | Macro-F1 | Summary Finding |
|---|---|---|---:|---:|---|
| 0 | Scans, cheating split | per slice | 79.1% | 0.78 | ~17 pp inflation from recognizing people vs. fair split (62%); scores 75% even with random diagnoses |
| 1 | Scans only | per patient | 54.5% | 0.45 | Honest starting point (always guessing commonest stage gives F1 0.25) |
| 2 | Scans + background | per patient | 55.5% | 0.45 | Gate took ~58% from scan; simple average instead of gate gives F1 0.48 |
| 3 | Scans + brain size | per patient | 55.5% | 0.42 | Gate took ~56% from scan; simple average gives F1 0.46 (brain size overlaps with MRI) |
| 4 | Scans + memory test | per patient | 60.0% | 0.48 | Gate took ~53% from scan; simple average gives F1 0.53 (upper limit, as MMSE is close to diagnosis) |
| 5 | Scans + all three | per patient | 60.5% | 0.48 | Similar to scans only (+0.03 F1) and scans + memory test (-0.00 F1) |
| 6 | All three, no scans | per patient | 74.5% | 0.69 | **+0.21 F1 higher without scans**; on this data the scan branch adds noise rather than signal |

#### 2. `results_all_models_detail.csv` (15 model rows)
Aggregated 5-fold mean ± SD across all evaluated variants (`model, accuracy, macro_f1, balanced_acc, auc, sensitivity, specificity`):
- **5 main gated/scan steps:** `Scans only`, `Scans + background`, `Scans + brain size`, `Scans + memory test`, `Scans + all three`
- **4 simple-average fusion checks (`(check)`):** `Scans + background`, `Scans + brain size`, `Scans + memory test`, `Scans + all three`
- **5 unimodal reference models (`(ref)`):** `Background only, no scans`, `Brain size only, no scans`, `Memory test only, no scans`, `Scans only, CNN + Random Forest`, `Scans only, averaging slices`
- **1 full tabular model:** `All three, no scans` (in `run3_final`: accuracy `0.745 ± 0.086`, macro-F1 `0.687 ± 0.093`, balanced accuracy `0.704 ± 0.09`, AUC `0.869 ± 0.039`, sensitivity `0.789 ± 0.158`, specificity `0.865 ± 0.047`)

#### 3. `results_A_leakage.csv` (4 rows)
Leakage ablation matrix (`labels, split, test_patients_also_in_train, train_slice_accuracy, slice_accuracy, slice_macro_f1`) crossing `{real labels, shuffled labels}` × `{Naive slice split (200 overlapping patients), Patient split (0 overlapping patients)}`. Note: `run1_8_epochs/results_A_leakage.csv` omits `train_slice_accuracy` (5 columns), whereas `run2_30_epochs` and `run3_final` include it (6 columns).

#### 4. `results_C_pbar.csv` (2 rows)
Grad-CAM spatial focus metrics (`median_PBAR, mean_PBAR, share_of_slices_with_PBAR_above_1`) comparing `Naive slice split CNN` vs. `Patient split CNN`. In `run3_final`:
- `Naive slice split CNN`: median PBAR `1.269`, mean `1.819`, share > 1: `0.618` (61.8%)
- `Patient split CNN`: median PBAR `1.175`, mean `1.437`, share > 1: `0.577` (57.7%)

#### 5. `results_steps_per_fold.csv` (75 rows)
Per-fold breakdown for all 15 models across 5 folds (`repeat` = `0`, `fold` = `0..4`), adding `auc_dementia` alongside `accuracy, balanced_acc, macro_f1, auc, sensitivity, specificity`.

#### 6. Run Figures (4 PNGs per folder)
- `fig_A_leakage.png` — Bar chart comparing naive slice split vs. patient split on real and shuffled labels (with dashed majority-class baseline).
- `fig_final_comparison.png` — Color-coded model comparison across Steps 1–6 (grey = starting point, blue = scans + extras, red = uses memory test, green = no scans).
- `fig_attention.png` — Step 1 slice attention weights on held-out patients vs. plain slice averaging (dashed line).
- `fig_C_gradcam.png` — Side-by-side slice visualizations showing ground-truth/predicted labels, brain interior mask contour, and Grad-CAM overlays with PBAR scores for both the naive-split and patient-split CNNs.


---

## 7. Notebooks 3 & 4 (OASIS-1 full + OASIS-2, `run4`)

Two additional Colab notebooks extend the pipeline to the full **OASIS-1** assessed cohort (`235` `MR1` subjects) and the longitudinal **OASIS-2** cohort (`150` subjects / `373` sessions):

- **`03_prepare_oasis12_data_colab.ipynb`** (16 cells): One-time resumable streaming prep in Colab. Downloads OASIS-1 (`disc1`–`disc12`) and OASIS-2 (`OAS2_RAW_PART1/2`) one archive at a time, extracts the central 24 axial slices (`224×224` `uint8`, single slab bounding box so 2.5D channels stay aligned), saves compressed `.npz` files into Google Drive, and deletes each archive/temp folder immediately.
- **`04_final_resnet18_and_fixes_colab.ipynb`** (18 cells): Dual-cohort 5-fold (`StratifiedGroupKFold`) modeling on the cached Drive `.npz` files (never merging OASIS-1 and OASIS-2), comparing a fixed **4-Block CNN** and pre-trained **ResNet-18** (`weights="DEFAULT"`, `layer4` fine-tuned) with 2.5D `[z-1, z, z+1]` slice stacks, joint Attention MIL, inverse-frequency weighted loss, mild per-bag augmentations, a 16-d fusion bottleneck with `Dropout(0.4)`, cross-fitted gated fusion, late probability stacking, and raw-hook Grad-CAM + PBAR audits.

### Google Drive Cache Layout (`/content/drive/MyDrive/group31_oasis12_cache/`)
- `oasis_cross-sectional.csv`, `oasis_longitudinal.csv`
- `oasis1_npz/OAS1_XXXX_MR1.npz` (`slices [24, 224, 224] uint8`, `z_index`, `src`)
- `oasis2_npz/OAS2_XXXX_MRY.npz` (`slices [24, 224, 224] uint8`, `z_index`, `src`, `mpr_used`)
- `oasis1_manifest.csv`, `oasis2_manifest.csv`
- `oasis1_done_discs.json`, `oasis2_done_parts.json` (resume checkpoints)
- `qc_oasis1.png`, `qc_oasis2.png` (visual QC grids)

### Recommended Execution Order
1. Run `03_prepare_oasis12_data_colab.ipynb` **once** on Colab (CPU runtime is sufficient) and inspect `qc_oasis1.png` and `qc_oasis2.png` (adjust `Z_BELOW_VERTEX_MM` if OASIS-2 slabs sit too high/low).
2. Run `04_final_resnet18_and_fixes_colab.ipynb` on a Colab **T4 GPU** with `SMOKE_TEST = True` first (~1 min synthetic check).
3. Switch `SMOKE_TEST = False` and run `04_final_resnet18_and_fixes_colab.ipynb` end-to-end (~1.5–3 hours for both cohorts, with per-fold checkpointing).

### Output Files per Cohort (`run4_oasis1/` & `run4_oasis2/`)
- `FINAL_TABLE.csv`, `results_all_models_detail.csv`, `results_steps_per_fold.csv`, `results_gates.csv`, `results_C_pbar.csv`
- `fig_final_comparison.png`, `fig_attention.png`, `fig_gradcam_cnn_vs_resnet.png`
- Packaged archives: `run4_oasis1_results.zip`, `run4_oasis2_results.zip`

### Completed `run4` Results (local copy in `group31_oasis12_cache/run4_oasis1/` and `run4_oasis2/`)

Both cohorts: 5-fold `StratifiedGroupKFold` by subject, scored per patient (OASIS-2: first visit of each unseen subject). Guessing the commonest stage gives macro-F1 0.24 in both cohorts.

#### `run4_oasis1/FINAL_TABLE.csv` (235 assessed OASIS-1 subjects)
| Step | Trained on | Accuracy | Macro-F1 |
|---|---|---:|---:|
| 1 | 4-Block CNN · Scans only | 57.4% | 0.47 |
| 1 | ResNet-18 · Scans only | 59.1% | 0.44 |
| 2 | ResNet-18 · Scans + background | 57.0% | 0.51 |
| 3 | ResNet-18 · Scans + brain size | 56.2% | 0.49 |
| 4 | ResNet-18 · Scans + memory test | 67.2% | 0.63 |
| 5 | 4-Block CNN · Scans + all three (gated) | 67.2% | 0.62 |
| 5 | ResNet-18 · Scans + all three (gated) | 62.1% | 0.57 |
| 5 | ResNet-18 · Scans + all three (late stacking) | 66.8% | 0.62 |
| 6 | All three, no scans | 71.5% | 0.66 |

#### `run4_oasis2/FINAL_TABLE.csv` (150 subjects / 373 sessions, first-visit scoring)
| Step | Trained on | Accuracy | Macro-F1 |
|---|---|---:|---:|
| 1 | 4-Block CNN · Scans only | 53.5% | 0.35 |
| 1 | ResNet-18 · Scans only | 57.9% | 0.38 |
| 2 | ResNet-18 · Scans + background | 45.9% | 0.35 |
| 3 | ResNet-18 · Scans + brain size | 48.6% | 0.39 |
| 4 | ResNet-18 · Scans + memory test | 68.6% | 0.55 |
| 5 | 4-Block CNN · Scans + all three (gated) | 62.8% | 0.52 |
| 5 | ResNet-18 · Scans + all three (gated) | 63.4% | 0.50 |
| 5 | ResNet-18 · Scans + all three (late stacking) | 68.8% | 0.57 |
| 6 | All three, no scans | 69.2% | 0.56 |

#### `results_C_pbar.csv` (Grad-CAM interior ÷ border, fold models on held-out patients)
| Cohort | Model | median PBAR | mean PBAR | share > 1 |
|---|---|---:|---:|---:|
| OASIS-1 | 4-Block CNN (2.5D, joint MIL) | 2.586 | 7.566 | 0.897 |
| OASIS-1 | ResNet-18 (2.5D, joint MIL) | 1.756 | 24.846 | 0.749 |
| OASIS-2 | 4-Block CNN (2.5D, joint MIL) | 1.026 | 1.207 | 0.519 |
| OASIS-2 | ResNet-18 (2.5D, joint MIL) | 1.720 | 3.183 | 0.791 |
| run3_final (ref) | Patient split CNN | 1.175 | 1.437 | 0.577 |

Mean gate scan share (`results_gates.csv`): OASIS-1 — CNN all three 40%, ResNet background 59%, brain size 57%, memory 49%, all three 43%. OASIS-2 — CNN all three 32%, ResNet background 48%, brain size 47%, memory 43%, all three 34%.

#### Key findings
1. **CNN fixes vs `run3_final`:** scans-only CNN macro-F1 0.455 → 0.467 (OASIS-1; within the ±0.08 fold wobble), but AUC 0.679 → 0.764, balanced accuracy 0.472 → 0.508, sensitivity 0.568 → 0.695. Fused CNN (step 5) 0.48 → 0.62. Cohorts/images differ (Kaggle JPEG 128 px, 200 patients vs WUSTL volumes 224 px, 235 patients), so this is indicative, not a controlled comparison. On OASIS-2 the CNN scans-only F1 is only 0.35.
2. **ResNet-18 vs CNN:** no clear advantage. Scans only: 0.44 vs 0.47 (OASIS-1), 0.38 vs 0.35 (OASIS-2), both within fold wobble. Gated step 5: ResNet 0.57 vs CNN 0.62 (OASIS-1), 0.50 vs 0.52 (OASIS-2). ResNet attention focuses sharply on the middle slices (OASIS-1) / upper slab (OASIS-2); CNN attention stays near uniform.
3. **Grad-CAM:** OASIS-1 medians are above run3 (CNN 2.59, ResNet 1.76 vs 1.18), and 90% of CNN slices have PBAR > 1; overlays show CNN heat on ventricles, insula and cortex, ResNet heat coarse and sometimes spilling into background. Means (7.6, 24.8) are inflated by slices with near-zero border activation — use medians. On skull-stripped OASIS-1 the "border" is cortex rim + background, so PBAR is easier to exceed 1 there. On raw-head OASIS-2 the CNN drops to median 1.03 (52% > 1) and overlays show it often lighting up the skull/scalp; ResNet stays at 1.72 (79% > 1) but with diffuse maps that also reach the skull.
4. **Fusion drag:** much smaller than run3 (gated − no-scans gap −0.21 in run3). OASIS-1: best scan+records 0.62 (CNN gated and ResNet late stacking) vs 0.66 no scans (step 6 higher in 4 of 5 folds, gap −0.04). OASIS-2: ResNet late stacking 0.57 vs 0.56 no scans (+0.01, within wobble). Drag is gone or nearly gone, but the scans still add no clear value over the records. The memory-test caveat (MMSE ≈ diagnosis) still applies.
