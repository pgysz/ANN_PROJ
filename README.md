# Group 31 — What should we add to a brain scan to diagnose Alzheimer's?

## The plan in one table
| Step | Trained on |
|---|---|
| 0 | Scans with the "cheating" split (same people in training and test), next to the same model split fairly |
| 1 | Scans only, tested on new people (starting point) |
| 2 | Scans + background (sex, education, socio-economic status) |
| 3 | Scans + brain size (nWBV, eTIV) |
| 4 | Scans + memory test (MMSE) — close to the diagnosis, treated as an upper limit |
| 5 | Scans + all three |
| 6 | All three, no scans |
Plus Grad-CAM heatmaps (written from scratch) on the step-0 models.

## Files
- `01_clinical_records_baselines.ipynb` — records only: which fields overlap, why we picked the three groups, how far records alone get. **Already run on the real data.**
- `02_scans_plus_extras_colab.ipynb` — steps 0–6, the final table, the heatmaps. **Run this in Colab.**
- `data/oasis_cross-sectional.csv` — OASIS-1 patient records.
- `fig_*.png`, `results_*.csv` — outputs of notebook 1.

## Running notebook 2 (Colab)
1. colab.research.google.com → Upload → `02_scans_plus_extras_colab.ipynb`.
2. Runtime → Change runtime type → T4 GPU.
3. Files panel (folder icon, left) → upload `oasis_cross-sectional.csv`.
4. Runtime → Run all. Images download from Kaggle (`ninadaithal/imagesoasis`, about 2 GB).
   If the download fails or asks for a login: download that dataset from kaggle.com, unzip it into Colab or Drive,
   and put the folder path in `DATA_DIR` in the first code cell.
5. Check the printout in section 2 (patients, slices per scan, three integrity counts).
6. At the end it writes `group31_results.zip` with `FINAL_TABLE.csv` and all figures. Download it from the Files panel.

`SMOKE_TEST = True` runs everything on small fake images in a few minutes to prove the code works. Never report those numbers.

## Results
- `run3_final/` — **the results to present.** Final run with cross-fitting. Start with `FINAL_TABLE.csv` and `fig_final_comparison.png`.
- `run1_8_epochs/` — first run: CNN under-trained (could not memorise even the cheating split).
- `run2_30_epochs/` — second run: fusion layer over-trusted the scan because it learned from patients the CNN had memorised. Fixed by cross-fitting in run 3.

Headline (run 3, 200 patients, 5-fold by patient): cheating split 79% vs fair 62% per slice; with random diagnoses 75% vs 46%.
Scans only F1 0.45; scans + all three 0.48; all three record groups without scans 0.69 (best in 5 of 5 folds).
