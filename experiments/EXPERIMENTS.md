# MediCLIP: experiment tracker

Every change we make to the original MediCLIP code, and the results of every real experiment run.

## How it works

1. Each experiment has a config in `config/experiments/`, with a label block at the top
   (`exp_name`, `exp_type`: baseline / major / variation, `exp_change`, `exp_description`).
2. Train with seed 100:
   ```powershell
   C:\Users\ishar\anaconda3\envs\mediclip\python.exe train.py --config_path config/experiments/<name>.yaml --k_shot 16 --seed 100
   ```
3. Update the tracker (it finds finished runs by itself; you never edit the CSVs):
   ```powershell
   C:\Users\ishar\anaconda3\envs\mediclip\python.exe tools/collect_results.py
   ```

**Smoke tests are not recorded.** To check that code still runs after a change, add `--epochs 5`
(one validation, ~1 min). The collector ignores those runs, and also unfinished ones.

**Protocol** (approved by the instructor): 50 epochs, validation every 5 epochs, k = 16, seed 100.
Later, 3 seeds (100, 200, 300) for the final report. **Metric:** image AUROC, mean of the last 3
validations (epochs 40/45/50). "Best" is for reference only, because the original code picks the
best test-set epoch, which is optimistic.

**Files**
- [`runs.csv`](runs.csv): one row per run, with metrics.
- [`curves.csv`](curves.csv): AUROC and training loss per validation epoch, for plots.
- [`figures/`](figures/): figures.

---

## Results

AUROC × 100. Δ = difference from the baseline of the same dataset.

<!-- AUTO-RESULTS:START -->

### brainmri

| Experiment | Type | Change | Description | Seeds | AUROC (mean last 3) | Δ vs baseline | Last | Best (epoch) |
|---|---|---|---|---|---|---|---|---|
| brainmri_baseline | baseline | - | Original method (fixed 50-epoch baseline) | 100 | **91.5** | — | 91.1 | 91.9 (40) |

### busi

| Experiment | Type | Change | Description | Seeds | AUROC (mean last 3) | Δ vs baseline | Last | Best (epoch) | Pixel AUROC (mean last 3) |
|---|---|---|---|---|---|---|---|---|---|
| busi_baseline | baseline | - | Original method (fixed 50-epoch baseline) | 100 | **83.5** | — | 85.1 | 89.5 (5) | 87.6 |

### chexpert

| Experiment | Type | Change | Description | Seeds | AUROC (mean last 3) | Δ vs baseline | Last | Best (epoch) |
|---|---|---|---|---|---|---|---|---|
| chexpert_baseline | baseline | - | Original method (fixed 50-epoch baseline) | 100 | **71.5** | — | 71.6 | 71.6 (40) |
| chexpert_C1_anatomy | major | C1 | Anatomy-aware lesion placement (original lesion size) | 100 | **69.5** | -2.0 | 69.6 | 69.6 (50) |
| chexpert_C1_size0.5_anatomy | variation | C1 | Lesion size x0.5 + anatomy-aware placement | 100 | **64.1** | -7.4 | 62.6 | 65.9 (35) |
| chexpert_C1_size0.5 | variation | C1 | Lesion size x0.5, random placement | 100 | **62.2** | -9.3 | 61.4 | 63.2 (40) |
<!-- AUTO-RESULTS:END -->

**Baselines vs the paper** (paper: 200 epochs, 3 runs, Table 1/2; ours: 50 epochs, seed 100).
The paper doesn't say which epoch it reports; the released code keeps the best test-set epoch.

| Dataset | Paper | Ours, mean last 3 | Ours, best epoch |
|---|---|---|---|
| BrainMRI | 94.8 ± 0.5 | 91.5 | 91.9 (ep 40) |
| BUSI | 90.8 ± 0.4 (pixel 89.9 ± 0.9) | 83.5 (pixel 87.6) | 89.5 (ep 5) |
| CheXpert | 72.5 ± 1.7 | 71.5 | 71.6 (ep 40) |

On BUSI, image AUROC peaks at epoch 5 (89.5) and then *drops* to ~83–85, so longer training hurts.
Picking the best test-set epoch would hide this.

---

## Changes

### Major changes (modify a MediCLIP method component)

| ID | Component | Change | Code / config | Experiments |
|---|---|---|---|---|
| C1 | Anomaly synthesis | **Anatomy-aware lesion placement:** fake lesions must lie ≥50% inside the lungs/heart (CheXpert). The placement rule already existed in the synthesis code but MediCLIP disabled it (`sample_mask = None`). | `tools/make_cxr_masks.py`, `datasets/dataset.py`, `medsyn/tasks.py`; config `anatomy_mask_dir` | `chexpert_C1_anatomy` |
| ↳ variation | | Lesion size ×0.5 (random placement): is size or location what matters? | config `anomaly_size_scale` | `chexpert_C1_size0.5` |
| ↳ variation | | Lesion size ×0.5 + anatomy-aware placement | both keys | `chexpert_C1_size0.5_anatomy` |

**C1 notes**
- **Masks:** a pretrained chest X-ray segmenter (torchxrayvision PSPNet) was run once on all 4,499
  training images. Lungs cover 38% of the image and the heart 8% on average. 7 masks failed, and
  those images fall back to random placement. The mask PNGs store values 0–3 (bit 1 = lung,
  bit 2 = heart), which is why they look black in an image viewer.
- **Placement check** (300 synthetic samples): the original lesions are large (~10% of the image),
  and 83–89% of them are already ≥50% inside lungs/heart. With C1 it's 100%, at the same size.
- **Finding:** lesion size matters a lot (×0.5 → −9 points). Anatomy-aware placement shows no
  clear effect (−2.0 at the original size), within one-seed noise.

### Minor changes (reproducibility and tooling: no change to the method)

| ID | Change | Files |
|---|---|---|
| m1 | `--seed N` flag, so runs are repeatable (off by default; the original `train.py` never seeds) | `train.py` |
| m2 | `--epochs N` flag for quick code checks (smoke tests); off by default | `train.py` |
| m3 | 50-epoch experiment configs with validation every 5 epochs | `config/experiments/` |
| m4 | The lesion placement loop gives up after 200 tries instead of looping forever | `medsyn/tasks.py` |
| m5 | Tooling: PyCharm run configs, setup notes, this tracker, the collector | `.run/`, `RUNNING_LOCALLY.md`, `experiments/`, `tools/collect_results.py` |
| — | `config/brainmri.yaml`: `epoch: 200` → `100` (your edit, for an early test run) | `config/brainmri.yaml` |

### Ideas not started yet
C2: lesion type matched to organ (Source → heart, brighter → lungs). C3: constrain only some
lesions. C4: clip lesions to the organ outline. C5: larger lesions. C6: head masks for BrainMRI.
C7: use the 16 normal images at test time.

---

## Figures

| File | Content |
|---|---|
| [`figures/c1_anatomy_masks_overlay.jpg`](figures/c1_anatomy_masks_overlay.jpg) | Training X-rays with lung (blue) and heart (red) masks |
| [`figures/c1_synthesis_original_small_anatomy.jpg`](figures/c1_synthesis_original_small_anatomy.jpg) | Synthetic lesions (red), 2 rows per variant: original, size ×0.5, size ×0.5 + anatomy |
| [`figures/c1_synthesis_anatomyfull_vs_original.jpg`](figures/c1_synthesis_anatomyfull_vs_original.jpg) | Anatomy at original size (rows 1–2) vs original (rows 3–4) |
