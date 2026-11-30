# MediCLIP: experiment tracker

Every change we make to the original MediCLIP code, and the results of every real experiment run.

## How it works

1. Configs are grouped by experiment: one folder per experiment, one file per dataset.
   ```
   config/experiments/
     baseline/      brainmri.yaml  busi.yaml  chexpert.yaml   (original method)
     C1_anatomy/    brainmri.yaml  chexpert.yaml              (C1 switched on)
   ```
   Each file has a label block at the top (`exp_name`, `exp_type`: baseline / major / variation,
   `exp_change`, `exp_description`). A new experiment = a new folder (e.g. `C2_<name>/`).
2. Train with seed 100:
   ```powershell
   C:\Users\ishar\anaconda3\envs\mediclip\python.exe train.py --config_path config/experiments/<experiment>/<dataset>.yaml --k_shot 16 --seed 100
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
| brainmri_C1_anatomy | major | C1 | Anatomy-aware lesion placement, head mask (original lesion size) | 100 | **91.8** | +0.3 | 90.9 | 93.0 (30) |

### busi

| Experiment | Type | Change | Description | Seeds | AUROC (mean last 3) | Δ vs baseline | Last | Best (epoch) | Pixel AUROC (mean last 3) |
|---|---|---|---|---|---|---|---|---|---|
| busi_baseline | baseline | - | Original method (fixed 50-epoch baseline) | 100 | **83.5** | — | 85.1 | 89.5 (5) | 87.6 |

### chexpert

| Experiment | Type | Change | Description | Seeds | AUROC (mean last 3) | Δ vs baseline | Last | Best (epoch) |
|---|---|---|---|---|---|---|---|---|
| chexpert_baseline | baseline | - | Original method (fixed 50-epoch baseline) | 100 | **71.5** | — | 71.6 | 71.6 (40) |
| chexpert_C1_anatomy | major | C1 | Anatomy-aware lesion placement (original lesion size) | 100 | **69.5** | -2.0 | 69.6 | 69.6 (50) |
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
| C1 | Anomaly synthesis | **Anatomy-aware lesion placement:** fake lesions must lie ≥50% inside the organ: lungs/heart (CheXpert) or head (BrainMRI). The placement rule already existed in the synthesis code but MediCLIP disabled it (`sample_mask = None`). Not applied to BUSI: breast tissue fills the image, so there is no organ to restrict to. | `tools/make_cxr_masks.py`, `tools/make_brain_masks.py`, `datasets/dataset.py`, `medsyn/tasks.py`; config `anatomy_mask_dir` | `chexpert_C1_anatomy`, `brainmri_C1_anatomy` |

**C1 notes**
- **CheXpert masks:** a pretrained chest X-ray segmenter (torchxrayvision PSPNet) was run once on all 4,499
  training images. Lungs cover 38% of the image and the heart 8% on average. 7 masks failed, and
  those images fall back to random placement. The mask PNGs store values 0–3 (bit 1 = lung,
  bit 2 = heart), which is why they look black in an image viewer.
- **BrainMRI masks:** no model needed, since the background is nearly black: brightness threshold
  (Otsu), fill holes, cut thin bridges to text bars, keep the largest region, ignore a 2% border
  (some scans have a white frame), erode 3% to drop the scalp rim. All 32 training images checked
  by eye ([figure](figures/c1_brainmri_head_masks_overlay.jpg)); the head covers 57% of the image on average.
- **Placement check, CheXpert** (300 synthetic samples): the original lesions are large (~10% of the
  image), and 83–89% of them are already ≥50% inside lungs/heart. With C1 it's 100%, at the same size.
- **Placement check, BrainMRI** (150 samples per task): 89% (CutPaste), 96% (Gauss intensity) and
  93% (Source deformation) of the original lesion shapes are already ≥50% inside the head; C1 makes
  it 100%. Random corners favour the image centre, and the head fills the centre. Also, the synthesis
  only labels pixels whose intensity changed, so the part of a lesion on black background is mostly
  not labelled anyway. So C1 changes few training samples on either dataset.
- **Finding:** anatomy-aware placement shows no clear effect, within one-seed noise: CheXpert −2.0, BrainMRI +0.3
  (mean last 3). On BrainMRI, C1 was at or above the baseline at 8 of 10 validations (epochs 15–35
  about +2), but the gap closes by epochs 40–50. Needs seeds 200/300 to say more.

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
lesions. C4: clip lesions to the organ outline. C5: larger lesions. C7: use the 16 normal images at
test time. (C6, head masks for BrainMRI, is now part of C1.)

---

## Figures

| File | Content |
|---|---|
| [`figures/c1_anatomy_masks_overlay.jpg`](figures/c1_anatomy_masks_overlay.jpg) | Training X-rays with lung (blue) and heart (red) masks |
| [`figures/c1_brainmri_head_masks_overlay.jpg`](figures/c1_brainmri_head_masks_overlay.jpg) | All 32 BrainMRI training images with the head mask outline (red) |
| [`figures/c1_synthesis_anatomyfull_vs_original.jpg`](figures/c1_synthesis_anatomyfull_vs_original.jpg) | Anatomy at original size (rows 1–2) vs original (rows 3–4) |
