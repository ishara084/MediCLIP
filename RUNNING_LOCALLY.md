# Running MediCLIP locally (Windows + PyCharm)

## Environment

A dedicated conda env `mediclip` holds the repo's pinned versions:

| Package | Version |
|---|---|
| Python | 3.9 |
| torch / torchvision | 1.11.0+cu113 / 0.12.0+cu113 |
| numpy | 1.22.4 (imgaug 0.4.0 breaks on numpy >= 1.24) |
| others | exactly as in `requirements.txt` |

Interpreter: `C:\Users\ishar\anaconda3\envs\mediclip\python.exe`

`sklearn==0.0` from `requirements.txt` was **skipped on purpose**: it is a deprecated
placeholder package that PyPI now refuses to install. `scikit-learn==1.1.2` is the real one.

torch 1.11 (CUDA 11.3) has no native kernels for the RTX 4060 (sm_89), but it runs the
sm_86 kernels through CUDA's binary compatibility, so the GPU works.

To recreate the env from scratch:

```powershell
conda create -n mediclip python=3.9 -y
```

```powershell
C:\Users\ishar\anaconda3\envs\mediclip\python.exe -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

```powershell
C:\Users\ishar\anaconda3\envs\mediclip\python.exe -m pip install Pillow==9.1.1 scikit-image==0.19.3 scikit-learn==1.1.2 opencv-python==4.6.0.66 grad_cam==1.4.3 tqdm==4.61.2 PyYAML==6.0 easydict==1.9 ftfy==6.1.3 regex==2023.12.25 imgaug==0.4.0 numpy==1.22.4 gdown
```

## Data and weights

- `data/brainmri/` is downloaded (authors' Google Drive link). For BUSI and CheXpert, download
  the zips from the links in `data/README.md` and unzip them into `data/`.
- CLIP ViT-L/14 weights (930 MB) download automatically on the first run to
  `C:\Users\ishar\.cache\clip\ViT-L-14.pt`.

## PyCharm

1. Open `C:\Projects\VLM\MediCLIP` as a project.
2. Settings → Project → Python Interpreter → Add Interpreter → Add Local Interpreter →
   Conda Environment → *Use existing* → `mediclip`.
3. The run configurations in `.run/` appear in the run dropdown automatically:
   - **Train BrainMRI / BUSI / CheXpert (k=16)**: `train.py --config_path config/<ds>.yaml --k_shot 16`
   - **Test BrainMRI (pick checkpoint)**: asks you for a `.pkl` file, then runs `test.py`.
   - **Experiment: &lt;dataset&gt; baseline / C1 anatomy (seed 100)**: the tracked 50-epoch experiment runs.

Training writes to `results/<timestamp>/` (log + `checkpoints_<epoch>.pkl`, saved whenever the
validation AUROC improves). `test.py` writes heat-map visualisations to `vis_results/<dataset>/`.

## Experiments and results

All changes (minor and major), experiment runs, results and figures are tracked in
**[experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md)**. Experiment configs are in
`config/experiments/<experiment>/<dataset>.yaml` (e.g. `baseline/chexpert.yaml`,
`C1_anatomy/chexpert.yaml`). After a run finishes, update the tracker (it finds new runs by itself):

```powershell
C:\Users\ishar\anaconda3\envs\mediclip\python.exe tools/collect_results.py
```

### Optional features added on top of the original code

| Feature | How to turn it on |
|---|---|
| Reproducible runs | `train.py ... --seed 100` |
| Quick code check (smoke test, not tracked) | `train.py ... --epochs 5` |
| Anatomy-aware anomaly placement (C1) | config `anatomy_mask_dir: anatomy_masks` (CheXpert and BrainMRI; masks in `data/<dataset>/anatomy_masks/`) |

BrainMRI head masks (simple thresholding, a few seconds, `mediclip` env):

```powershell
C:\Users\ishar\anaconda3\envs\mediclip\python.exe tools/make_brain_masks.py --source data/brainmri
```

Regenerating the CheXpert lung and heart masks (only needed if `data/chexpert` changes) uses the
separate `cxrseg` env (= mediclip + `torchxrayvision==1.2.4`, the last version that works with torch 1.11):

```powershell
C:\Users\ishar\anaconda3\envs\cxrseg\python.exe tools/make_cxr_masks.py --source data/chexpert
```

## Notes for reimplementation

- Paper target (Table 1): BrainMRI k=16 Image-AUROC **94.8 ± 0.5**, BUSI k=16 **90.8 ± 0.4**
  (Pixel-AUROC 89.9), CheXpert k=16 **72.5 ± 1.7**. Each is a mean over 3 runs with different
  support sets.
- `train.py` never calls `set_seed`, so every run samples a different k-shot support set and
  results vary between runs (by design, matching the paper's 3-run protocol).
- `train.py` picks its "best" checkpoint by evaluating on the **test set** every epoch, so the
  reported number is the best test AUROC across 200 epochs.
