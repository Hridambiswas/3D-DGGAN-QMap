# 3D-DGGAN-QMap

Statistically calibrated voxel-wise quality maps (**Q\***) for 3D medical image
synthesis, with a reimplementation of the 3D-DGGAN generator (Kim et al.,
IEEE JBHI 2024) trained on TotalSegmentator CT of the liver, spine and brain.

Scalar metrics (MMD, FID, LPIPS, PSNR) rank generative models but cannot say
*where* a synthetic volume fails. Q\* turns a local similarity map into an
explicit anomaly set with a stated error level: a mask-restricted window in
millimetres, deformation-tolerant matching, a Monte-Carlo null, false-discovery
control and a cluster-extent threshold.

**Status:** manuscript under revision for IEEE Journal of Biomedical and
Health Informatics. The draft that started the revision is in
[`paper/manuscript`](paper/manuscript); the review that drives the revision is
in [`qstar/FINDINGS.md`](qstar/FINDINGS.md).

## Repository layout

| folder | contents |
|---|---|
| [`setup/`](setup) | Windows installer for the CUDA environment and a pre-flight check |
| [`data/`](data) | preprocessing and QC scripts, per-subject metadata, QC montages, the exact training splits |
| [`model/`](model) | 3D-DGGAN networks (generator, encoder, volume/slab/slice critics) and losses |
| [`training/`](training) | training loop, launchers, training journal |
| [`evaluation/`](evaluation) | held-out evaluation and training health checks |
| [`qstar/`](qstar) | Q\* implementation, calibration and generator-null experiments, their results |
| [`results/`](results) | every finished training run: loss and validation histories, logs, held-out evaluation |
| [`weights/`](weights) | best checkpoint of each retrained run (G and E) |
| [`paper/`](paper) | manuscript |

## Generators: held-out reconstruction G(E(x))

All held-out patients of each organ (83 liver, 117 spine, 11 brain), from
`evaluation/evaluate.py`. `ssim_fg` is 3D SSIM over the body (brain: the
brain); MAE is in-body, also given in Hounsfield units through each organ's
intensity window. The baselines need no training: predicting the mean
training volume, and retrieving the closest training volume.

| organ | model | ssim_fg | in-body MAE | PSNR (dB) |
|---|---|---:|---:|---:|
| liver | mean training volume | 0.128 | 0.213 (68 HU) | 12.22 |
| liver | first run (140 volumes, sagittal) | 0.143 | 0.209 (67 HU) | 12.71 |
| liver | r2 RMSprop (783 volumes, axial) | 0.207 | 0.183 (58 HU) | 13.98 |
| liver | **r2 Adam** (783 volumes, axial) | **0.225** | **0.178 (57 HU)** | **14.01** |
| spine | mean training volume | 0.273 | 0.081 (113 HU) | 21.26 |
| spine | first run (128 volumes, sagittal) | 0.272 | 0.082 (115 HU) | 22.40 |
| brain | mean training volume | 0.327 | 0.100 (20 HU) | 20.90 |
| brain | first run (105 volumes, sagittal) | 0.375 | 0.087 (17 HU) | 22.41 |
| brain | r2 Adam | 0.401 | 0.088 (18 HU) | 22.62 |
| brain | **r2 RMSprop** | **0.407** | **0.083 (17 HU)** | **23.07** |

The first spine generator does not beat the mean volume; spine is being
retrained with the r2 settings. Brain checkpoints were selected on the same
11 held-out brains they are scored on, so the brain rows are optimistic.

## Data

TotalSegmentator v2.0.1 (Wasserthal et al., Radiology: AI 2023, CC BY 4.0).
The preprocessed volumes (16.6 GB) are not in git. Rebuild them with
`data/scripts/DOWNLOAD_DATASET.bat` and `REBUILD_DATASET.bat`, or copy an
existing set into `data/<organ>/{train,val}`. `data/splits/` lists exactly
which subjects each run trained on.

## Quick start (Windows, NVIDIA GPU)

```bat
setup\INSTALL.bat                 :: creates .venv with CUDA PyTorch, runs the pre-flight check
training\SMOKE_TEST.bat           :: 1-minute training + resume check
training\START_TRAINING_ALL.bat   :: round r2: liver and brain, Adam and RMSprop
.venv\Scripts\python evaluation\evaluate.py --organ liver --run_dir runs_r2\liver_adam
```
