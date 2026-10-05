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
| [`system/`](system) | how the whole project fits together: pipeline, data flow, compute, reproduction, and 15 decision records |
| [`setup/`](setup) | Windows installer for the CUDA environment and a pre-flight check |
| [`data/`](data) | preprocessing, QC and native-crop scripts, per-subject metadata, QC montages, data cards, exact training splits |
| [`model/`](model) | 3D-DGGAN networks and losses, with one architecture document per network |
| [`training/`](training) | training loop, launchers, exact run configurations, training journal |
| [`evaluation/`](evaluation) | held-out evaluation and training health checks |
| [`qstar/`](qstar) | Q\* implementation, the multi-subject studies, Q\*-G, and every result file |
| [`results/`](results) | every finished training run: loss and validation histories, logs, held-out evaluation |
| [`weights/`](weights) | best checkpoint of each retrained run (G and E) |
| [`graphs/`](graphs) | every figure, per organ and per study, with the scripts that draw them |
| [`topsis/`](topsis) | TOPSIS rankings of the published 3D GANs and of our runs (kept separate) |
| [`literature/`](literature) | related work, notes, and the base paper's reported metrics |
| [`paper/`](paper) | the draft, its inconsistencies, and the revised IEEE JBHI manuscript (LaTeX) |

## Q\* in one paragraph

For an assessed volume, Q\* standardises local SSIM (Gaussian window in mm,
restricted to the organ, maximised over displacements up to τ) against 39
corrupted copies of the reference, converts it to an empirical p-value by
its rank among the pooled leave-one-out null maps, forms clusters at
p < 0.001, and reports those larger than the second-largest leave-one-out
maximum: if the maps are exchangeable, the chance of reporting any false
cluster is at most 5% (Proposition 1 of the revision). Q\*-G does the same on
real generator output, with a null learned from the generator's errors on
unseen patients and a split-conformal threshold.

| lesion-free volumes with a false cluster (30 subjects × 10 volumes) | liver | spine |
|---|---|---|
| rule of the draft (normal-theory p, BH clusters, 6 null maps) | 8.3% | 13.3% |
| **Q\*** | **3.0%** | **2.7%** |

On real reconstructions of 83 unseen livers, the draft's corruption null
flags 100% of tissue; Q\*-G reports a false cluster for 4.8% of patients.
Full results, including brain, are generated into the revised manuscript.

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
