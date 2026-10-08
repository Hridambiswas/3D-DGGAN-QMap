# 3D-DGGAN-QMap

Statistically calibrated voxel-wise quality maps (**Q\***) for 3D medical image
synthesis, with a reimplementation of the 3D-DGGAN generator (Kim et al.,
IEEE JBHI 2024) trained on TotalSegmentator CT of the liver, spine and brain.

Scalar metrics (MMD, FID, LPIPS, PSNR) rank generative models but cannot say
*where* a synthetic volume fails. Q\* turns a local similarity map into an
explicit anomaly set with a stated error level: a mask-restricted window in
millimetres, deformation-tolerant matching, a Monte-Carlo null with
leave-one-out empirical p-values, and an order-statistic cluster-extent
threshold.

**Status:** revised manuscript and supplement for the IEEE Journal of
Biomedical and Health Informatics in [`paper/revision`](paper/revision)
(`main.pdf` 10 pages, `supplementary.pdf` 4 pages; what is left before
submission is in
[`SUBMISSION_CHECKLIST.md`](paper/revision/SUBMISSION_CHECKLIST.md)). An
extended version with every figure and table (28 pages, 34 figures including
3D renderings) is in [`paper/full`](paper/full). Both are packaged as
Overleaf projects in [`paper/overleaf`](paper/overleaf) by
`paper/make_overleaf.py`. The draft that started the revision is in
[`paper/manuscript`](paper/manuscript), the review that drove it in
[`qstar/FINDINGS.md`](qstar/FINDINGS.md), and every change in
[`CHANGES.md`](paper/revision/CHANGES.md).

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
cluster is at most 5% (Proposition 1 of the revision). The same calibration
combines SSIM with a local intensity difference by a per-voxel maximum, and
Q\*-G does it on real generator output, with a null learned from the
generator's errors on unseen patients and a split-conformal threshold.

| lesion-free volumes with a false cluster (30 subjects × 5 null sets × 10 volumes) | liver | spine | brain |
|---|---|---|---|
| rule of the draft (normal-theory p, BH clusters, 6 null maps) | 9.8% | 12.7% | 11.6% |
| **Q\*** | **5.1%** | **4.1%** | **4.7%** |

- Intensity lesions (9 sizes and contrasts): SSIM alone detects 74%, the
  local intensity difference 96%, the calibrated combination 96%.
- Failures that keep the local mean (lost texture, checkerboard artefacts):
  the intensity difference is blind; SSIM and the combination see them.
- With a lesion present, BH-formed clusters report false clusters far from
  it in 60–67% of volumes; Q\* in 4%.
- Real generator output: the draft's corruption null flags 89–100% of
  tissue. Q\*-G's false-cluster rate, averaged over random assignments of
  patients to fit, calibration and test, stays near 5% for every generator
  (our liver, spine and brain generators and NVIDIA's MAISI). Erased 15 mm
  lesions are localized in 48% of patients with our liver generator and 83%
  with MAISI's autoencoder; MAISI generating from labels departs from the
  scan everywhere, and no injected failure stands out from that.

Every number of the manuscript is generated from the result files by
`paper/revision/make_tables.py`.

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
| spine | **r2 Adam** (600 volumes, axial) | **0.355** | **0.071 (99 HU)** | **23.27** |
| brain | mean training volume | 0.327 | 0.100 (20 HU) | 20.90 |
| brain | first run (105 volumes, sagittal) | 0.375 | 0.087 (17 HU) | 22.41 |
| brain | r2 Adam | 0.401 | 0.088 (18 HU) | 22.62 |
| brain | **r2 RMSprop** | **0.407** | **0.083 (17 HU)** | **23.07** |
| brain | r2 RMSprop, 52 volumes (for Q\*-G) | 0.379 | 0.089 (18 HU) | 22.68 |

The first spine generator does not beat the mean volume; retrained with the
r2 settings it does (0.355 against 0.277 for the mean of its 600 training
volumes). Brain checkpoints were selected on the same 11 held-out brains
they are scored on, so the brain rows are optimistic.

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
