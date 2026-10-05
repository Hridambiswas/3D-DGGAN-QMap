# Data card — spine

| | |
|---|---|
| source | TotalSegmentator v2.0.1, union of `vertebrae_*.nii.gz`, components ≥ 2% of the largest |
| training cubes | 1019 train / 117 held out (hash split), 128³ |
| window | −160 … 1240 HU → [0, 1] (1400 HU span) |
| native crops | 30 spines with at least 10 vertebrae, first s0011 |
| native volumes | median 434 mL (IQR 319–616) |
| surface voxels | 32.5% of the bone within one voxel of its surface (median) |
| noise | ~58 HU (upper estimate; includes trabecular texture) |

**Content.** The spine is not one body but up to 25 vertebrae; the
largest-component rule used for liver and brain would keep one, so every
component of at least 2% of the largest is kept (98.4% of segmented voxels on
s0011). Adjacent vertebrae abut, so the mask forms a few connected chains.

**Why it matters for Q\*.** Thin bones put a third of the voxels on a
surface, where the window is truncated: the median effective sample size at
σ = 2.5 mm is 144 against 205 for liver and brain, and 3.7% of the bone is
"truncated" (n_eff below half the median) at 2.5 mm, 7.9% at 6 mm.

**QC note.** One volume, s1194, is a cervical scan among thoracolumbar ones
and has unusually high contrast (air around the neck); it is real anatomy
and was kept (`metadata/qc_spine_outlier.png`).

**Runs trained on it.** First run on the first 128 volumes (v1, sagittal);
r2 Adam on the first 600 (axial), leaving 419 + 117 = 536 unseen for Q\*-G.
