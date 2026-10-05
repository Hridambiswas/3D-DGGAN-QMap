# Data card — liver

| | |
|---|---|
| source | TotalSegmentator v2.0.1, mask `liver.nii.gz` (largest connected component) |
| training cubes | 783 train / 83 held out (hash split), 128³, 1.22–2.19 mm per voxel |
| window | −100 … 220 HU → [0, 1] (320 HU span) |
| native crops | 30 complete livers (not touching the scan boundary), first s0011 |
| native volumes | median 1554 mL (IQR 1371–1740) |
| surface voxels | 7.6% of the organ within one voxel of its surface (median) |
| noise | ~18 HU (upper estimate: residual of a 1.5 mm smooth inside the organ) |

**Content.** Each cube holds the liver with 12 mm of surroundings: ribs,
kidney, stomach, vessels, often contrast-enhanced. Liver parenchyma measured
72.9 ± 26.3 HU on s0011 against 21.8 HU for surrounding soft tissue, so
intensity alone cannot separate the organ; masks come from the expert
segmentation.

**Known issues.** Many TotalSegmentator scans truncate the liver (33 of the
first 76 candidates for the native set were skipped for that reason).
Contrast phase varies across subjects.

**Runs trained on it.** First run on the first 140 sorted volumes (v1,
sagittal); r2 Adam and RMSprop on all 783 (axial). Unseen patients for Q\*-G:
the 83 held-out volumes for r2; 643 + 83 = 726 for v1.
