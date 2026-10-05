# Data card — brain (CT)

| | |
|---|---|
| source | TotalSegmentator v2.0.1, mask `brain.nii.gz` |
| selection | whole brains only: mask ≥ 800 mL (116 of 237 scans with any brain) |
| training cubes | 105 train / 11 held out, 128³, skull-stripped (voxels outside the mask set to 0), 1.22–1.58 mm per voxel |
| window | −50 … 150 HU → [0, 1] (200 HU span) |
| native crops | 30 complete brains, first s1206; the skull is kept in the native crops so that switching the masked window off means what it should |
| native volumes | median 1300 mL (IQR 1171–1379) |
| surface voxels | 6.3% (median) |
| noise | ~12 HU (upper estimate) |

**This is CT, not MRI.** The base paper's brain experiments use 200 HCP T1w
MRI; only 10 HCP volumes were available here (`brain_mri_hcp`, not in git and
not trained on). Brain results in this repository are on CT and are labelled
as such.

**Known heterogeneity, kept because it is real.** Some scans are
contrast-enhanced (bright vessels), some are low-dose and noisy (e.g. s1192),
a few brains touch the field-of-view edge (e.g. s0101).

**Runs trained on it.** First run and r2 Adam / RMSprop on all 105 (only the
11 held-out brains are unseen); a half-data generator on the first 52, which
leaves 53 + 11 = 64 unseen brains for a valid Q\*-G calibration.
