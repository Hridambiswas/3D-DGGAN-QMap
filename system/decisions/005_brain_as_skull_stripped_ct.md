# 005 — Brain as skull-stripped CT, whole brains only

**Context.** The base paper trains brain synthesis on 200 HCP T1w MRI. Only
10 HCP volumes were available; the first CT brain set had a saturated skull.

**Evidence.** In v1 brain CT about 10% of voxels were clipped at 1.0 by the
skull. TotalSegmentator masks a brain in 237 of 1228 scans, but the mask
volumes are bimodal: 50–150 mL caps clipped by the field of view against
1100–1400 mL whole brains.

**Decision.** Skull-strip with the TotalSegmentator brain mask, keep brains of
at least 800 mL (116 kept), window −50..150 HU. The 10 HCP MRI volumes are kept
apart (`data/brain_mri_hcp`, not in git) and are not trained on.

**Consequence.** Saturation 0.02%; 105 training and 11 held-out brains. The
brain results are CT, not the base paper's MRI, and the revised manuscript
says so wherever they are reported.
