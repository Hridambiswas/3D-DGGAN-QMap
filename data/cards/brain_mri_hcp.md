# Data card — HCP brain MRI (not included)

| | |
|---|---|
| source | WU-Minn HCP1200 release, `T1w_acpc_dc_restore_brain` (skull-stripped T1w) |
| subjects | 10 (100206 … 102008) |
| format | 128³ in [0, 1] |
| use | none in the published results |

These ten volumes are the base paper's brain modality. Ten subjects are far
too few to train a 3D GAN, so they were kept aside for possible comparison
only. They are not in this repository: the HCP Open Access Data Use Terms
require recipients to agree to those terms, and more subjects need an
approved HCP account.

The first manuscript's Table I listed brain as "HCP1200 (T1w MRI), 10
subjects"; every brain result was in fact on TotalSegmentator CT, and the
revision says so.
