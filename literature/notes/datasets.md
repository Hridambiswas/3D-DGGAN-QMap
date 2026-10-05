# Datasets

| dataset | reference | used here |
|---|---|---|
| TotalSegmentator v2.0.1 | Wasserthal et al., Radiology: AI 5(5):e230024, 2023 | yes: all three organs, training cubes and native crops |
| CT-ORG | Rister et al., Sci. Data 7:381, 2020 | no: the base paper's liver and spine source; distributed through a browser-based package that cannot be scripted |
| WU-Minn HCP1200 | Van Essen et al., NeuroImage 80:62–79, 2013 | no: the base paper's brain MRI source; 10 subjects kept aside, not trained on |
| VerSe | Sekuboyina et al., MedIA 73, 2021 | no: vertebra-level labels; a route to real spinal pathology |

TotalSegmentator labels liver, vertebrae and brain in one annotation standard
across 1228 CT scans at 1.5 mm isotropic spacing, under CC BY 4.0, which made
it possible to use one modality, one preprocessing and exact masks for all
three organs, and to download and rebuild everything by script.
