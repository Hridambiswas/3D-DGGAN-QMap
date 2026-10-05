# data — datasets, splits and metadata

The volumes themselves are not in git (16.6 GB of training cubes, 23.6 GB of
raw data); everything needed to rebuild them exactly, and the record of
which subject went where, is.

| path | contents |
|---|---|
| [`scripts/`](scripts) | download, preprocessing (v2), QC, native-crop extraction |
| [`metadata/dataset_v2.json`](metadata) | one record per subject: spacing, organ extent, cube size, mm per voxel, intensity statistics, split |
| `metadata/qc_*.png` | QC montages of sampled volumes |
| [`splits/`](splits) | the exact training list of every published run |
| [`native_manifest.json`](native_manifest.json) | the 90 native-resolution crops of the Q\* studies, with the subjects skipped and why |
| [`cards/`](cards) | one data card per organ |
| `<organ>/{train,val}/` | training cubes *(not in git; rebuild or copy here)* |
| `native/<organ>/` | native crops *(not in git; `scripts/extract_native_crops.py`)* |
| `raw/` | the TotalSegmentator zip *(not in git; `scripts/DOWNLOAD_DATASET.bat`)* |

## Source

**TotalSegmentator v2.0.1** — 1228 whole-body CT scans at 1.5 mm isotropic
spacing with expert-reviewed segmentations of 104 structures. Wasserthal et
al., *Radiology: AI* 5(5), 2023. Licence CC BY 4.0 (Zenodo record 10047292).

## Two derived sets

| | training cubes (generators) | native crops (Q\*) |
|---|---|---|
| script | `preprocess_v2.py` | `extract_native_crops.py` |
| geometry | organ box + 12 mm, padded to a cube in mm, resampled to 128³ | organ box + 12 mm at the scan's own 1.5 mm |
| intensity | fixed HU window per organ → [0, 1] | same windows |
| mask | not stored (brain: voxels outside the brain set to 0) | expert mask stored with the volume |
| subjects | liver 783 + 83, spine 1019 + 117, brain 105 + 11 (train + held-out) | 30 per organ |
| split | MD5 of the subject id, 10% held out | — |

## Orientation

Arrays are TotalSegmentator RAS: **axis 0 left–right, axis 1
posterior–anterior, axis 2 inferior–superior**. Axial slices are taken along
axis 2. (The training package's README said "axis 0 = axial"; that was wrong,
and the first training runs sliced sagittally because of it — see
`system/decisions/006_axial_slicing.md`.)

## Windows

| organ | HU window | chosen from |
|---|---|---|
| liver | −100 … 220 | pooled in-mask p1–p99 of liver parenchyma (−37 … 156) |
| spine | −160 … 1240 | pooled in-mask range of vertebrae (8 … 1176) |
| brain | −50 … 150 | pooled in-mask p1–p99 of brain (−52 … 189) |
