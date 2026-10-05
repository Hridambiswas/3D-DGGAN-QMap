# Data flow — what each script reads and writes

Paths are relative to the repository root. Folders marked *(not in git)*
are produced locally and are too large to version.

| stage | script | reads | writes |
|---|---|---|---|
| download | `data/scripts/DOWNLOAD_DATASET.bat` | TotalSegmentator v2.0.1 (Zenodo / Dropbox, 23.6 GB) | `data/raw/*.zip` *(not in git)* |
| training cubes | `data/scripts/preprocess_v2.py` | raw zip | `data/<organ>/{train,val}/*.npy` *(not in git)*, `data/metadata/dataset_v2.json` |
| QC | `data/scripts/qc_report.py` | cubes, metadata | `data/metadata/qc_<organ>.png` |
| native crops | `data/scripts/extract_native_crops.py` | raw zip | `data/native/<organ>/*.npz` *(not in git)*, `data/native_manifest.json` |
| training | `training/train.py` | cubes | `runs_r2/<run>/` *(not in git)*: `<organ>_latest.pt`, `_best.pt`, `_epochN.pt`, `_history.json`, `_val.json`, `_split.json`, `train_<organ>.log` |
| publishing | (copied) | `runs_r2/<run>/` | `weights/r2_<run>_best.pt`, `results/r2/<run>/`, `data/splits/r2_<run>.json` |
| held-out evaluation | `evaluation/evaluate.py` | cubes, checkpoints | `<run>/eval/{eval.json, eval.md, recon.png, samples.png}` |
| Q\* studies | `qstar/study_native.py` | native crops, manifest | `qstar/results/native/<study>_<organ>.jsonl` |
| Q\* summary | `qstar/summarize_native.py` | the JSONL files | `qstar/results/native/summary.json` |
| noise ceiling | `qstar/study_noise.py` | native crops | `qstar/results/native/noise.json` |
| Q\*-G | `qstar/study_generator.py` | cubes, weights, split | `qstar/results/generator/<tag>.json` |
| figures | `graphs/scripts/*.py` | the result files | `graphs/<topic>/*.png`, `paper/revision/figures/*.pdf` |
| manuscript | `paper/revision/make_tables.py` | the result files | `paper/revision/tables/*.tex`, `numbers.tex` |
| build | Tectonic or pdfLaTeX | `paper/revision/main.tex` | `paper/revision/main.pdf` |

## Formats

- **Training cube** `sXXXX.npy`: float32, 128³, values in [0, 1], RAS
  (axis 0 left–right, axis 2 inferior–superior); `mm_per_voxel` per subject in
  the metadata.
- **Native crop** `sXXXX.npz`: `vol` (float32, [0, 1] with the organ's HU
  window), `mask` (bool), `spacing` (mm), at the scan's 1.5 mm spacing.
- **Checkpoint** `.pt`: `G`, `E` (and for `latest`: critics, optimisers,
  epoch, step), plus `arch`, `slice_axis`, `n_train`; `load_generator` in
  `model/dggan3d.py` reads any of them.
- **Split record** `<organ>_split.json`: the exact list of training subject
  ids; `train.py` refuses to resume if it would change.
