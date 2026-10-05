# Reproducing every result

Windows with an NVIDIA GPU; commands run from the repository root. Each step
writes to the folders listed in [data_flow.md](data_flow.md).

## 1. Environment

```bat
setup\INSTALL.bat                    :: .venv with CUDA PyTorch, then the pre-flight check
```

## 2. Data

```bat
data\scripts\DOWNLOAD_DATASET.bat    :: 23.6 GB, resumable
data\scripts\REBUILD_DATASET.bat     :: training cubes (several hours, resumable)
data\scripts\RUN_QC.bat              :: 12 checks per organ; all must pass
.venv\Scripts\python data\scripts\extract_native_crops.py --zip data\raw\Totalsegmentator_dataset_v201.zip --out_root data\native --manifest data\native_manifest.json
```

The extraction picks the same 90 subjects as `data/native_manifest.json`
(deterministic order).

## 3. Generators

```bat
training\SMOKE_TEST.bat              :: 1-minute check including a resume
training\START_TRAINING_ALL.bat      :: liver and brain, Adam and RMSprop (round r2)
training\START_TRAINING_SPINE.bat adam
training\START_TRAINING_BRAIN_HALF.bat
.venv\Scripts\python evaluation\evaluate.py --organ liver --run_dir runs_r2\liver_adam
```

Training writes the exact training list to `<run>/<organ>_split.json`;
compare it with `data/splits/` to confirm the same split.

## 4. Q\* studies

```bat
cd qstar
..\.venv\Scripts\python run_native_studies.py          :: geometry, calibration, detection, misalignment; ~6-8 h
..\.venv\Scripts\python study_noise.py
..\.venv\Scripts\python summarize_native.py
..\.venv\Scripts\python study_generator.py --organ liver --tag r2_liver_adam --weights ..\weights\r2_liver_adam_best.pt --split ..\data\splits\r2_liver_adam.json --data_root ..\data --folds 3
```

Seeds are derived from the subject id and the study name, so every number
reproduces exactly on the same hardware and library versions.

## 5. Figures and manuscript

```bat
cd graphs\scripts
..\..\.venv\Scripts\python plot_generators.py
..\..\.venv\Scripts\python plot_qstar.py
cd ..\..\paper\revision
..\..\.venv\Scripts\python make_tables.py
tectonic -X compile main.tex          :: or pdflatex + bibtex
```
