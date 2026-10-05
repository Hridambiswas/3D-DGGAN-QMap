@echo off
rem ====================================================================
rem  ONLY NEEDED TO REBUILD THE DATASET FROM SCRATCH.
rem  Rebuilds data\{liver,spine,brain}\{train,val} from the raw
rem  TotalSegmentator zip (run DOWNLOAD_DATASET.bat first).
rem  Resumable: subjects already in metadata\dataset_v2.json are skipped.
rem  Takes several hours on CPU.
rem ====================================================================
setlocal
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
set PY=python
if exist "..\..\.venv\Scripts\python.exe" set PY=..\..\.venv\Scripts\python.exe

"%PY%" preprocess_v2.py --zip "..\raw\Totalsegmentator_dataset_v201.zip" --out_root .. --organs liver,spine,brain
echo.
echo Done. Now run RUN_QC.bat - all checks must pass before training.
pause
