@echo off
rem 12 pass/fail checks on the training volumes (count, split, range,
rem saturation, contrast, duplicates...). Run after copying the package to
rem a new machine to confirm nothing was corrupted in transfer.
setlocal
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
set PY=python
if exist "..\..\.venv\Scripts\python.exe" set PY=..\..\.venv\Scripts\python.exe

"%PY%" qc_report.py --root .. --organ liver
"%PY%" qc_report.py --root .. --organ spine
"%PY%" qc_report.py --root .. --organ brain
pause
