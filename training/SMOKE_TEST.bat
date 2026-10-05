@echo off
rem ====================================================================
rem  2-minute check that training runs on this machine BEFORE starting a
rem  multi-day job, with the same settings the launchers use (axial,
rem  Adam, EMA, held-out validation, best checkpoint). Trains 2 epochs on 8
rem  liver volumes into ..\runs\_smoke_test (deleted first), then resumes
rem  for a third epoch, so checkpoint + resume are tested too.
rem
rem  Look for: "device=cuda", "split:", "[val]" lines, "RESUMED from epoch 2",
rem  and SMOKE TEST PASSED at the end.
rem ====================================================================

setlocal
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
set PY=python
if exist "..\.venv\Scripts\python.exe" set PY=..\.venv\Scripts\python.exe
set ARGS=--organ liver --data_dir ..\data\liver\train --out_dir ..\runs\_smoke_test --limit 8 --batch 4 --alpha 3 --arch dggan --slice_axis 2 --optim adam --lr_g 1e-4 --lr_d 4e-4 --lr_e 1e-5 --val_every 2 --val_n 4 --log_every 1

if exist "..\runs\_smoke_test" rmdir /s /q "..\runs\_smoke_test"
"%PY%" train.py %ARGS% --epochs 2
if not "%ERRORLEVEL%"=="0" goto fail
"%PY%" train.py %ARGS% --epochs 3
if not "%ERRORLEVEL%"=="0" goto fail

echo.
echo SMOKE TEST PASSED - safe to start START_TRAINING_ALL.bat
pause
exit /b 0

:fail
echo.
echo SMOKE TEST FAILED - see the error above.
pause
exit /b 1
