@echo off
rem Loss curves + pass/fail health checks + held-out reconstruction check.
rem Safe to run while training is going.
rem Usage: CHECK_HEALTH.bat [liver^|spine^|brain] [adam^|rmsprop^|run folder]
rem   CHECK_HEALTH.bat liver                 -> ..\runs_r2\liver_adam
rem   CHECK_HEALTH.bat liver rmsprop         -> ..\runs_r2\liver_rmsprop
rem   CHECK_HEALTH.bat liver ..\runs\liver   -> the first 400-epoch run
rem The validation history of a run is in <run>\<organ>_val.json and in the
rem "[val]" lines of its log; <organ>_best.pt is the model to use.
setlocal
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
set ORGAN=%~1
if "%ORGAN%"=="" set ORGAN=liver
set RUN=..\runs_r2\%ORGAN%_adam
if not "%~2"=="" set RUN=..\runs_r2\%ORGAN%_%~2
if not "%~2"=="" if exist "%~2\" set RUN=%~2
set PY=python
if exist "..\.venv\Scripts\python.exe" set PY=..\.venv\Scripts\python.exe

"%PY%" ..\evaluation\plot_progress.py --organ %ORGAN% --out_dir "%RUN%"
echo.
"%PY%" ..\evaluation\check_progress.py --organ %ORGAN% --run_dir "%RUN%"
pause
