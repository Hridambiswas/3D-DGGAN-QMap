@echo off
rem ====================================================================
rem  3D-DGGAN training launcher, BRAIN on HALF the training brains.
rem  Trains on the first 52 of 105 so that 53 + 11 = 64 brains stay unseen:
rem  enough for a valid split-conformal Q*-G calibration (qstar/study_generator.py).
rem
rem  Same behaviour as START_TRAINING_LIVER.bat: optimiser as the first
rem  argument (adam = default, or rmsprop), auto-resume, auto-restart after
rem  a crash, stop on a refused setting, Ctrl+C saves before exiting.
rem  Writes to ..\runs_r2\brain_<optimiser>.
rem ====================================================================

setlocal
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE

rem --- edit these if you want a different run ---------------------------
set ORGAN=brain
set DATA=..\data\brain\train
set LIMIT=52
set EPOCHS=400
set BATCH=4
set ALPHA=3
set THREADS=8
set VAL_EVERY=500
rem  LIMIT=0 uses all 105 training brains (too few to hold any back); the
rem  11 in ..\data\brain\val are the only unseen brains. The paper's
rem  base method used 200 HCP MRI; this is skull-stripped CT, see
rem  ..\data\README.md.
set EXTRA=
rem ---------------------------------------------------------------------

set OPTIM=rmsprop
if not "%~1"=="" set OPTIM=%~1
if /i "%OPTIM%"=="adam" (
    set LRS=--lr_g 1e-4 --lr_d 4e-4 --lr_e 1e-5
) else if /i "%OPTIM%"=="rmsprop" (
    set LRS=--lr_g 2e-5 --lr_d 2e-5 --lr_e 2e-6
) else (
    echo Unknown optimiser "%OPTIM%" - use adam or rmsprop.
    pause
    exit /b 2
)
set OUT=..\runs_r2\%ORGAN%_%OPTIM%_half

set PY=python
if exist "..\.venv\Scripts\python.exe" set PY=..\.venv\Scripts\python.exe
set CMDLINE="%PY%" train.py --organ %ORGAN% --data_dir "%DATA%" --out_dir "%OUT%" --limit %LIMIT% --epochs %EPOCHS% --batch %BATCH% --alpha %ALPHA% --threads %THREADS% --arch dggan --slice_axis 2 --optim %OPTIM% %LRS% --val_every %VAL_EVERY% %EXTRA%

set /a ATTEMPT=0
:loop
set /a ATTEMPT+=1
echo.
echo ==========================================================
echo  attempt %ATTEMPT%  -  %DATE% %TIME%
echo  %CMDLINE%
echo ==========================================================
echo.
if defined DGGAN_DRYRUN exit /b 0

%CMDLINE%
set RC=%ERRORLEVEL%
if "%RC%"=="0" goto done
if "%RC%"=="2" goto refused
echo.
echo [launcher] python exited with code %RC% - restarting in 60 s.
echo [launcher] Close this window now if you want it to stop.
timeout /t 60
goto loop

:refused
echo.
echo [launcher] train.py refused these settings - read the message above.
echo [launcher] Not restarting. Fix the settings at the top of this file.
pause
exit /b 2

:done
echo.
echo [launcher] finished cleanly.
pause
