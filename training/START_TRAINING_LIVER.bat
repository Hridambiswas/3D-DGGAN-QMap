@echo off
rem ====================================================================
rem  3D-DGGAN training launcher, LIVER - double-click to start.
rem
rem  Optimiser as the first argument:
rem    START_TRAINING_LIVER.bat           Adam 1e-4 / 4e-4 (paper Table III)
rem    START_TRAINING_LIVER.bat rmsprop   RMSprop 2e-5 (base paper, paper Fig. 4)
rem  Each writes to its own folder: ..\runs_r2\liver_adam, ..\runs_r2\liver_rmsprop.
rem
rem  If Python crashes it waits 60 s and restarts, resuming from the last
rem  checkpoint, so a transient failure cannot cost you the run. If train.py
rem  REFUSES the settings (exit code 2, e.g. LIMIT changed on a resume) the
rem  launcher stops instead, because a retry would only refuse again.
rem
rem  To STOP:   press Ctrl+C in this window, answer Y. The current step
rem             is saved first, so nothing is lost.
rem  To RESUME: start this file again with the same optimiser argument.
rem  To WATCH:  CHECK_HEALTH.bat liver adam   (or rmsprop)
rem  The model to use is always ..\runs_r2\liver_<optimiser>\liver_best.pt
rem ====================================================================

setlocal
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE

rem --- edit these if you want a different run ---------------------------
set ORGAN=liver
set DATA=..\data\liver\train
set LIMIT=0
set EPOCHS=400
set BATCH=4
set ALPHA=3
set THREADS=8
set VAL_EVERY=500
rem  LIMIT=0 trains on all 783 training volumes (chosen 2026-10-02). Only the
rem  83 in ..\data\liver\val are never trained on, so they are the
rem  only unseen patients for Q*-G (qstar). LIMIT=600 would keep 183
rem  more unseen. The list actually used is written to liver_split.json,
rem  and a resume with a different LIMIT is refused.
rem  ALPHA=3 goes with the scale-normalised adversarial term (on by
rem  default) - see README.md in this folder.
rem  EXTRA is appended to the python command, e.g. --reset_critics
set EXTRA=
rem ---------------------------------------------------------------------

set OPTIM=adam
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
set OUT=..\runs_r2\%ORGAN%_%OPTIM%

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
