@echo off
rem ====================================================================
rem  Retraining round r2 - double-click to start all four runs.
rem
rem  The paper states two different optimisers for its own generator:
rem  Table III / Sec. IV-A say Adam 1e-4 / 4e-4, Fig. 4 says RMSprop 2e-5.
rem  Neither has been run with the fixed code (axial slicing, held-out
rem  validation, EMA), so this trains both, on the two organs the paper's
rem  generator experiments use:
rem
rem    liver adam     ..\runs_r2\liver_adam
rem    liver rmsprop  ..\runs_r2\liver_rmsprop
rem    brain adam     ..\runs_r2\brain_adam
rem    brain rmsprop  ..\runs_r2\brain_rmsprop
rem
rem  Spine waits for the result: START_TRAINING_SPINE.bat ^<winner^>.
rem  Each run opens its own window with auto-resume and auto-restart.
rem  Each uses ~1.2 GB of GPU memory; four share the GPU, so each is slower
rem  than alone (about 700 steps/h each; brain finishes in ~15 h, after
rem  which the liver runs speed up).
rem
rem  To STOP one run:  Ctrl+C in its window (it saves first).
rem  To RESUME all:    double-click this file again.
rem  Compare:          CHECK_HEALTH.bat liver adam / liver rmsprop / ...
rem ====================================================================

cd /d "%~dp0"

start "DGGAN liver adam" "%~dp0START_TRAINING_LIVER.bat" adam
timeout /t 20 /nobreak >nul
start "DGGAN liver rmsprop" "%~dp0START_TRAINING_LIVER.bat" rmsprop
timeout /t 20 /nobreak >nul
start "DGGAN brain adam" "%~dp0START_TRAINING_BRAIN.bat" adam
timeout /t 20 /nobreak >nul
start "DGGAN brain rmsprop" "%~dp0START_TRAINING_BRAIN.bat" rmsprop

echo Started liver and brain, each with Adam and RMSprop, in four windows.
echo Check any of them with: CHECK_HEALTH.bat liver adam  (etc.)
pause
