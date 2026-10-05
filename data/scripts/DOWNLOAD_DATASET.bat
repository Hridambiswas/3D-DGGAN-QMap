@echo off
rem ====================================================================
rem  ONLY NEEDED TO REBUILD THE DATASET FROM SCRATCH. The preprocessed
rem  volumes are already in data\liver and data\spine.
rem
rem  Resumable TotalSegmentator v2.0.1 download (23.6 GB) into
rem  data\raw. Each curl invocation resumes from whatever is on
rem  disk (-C -), and the loop re-invokes it until the file is complete,
rem  so a dropped connection or a sleeping PC never restarts it from zero.
rem
rem  Safe to close and re-run at any time.
rem ====================================================================

setlocal
cd /d "%~dp0"

set TARGET=23581218285
set OUT=..\raw\Totalsegmentator_dataset_v201.zip
set URL=https://www.dropbox.com/scl/fi/oq0fsz8oauory204g8o6f/Totalsegmentator_dataset_v201.zip?rlkey=afnl2ixhqca2ukkf1v9p6jz7p^&dl=1

if not exist ..\raw mkdir ..\raw

:loop
set SIZE=0
if exist "%OUT%" for %%A in ("%OUT%") do set SIZE=%%~zA
echo.
echo [%TIME%] have %SIZE% of %TARGET% bytes
if "%SIZE%"=="%TARGET%" goto done

curl.exe -L -C - --connect-timeout 30 --speed-time 60 --speed-limit 10240 -# -o "%OUT%" "%URL%"

for %%A in ("%OUT%") do set SIZE=%%~zA
if "%SIZE%"=="%TARGET%" goto done
echo [%TIME%] interrupted at %SIZE% bytes - resuming in 20 s
timeout /t 20 >nul
goto loop

:done
echo.
echo [%TIME%] download complete: %SIZE% bytes
echo Next: REBUILD_DATASET.bat
pause
