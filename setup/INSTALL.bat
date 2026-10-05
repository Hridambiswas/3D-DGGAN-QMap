@echo off
rem ====================================================================
rem  One-time environment setup. Creates ..\.venv (a private Python
rem  environment inside this package, so nothing on the professor's
rem  system Python is touched) and installs a CUDA build of PyTorch.
rem
rem  Needs: Python 3.10-3.13 on PATH, and an NVIDIA driver (run
rem  `nvidia-smi` - the "CUDA Version" it shows must be >= the CUDA
rem  version below). Every launcher uses ..\.venv automatically.
rem ====================================================================
setlocal
cd /d "%~dp0"

rem  cu126 suits most GPUs with a 2024+ driver. Use cu128 for RTX 50-series
rem  (Blackwell), cu118 for old drivers, or "cpu" if there is no NVIDIA GPU.
set CUDA=cu126

if not exist "..\.venv\Scripts\python.exe" (
    echo Creating virtual environment in ..\.venv ...
    python -m venv ..\.venv
    if errorlevel 1 (
        echo.
        echo [setup] could not create the venv - is Python on PATH?
        pause
        exit /b 1
    )
)

set PY=..\.venv\Scripts\python.exe
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/%CUDA%
"%PY%" -m pip install -r requirements.txt

echo.
echo ==========================================================
"%PY%" check_environment.py
echo ==========================================================
pause
