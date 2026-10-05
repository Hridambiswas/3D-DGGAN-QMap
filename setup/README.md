# setup — environment

`INSTALL.bat` creates a private virtual environment at `.venv` in the
repository root, installs a CUDA build of PyTorch from the PyTorch index and
the packages in `requirements.txt`, then runs `check_environment.py`.

## Requirements

- Windows 10/11, 64-bit; Python 3.10–3.13 on PATH
- NVIDIA GPU and driver (training also runs on CPU, but takes days per organ)
- disk: ~3 GB for the environment; the data needs ~17 GB (cubes) and 23.6 GB
  for the raw download if rebuilding

Set `CUDA=` at the top of `INSTALL.bat` to match `nvidia-smi`: `cu128` for
CUDA 12.8 or newer (RTX 50-series), `cu126` for 12.6–12.7 (default), `cu118`
for 11.8–12.5, `cpu` without an NVIDIA GPU.

## `check_environment.py`

| check | verifies |
|---|---|
| python ≥ 3.10, numpy, pytorch | the interpreter and packages |
| CUDA GPU | PyTorch sees the GPU, and its memory |
| data `<organ>/<split>` | every expected volume present and exactly 8,388,736 bytes (FAILs until the data is rebuilt or copied in, since volumes are not in git) |
| networks build | all five networks construct; parameter counts |
| weights | every checkpoint in `weights/` loads |

Tested environment: Python 3.13.5, PyTorch 2.14.1 + CUDA 12.6, NumPy 2.5.3,
SciPy 1.18.1, Matplotlib 3.11.2, nibabel 5.4.2.
