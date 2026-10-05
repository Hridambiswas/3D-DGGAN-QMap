# graphs — every figure, and the code that draws it

All figures are produced by the scripts in [`scripts/`](scripts) from the
result files; none is drawn by hand. One look throughout
([`scripts/style.py`](scripts/style.py)): a validated categorical palette in
fixed order, the accent-plus-gray emphasis form when one series is the
point (the proposed method in blue), thin marks, solid hairline grids, text
in ink colours, and a legend whenever there are two or more series.
Manuscript figures are also written as PDF to `paper/revision/figures/`.

| folder | figures | script |
|---|---|---|
| [`liver/`](liver), [`spine/`](spine), [`brain/`](brain) | held-out SSIM and in-body MAE of every run by epoch, against the mean training volume | `plot_generators.py` |
| [`generators/`](generators) | the three organs side by side (manuscript) | `plot_generators.py` |
| [`qstar/`](qstar) | false-cluster rate per rule and organ; per-subject spread; detection and Dice against contrast; misalignment | `plot_qstar.py` |

Regenerate everything:

```bat
cd graphs\scripts
..\..\.venv\Scripts\python plot_generators.py
..\..\.venv\Scripts\python plot_qstar.py
```
