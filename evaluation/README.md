# evaluation — held-out evaluation and training health

| script | use |
|---|---|
| `evaluate.py` | the reported evaluation of a run: every checkpoint on **all** held-out patients and on 48 training volumes |
| `check_progress.py` | quick held-out reconstruction check during training (6 volumes) |
| `plot_progress.py` | loss curves with pass/fail health checks |

## `evaluate.py`

```bat
.venv\Scripts\python evaluation\evaluate.py --organ liver --run_dir runs_r2\liver_adam
```

For each checkpoint it scores the reconstruction `G(E(x))`:

| metric | definition |
|---|---|
| in-body SSIM (`ssim_fg`) | 3D Gaussian-window SSIM (σ = 2 voxels, FP32) averaged over voxels the real volume has above background |
| in-body MAE (`mae_fg`) | mean absolute error over the same voxels, in [0, 1] units (× the organ's HU span gives HU) |
| PSNR | over the whole volume |
| train–validation gap | training PSNR minus held-out PSNR (overfitting) |

against two baselines that need no training: the mean training volume and
the nearest training volume (retrieval; a model that does not beat it has
memorised). For the selected checkpoint it also scores data-guided samples:
intensity-histogram W1 and MMD² to the held-out set, diversity, and the
distance of each sample to its nearest training volume (copying check).

Outputs: `<run>/eval/{eval.json, eval.md, recon.png, samples.png}`.

## Health checks

`plot_progress.py` flags `critic bounded` as BAD when |d| exceeds 50. On
these 128³ volumes a 1-Lipschitz critic's Wasserstein estimate legitimately
reaches the hundreds, so that line reads BAD for every run here; judge
training by the held-out lines instead.
