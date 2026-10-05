# brain evaluation

11 held-out volumes; 52 training volumes.

| model | val MAE | val in-body MAE | val PSNR | val in-body SSIM | train PSNR | train-val gap (dB) |
|---|---|---|---|---|---|---|
| mean training volume | 0.0391 | 0.1052 | 20.71 | 0.3057 | | |
| nearest training volume | 0.0262 | 0.1018 | 21.34 | 0.3177 | | |
| ep50 (epoch 50) | 0.1637 | 0.0953 | 14.78 | 0.2124 | 14.67 | -0.10 |
| ep100 (epoch 100) | 0.0731 | 0.1034 | 20.09 | 0.2870 | 20.28 | +0.18 |
| ep150 (epoch 150) | 0.0384 | 0.0950 | 22.11 | 0.3446 | 23.21 | +1.10 |
| ep200 (epoch 200) | 0.0284 | 0.0896 | 22.66 | 0.3770 | 24.61 | +1.95 |
| ep250 (epoch 250) | 0.0254 | 0.0886 | 22.65 | 0.3786 | 25.35 | +2.70 |
| ep300 (epoch 300) | 0.0243 | 0.0884 | 22.58 | 0.3771 | 25.81 | +3.24 |
| ep350 (epoch 350) | 0.0239 | 0.0883 | 22.51 | 0.3763 | 26.18 | +3.67 |
| ep400 (epoch 400) | 0.0237 | 0.0884 | 22.47 | 0.3769 | 26.50 | +4.03 |
| best (epoch 231) | 0.0262 | 0.0889 | 22.68 | 0.3792 | 25.11 | +2.44 |
| latest (epoch 400) | 0.0237 | 0.0884 | 22.47 | 0.3769 | 26.50 | +4.03 |

Selected checkpoint: **best**. Beats nearest-training-volume retrieval on 100% of held-out subjects (in-body SSIM) and 82% (in-body MAE); beats the mean volume on 91% (in-body MAE).

| samples G(0.5n+0.5E(x)) | hist W1 vs val | MMD^2 vs val | diversity | mean NN distance to train |
|---|---|---|---|---|
| generated | 0.0042 | -0.0376 | 0.0400 | 0.0273 |
| real training volumes (reference) | 0.0060 | 0.0001 | 0.0524 | 0 |
| real held-out volumes | 0 | - | 0.0466 | 0.0262 |
