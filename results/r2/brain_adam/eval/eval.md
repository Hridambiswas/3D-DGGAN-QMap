# brain evaluation

11 held-out volumes; 105 training volumes.

| model | val MAE | val in-body MAE | val PSNR | val in-body SSIM | train PSNR | train-val gap (dB) |
|---|---|---|---|---|---|---|
| mean training volume | 0.0377 | 0.0995 | 20.90 | 0.3274 | | |
| nearest training volume | 0.0260 | 0.1018 | 21.29 | 0.3196 | | |
| ep50 (epoch 50) | 0.0226 | 0.0874 | 23.14 | 0.3574 | 25.43 | +2.28 |
| ep100 (epoch 100) | 0.0222 | 0.0879 | 22.84 | 0.3732 | 26.61 | +3.77 |
| ep150 (epoch 150) | 0.0220 | 0.0872 | 22.79 | 0.3932 | 27.07 | +4.28 |
| ep200 (epoch 200) | 0.0220 | 0.0872 | 22.74 | 0.3977 | 27.34 | +4.60 |
| ep250 (epoch 250) | 0.0221 | 0.0875 | 22.69 | 0.3985 | 27.55 | +4.86 |
| ep300 (epoch 300) | 0.0221 | 0.0876 | 22.66 | 0.3993 | 27.71 | +5.05 |
| ep350 (epoch 350) | 0.0222 | 0.0878 | 22.62 | 0.3986 | 27.86 | +5.24 |
| ep400 (epoch 400) | 0.0224 | 0.0881 | 22.57 | 0.3976 | 28.00 | +5.43 |
| best (epoch 327) | 0.0222 | 0.0879 | 22.62 | 0.4013 | 27.70 | +5.07 |
| latest (epoch 400) | 0.0224 | 0.0881 | 22.57 | 0.3976 | 28.00 | +5.43 |

Selected checkpoint: **best**. Beats nearest-training-volume retrieval on 100% of held-out subjects (in-body SSIM) and 91% (in-body MAE); beats the mean volume on 82% (in-body MAE).

| samples G(0.5n+0.5E(x)) | hist W1 vs val | MMD^2 vs val | diversity | mean NN distance to train |
|---|---|---|---|---|
| generated | 0.0064 | -0.0358 | 0.0384 | 0.0201 |
| real training volumes (reference) | 0.0105 | -0.0140 | 0.0497 | 0 |
| real held-out volumes | 0 | - | 0.0466 | 0.0260 |
