# brain evaluation

11 held-out volumes; 105 training volumes.

| model | val MAE | val in-body MAE | val PSNR | val in-body SSIM | train PSNR | train-val gap (dB) |
|---|---|---|---|---|---|---|
| mean training volume | 0.0377 | 0.0995 | 20.90 | 0.3274 | | |
| nearest training volume | 0.0260 | 0.1018 | 21.29 | 0.3196 | | |
| ep50 (epoch 50) | 0.0929 | 0.1001 | 18.67 | 0.2995 | 18.40 | -0.27 |
| ep100 (epoch 100) | 0.0300 | 0.0943 | 22.76 | 0.3403 | 23.16 | +0.41 |
| ep150 (epoch 150) | 0.0256 | 0.0962 | 22.63 | 0.3293 | 24.30 | +1.67 |
| ep200 (epoch 200) | 0.0240 | 0.0919 | 22.59 | 0.3514 | 25.04 | +2.45 |
| ep250 (epoch 250) | 0.0226 | 0.0870 | 22.90 | 0.3756 | 25.77 | +2.87 |
| ep300 (epoch 300) | 0.0221 | 0.0851 | 22.98 | 0.3896 | 26.14 | +3.16 |
| ep350 (epoch 350) | 0.0218 | 0.0841 | 23.01 | 0.3979 | 26.40 | +3.40 |
| ep400 (epoch 400) | 0.0216 | 0.0835 | 23.02 | 0.4032 | 26.62 | +3.60 |
| best (epoch 400) | 0.0214 | 0.0828 | 23.07 | 0.4066 | 26.71 | +3.64 |
| latest (epoch 400) | 0.0216 | 0.0835 | 23.02 | 0.4032 | 26.62 | +3.60 |

Selected checkpoint: **best**. Beats nearest-training-volume retrieval on 100% of held-out subjects (in-body SSIM) and 100% (in-body MAE); beats the mean volume on 91% (in-body MAE).

| samples G(0.5n+0.5E(x)) | hist W1 vs val | MMD^2 vs val | diversity | mean NN distance to train |
|---|---|---|---|---|
| generated | 0.0052 | -0.0453 | 0.0365 | 0.0208 |
| real training volumes (reference) | 0.0105 | -0.0140 | 0.0497 | 0 |
| real held-out volumes | 0 | - | 0.0466 | 0.0260 |
