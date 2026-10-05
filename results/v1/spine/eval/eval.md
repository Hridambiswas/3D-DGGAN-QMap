# spine evaluation

117 held-out volumes; 128 training volumes.

| model | val MAE | val in-body MAE | val PSNR | val in-body SSIM | train PSNR | train-val gap (dB) |
|---|---|---|---|---|---|---|
| mean training volume | 0.0605 | 0.0805 | 21.26 | 0.2734 | | |
| nearest training volume | 0.0437 | 0.0904 | 21.23 | 0.2269 | | |
| ep50 (epoch 50) | 0.0655 | 0.0853 | 20.78 | 0.2259 | 21.79 | +1.00 |
| ep100 (epoch 100) | 0.0457 | 0.0875 | 21.92 | 0.2363 | 23.71 | +1.79 |
| ep150 (epoch 150) | 0.0433 | 0.0855 | 22.12 | 0.2494 | 24.43 | +2.31 |
| ep200 (epoch 200) | 0.0420 | 0.0833 | 22.30 | 0.2624 | 25.01 | +2.71 |
| ep250 (epoch 250) | 0.0417 | 0.0826 | 22.30 | 0.2667 | 25.35 | +3.04 |
| ep300 (epoch 300) | 0.0412 | 0.0821 | 22.38 | 0.2703 | 25.70 | +3.33 |
| ep350 (epoch 350) | 0.0416 | 0.0820 | 22.30 | 0.2711 | 25.84 | +3.54 |
| ep400 (epoch 400) | 0.0410 | 0.0818 | 22.40 | 0.2718 | 26.19 | +3.79 |
| latest (epoch 400) | 0.0410 | 0.0818 | 22.40 | 0.2718 | 26.19 | +3.79 |

Selected checkpoint: **latest**. Beats nearest-training-volume retrieval on 83% of held-out subjects (in-body SSIM) and 86% (in-body MAE); beats the mean volume on 45% (in-body MAE).

| samples G(0.5n+0.5E(x)) | hist W1 vs val | MMD^2 vs val | diversity | mean NN distance to train |
|---|---|---|---|---|
| generated | 0.0123 | 0.0415 | 0.0504 | 0.0342 |
| real training volumes (reference) | 0.0057 | 0.0131 | 0.0629 | 0 |
| real held-out volumes | 0 | - | 0.0719 | 0.0437 |
