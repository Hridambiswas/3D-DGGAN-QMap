# brain evaluation

11 held-out volumes; 105 training volumes.

| model | val MAE | val in-body MAE | val PSNR | val in-body SSIM | train PSNR | train-val gap (dB) |
|---|---|---|---|---|---|---|
| mean training volume | 0.0377 | 0.0995 | 20.90 | 0.3274 | | |
| nearest training volume | 0.0260 | 0.1018 | 21.29 | 0.3196 | | |
| ep50 (epoch 50) | 0.0780 | 0.1046 | 20.01 | 0.2965 | 20.08 | +0.07 |
| ep100 (epoch 100) | 0.0285 | 0.0944 | 22.55 | 0.3266 | 24.15 | +1.60 |
| ep150 (epoch 150) | 0.0252 | 0.0916 | 22.50 | 0.3173 | 25.24 | +2.73 |
| ep200 (epoch 200) | 0.0240 | 0.0888 | 22.53 | 0.3326 | 25.73 | +3.21 |
| ep250 (epoch 250) | 0.0232 | 0.0870 | 22.64 | 0.3580 | 25.99 | +3.35 |
| ep300 (epoch 300) | 0.0231 | 0.0860 | 22.54 | 0.3681 | 26.19 | +3.66 |
| ep350 (epoch 350) | 0.0229 | 0.0843 | 22.55 | 0.3706 | 26.37 | +3.82 |
| ep400 (epoch 400) | 0.0234 | 0.0867 | 22.41 | 0.3748 | 26.51 | +4.10 |
| latest (epoch 400) | 0.0234 | 0.0867 | 22.41 | 0.3748 | 26.51 | +4.10 |

Selected checkpoint: **latest**. Beats nearest-training-volume retrieval on 100% of held-out subjects (in-body SSIM) and 82% (in-body MAE); beats the mean volume on 91% (in-body MAE).

| samples G(0.5n+0.5E(x)) | hist W1 vs val | MMD^2 vs val | diversity | mean NN distance to train |
|---|---|---|---|---|
| generated | 0.0074 | -0.0322 | 0.0377 | 0.0230 |
| real training volumes (reference) | 0.0105 | -0.0140 | 0.0497 | 0 |
| real held-out volumes | 0 | - | 0.0466 | 0.0260 |
