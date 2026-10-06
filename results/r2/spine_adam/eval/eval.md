# spine evaluation

117 held-out volumes; 600 training volumes.

| model | val MAE | val in-body MAE | val PSNR | val in-body SSIM | train PSNR | train-val gap (dB) |
|---|---|---|---|---|---|---|
| mean training volume | 0.0592 | 0.0808 | 21.40 | 0.2766 | | |
| nearest training volume | 0.0411 | 0.0870 | 21.53 | 0.2491 | | |
| ep50 (epoch 50) | 0.0336 | 0.0709 | 23.35 | 0.3463 | 25.77 | +2.42 |
| ep100 (epoch 100) | 0.0338 | 0.0712 | 23.30 | 0.3496 | 26.57 | +3.27 |
| ep150 (epoch 150) | 0.0339 | 0.0714 | 23.25 | 0.3495 | 26.98 | +3.74 |
| ep200 (epoch 200) | 0.0341 | 0.0717 | 23.21 | 0.3489 | 27.23 | +4.02 |
| ep250 (epoch 250) | 0.0342 | 0.0719 | 23.18 | 0.3483 | 27.40 | +4.22 |
| best (epoch 81) | 0.0342 | 0.0707 | 23.27 | 0.3548 | 26.12 | +2.85 |
| latest (epoch 250) | 0.0342 | 0.0719 | 23.18 | 0.3483 | 27.40 | +4.22 |

Selected checkpoint: **best**. Beats nearest-training-volume retrieval on 97% of held-out subjects (in-body SSIM) and 97% (in-body MAE); beats the mean volume on 80% (in-body MAE).

| samples G(0.5n+0.5E(x)) | hist W1 vs val | MMD^2 vs val | diversity | mean NN distance to train |
|---|---|---|---|---|
| generated | 0.0110 | 0.0102 | 0.0690 | 0.0376 |
| real training volumes (reference) | 0.0049 | -0.0002 | 0.0725 | 0 |
| real held-out volumes | 0 | - | 0.0719 | 0.0411 |
