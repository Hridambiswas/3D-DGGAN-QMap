# liver evaluation

83 held-out volumes; 783 training volumes.

| model | val MAE | val in-body MAE | val PSNR | val in-body SSIM | train PSNR | train-val gap (dB) |
|---|---|---|---|---|---|---|
| mean training volume | 0.1899 | 0.2102 | 12.30 | 0.1316 | | |
| nearest training volume | 0.1584 | 0.2326 | 11.83 | 0.1205 | | |
| ep50 (epoch 50) | 0.1291 | 0.1962 | 13.59 | 0.1632 | 15.29 | +1.70 |
| ep100 (epoch 100) | 0.1218 | 0.1871 | 13.90 | 0.1867 | 16.14 | +2.24 |
| ep150 (epoch 150) | 0.1200 | 0.1844 | 14.00 | 0.1965 | 16.78 | +2.78 |
| ep200 (epoch 200) | 0.1198 | 0.1840 | 14.00 | 0.2007 | 17.17 | +3.17 |
| ep250 (epoch 250) | 0.1200 | 0.1842 | 13.98 | 0.2019 | 17.48 | +3.49 |
| ep300 (epoch 300) | 0.1204 | 0.1847 | 13.95 | 0.2021 | 17.72 | +3.77 |
| ep350 (epoch 350) | 0.1206 | 0.1851 | 13.93 | 0.2019 | 17.92 | +3.98 |
| ep400 (epoch 400) | 0.1208 | 0.1853 | 13.92 | 0.2019 | 18.08 | +4.16 |
| best (epoch 262) | 0.1203 | 0.1827 | 13.98 | 0.2071 | 17.45 | +3.47 |
| latest (epoch 400) | 0.1208 | 0.1853 | 13.92 | 0.2019 | 18.08 | +4.16 |

Selected checkpoint: **best**. Beats nearest-training-volume retrieval on 100% of held-out subjects (in-body SSIM) and 100% (in-body MAE); beats the mean volume on 86% (in-body MAE).

| samples G(0.5n+0.5E(x)) | hist W1 vs val | MMD^2 vs val | diversity | mean NN distance to train |
|---|---|---|---|---|
| generated | 0.0128 | -0.0017 | 0.2110 | 0.1388 |
| real training volumes (reference) | 0.0288 | 0.0044 | 0.2292 | 0 |
| real held-out volumes | 0 | - | 0.2346 | 0.1584 |
