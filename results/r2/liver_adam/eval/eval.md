# liver evaluation

83 held-out volumes; 783 training volumes.

| model | val MAE | val in-body MAE | val PSNR | val in-body SSIM | train PSNR | train-val gap (dB) |
|---|---|---|---|---|---|---|
| mean training volume | 0.1899 | 0.2102 | 12.30 | 0.1316 | | |
| nearest training volume | 0.1584 | 0.2326 | 11.83 | 0.1205 | | |
| ep50 (epoch 50) | 0.1173 | 0.1784 | 14.13 | 0.2148 | 17.00 | +2.87 |
| ep100 (epoch 100) | 0.1177 | 0.1784 | 14.09 | 0.2193 | 18.02 | +3.92 |
| ep150 (epoch 150) | 0.1183 | 0.1787 | 14.05 | 0.2210 | 18.45 | +4.40 |
| ep200 (epoch 200) | 0.1186 | 0.1788 | 14.03 | 0.2219 | 18.72 | +4.69 |
| ep250 (epoch 250) | 0.1189 | 0.1790 | 14.02 | 0.2218 | 18.90 | +4.89 |
| ep300 (epoch 300) | 0.1192 | 0.1791 | 14.01 | 0.2215 | 19.04 | +5.03 |
| ep350 (epoch 350) | 0.1194 | 0.1793 | 13.99 | 0.2213 | 19.14 | +5.15 |
| ep400 (epoch 400) | 0.1196 | 0.1795 | 13.98 | 0.2209 | 19.24 | +5.26 |
| best (epoch 172) | 0.1191 | 0.1779 | 14.01 | 0.2249 | 18.37 | +4.35 |
| latest (epoch 400) | 0.1196 | 0.1795 | 13.98 | 0.2209 | 19.24 | +5.26 |

Selected checkpoint: **best**. Beats nearest-training-volume retrieval on 100% of held-out subjects (in-body SSIM) and 100% (in-body MAE); beats the mean volume on 90% (in-body MAE).

| samples G(0.5n+0.5E(x)) | hist W1 vs val | MMD^2 vs val | diversity | mean NN distance to train |
|---|---|---|---|---|
| generated | 0.0094 | -0.0054 | 0.2199 | 0.1401 |
| real training volumes (reference) | 0.0288 | 0.0044 | 0.2292 | 0 |
| real held-out volumes | 0 | - | 0.2346 | 0.1584 |
