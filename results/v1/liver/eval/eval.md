# liver evaluation

83 held-out volumes; 140 training volumes.

| model | val MAE | val in-body MAE | val PSNR | val in-body SSIM | train PSNR | train-val gap (dB) |
|---|---|---|---|---|---|---|
| mean training volume | 0.1907 | 0.2125 | 12.22 | 0.1282 | | |
| nearest training volume | 0.1669 | 0.2444 | 11.44 | 0.1055 | | |
| ep50 (epoch 50) | 0.1623 | 0.2203 | 12.14 | 0.1188 | 13.70 | +1.57 |
| ep100 (epoch 100) | 0.1517 | 0.2200 | 12.37 | 0.1209 | 14.56 | +2.19 |
| ep150 (epoch 150) | 0.1471 | 0.2151 | 12.56 | 0.1294 | 15.48 | +2.92 |
| ep200 (epoch 200) | 0.1443 | 0.2113 | 12.70 | 0.1366 | 16.40 | +3.70 |
| ep250 (epoch 250) | 0.1438 | 0.2104 | 12.72 | 0.1383 | 17.06 | +4.34 |
| ep300 (epoch 300) | 0.1430 | 0.2092 | 12.76 | 0.1405 | 17.60 | +4.84 |
| ep350 (epoch 350) | 0.1446 | 0.2093 | 12.68 | 0.1411 | 17.82 | +5.15 |
| ep400 (epoch 400) | 0.1442 | 0.2088 | 12.71 | 0.1433 | 18.22 | +5.51 |
| latest (epoch 400) | 0.1442 | 0.2088 | 12.71 | 0.1433 | 18.22 | +5.51 |

Selected checkpoint: **latest**. Beats nearest-training-volume retrieval on 94% of held-out subjects (in-body SSIM) and 96% (in-body MAE); beats the mean volume on 53% (in-body MAE).

| samples G(0.5n+0.5E(x)) | hist W1 vs val | MMD^2 vs val | diversity | mean NN distance to train |
|---|---|---|---|---|
| generated | 0.0144 | 0.0363 | 0.1721 | 0.1293 |
| real training volumes (reference) | 0.0201 | 0.0091 | 0.2211 | 0 |
| real held-out volumes | 0 | - | 0.2346 | 0.1669 |
