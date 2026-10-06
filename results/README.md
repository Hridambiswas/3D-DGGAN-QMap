# results — every finished training run

Each run folder holds the loss history (one row per 25 steps), the console
log, the validation history (round r2 only) and the held-out evaluation from
`evaluation/evaluate.py` on **all** held-out patients of the organ.

| folder | run | data | slicing | optimiser | best held-out SSIM (epoch) |
|---|---|---|---|---|---|
| `v0_laptop_liver/` | laptop, CPU | liver, 140 | sagittal | RMSprop | stopped at epoch 58 |
| `v1/liver/` | first GPU run | liver, 140 | sagittal | RMSprop | 0.143 (400) |
| `v1/spine/` | first GPU run | spine, 128 | sagittal | RMSprop | 0.272 (400) |
| `v1/brain/` | first GPU run | brain, 105 | sagittal | RMSprop | 0.375 (400) |
| `r2/liver_adam/` | round r2 | liver, 783 | axial | Adam | **0.225** (172) |
| `r2/liver_rmsprop/` | round r2 | liver, 783 | axial | RMSprop | 0.207 (262) |
| `r2/brain_adam/` | round r2 | brain, 105 | axial | Adam | 0.401 (327) |
| `r2/brain_rmsprop/` | round r2 | brain, 105 | axial | RMSprop | **0.407** (400) |
| `r2/brain_rmsprop_half/` | round r2, for Q\*-G | brain, 52 of 105 | axial | RMSprop | 0.379 (231) |
| `r2/spine_adam/` | round r2 | spine, 600 of 1019 | axial | Adam | **0.355** (81) |

Baselines that need no training (all held-out patients):

| organ | mean training volume | nearest training volume |
|---|---|---|
| liver | 0.128 | 0.106 |
| spine | 0.273 | 0.227 |
| brain | 0.327 | 0.320 |
| brain, 52 training volumes | 0.306 | 0.318 |

The first spine run does not beat the mean volume; the r2 spine run (Adam,
600 of 1019 volumes, 250 epochs, 11.4 h) does, and beats nearest-volume
retrieval on 97% of the 117 held-out spines. The half-data
brain generator leaves 53 training brains unseen, so that Q\*-G has 64
unseen patients; it beats nearest-volume retrieval on all 11 held-out brains.
Brain checkpoints are selected on the same 11 held-out brains they are
scored on, so brain numbers are optimistic.

## Files in each folder

| file | content |
|---|---|
| `history.json` | critic loss `d`, adversarial term, `L_dist`, `L_sim`, `L_cont`, sample SD, learning-rate scale, elapsed hours |
| `validation.json` | per validation: held-out SSIM, in-body MAE, PSNR and MMD² for raw and EMA weights |
| `train.log` | full console log of every launch |
| `eval/eval.json`, `eval/eval.md` | every checkpoint on all held-out and 48 training volumes; baselines; sample realism and copying check |
| `eval/recon.png` | held-out reconstructions in three planes |
| `eval/samples.png` | data-guided samples next to real held-out volumes |
