# 007 — Held-out validation, weight averaging and a best checkpoint

**Context.** The first runs saved checkpoints every 50 epochs but never
looked at held-out data during training.

**Evidence.** The first 400-epoch runs plateaued on held-out data at epoch
200–300 while training metrics kept improving (train–validation PSNR gap
5.4 dB for liver); the liver model barely beat the mean training volume.

**Decision.** Every 500 steps, `train.py` scores reconstruction on up to 24
held-out volumes (3D SSIM over the body, FP32), for both the raw weights and
an exponential moving average (decay 0.999), and keeps the better one as
`<organ>_best.pt`, along with the mean-training-volume baseline in the log.

**Consequence.** A run can be stopped at any time with the model to use on
disk. The selected liver Adam model is from epoch 172 of 400. Caveat: brain
has only 11 held-out volumes, so its best checkpoint is selected on the same
volumes it is scored on.
