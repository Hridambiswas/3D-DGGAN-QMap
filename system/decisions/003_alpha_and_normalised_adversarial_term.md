# 003 — α = 3 with a scale-normalised adversarial term

**Context.** The base paper writes `L_G = −E[D(fake)] + α·L_recon` but does
not publish α.

**Evidence.**
- α = 1: reconstruction did not learn; 1 − SSIM rose towards 1 (trial on 28
  volumes, 2026-09-16).
- α = 10 without normalisation: reconstruction learned at first, but the raw
  adversarial term grew from ~1 to ~90 by epoch 50 against α·L_recon ≈ 13, and
  held-out MAE moved backwards (0.4484 → 0.4635).

**Decision.** Divide the adversarial term by a running mean of its own
magnitude (`--adv_norm 1`) and use α = 3, which gives about 4 : 1 in favour of
reconstruction whatever the critics' scale.

**Consequence.** α keeps a fixed meaning over training; the published runs
all use α = 3 with normalisation. The revised manuscript states α and the
normalisation explicitly.
