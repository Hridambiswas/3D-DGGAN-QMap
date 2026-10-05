# Training objective

One training step (`training/train.py`), batch `B = 4`:

1. **Critic, twice** (`--n_critic 2`). With `z = 0.5·n + 0.5·E(x)` and
   `fake = G(z)` (no gradient to G or E):

   `d = ⅓ Σ_k [D_k(fake) − D_k(real)] + λ · ⅓ Σ_k GP_k`

   over k ∈ {vol, slab, slice}, slabs and slices drawn along the axial axis.
2. **Generator and encoder, once.** `fake = G(0.5·n + 0.5·E(x))`,
   `dec = G(E(x))`,

   `adv = −⅓ Σ_k D_k(fake)`,  `L_G = w_adv · adv / ā + α · L_recon(x, dec)`

   where `ā` is a running mean (decay 0.99) of `|adv|` and α = 3.
3. **Weight averaging.** An exponential moving average of G and E
   (decay 0.999, with warm-up) is kept alongside the raw weights; validation
   scores both and the better one becomes `<organ>_best.pt`.

## Why the normalised adversarial term

The base paper writes `L_G = −E[D(fake)] + α·L_recon` but never publishes α.
A WGAN critic's output has no fixed scale and grows as the critics sharpen:
on the laptop run `adv` went from about 1 at epoch 0 to about 90 by epoch 50,
against `α·L_recon ≈ 13`, so the generator was optimising roughly 7 : 1 for
the critics and held-out MAE moved backwards (0.4484 → 0.4635). Dividing by
the running mean keeps the adversarial term at unit scale, so α keeps a
fixed meaning; α = 3 gives about 4 : 1 in favour of reconstruction.

## Optimisers compared in round r2

| | Adam (paper's Table III) | RMSprop (base paper) |
|---|---|---|
| G / critics / E | 1e-4 / 4e-4 / 1e-5, β = (0, 0.9) | 2e-5 / 2e-5 / 2e-6 |
| liver, best held-out SSIM | **0.225** (epoch 172) | 0.207 (epoch 262) |
| brain, best held-out SSIM | 0.401 (epoch 327) | **0.407** (epoch 400, still rising) |

Held-out numbers are from `evaluation/evaluate.py` on all held-out patients
(`results/r2/*/eval`).
