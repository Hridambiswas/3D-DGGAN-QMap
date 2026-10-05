# Losses (`losses.py`)

## Gradient penalty

`gradient_penalty(D, real, fake)`: WGAN-GP (Gulrajani et al., 2017). For a
random interpolate `x̂ = ε·real + (1 − ε)·fake`, ε ~ U(0, 1) per sample, the
penalty is `E[(‖∇ D(x̂)‖₂ − 1)²]`. Applied to all three critics on every
critic step with weight λ = 10 (`--gp 10`), averaged over the three.

## Reconstruction loss

`recon_loss(real, dec, stride=8, axis)` on the reconstruction `dec = G(E(x))`:

| term | definition |
|---|---|
| `L_dist` | mean absolute error between `x` and `G(E(x))` (in [-1, 1] units) |
| `L_sim` | 1 − mean 2D SSIM over every 8th slice along `axis` (11-voxel uniform window, C1 = 0.01², C2 = 0.03²) |
| `L_cont` | absolute difference between the mean absolute inter-slice change of `x` and that of `G(E(x))` along `axis` |

`L_recon = L_dist + L_sim + L_cont`, unweighted, as in the base paper. The
weight between reconstruction and adversarial terms is `α` (see
[training_objective](training_objective.md)).

## 3D SSIM for validation

`ssim3d(a, b, sigma=2.0)` returns the voxel-wise 3D SSIM map with a Gaussian
window (σ = 2 voxels, about 3–4 mm in the 128³ frames). It is used for
held-out validation and model selection, never as a training loss. It runs
with TF32 disabled: the variances are differences of nearly equal numbers
(E[x²] − μ²), and TF32 convolutions made the same mean-volume baseline score
0.136–0.141 in four processes; in FP32 the result is reproducible.
