# Generator `G` (`Generator3D`)

Maps a 200-dimensional latent vector to a 128³ volume in [-1, 1].

| stage | layer | output |
|---|---|---|
| input | latent `z` | 200 |
| `fc` | Linear 200 → 256·4³ | reshaped to 256 × 4 × 4 × 4 |
| `net.0` | ConvTranspose3d 256→128, k4 s2 p1, InstanceNorm3d (affine), ReLU | 128 × 8³ |
| `net.1` | ConvTranspose3d 128→64, same block | 64 × 16³ |
| `net.2` | ConvTranspose3d 64→32 | 32 × 32³ |
| `net.3` | ConvTranspose3d 32→16 | 16 × 64³ |
| `net.4` | ConvTranspose3d 16→1, no norm, tanh | 1 × 128³ |

6,079,969 parameters, of which 3,293,184 are in the first linear layer
(200 × 16,384 weights plus 16,384 biases). `base_ch` (default 256) sets the widths;
changing it makes existing checkpoints unloadable.

## How it is used

The generator is evaluated twice per training step (see
[training_objective](training_objective.md)):

- on `Z = 0.5·noise + 0.5·E(x)` to produce the volume the three critics judge;
- on `E(x)` alone to produce the reconstruction `G(E(x))` that the
  reconstruction loss compares with `x`.

Sampling is therefore data-guided. `G(randn)` alone is out of distribution:
encoder codes have per-dimension means near ±1 and norms of 22–24 (liver and
spine) against 14.1 for N(0, I), and the MMD² of `G(randn)` to held-out data
is 3–50 times that of data-guided samples (training journal, 2026-10-02).
`dggan3d.data_guided_sample(G, E, x)` implements the correct sampler.

## Known property

The 200-number code is a hard limit on patient-specific detail: the held-out
liver reconstruction has an in-body MAE of 57 HU even for the best run
(`results/r2/liver_adam`), which bounds how small a synthesis failure Q*-G
can localize on this generator.
