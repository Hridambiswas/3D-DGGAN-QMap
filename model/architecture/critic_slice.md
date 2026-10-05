# Slice critic `D_slice` (`SliceDiscriminator`)

Scores one axial slice together with its two neighbours (3 input channels),
so it sees in-plane texture with a little through-plane context.

| stage | layer | output |
|---|---|---|
| input | slice and neighbours | 3 × 128 × 128 |
| `net.0` | Conv2d 3→32, k4 s2 p1, LeakyReLU 0.2 (no norm) | 32 × 64² |
| `net.1` | Conv2d 32→64, InstanceNorm2d, LeakyReLU | 64 × 32² |
| `net.2` | Conv2d 64→128 | 128 × 16² |
| `net.3` | Conv2d 128→256 | 256 × 8² |
| `net.4` | AdaptiveAvgPool2d(1) | 256 |
| `fc` | Linear 256 → 1 | 1 |

690,849 parameters. The slice index is drawn uniformly from 1..126 each step
(`dggan3d.sample_slice`).

Penalising only `D_vol` left this critic and the slab critic unconstrained:
the critic loss reached −252 with an adversarial term of +135 by epoch 22 of
the laptop run. Since then the gradient penalty is applied to all three
critics (`--gp_all 1`).
