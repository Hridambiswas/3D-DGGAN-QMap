# Volume critic `D_vol` (`VolumeDiscriminator`)

Scores a whole 128³ volume (WGAN critic: an unbounded real number, not a
probability).

| stage | layer | output |
|---|---|---|
| input | volume | 1 × 128³ |
| `net.0` | Conv3d 1→16, k4 s2 p1, LeakyReLU 0.2 (no norm on the first layer) | 16 × 64³ |
| `net.1` | Conv3d 16→32, InstanceNorm3d, LeakyReLU | 32 × 32³ |
| `net.2` | Conv3d 32→64 | 64 × 16³ |
| `net.3` | Conv3d 64→128 | 128 × 8³ |
| `net.4` | Conv3d 128→256 | 256 × 4³ |
| `fc` | flatten, Linear 16,384 → 1 | 1 |

2,803,665 parameters. It judges global anatomy and proportions; the slab and
slice critics judge local continuity and texture.

Its gradient penalty is applied on every critic step (`--gp_every 1`).
Applying it every fourth step, a memory optimisation tried on the laptop, let
the critic loss diverge from +5.3 to −15.9 in 55 steps (training journal,
2026-09-16).
