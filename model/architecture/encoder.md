# Encoder `E` (`Encoder3D`)

Maps a 128³ volume in [-1, 1] to the 200-dimensional reference code that
guides the generator.

| stage | layer | output |
|---|---|---|
| input | volume | 1 × 128³ |
| `net.0` | Conv3d 1→16, k4 s2 p1, InstanceNorm3d (affine), LeakyReLU 0.2 | 16 × 64³ |
| `net.1` | Conv3d 16→32 | 32 × 32³ |
| `net.2` | Conv3d 32→64 | 64 × 16³ |
| `net.3` | Conv3d 64→128 | 128 × 8³ |
| `net.4` | Conv3d 128→256 | 256 × 4³ |
| `fc` | flatten, Linear 16,384 → 200 | 200 |

6,064,296 parameters; the final linear layer holds 3,277,000 of them, which is
where the encoder can memorise training subjects (the adaptive encoder
squeezes channels before it for that reason, see
[adaptive_encoder](adaptive_encoder.md)).

The encoder is trained jointly with the generator through the reconstruction
loss and the adversarial term on `G(0.5·noise + 0.5·E(x))`, with its own
learning rate (`--lr_e`, ten times lower than the generator's).
