# Adaptive encoder (`AdaptiveEncoder3D`)

The same stride-2 3D convolution stack as `Encoder3D`, capped at 128 channels
and squeezed to 32 channels by a 1×1×1 convolution before the linear layer.

| stage | layer | output |
|---|---|---|
| `net.0`–`net.4` | Conv3d blocks 1→16→32→64→128→128, k4 s2 p1, InstanceNorm3d, LeakyReLU | 128 × 4³ |
| `net.5`, `net.6` | Conv3d 128→32, k1, LeakyReLU | 32 × 4³ |
| `fc` | flatten, Linear 2,048 → 200 | 200 |

2,152,392 parameters against 6,064,296 for `Encoder3D`. Of the 3.91 M
difference, 2.87 M is in the final linear layer (2,048 inputs instead of
16,384: 409,800 parameters instead of 3,277,000), the part of the original
encoder that can memorise individual training subjects; the rest comes from
capping the last convolution at 128 channels.
Used together with the adaptive generator (`--arch adaptive`).
