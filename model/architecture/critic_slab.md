# Slab critic `D_slab` (`SlabDiscriminator`)

Scores a slab of `s` adjacent axial slices, presented as `s` input channels
of a 2D network.

| stage | layer | output |
|---|---|---|
| input | slab | s × 128 × 128 |
| `net.0` | Conv2d s→32, k4 s2 p1, LeakyReLU 0.2 (no norm) | 32 × 64² |
| `net.1` | Conv2d 32→64, InstanceNorm2d, LeakyReLU | 64 × 32² |
| `net.2` | Conv2d 64→128 | 128 × 16² |
| `net.3` | Conv2d 128→256 | 256 × 8² |
| `net.4` | AdaptiveAvgPool2d(1) | 256 |
| `fc` | Linear 256 → 1 | 1 |

`s` is 28 for liver and spine and 18 for brain (the optimal slab depths of
the base paper); 703,649 and 698,529 parameters respectively. The slab start
is drawn uniformly at random each step (`dggan3d.sample_slab`), along the
axial axis for every run since round r2.

This is a 2D-convolution critic over slices-as-channels, as in the base
paper. (The first draft of our manuscript described it as 3D convolutions;
that was wrong and is corrected in the revision.)
