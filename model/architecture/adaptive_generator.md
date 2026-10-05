# Adaptive generator (`AdaptiveGenerator3D`)

An alternative generator with the same 200-dimensional interface, so the
training loop, the critics and Q* need no change. 3,385,698 parameters
(about half of `Generator3D`).

Design:

- **Two routes for the code.** A linear layer lays out the 4³ seed (where
  things are), and a two-layer mapping MLP produces a style vector `w`
  (256-d) that modulates every block through adaptive instance norm (what
  they look like at each scale).
- **Resize-then-convolve upsampling.** Each upsampling block reduces channels
  with a 1×1×1 convolution, upsamples trilinearly and applies a 3×3×3
  convolution, AdaIN and LeakyReLU. No transposed convolutions, so no
  checkerboard artefacts.
- **Multi-scale output.** Heads at 32³ and 64³, and a sub-pixel head that
  emits the eight sub-voxels of each 64³ voxel (ICNR-initialised, so it starts
  as a smooth upsampler), are summed after upsampling: coarse anatomy is
  learned first and finer stages add residual detail. No multi-channel 128³
  tensor is ever materialised, which keeps 128³ output affordable.

| block | resolution | channels |
|---|---|---|
| seed | 4³ | 128 |
| blocks 0–1 | 4³ → 8³ | 128 → 96 |
| blocks 2–3 | 8³ → 16³ | 96 → 64 |
| blocks 4–6 | 16³ → 32³ | 64 → 48 (head32) |
| block 7 | 32³ → 64³ | 48 → 24 (head64) |
| sub-pixel head | 64³ → 128³ | 24 → 1 |

Selected with `--arch adaptive`; the architecture is stored in every
checkpoint, and `train.py` refuses to resume a run with a different one.
It passed functional tests (training, validation, resume) but no long run has
been made with it.
