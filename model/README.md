# model — 3D-DGGAN networks and losses

`dggan3d.py` holds every network; `losses.py` the WGAN-GP penalty, the
reconstruction loss and the FP32 3D SSIM used for validation. Class and
attribute names are kept from the original training code, so every
checkpoint in `weights/` and in the runs loads unchanged.

```mermaid
flowchart LR
    X["real volume x<br/>1×128³ in [-1, 1]"] --> E["Encoder E<br/>5 × Conv3d + Linear"]
    E -->|"code E(x) ∈ ℝ²⁰⁰"| MIX(("Z = 0.5·noise + 0.5·E(x)"))
    N["noise ~ N(0, I)"] --> MIX
    MIX --> G["Generator G<br/>Linear + 5 × ConvTranspose3d"]
    E -->|"E(x) alone"| G2["G (same weights)"]
    G -->|"fake G(Z)"| DV["D_vol<br/>whole volume"]
    G -->|"axial slab of s slices"| DS["D_slab<br/>4 × Conv2d"]
    G -->|"axial slice + 2 neighbours"| DSL["D_slice<br/>4 × Conv2d"]
    G2 -->|"reconstruction G(E(x))"| REC["L_recon = L1 + (1 − SSIM₂D) + L_cont"]
    X --> DV & DS & DSL & REC
```

| network | file / class | parameters | input → output | doc |
|---|---|---:|---|---|
| generator | `Generator3D` | 6,079,969 | ℝ²⁰⁰ → 1×128³ | [generator](architecture/generator.md) |
| encoder | `Encoder3D` | 6,064,296 | 1×128³ → ℝ²⁰⁰ | [encoder](architecture/encoder.md) |
| volume critic | `VolumeDiscriminator` | 2,803,665 | 1×128³ → ℝ | [critic_volume](architecture/critic_volume.md) |
| slab critic | `SlabDiscriminator` | 703,649 (s = 28), 698,529 (s = 18) | s×128² → ℝ | [critic_slab](architecture/critic_slab.md) |
| slice critic | `SliceDiscriminator` | 690,849 | 3×128² → ℝ | [critic_slice](architecture/critic_slice.md) |
| adaptive generator | `AdaptiveGenerator3D` | 3,385,698 | ℝ²⁰⁰ → 1×128³ | [adaptive_generator](architecture/adaptive_generator.md) |
| adaptive encoder | `AdaptiveEncoder3D` | 2,152,392 | 1×128³ → ℝ²⁰⁰ | [adaptive_encoder](architecture/adaptive_encoder.md) |

Counts come from [`tools/count_parameters.py`](tools/count_parameters.py), which
also writes [`architecture/parameter_counts.csv`](architecture/parameter_counts.csv)
and the per-layer output shapes in [`architecture/layer_shapes.md`](architecture/layer_shapes.md).
The losses and the full generator objective are in
[`architecture/losses.md`](architecture/losses.md) and
[`architecture/training_objective.md`](architecture/training_objective.md).

All published weights are the `dggan` family; the adaptive family is
implemented and tested but has not been trained at length.

## Array layout

The volumes are TotalSegmentator RAS arrays: axis 0 left–right, axis 1
posterior–anterior, axis 2 inferior–superior. Axial slices are taken along
axis 2 (`AXIAL_AXIS`). The first training runs sliced along axis 0 (sagittal);
`LEGACY_AXIS` keeps them loadable and `train.py` refuses to resume a run with
a different axis.
