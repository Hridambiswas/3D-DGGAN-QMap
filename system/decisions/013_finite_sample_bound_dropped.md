# 013 — The finite-sample bound (M4) is dropped as a component

**Context.** The first manuscript tested a one-sided upper confidence bound
`Q⁺ = tanh(atanh Q + z₁₋α / √(n_eff − 3))` instead of Q, conservative where the
window is truncated, and reported it as an "honest negative": no measurable
effect.

**Evidence.**
- Structural: `n_eff` depends only on the mask and σ, so the shift is the
  same fixed, increasing transform at each voxel for every null draw and for
  the assessed volume. A per-voxel standardisation cancels any such transform
  to first order (Proposition 2 of the revision).
- Measured: the correlation between z with and without the bound was
  0.99998 over 300 liver test volumes.

**Decision.** Q\* standardises Q itself; the bound appears in the revision as
Proposition 2 with this explanation, not as a contribution.

**Consequence.** One fewer component, and a general warning for similar
methods: effective-sample-size corrections need a null pooled across voxels
to matter.
