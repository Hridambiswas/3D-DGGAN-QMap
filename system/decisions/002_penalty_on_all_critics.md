# 002 — Gradient penalty on all three critics

**Context.** The base method applies the gradient penalty to the volume
critic; the slab and slice critics are 2D networks that see slabs and slices
of the same volumes.

**Evidence.** With the penalty on `D_vol` alone, the critic loss reached −252
and the adversarial term +135 by epoch 22 of the laptop run while
reconstruction was still improving: the two unconstrained 2D critics were
running away (training journal, 2026-09-17 to 09-18).

**Decision.** `--gp_all 1`: penalise every critic on every critic step and
average the three penalties.

**Consequence.** All later runs keep bounded critic losses (for example
−167 at the end of r2 liver Adam, −30 for r2 brain Adam).
