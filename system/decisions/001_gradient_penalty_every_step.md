# 001 — Gradient penalty on every critic step

**Context.** WGAN-GP keeps the critic 1-Lipschitz only through the gradient
penalty. To save memory on the laptop, the penalty was applied on every
fourth critic step.

**Evidence.** In an 8-epoch trial on 28 liver volumes the critic loss fell
from +5.28 to −12.70 in 55 steps while the adversarial term climbed from
+0.33 to +8.26: the critic was diverging (training journal, 2026-09-16).

**Decision.** `--gp_every 1`: penalise on every critic step. The flag
remains, documented as "must be 1".

**Consequence.** About 30% more time per critic step; the critic no longer
diverges early.
