# 009 — Adam and RMSprop compared, not assumed

**Context.** The first manuscript contradicted itself: its Table III and
Sec. IV-A stated Adam (β = (0, 0.9), learning rates 1e-4 / 4e-4), while its
Fig. 4, drawn from the code, showed RMSprop at 2e-5, which is what had been
run.

**Decision.** Round r2 trained liver and brain with both optimisers,
otherwise identical (axial, α = 3, EMA, validation), and let held-out
reconstruction decide.

**Evidence (all held-out patients, `results/r2/*/eval`).**

| | Adam | RMSprop |
|---|---|---|
| liver held-out SSIM | **0.225** | 0.207 |
| brain held-out SSIM | 0.401 | **0.407** (still rising at epoch 400) |

**Consequence.** Adam for liver and spine; RMSprop for brain. The revised
manuscript describes exactly the optimiser each published model used.
