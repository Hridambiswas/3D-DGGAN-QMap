# 011 — Empirical p-values and an order-statistic extent threshold

**Context.** The first manuscript referred z to a standard normal and set the
cluster-extent threshold to the 95th percentile of the largest cluster in 6
leave-one-out null maps (its Sec. V-D and Fig. 6).

**Evidence.**
- z built from N null draws is closer to √(1 + 1/N)·t than to N(0, 1); its
  normal-theory p-values were anti-conservative: 1.26× and 1.82× the nominal
  rate at p < 0.01 and 0.001 over 30 livers (the draft's own Table VI had
  1.37× and 2.05× on one subject).
- A threshold that guarantees α = 0.05 at finite sample needs at least 19
  null maps (Proposition 1 of the revision); 6 cannot.
- Measured on 300 lesion-free liver volumes, the published rule reported a
  false cluster in 8.3% [5.5, 12.1] of them; one subject (s0011, the draft's
  own) reached 40%.

**Decision.** p-values are ranks among the pooled leave-one-out null z
(Phipson & Smyth 2010); N = 39 null draws; the extent threshold is the
⌈(N+1)(1−α)⌉-th order statistic of the leave-one-out maps' largest clusters.

**Consequence.** Voxel-level exceedance 0.99× / 0.98×, and false-cluster rate
3.0% [1.4, 5.6] on the same 300 liver volumes. Stratifying the empirical
p-values by effective sample size also balances interior and border
(1.00× at the border).
