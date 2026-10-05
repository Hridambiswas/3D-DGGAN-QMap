# Permutation cluster-extent inference

**Nichols & Holmes, Hum. Brain Mapp. 15(1):1–25, 2002** — a primer on
nonparametric permutation tests for neuroimaging: threshold a statistic map at
a cluster-forming level, record the size of the largest cluster in each
permutation, and keep observed clusters larger than the (1 − α) quantile of
that maximum. The maximum statistic gives family-wise error control without
random-field assumptions.

**Hayasaka & Nichols, NeuroImage 20(4):2343–2356, 2003** — validates cluster
size inference, comparing random-field and permutation thresholds; the
permutation version holds its level where the random-field one depends on
smoothness assumptions.

**Worsley et al., Hum. Brain Mapp. 4:58–73, 1996** — random-field cluster
thresholds, which need assumptions about smoothness that a Monte-Carlo null
of a similarity map need not satisfy.

**How Q\* uses this.** Q\*'s null realisations are corrupted copies of the
reference (or, for Q\*-G, unseen patients) instead of relabelled subjects;
leave-one-out maps play the role of permutations. Clusters form at a fixed
level (p < 0.001), and the extent threshold is the ⌈(N+1)(1−α)⌉-th order
statistic of the leave-one-out maxima, the finite-sample form of the
permutation quantile. With N = 39, the guarantee is exactly 2/40 = 0.05.
