# Cluster failure — Eklund, Nichols, Knutsson, PNAS 113(28):7900–7905, 2016

**Finding.** Applying common fMRI software to resting-state data analysed as
if it were a task experiment (so no true effect exists), parametric
cluster-wise inference produced family-wise error rates far above the
nominal 5% for many settings, because the spatial autocorrelation assumed by
the parametric (random-field) model did not hold; the nonparametric
permutation test stayed close to nominal.

**Why it is cited.** It is the canonical warning that a cluster threshold
derived from distributional assumptions can fail badly while looking
principled. This project measured a milder instance in voxel-wise quality
maps: normal-theory p-values were anti-conservative (1.26× and 1.82× the
nominal rate at p < 0.01 and 0.001 over 30 livers), and the threshold learned
from 6 null maps reported a false cluster in 8.3% of lesion-free liver volumes
(40% on one subject). The revised rule is the permutation-style alternative
that paper recommends.
