# 012 — Clusters formed at a fixed level, not by Benjamini-Hochberg

**Context.** The first manuscript formed clusters from the voxels that
survive the Benjamini–Hochberg (BH) procedure, then applied the extent
threshold.

**Evidence.**
- Under the null, BH almost never selects anything, so the largest null
  cluster is usually zero: the median learned threshold was **0 voxels** over
  30 livers. The extent step does nothing.
- With a lesion present, BH lowers its cut-off for every voxel, so small
  false clusters appear elsewhere. The draft's own Table VII kept clusters of
  1 voxel. In a test on one brain with a 10 mm lesion, BH-formed clusters
  produced 9 false clusters where the fixed-level rule produced none.

**Decision.** Form clusters at p < 10⁻³ (on the calibrated p-values), a level
that does not depend on the assessed map, and learn the extent threshold
from the leave-one-out maps formed the same way (Nichols & Holmes 2002;
Hayasaka & Nichols 2003). BH is kept only inside the two-stage detector,
where it refines the extent of clusters already found.

**Consequence.** The median learned threshold is about 268 voxels for liver
at σ = 4 mm; a lesion cannot loosen the threshold elsewhere.
