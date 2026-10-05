# 004 — Preprocessing v2: cube in millimetres, fixed per-organ windows

**Context.** The first preprocessing resized each organ's bounding box
straight to 128³, applied one soft-tissue window to every organ, and
min-max rescaled each volume.

**Evidence (measured on the data, 2026-09-17).**

| defect | measurement |
|---|---|
| anisotropic squashing | bounding-box aspect ratios 1.04–2.38 (liver) and 1.59–5.64 (spine), each subject distorted by a different factor |
| clipped bone | the −160..240 HU window saturated 3.39% of spine voxels |
| per-volume rescaling | identical tissue mapped to different values depending on the rest of the crop |

**Decision.** Pad the bounding box to a cube in millimetres before
resampling; one fixed HU window per organ from pooled in-mask percentiles
(liver −100..220, spine −160..1240, brain −50..150); no per-volume rescaling;
deterministic 90/10 split by hashing the subject id.

**Consequence.** Spine saturation 3.39% → 0.01%; liver contrast 0.2527 →
0.2679; true scale recoverable from the per-subject `mm_per_voxel`. A fixed
280 mm field of view and a −200..1300 HU spine window were tried and
rejected (the liver filled too little of the cube; spine contrast fell from
0.276 to 0.091).
