# 010 — SSIM computed in full FP32

**Context.** SSIM's variances are differences of nearly equal numbers,
E[x²] − μ². Ampere GPUs run convolutions in TF32 by default.

**Evidence.** The same quantity, held-out SSIM of the mean training volume,
came out 0.136–0.141 in four processes with TF32 convolutions.

**Decision.** `losses.ssim3d` and `qstar.blur` switch TF32 off around their
convolutions.

**Consequence.** Validation scores and every Q\* statistic are reproducible
across processes. The brain evaluation written before this fix was
regenerated (the old report is kept locally as `eval_2026-10-02_tf32`).
