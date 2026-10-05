# The Q\* computation

For a reference volume `V_ref`, an assessed volume `Ṽ`, the organ mask `R`
and the voxel spacing `s` (mm). Implementation: `qstar/qstar.py` (window,
matching, corruption, lesions) and `qstar/study_native.py` (null, p-values,
rules).

```mermaid
flowchart LR
    A["1. Window in mm<br/>Gaussian σ ∈ {2.5, 4, 6} mm<br/>renormalised inside R<br/>local SSIM Q(x)"] --> B["2. Tolerance<br/>Q_τ = max over |d| ≤ τ<br/>τ = 3 mm: 33 shifts<br/>d* refined by parabola"]
    B --> C["3. Null<br/>N = 39 draws of C(V_ref)<br/>z = (S − μ₀)/s₀<br/>39 leave-one-out maps"]
    C --> D["4. Calibrated set<br/>empirical p (Phipson-Smyth)<br/>clusters at p < 0.001<br/>c = 2nd largest of 39"]
    D --> E["5. Two stages<br/>locate at σ = 6 mm<br/>extent by BH at 2.5 mm<br/>inside 2-voxel dilation"]
```

| step | constant | value | why |
|---|---|---|---|
| window | σ | 2.5, 4, 6 mm | fine scale resolves extent, coarse scale detects faint anomalies |
| window | truncation | 3σ | Gaussian tails beyond 3σ are negligible |
| SSIM | C1, C2 | (0.01)², (0.03)² | Wang et al. 2004, L = 1 |
| tolerance | τ | 3 mm | larger than the 2 mm residual misregistration simulated |
| corruption C | blur | 1.2 mm (0.8 voxel) | mild smoothing of a synthesis |
| corruption C | noise | SD 0.02, smoothed 0.75 mm | texture noise |
| corruption C | warp | max 2 mm, smoothed 10 mm | residual misregistration (when used) |
| null | N | 39 | (N + 1)·α = 2, so c is the second-largest LOO cluster |
| null | s₀ smoothing | 2 voxels | stabilises a 39-sample variance; μ₀ is not smoothed |
| p-value | rule | rank among pooled LOO z | never zero; no normality assumed |
| clusters | forming level | p < 10⁻³ | fixed, so a lesion cannot loosen it elsewhere |
| clusters | connectivity | 6 | face neighbours |
| extent | rule | ⌈(N+1)(1−α)⌉-th order statistic | finite-sample FWER ≤ α (Proposition 1) |
| two-stage | dilation | 2 voxels | lets the fine scale reach the coarse cluster's edge |
| two-stage | stage-2 level | BH, q = 0.05 | voxel-level FDR inside the selected region |

What changed from the draft's rule (Sec. V-D, Fig. 6 of the first
manuscript): p-values were 1 − Φ(z); clusters were formed from
Benjamini-Hochberg survivors; and c was the 95th percentile of the largest
cluster in 6 leave-one-out maps. The measured consequences are in
`qstar/results/native/summary.json` and the revised manuscript.
