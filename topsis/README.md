# topsis — multi-criteria ranking of generators

TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution;
Hwang & Yoon, 1981) ranks alternatives that are scored on several criteria
by their relative closeness to an ideal alternative (best on every
criterion) and distance from an anti-ideal one. [`topsis.py`](topsis.py)
implements it with vector normalisation, plus objective entropy weights;
[`run_topsis.py`](run_topsis.py) applies it twice.

## Two rankings, never mixed

1. **Published 3D GANs.** The scalar metrics Kim et al. (IEEE JBHI 2024)
   report for 3D-GAN, HA-GAN, 3D-α-WGAN, CT-SGAN and 3D-DGGAN on liver,
   spine and brain ([`literature/table_x_kim2024.csv`](../literature/table_x_kim2024.csv)):
   MMD, FID and LPIPS as costs, PSNR as a benefit.
2. **Our generator runs**, on our own held-out evaluation: held-out SSIM and
   PSNR as benefits; in-body MAE, the train–validation PSNR gap and the
   samples' intensity-histogram distance as costs.

The two cannot be put in one table: the published numbers come from CT-ORG
and HCP MRI with their authors' feature extractors and protocol, ours from
TotalSegmentator CT with ours. TOPSIS ranks within a table; it cannot make
incomparable measurements comparable.

## Results ([`outputs/summary.md`](outputs/summary.md))

**Published methods.** 3D-DGGAN ranks first for all three organs, with equal
and with entropy weights, and stays first whichever single metric is dropped.
Below it the order is less stable: on brain, 3D-α-WGAN moves between second
and fifth depending on which metric is left out. Entropy weights put most
weight on FID for liver (0.66) and on MMD for brain (0.66), where the methods
differ most; LPIPS barely separates them (weight 0.01–0.07).

**Our runs.** Liver: r2 Adam first, r2 RMSprop second, the first run last
(closeness 0). Brain: r2 RMSprop first; r2 Adam ranks below the first run
because of its larger train–validation gap (5.1 dB against 4.1), although its
held-out SSIM is higher. Spine is added when its retraining finishes.

## What TOPSIS does not do

It ranks; it does not test. Closeness depends on the set of alternatives and
on the weights, and a difference in closeness carries no confidence interval.
The manuscript therefore reports the held-out metrics with their baselines,
and uses no TOPSIS score as evidence.
