# qstar — calibrated voxel-wise quality maps

| file | what it is |
|---|---|
| `qstar.py` | the core: masked Gaussian window in mm, local SSIM, deformation-tolerant matching, effective sample size, corruption model, synthetic lesions, BH, clusters |
| `study_native.py` | the studies of the revised manuscript on 90 native-resolution organs: geometry, calibration, replication, detection, combined (SSIM with intensity difference), structural failures, misalignment |
| `run_native_studies.py` | runs geometry, calibration, detection and misalignment for every organ, one process each, resumable |
| `summarize_native.py` | aggregates per-subject records into `results/native/summary.json`: intervals that resample subjects, beta-binomial fit and subject permutation test for the replication, paired Wilcoxon tests, runtime |
| `study_noise.py` | the noise ceiling of local SSIM on CT |
| `study_generator.py` | Q\*-G: Q\* on real generator output with a split-conformal, generator-specific null; `--pairs` takes an external generator's outputs, `--null_repeats` averages the false-cluster rate over random role assignments |
| `maisi_pairs.py` | NVIDIA's MAISI as an external generator: TotalSegmentator scans and 132-class labels, its autoencoder (A) and label-conditioned generation (B), liver cubes for Q\*-G, output statistics |
| `exp_calibration.py`, `exp_generator_null.py`, `exp_generator_null_brain.py` | the first experiments of 2026-10-02 (6 brain cubes, one liver generator) that motivated the revision |
| `FINDINGS.md` | the review that drove the revision, with its later corrections |
| `results/` | every result file quoted in the manuscript |

## The rule, in one paragraph

For an assessed volume, Q\* standardises `−Q_τ` against `N = 39` corrupted
copies of the reference, converts the result to an empirical p-value by its
rank among the pooled leave-one-out null maps, forms 6-connected clusters at
`p < 0.001`, and reports clusters larger than the second-largest
leave-one-out maximum. If the assessed map and the 39 leave-one-out maps are
exchangeable, the probability of reporting any false cluster is at most 5%.
Other statistics pass through the same steps, and several are combined by
the per-voxel maximum of their z maps, calibrated on the maxima of the
leave-one-out maps (`MaxRule`), which keeps the guarantee.

## Results

Lesion-free volumes, 30 subjects per organ × 5 independent null sets × 10
volumes (1,500 per organ), `τ = 0`; 95% intervals resample subjects:

| rule | liver | spine | brain |
|---|---|---|---|
| parametric rule of the draft (normal-theory p, BH clusters, 6 maps) | 9.8% | 12.7% | 11.6% |
| **Q\* cluster rule** | **5.1% [3.7, 6.4]** | **4.1% [3.0, 5.2]** | **4.7% [3.6, 5.8]** |
| voxel max-statistic | 4.5% | 3.8% | 5.2% |

With one null set per subject the conditional rate is Beta(2, 38) for
`N = 39` (5–95% range 0.9–11.6%), which is why a single-set estimate can
exceed 5% (brain: 8.0% on the first set) while the average holds. The false
clusters per null set fit that beta-binomial law on every organ (χ² p ≥ 0.27)
and no subject is systematically miscalibrated (permutation p ≥ 0.21).

Detection, structural failures, misalignment and the real-generator study:
`summarize_native.py`, then `paper/revision/make_tables.py` (paper) and
`make_supplementary.py` (supplement).
