# qstar — calibrated voxel-wise quality maps

| file | what it is |
|---|---|
| `qstar.py` | the core: masked Gaussian window in mm, local SSIM, deformation-tolerant matching, effective sample size, corruption model, synthetic lesions, BH, clusters |
| `study_native.py` | the four studies of the revised manuscript on 90 native-resolution organs: geometry, calibration, detection, misalignment |
| `run_native_studies.py` | runs every study for every organ, one process each, resumable |
| `summarize_native.py` | aggregates per-subject records into `results/native/summary.json` with Clopper–Pearson, Wilson and subject-bootstrap intervals |
| `study_noise.py` | the noise ceiling of local SSIM on CT |
| `study_generator.py` | Q\*-G: Q\* on real generator output with a split-conformal, generator-specific null |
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

## Results so far

Lesion-free liver volumes, 30 subjects × 10 volumes, `τ = 0`:

| rule | volumes with a false cluster |
|---|---|
| published (normal-theory p, BH clusters, 6 maps) | 8.3% [5.5, 12.1] |
| **Q\* cluster rule** | **3.0% [1.4, 5.6]** |
| voxel max-statistic | 4.0% [2.1, 6.9] |
| uncorrected p < 0.001 | 100% |

The full tables for liver, spine and brain, detection, misalignment and the
real-generator study are produced by `summarize_native.py` and
`paper/revision/make_tables.py`.
