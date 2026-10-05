# Changes from the draft to the revision

Each change gives the problem, what the revision does, and where the
evidence is. Numbers marked *pending* are filled in by `make_tables.py` when
the studies finish.

## Claims and method

1. **"Statistically calibrated" now holds, and is proved.**
   *Problem:* normal-theory p-values on a z built from N null draws are
   anti-conservative; a threshold from 6 null maps has no finite-sample
   guarantee. *Revision:* leave-one-out empirical p-values, N = 39, clusters
   formed at p < 0.001, extent threshold by order statistic; Proposition 1
   (P(any false cluster) ≤ α). *Evidence:* over 300 lesion-free liver volumes
   the published rule reported a false cluster in 8.3% [5.5, 12.1], Q\* in
   3.0% [1.4, 5.6]; spine and brain *pending*.
2. **Clusters are formed at a fixed level.** BH-formed clusters made the
   extent threshold 0 under the null (median over 30 livers) and let a lesion
   loosen the threshold elsewhere (Table VII of the draft kept 1-voxel
   clusters). BH remains only inside the two-stage detector.
3. **M4 removed as a contribution.** Proposition 2 shows why it cannot change
   z; measured correlation of z with and without it 0.99998.
4. **Q\*-G added**: a null learned from the generator on unseen patients,
   calibrated by split conformal inference, with separate omission and
   commission tests. The corruption null flags 100% of tissue on real
   reconstructions.

## Evaluation

5. **30 subjects per organ** instead of one, with exact or bootstrap 95%
   intervals; the draft's subjects are included first and reproduce its
   geometry (liver 1956.8 mL, 8.1% surface voxels; spine 716.1 mL, 30.5%;
   brain 1508.9 mL, 6.0%).
6. **Baselines** for localisation: published rule, BH-formed clusters, BH
   alone, voxel max-statistic, uncorrected thresholding, and a
   local-difference statistic with the same calibration.
7. **Misalignment** on 15 subjects per organ, with displacement recovery
   measured against the applied field (sub-voxel refined).
8. **Noise ceiling measured**: a perfect generator scores local SSIM 0.21
   (liver), 0.56 (spine), 0.34 (brain) against a real scan; 0.96–0.99 after
   2 mm smoothing.
9. **Generators retrained** (round r2): axial slicing, all training data,
   held-out model selection, Adam vs RMSprop compared; liver held-out SSIM
   0.143 → 0.225.

## Text

10. Every inconsistency in [`../notes/02_draft_inconsistencies.md`](../notes/02_draft_inconsistencies.md)
    is resolved in favour of what was run.
11. The account of the superseded surface rendering (Sec. VI-A1, Fig. 7) is
    removed: it describes a bug in an earlier implementation, not a result.
12. Length cut towards a journal paper; per-configuration tables move to
    supplementary material.
