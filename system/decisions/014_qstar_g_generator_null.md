# 014 — Q\*-G: a null learned from the generator on unseen patients

**Context.** The first manuscript applied Q\* to its trained generator but
reported no anomaly set, because a corruption-model null does not describe a
generator's errors.

**Evidence.**
- The corruption-model null applied to real reconstructions of lesion-free
  unseen patients flags 100% of the analysed tissue (liver).
- The generator's errors are regional biases and errors along edges: a
  signed local difference, or its 4-minus-25 mm band-pass, formed null
  clusters of thousands of voxels in every patient, so those statistics had
  no power; conditioning on the generator's appearance explained away blobs
  the generator added; some patients are reconstructed uniformly worse than
  others.

**Decision.** Two directional tests on the log local-mean difference after
2 mm smoothing: conditioned on the generator's appearance (omission: the
scan has something the generator did not draw) and on the reference's
appearance (commission: the generator drew something the scan does not
have). Each patient's map is re-standardised by its own median and MAD.
Clusters are formed at p < 10⁻³; the extent threshold is the order statistic
over a calibration set of unseen patients (split conformal), so each test's
patient-level false-cluster rate is at most α for a new patient.

**Consequence.** A valid test on real synthesis output whose power is bounded
by the generator's normal error; it quantifies the smallest failure a given
generator lets one localize.
