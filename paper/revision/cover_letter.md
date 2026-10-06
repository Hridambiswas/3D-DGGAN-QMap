# Cover letter

*Numbers are those of the submitted manuscript. Add the date, and
optionally suggested reviewers, before submitting.*

---

[Date]

To the Editor-in-Chief,
IEEE Journal of Biomedical and Health Informatics

Dear Editor,

We submit the manuscript **"Calibrated, Alignment-Tolerant Voxel-Wise
Quality Maps for Localizing Failures in 3D Medical Image Synthesis"** by
Anjan Bandyopadhyay, Hridam Biswas and Krishna Pratap Singh for
consideration as a Regular Paper in the IEEE Journal of Biomedical and
Health Informatics.

**Problem.** Generative models of three-dimensional medical images are
evaluated with scalar scores (FID, MMD, LPIPS, PSNR) that rank models but
cannot say where a synthetic volume fails. Voxel-wise similarity maps can,
but as used so far they have no error control: they colour the whole organ,
assume a voxel correspondence that synthetic volumes do not have, and mix
tissue across organ boundaries.

**Contribution.** We present Q\*, which turns a voxel-wise similarity map
into an explicit set of anomalous voxels with a finite-sample guarantee on
the probability of reporting any false cluster. A window defined in
millimetres and restricted to the organ, deformation-tolerant matching, and
leave-one-out permutation cluster-extent inference make the guarantee hold
without parametric assumptions; the same calibration combines structural
similarity with a local intensity difference, which see different failures.
For real synthesis output, Q\*-G learns the null from a trained generator's
own errors on unseen patients and keeps a patient-level guarantee by split
conformal inference.

**Evidence.** On 90 organs from TotalSegmentator CT, the parametric
calibration used by earlier voxel-wise quality maps reported false clusters
in 10–13% of anomaly-free volumes at a nominal 5%; Q\* held 4.1–5.1% over
1,500 volumes per organ, and its per-null-set behaviour matches the
distribution its proof predicts. Combined with an intensity difference it
detects intensity lesions and losses of texture that either statistic alone
misses, and it tolerates elastic misalignment. On real reconstructions by
retrained 3D generative adversarial networks, a corruption-model null flags
all tissue, whereas Q\*-G keeps a patient-level false-cluster rate near the
nominal level.

**Relevance to J-BHI.** The work addresses the trustworthy evaluation of
synthetic medical data, a prerequisite for using generative models in data
augmentation, privacy-preserving data sharing and simulation. Code, data
splits, trained weights and every result file are public at
<https://github.com/Hridambiswas/3D-DGGAN-QMap>, and every number in the
manuscript is generated from the result files.

**Originality.** The manuscript is original, has not been published, and is
not under consideration elsewhere. All authors have approved the
submission. This work received no external funding. The study uses only
public, de-identified data (TotalSegmentator, CC BY 4.0).

Sincerely,

Anjan Bandyopadhyay (corresponding author), on behalf of all authors
School of Computer Engineering, Kalinga Institute of Industrial Technology,
Bhubaneswar 751024, India
anjan.bandyopadhyayfcs@kiit.ac.in
