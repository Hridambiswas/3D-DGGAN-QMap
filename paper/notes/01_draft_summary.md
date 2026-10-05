# The draft: what it claims

**Title.** 3D-DGGAN-QMap: Statistically Calibrated Voxel-Wise Quality Mapping
with Anomaly-Localised Visualization for High-Fidelity Medical Image
Synthesis. 21 pages, 25 figures, 10 tables.

**Problem.** Scalar metrics (MMD, FID, LPIPS, PSNR) cannot say *where*
synthesis fails. A voxel-wise similarity map is uncalibrated, presumes voxel
correspondence, and ignores organ boundaries and voxel geometry.

**Method, Q\*, four components.**
- M1, a mask-restricted Gaussian window in millimetres (Eq. 4–5);
- M2, deformation-tolerant matching: maximum of local SSIM over
  displacements up to τ = 3 mm, returning a displacement field (Eq. 6);
- M4, a finite-sample upper confidence bound from the window's effective
  sample size (Eq. 7–8);
- M3, a Monte-Carlo null (N = 32, or 12 with τ), z = (μ₀ − Q⁺)/s₀,
  p = 1 − Φ(z), Benjamini–Hochberg at q = 0.05, and clusters of at least c_α
  voxels, c_α the 95th percentile of the largest cluster in 6 leave-one-out
  null maps (Eq. 9–10, Fig. 6);
- a two-stage detector: locate at σ = 6 mm, resolve extent at 2.5 mm (Eq. 11).

**Validation.** A corruption model (blur, texture noise, optional 2 mm warp)
stands in for imperfect synthesis; synthetic spherical lesions give exact
ground truth. All quantitative results are on one subject per organ (liver
s0011, spine s0011, brain s1206).

**Headline numbers.**
- Two-stage detector: 7 of 9 lesion configurations detected on liver, mean
  Dice 0.318, mean volume ratio 2.44 (Table IV).
- 2 mm warp: warp-free null flags 289,059 voxels (half the liver); matched
  null with τ = 0 detects nothing; τ = 3 mm recovers the lesion
  (5,937 voxels, Dice 0.345) (Table V).
- Calibration (Table VI, N = 32): empirical/nominal exceedance 1.37× at
  p = 0.01 and 2.05× at p = 0.001; M4 has "no measurable effect".
- Multi-organ (Tables VIII–IX): spine detects 8/9 (Dice 0.458), brain 8/9
  (0.426); removing the mask inflates the spine's interior rate from 0.99× to
  1.81×.
- Trained generator (Sec. VI-I): on a liver generator at epoch 58 the
  tolerance binds on 99% of the organ; no calibrated anomaly set is reported.

**Limitations it states.** One subject per organ; a single smooth lesion
model; brain on CT rather than the base paper's MRI; the generator only
part-trained; no null for real synthesis output.
