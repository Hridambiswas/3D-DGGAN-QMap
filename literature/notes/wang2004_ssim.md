# SSIM — Wang, Bovik, Sheikh, Simoncelli, IEEE TIP 13(4):600–612, 2004

**What it is.** A local similarity of two images built from three terms
computed in a sliding window: luminance `(2μxμy + C1)/(μx² + μy² + C1)`,
contrast and structure, combined as
`(2μxμy + C1)(2σxy + C2) / ((μx² + μy² + C1)(σx² + σy² + C2))`
with `C1 = (0.01L)²`, `C2 = (0.03L)²`.

**How Q\* uses it.** Q\* computes it in a Gaussian window defined in
millimetres and renormalised inside the organ, so a voxel on the surface is
compared only with organ tissue.

**Two properties that matter on CT** (measured in this project):
- The luminance term is relative: on the liver window a 32 HU difference
  moves it by only 1.6–2.4%, depending on the tissue's own HU (computed
  analytically from the formula above). Q\*-G therefore uses the absolute
  difference of local means.
- Against a real scan, a generator cannot reproduce the noise realisation.
  Two noise realisations of the same anatomy score a median local SSIM of
  0.21 (liver), 0.56 (spine), 0.34 (brain); after smoothing both at 2 mm,
  0.96–0.99 (`qstar/study_noise.py`).
