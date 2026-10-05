# Unsupervised anomaly localisation in medical images

| work | venue | approach |
|---|---|---|
| Chen & Konukoglu | MIDL 2018 | constrained adversarial auto-encoders trained on healthy brains; anomalies where reconstruction fails |
| f-AnoGAN (Schlegl et al.) | MedIA 54, 2019 | map an image into a GAN's latent space; score the residual |
| Baur et al. | MedIA 69, 2021 | comparative study of auto-encoder variants for brain MRI anomaly segmentation |
| MOOD 2020 (Zimmerer et al.) | IEEE TMI 41(10), 2022 | public benchmark for out-of-distribution detection and localisation |
| Pan et al. | arXiv 2024 | brain-MRI anomaly detection framed as image quality assessment |

**How Q\*-G differs.** These methods find disease relative to a model of
normal anatomy. Q\*-G finds synthesis failure relative to a reference, and its
statistical machinery is the point: a reconstruction-residual map, which is
what f-AnoGAN-style methods threshold, is exactly what a generator's normal
errors fill with structured false positives. Q\*-G learns those normal errors
on unseen patients and calibrates its threshold so that the chance of any
false cluster in a new patient is at most α.
