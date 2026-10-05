# Critiques of scalar generative metrics

| work | finding relevant here |
|---|---|
| Kynkäänniemi et al., ICLR 2023 | FID's Inception features encode ImageNet classes, so FID can be moved by class-like cues that have little to do with image fidelity |
| Stein et al., NeurIPS 2023 | across many models and metrics, popular metrics disagree with human judgement and treat some model families unfairly |
| Deo et al., arXiv 2025 | for medical image generation, widely used no-reference metrics correlate poorly with suitability for downstream tasks |

**Relevance.** These works argue that scalar metrics can mislead; Q\* adds a
complementary, spatial view: not "how good is the model" but "where, in this
volume, is synthesis wrong, at a stated error rate". This project measured a
direct instance: erasing a 15 mm lesion from a liver reconstruction changes
its PSNR by about −0.03 dB (`qstar/results/generator`).
