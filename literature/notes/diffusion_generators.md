# Recent 3D diffusion generators

| work | venue | idea |
|---|---|---|
| Make-A-Volume (Zhu et al.) | MICCAI 2023 | 2D latent diffusion with volumetric layers for cross-modality 3D brain MRI synthesis |
| 3D MedDiffusion (Wang et al.) | arXiv:2412.13059, 2024 | 3D medical latent diffusion for controllable, high-quality generation |
| MAISI (Guo et al.) | WACV 2025 | latent diffusion with control for large-scale synthetic CT |
| GenerateCT (Hamamci et al.) | ECCV 2024 | text-conditioned 3D chest CT generation |
| WDM (Friedrich et al.) | DGM4MICCAI 2024 | diffusion in the wavelet domain for high-resolution 3D images |

**Relevance.** These models change how volumes are produced, not how they
are judged: their papers also report distribution and fidelity scores per
model or per volume. Q\* and Q\*-G need only a reference and an assessed
volume (and, for Q\*-G, the model's outputs on unseen patients), so they apply
unchanged. Results across these papers are not comparable with each other or
with ours: datasets, resolutions and protocols differ, and we do not quote
their numbers.
