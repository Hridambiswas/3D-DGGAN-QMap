# literature — related work and what it means for this project

Full references are in [`paper/revision/references.bib`](../paper/revision/references.bib).
The notes in [`notes/`](notes) cover the works the revision depends on most.

## The base method and its comparison set

| work | venue | role here |
|---|---|---|
| 3D-DGGAN (Kim, Li, Shin) | IEEE JBHI 2024 | the generator reimplemented and trained here; its Table of MMD/FID/LPIPS/PSNR for five 3D GANs is in [`table_x_kim2024.csv`](table_x_kim2024.csv) ([note](notes/kim2024_3d_dggan.md)) |
| 3D-GAN (Wu et al.) | NeurIPS 2016 | first volumetric GAN; baseline in 3D-DGGAN's comparison |
| 3D-α-WGAN (Kwon, Han, Kim) | MICCAI 2019 | auto-encoding 3D GAN for brain MRI; baseline |
| HA-GAN (Sun et al.) | IEEE JBHI 2022 | hierarchical amortized GAN for high-resolution 3D; baseline ([note](notes/sun2022_ha_gan.md)) |
| CT-SGAN (Pesaranghader et al.) | DGM4MICCAI 2021 | slab and slice critics, which 3D-DGGAN extends ([note](notes/pesaranghader2021_ct_sgan.md)) |
| 3D-StyleGAN (Hong et al.) | DGM4MICCAI 2021 | style-based 3D generation |

## Recent 3D generators (the evaluation gap applies to them too)

| work | venue | note |
|---|---|---|
| Make-A-Volume (Zhu et al.) | MICCAI 2023 | latent diffusion for cross-modality 3D brain MRI |
| 3D MedDiffusion (Wang et al.) | arXiv 2024 | controllable 3D medical latent diffusion |
| MAISI (Guo et al.) | WACV 2025 | large-scale synthetic CT ([note](notes/diffusion_generators.md)) |
| GenerateCT (Hamamci et al.) | ECCV 2024 | text-conditioned chest CT |
| WDM (Friedrich et al.) | DGM4MICCAI 2024 | wavelet diffusion for high-resolution 3D |

## Evaluating generative models

| work | venue | relevance |
|---|---|---|
| FID (Heusel et al.) | NeurIPS 2017 | distribution distance in a feature space; also introduced the two time-scale update rule behind the Adam learning rates compared here |
| MMD (Gretton et al.) | JMLR 2012 | kernel two-sample statistic; used in our sample-realism check |
| LPIPS (Zhang et al.) | CVPR 2018 | learned perceptual distance |
| SSIM (Wang et al.) | IEEE TIP 2004 | the local similarity Q\* builds on ([note](notes/wang2004_ssim.md)) |
| Deo et al. | arXiv 2025 | no-reference metrics correlate poorly with downstream suitability |
| Stein et al.; Kynkäänniemi et al. | NeurIPS 2023; ICLR 2023 | flaws and ImageNet bias of FID-type metrics ([note](notes/metric_critiques.md)) |

## Anomaly localization in medical images

f-AnoGAN (Schlegl et al., MedIA 2019), auto-encoder comparison (Baur et al.,
MedIA 2021), constrained adversarial auto-encoders (Chen & Konukoglu, MIDL
2018), the MOOD benchmark (Zimmerer et al., IEEE TMI 2022) and an
image-quality view of brain anomaly detection (Pan et al., 2024). They find
disease relative to a model of normal anatomy; Q\* finds synthesis failure
relative to a reference, and attaches an error rate to every reported region
([note](notes/anomaly_localisation.md)).

## Inference on statistic maps and conformal methods

| work | venue | what Q\* takes from it |
|---|---|---|
| Benjamini & Hochberg | JRSS-B 1995 | FDR control, used inside the two-stage detector |
| Genovese, Lazar, Nichols | NeuroImage 2002 | FDR on brain maps |
| Worsley et al. | Hum. Brain Mapp. 1996 | random-field cluster thresholds (not used: assumptions) |
| Nichols & Holmes | Hum. Brain Mapp. 2002 | permutation cluster-extent inference, the basis of the revised rule ([note](notes/permutation_cluster_inference.md)) |
| Hayasaka & Nichols | NeuroImage 2003 | validation of permutation cluster-size inference |
| Smith & Nichols | NeuroImage 2009 | TFCE, a threshold-free alternative (future work) |
| Eklund, Nichols, Knutsson | PNAS 2016 | parametric cluster inference inflates false positives ([note](notes/eklund2016_cluster_failure.md)) |
| Phipson & Smyth | SAGMB 2010 | permutation p-values that are never zero, used for Q\*'s empirical p |
| Vovk et al.; Lei et al.; Bates et al.; Angelopoulos & Bates | 2005; JASA 2018; Ann. Stat. 2023; FnT ML 2023 | split-conformal calibration behind Q\*-G ([note](notes/conformal_inference.md)) |
| Kish | Survey Sampling, 1965 | effective sample size of the weighted window |

## Data

TotalSegmentator (Wasserthal et al., Radiology: AI 2023) for all three
organs; CT-ORG (Rister et al., Sci. Data 2020) and HCP (Van Essen et al.,
NeuroImage 2013) are the base paper's sources, not used here
([note](notes/datasets.md)).
