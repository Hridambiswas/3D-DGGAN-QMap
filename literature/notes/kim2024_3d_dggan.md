# 3D-DGGAN — Kim, Li, Shin, IEEE JBHI 28(5):2904–2915, 2024

**What it does.** A data-guided GAN for 3D medical volumes. An encoder maps a
real volume to a reference code; the generator receives a fixed mix of noise
and that code (λ_noise = λ_code = 0.5), so generation is guided by real data.
Three critics judge the whole volume, slabs of adjacent slices and single
slices (with neighbours), and a reconstruction loss (ℓ1, SSIM and an
inter-slice continuity term) ties `G(E(x))` to `x`. Evaluated on liver and
spine CT (CT-ORG) and brain MRI (HCP) with MMD, FID, LPIPS and PSNR.

**Reported results** (its comparison table, reproduced in the manuscript's
Table X and in [`../table_x_kim2024.csv`](../table_x_kim2024.csv)): best MMD
and FID on all three organs; 3D-α-WGAN keeps an advantage in LPIPS on spine
and in LPIPS and PSNR on brain. TOPSIS over the four metrics ranks 3D-DGGAN
first on every organ ([`../../topsis`](../../topsis)).

**What our reimplementation keeps and changes.** Same networks, mixing and
loss terms. Unpublished or changed, each for a measured reason: α = 3 with a
scale-normalised adversarial term; gradient penalty on all three critics on
every step; axial slicing; TotalSegmentator CT for all three organs (brain is
CT, not MRI). Optimiser: Adam (liver, spine) or RMSprop (brain), chosen by a
held-out comparison. See [`../../system/decisions`](../../system/decisions).

**Why it matters for the paper.** The base paper evaluates only with scalar
metrics, which cannot say where a volume fails; that gap is what Q\* fills.
