"""
Loss functions for 3D-DGGAN training.

  gradient_penalty   WGAN-GP term (Gulrajani et al. 2017) that keeps each
                     critic 1-Lipschitz. Applied to all three critics every
                     critic step -- see training/README.md for why.
  recon_loss         paper Eq. (8): L_recon = L_dist + L_sim + L_cont,
                     unweighted, on the reconstruction G(E(x)).
  ssim3d             Gaussian-window 3D SSIM map, the same family of local
                     statistic Q* uses; used for validation and selection,
                     never as a training loss.

`axis` is the spatial axis that slices are taken along. AXIAL_AXIS (2) for
the TotalSegmentator RAS arrays; the original runs used 0, which is
sagittal (see model/dggan3d.py).
"""
import math

import torch
import torch.nn.functional as F


def gradient_penalty(D, real, fake):
    b = real.shape[0]
    eps = torch.rand([b] + [1] * (real.dim() - 1), device=real.device)
    x = (eps * real + (1 - eps) * fake).requires_grad_(True)
    d = D(x)
    g = torch.autograd.grad(d, x, torch.ones_like(d), create_graph=True)[0]
    return ((g.reshape(b, -1).norm(2, dim=1) - 1) ** 2).mean()


def _ssim2d(a, b, w=11, C1=0.01 ** 2, C2=0.03 ** 2):
    pad = w // 2
    mu_a, mu_b = F.avg_pool2d(a, w, 1, pad), F.avg_pool2d(b, w, 1, pad)
    saa = F.avg_pool2d(a * a, w, 1, pad) - mu_a ** 2
    sbb = F.avg_pool2d(b * b, w, 1, pad) - mu_b ** 2
    sab = F.avg_pool2d(a * b, w, 1, pad) - mu_a * mu_b
    return (((2 * mu_a * mu_b + C1) * (2 * sab + C2)) /
            ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))).mean()


def recon_loss(real, dec, stride=8, axis=0):
    """Paper Eq. (8): L_recon = L_dist + L_sim + L_cont, unweighted.

    L_dist  L1 between x and G(E(x))
    L_sim   1 - SSIM, per-slice 2D SSIM on every `stride`-th slice along `axis`
    L_cont  |mean inter-slice change of x - that of G(E(x))| along `axis`
    """
    d = F.l1_loss(dec, real)
    real, dec = real.movedim(2 + axis, 2), dec.movedim(2 + axis, 2)
    a = real[:, 0, ::stride]
    b = dec[:, 0, ::stride]
    s = 1 - _ssim2d(a.reshape(-1, 1, *a.shape[-2:]), b.reshape(-1, 1, *b.shape[-2:]))
    dr = (real[:, :, 1:] - real[:, :, :-1]).abs().mean()
    df = (dec[:, :, 1:] - dec[:, :, :-1]).abs().mean()
    c = (dr - df).abs()
    return d + s + c, {"L_dist": float(d.detach()), "L_sim": float(s.detach()),
                       "L_cont": float(c.detach())}


def _gauss1d(sigma, device):
    r = int(math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def _blur3d(x, k):
    """Separable Gaussian blur of (B,1,D,H,W), zero padding."""
    n = k.numel()
    p = n // 2
    x = F.conv3d(x, k.view(1, 1, n, 1, 1), padding=(p, 0, 0))
    x = F.conv3d(x, k.view(1, 1, 1, n, 1), padding=(0, p, 0))
    return F.conv3d(x, k.view(1, 1, 1, 1, n), padding=(0, 0, p))


def ssim3d(a, b, sigma=2.0, C1=0.01 ** 2, C2=0.03 ** 2):
    """Voxel-wise 3D SSIM map with a Gaussian window (sigma in voxels; about
    3-4 mm in the 128^3 frames). a, b: (B,1,D,H,W) in [0,1].

    Runs with TF32 off. The variances are differences of nearly equal
    numbers (E[x^2] - mu^2), and Ampere's default TF32 convolutions round
    them badly enough that the same mean-volume baseline scored 0.136-0.141
    in four processes. In full FP32 the result is reproducible."""
    prev = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        k = _gauss1d(sigma, a.device)
        mu_a, mu_b = _blur3d(a, k), _blur3d(b, k)
        saa = _blur3d(a * a, k) - mu_a ** 2
        sbb = _blur3d(b * b, k) - mu_b ** 2
        sab = _blur3d(a * b, k) - mu_a * mu_b
        return ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / \
            ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))
    finally:
        torch.backends.cudnn.allow_tf32 = prev
