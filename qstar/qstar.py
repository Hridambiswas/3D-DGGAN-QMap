"""
Q*: statistically calibrated voxel-wise quality mapping -- a compact GPU
reimplementation of Sec. V of the paper, written from its equations for the
experiments in this folder (the original implementation is on the project
laptop, not in this package).

    Window              Eq. (4)-(5), (7): mask-restricted Gaussian window in
                        millimetres, local SSIM Q, effective sample size n_eff
    Window.q_tau        Eq. (6): deformation-tolerant matching
    Window.upper        Eq. (8): finite-sample bound (M4)
    NullModel           Eq. (9): Monte-Carlo null and z map, with three rules
                        for turning z into a p-value (see NullModel.pvalues)
    bh, clusters        Eq. (10): Benjamini-Hochberg and 6-connected clusters
    extent_threshold    the cluster-extent threshold c_alpha, two rules
    corrupt, lesion     the validation protocol of Sec. V-G

Volumes are float32 torch tensors (D,H,W) in [0,1]; masks are bool tensors of
the same shape; spacing is a 3-tuple in mm. Convolutions run with TF32 off:
the moments are differences of nearly equal numbers (E[x^2] - mu^2) and TF32
rounding makes them irreproducible (measured, see model/losses.py).
"""
import itertools
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage, stats

C1, C2 = 0.01 ** 2, 0.03 ** 2                 # Eq. (5) with L = 1
SIX = ndimage.generate_binary_structure(3, 1)  # 6-connectivity


class fp32:
    def __enter__(s):
        s.prev = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False

    def __exit__(s, *exc):
        torch.backends.cudnn.allow_tf32 = s.prev


def blur(x, sigma_mm, spacing, power=1):
    """Separable g(u) = exp(-|diag(s) u|^2 / 2 sigma^2), zero padding,
    unnormalised (Eq. 4 and Eq. 7 are invariant to the kernel's scale).
    power=2 gives g^2, needed for n_eff."""
    y = x[None, None]
    with fp32():
        for ax in range(3):
            sv = sigma_mm / spacing[ax]
            r = max(int(math.ceil(3 * sv)), 1)
            t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
            k = torch.exp(-t ** 2 / (2 * sv ** 2)) ** power
            shape = [1, 1, 1, 1, 1]
            shape[2 + ax] = len(k)
            pad = [0, 0, 0]
            pad[ax] = r
            y = F.conv3d(y, k.view(shape), padding=tuple(pad))
    return y[0, 0]


def shift(v, d):
    """result[x] = v[x + d], edges replicated."""
    if not any(d):
        return v
    p = max(abs(c) for c in d)
    vp = F.pad(v[None, None], [p] * 6, mode="replicate")[0, 0]
    D, H, W = v.shape
    return vp[p + d[0]:p + d[0] + D, p + d[1]:p + d[1] + H, p + d[2]:p + d[2] + W]


def displacements(tau_mm, spacing):
    """Integer displacements with |diag(s) d| <= tau (33 at tau=3, s=1.5)."""
    k = [int(math.floor(tau_mm / s + 1e-9)) for s in spacing]
    return [d for d in itertools.product(*(range(-ki, ki + 1) for ki in k))
            if sum((di * si) ** 2 for di, si in zip(d, spacing)) <= tau_mm ** 2 + 1e-9]


class Window:
    """Everything that depends only on the reference, its mask and sigma."""

    def __init__(s, ref, mask, spacing, sigma_mm):
        s.ref, s.mask, s.sp, s.sig = ref, mask, tuple(spacing), sigma_mm
        s.m = mask.to(ref.dtype)
        s.den = blur(s.m, sigma_mm, s.sp).clamp_min(1e-12)
        s.neff = s.den ** 2 / blur(s.m, sigma_mm, s.sp, power=2).clamp_min(1e-12)  # Eq. (7)
        s.mr = s.avg(ref)
        s.vr = (s.avg(ref * ref) - s.mr ** 2).clamp_min(0)

    def avg(s, f):
        """Masked, renormalised local mean of f (Eq. 4 weights)."""
        return blur(s.m * f, s.sig, s.sp) / s.den

    def q(s, test):
        """Local SSIM Q(x) between reference and test (Eq. 5)."""
        return s.q_moments(test)[0]

    def q_moments(s, test):
        """Q and the test volume's own local mean and variance (same window)."""
        mg = s.avg(test)
        vg = (s.avg(test * test) - mg ** 2).clamp_min(0)
        cov = s.avg(s.ref * test) - s.mr * mg
        q = ((2 * s.mr * mg + C1) * (2 * cov + C2)) / \
            ((s.mr ** 2 + mg ** 2 + C1) * (s.vr + vg + C2))
        return q, mg, vg

    def q_tau(s, test, tau_mm):
        """max over |diag(s) d| <= tau of Q(x; d) (Eq. 6), and argmax index."""
        if tau_mm <= 0:
            return s.q(test), None
        best = arg = None
        for i, d in enumerate(displacements(tau_mm, s.sp)):
            qd = s.q(shift(test, d))
            if best is None:
                best, arg = qd, torch.full_like(qd, i, dtype=torch.int16)
            else:
                up = qd > best
                best = torch.where(up, qd, best)
                arg[up] = i
        return best, arg

    def upper(s, q, alpha=0.05):
        """One-sided upper bound Q+ (Eq. 8), the M4 component."""
        z = float(stats.norm.isf(alpha))
        return torch.tanh(torch.atanh(q.clamp(-1 + 1e-6, 1 - 1e-6))
                          + z / (s.neff - 3).clamp_min(0.25).sqrt())


class NullModel:
    """Per-voxel Monte-Carlo null from N realisations of the statistic (Eq. 9).

    mu0 is the plain mean; s0 is the SD with its variance smoothed inside the
    mask (the paper's two-voxel pooling). Besides z for a new map, it keeps
    each realisation's z computed two ways:
      z_in   with mu0, s0 that include that realisation (in-sample)
      z_loo  with mu0, s0 from the other N-1 (leave-one-out), smoothed alike
    """

    def __init__(s, maps, mask, smooth_vox=2.0):
        s.mask = mask
        s.m = mask.float()
        s.sv = smooth_vox
        s.den = blur(s.m, smooth_vox, (1, 1, 1)).clamp_min(1e-12)
        Y = torch.stack([v[mask] for v in maps])
        s.N = N = len(Y)
        s.mu = Y.mean(0)
        s.sd = s._smooth(Y.var(0, unbiased=True)).sqrt().clamp_min(1e-8)
        s.z_in = (s.mu - Y) / s.sd
        S1, S2 = Y.sum(0), (Y * Y).sum(0)
        loo = []
        for k in range(N):
            mu_k = (S1 - Y[k]) / (N - 1)
            var_k = ((S2 - Y[k] ** 2) - (N - 1) * mu_k ** 2) / (N - 2)
            loo.append((mu_k - Y[k]) / s._smooth(var_k.clamp_min(0)).sqrt().clamp_min(1e-8))
        s.z_loo = torch.stack(loo)
        s._sorted = s.z_loo.flatten().sort().values

    def _smooth(s, v):
        vol = torch.zeros_like(s.m)
        vol[s.mask] = v
        return (blur(vol, s.sv, (1, 1, 1)) / s.den)[s.mask]

    def z(s, stat_map):
        """Positive = lower quality than the null (Eq. 9)."""
        return (s.mu - stat_map[s.mask]) / s.sd

    def pvalues(s, z, rule):
        """One-sided p-values for a z vector.

        phi     1 - Phi(z): the paper's reference distribution.
        pred_t  Student predictive distribution: (mu0 - Q)/s0 for a NEW draw
                is sqrt(1 + 1/N) * t_{N-1} when mu0, s0 come from N draws.
        loo     empirical: rank of z among the pooled leave-one-out null z.
        """
        if rule == "phi":
            return torch.special.ndtr(-z)
        if rule == "pred_t":
            p = stats.t.sf(z.double().cpu().numpy() / math.sqrt(1 + 1 / s.N), df=s.N - 1)
            return torch.from_numpy(p).to(z.device, torch.float64)
        if rule == "loo":
            n = s._sorted.numel()
            ge = n - torch.searchsorted(s._sorted, z.contiguous(), right=False)
            return (1.0 + ge.double()) / (1.0 + n)
        raise ValueError(rule)


def bh(p, q):
    """Benjamini-Hochberg selection at level q (bool vector)."""
    m = p.numel()
    ps = p.sort().values
    ok = ps <= q * torch.arange(1, m + 1, device=p.device, dtype=ps.dtype) / m
    if not bool(ok.any()):
        return torch.zeros_like(p, dtype=torch.bool)
    return p <= ps[int(ok.nonzero().max())]


def clusters(sel, mask_np):
    """Label 6-connected clusters of selected mask voxels (numpy)."""
    vol = np.zeros(mask_np.shape, bool)
    vol[mask_np] = sel.cpu().numpy()
    lab, n = ndimage.label(vol, SIX)
    sizes = np.bincount(lab.ravel())[1:] if n else np.zeros(0, np.int64)
    return lab, sizes


def max_cluster(p, mask_np, q):
    _, sizes = clusters(bh(p, q), mask_np)
    return int(sizes.max()) if sizes.size else 0


def extent_threshold(max_sizes, alpha, rule):
    """c_alpha from null maximum cluster sizes.

    quantile  np.quantile(., 1 - alpha), clusters >= c kept: Sec. V-D as written.
    order     the ceil((n+1)(1-alpha))-th smallest, clusters > c kept. This is
              the finite-sample-valid permutation/conformal rule; for n < 19 at
              alpha = 0.05 no threshold is valid and it returns inf.
    """
    ms = np.sort(np.asarray(max_sizes))
    if rule == "quantile":
        return float(np.quantile(ms, 1 - alpha)), "ge"
    k = math.ceil((len(ms) + 1) * (1 - alpha))
    return (float("inf") if k > len(ms) else float(ms[k - 1])), "gt"


def anomaly_set(p, mask_np, q, c, op):
    """Eq. (10): BH-selected voxels in clusters that pass the extent rule."""
    lab, sizes = clusters(bh(p, q), mask_np)
    keep = np.nonzero(sizes >= c if op == "ge" else sizes > c)[0] + 1
    return np.isin(lab, keep) if keep.size else np.zeros(mask_np.shape, bool)


# ------------------------------------------------------------ protocol (V-G)
def warp(v, spacing, gen, max_mm, smooth_mm=10.0):
    """Smooth random elastic warp, displacement magnitude at most max_mm."""
    D, H, W = v.shape
    d = torch.randn((3, D, H, W), device=v.device, generator=gen)
    d = torch.stack([blur(c, smooth_mm, spacing) for c in d])
    d = d * (max_mm / (d ** 2).sum(0).sqrt().max())
    zz, yy, xx = torch.meshgrid(*(torch.arange(n, device=v.device, dtype=v.dtype)
                                  for n in (D, H, W)), indexing="ij")
    grid = torch.stack([2 * (xx + d[2] / spacing[2]) / (W - 1) - 1,
                        2 * (yy + d[1] / spacing[1]) / (H - 1) - 1,
                        2 * (zz + d[0] / spacing[0]) / (D - 1) - 1], -1)[None]
    return F.grid_sample(v[None, None], grid, mode="bilinear",
                         padding_mode="border", align_corners=True)[0, 0]


def corrupt(v, spacing, gen, blur_mm=1.0, noise_sd=0.02, noise_mm=0.75, warp_mm=0.0):
    """The corruption model C: mild smoothing + additive texture noise,
    optionally a smooth elastic warp."""
    out = blur(v, blur_mm, spacing) / blur(torch.ones_like(v), blur_mm, spacing)
    n = blur(torch.randn(v.shape, device=v.device, generator=gen), noise_mm, spacing)
    out = out + n * (noise_sd / n.std())
    return warp(out, spacing, gen, warp_mm) if warp_mm > 0 else out


def lesion(shape, center, r_mm, delta, spacing, device, taper_mm=1.0):
    """Sphere of radius r with a smoothly tapered offset delta; returns the
    offset volume and the ground-truth support T (dist <= r)."""
    zz, yy, xx = torch.meshgrid(*(torch.arange(n, device=device, dtype=torch.float32)
                                  for n in shape), indexing="ij")
    dist = (((zz - center[0]) * spacing[0]) ** 2 + ((yy - center[1]) * spacing[1]) ** 2
            + ((xx - center[2]) * spacing[2]) ** 2).sqrt()
    return delta * 0.5 * (1 - torch.tanh((dist - r_mm) / taper_mm)), dist <= r_mm


def deepest_point(mask_np, spacing, region=None):
    edt = ndimage.distance_transform_edt(mask_np, sampling=spacing)
    if region is not None:
        edt = edt * region
    c = np.unravel_index(int(np.argmax(edt)), edt.shape)
    return c, float(edt[c])


def detection(A, T, spacing):
    """Detected (any overlap), Dice, |A|/|T|, centroid error in mm."""
    inter, a, t = int((A & T).sum()), int(A.sum()), int(T.sum())
    out = {"detected": inter > 0, "dice": 2 * inter / (a + t) if a + t else 0.0,
           "ratio": a / t if t else float("nan"), "size": a, "centroid_mm": float("nan")}
    if a and t:
        ca = np.array(np.nonzero(A)).mean(1)
        ct = np.array(np.nonzero(T)).mean(1)
        out["centroid_mm"] = float(np.sqrt((((ca - ct) * np.asarray(spacing)) ** 2).sum()))
    return out


def largest_component(mask_np):
    lab, n = ndimage.label(mask_np, SIX)
    if n <= 1:
        return mask_np
    return lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
