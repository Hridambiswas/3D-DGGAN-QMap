"""
Candidate B -- a null for REAL generator output (the gap the paper states in
Sec. VI-I: "a Monte-Carlo null for synthesis output would require a model of
the generator's own error distribution, which we do not have").

Q*-G calibrates Q* against the trained generator's own behaviour on patients
it never saw, instead of against a hand-made corruption model:

  1. fit split    context-conditional null of the local similarity
                  Q(x, G(E(x))): mean and SD of atanh Q within bins of n_eff
                  (window truncation), local reference SD and local reference
                  mean -> a z and p-value for every voxel of a new patient
  2. calib split  for each patient, the largest BH-selected cluster; the
                  ceil((K+1)(1-alpha))-th order statistic is the extent
                  threshold. Split-conformal: for a new exchangeable patient,
                  P(any false cluster) <= alpha in finite samples, whatever
                  the generator's error distribution and however rough the
                  step-1 model is (it only affects power).
  3. test split   lesion-free patients -> measured family-wise error; the
                  same patients with a lesion inserted into the INPUT -> the
                  generator erases it (measured), Q*-G must find it.

Two statistics:
  raw    the paper's Q (Eq. 5) on the volumes as they are
  dn     Q after pre-smoothing both volumes at --denoise mm. No generator can
         reproduce a scan's noise realisation, so in homogeneous tissue raw Q
         measures noise agreement: a PERFECT denoiser of the same scan scores
         only 0.72 on raw Q, 0.99 at 2 mm (noise probe, 2026-10-02).
Baselines:
  paper-null   Q*'s own corruption-model null (N=19 draws of C(x)) applied to
               the generator output -- the mismatch the paper warns about
  dn-global    the dn statistic with one pooled bin (no context)

Data: the liver generator of ../runs/liver trained on the first 140 of 783
training volumes, so 643 + 83 held-out volumes are unseen. The analysis
region is the body-tissue mask of the liver crop (HU > -20, largest
component); the 128^3 arrays carry no liver mask. With the raw
TotalSegmentator masks the same code runs on the organ mask.

    python exp_generator_null.py            # ~20-30 min on the RTX A2000
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))
from qstar import (Window, NullModel, blur, corrupt, lesion, detection,  # noqa: E402
                   largest_component, max_cluster, extent_threshold, anomaly_set)
from dggan3d import load_generator  # noqa: E402

DEV = "cuda"


def tissue_mask(x_np):
    """Non-fat body tissue of a liver crop: v > 0.25 is HU > -20 in the
    (-100, 220) window; opened once, largest 6-connected component."""
    return largest_component(ndimage.binary_opening(x_np > 0.25, iterations=1))


@torch.no_grad()
def recon(G, E, x):
    return ((G(E((x * 2 - 1)[None, None])) + 1) / 2)[0, 0]


def smooth(v, sd_mm, sp):
    return blur(v, sd_mm, sp) / blur(torch.ones_like(v), sd_mm, sp)


def prep(x_np, s, G, E, a, mask_np=None):
    """Reference x, generator output r = G(E(x)) and, per statistic, in-mask
    anomaly scores (larger = worse) and context features.

    Scores:  Q  -atanh of the local SSIM (Eq. 5)
             D  log of the absolute local-mean difference |mu_ref - mu_gen|
                in the same masked window: SSIM's luminance term is relative,
                so a 32 HU drop in liver moves it by ~1.6%; D is absolute (HU).
    Context: n_eff and the GENERATOR output's local SD and mean. Conditioning
             on the reference would explain an anomaly away by its own
             appearance; the generator did not render the anomaly, so its
             local statistics describe the tissue that should be there."""
    sp = (s, s, s)
    x = torch.from_numpy(x_np).to(DEV)
    if mask_np is None:
        mask_np = tissue_mask(x_np)
    mask = torch.from_numpy(mask_np).to(DEV)
    r = recon(G, E, x)
    out = {"x": x, "r": r, "mask": mask, "mask_np": mask_np, "sp": sp}
    for stat, (xs, rs) in (("raw", (x, r)), ("dn", (smooth(x, a.denoise, sp), smooth(r, a.denoise, sp)))):
        win = Window(xs, mask, sp, a.sigma)
        q, mg, vg = win.q_moments(rs)
        out[stat] = {"Q": -torch.atanh(q[mask].clamp(-0.999, 0.999)),
                     "D": torch.log((win.mr - mg)[mask].abs() + 1e-3),
                     "f": torch.stack([win.neff[mask], vg[mask].sqrt(), mg[mask]], 1),
                     "win": win}
    return out


class ContextNull:
    """Per-bin mean and SD of an anomaly score on the fit split; z and
    one-sided p (upper tail) for new voxels. Bins with < min_count samples
    fall back to the pooled fit."""

    def __init__(s, feats, score, nbins, min_count=200):
        s.nb = nbins
        s.edges = [torch.quantile(feats[:, j], torch.linspace(0, 1, nb + 1, device=DEV)[1:-1])
                   if nb > 1 else torch.zeros(0, device=DEV) for j, nb in enumerate(nbins)]
        y = score.double()
        i = s.ids(feats)
        n = int(np.prod(nbins))
        z0 = torch.zeros(n, dtype=torch.float64, device=DEV)
        cnt = z0.clone().scatter_add_(0, i, torch.ones_like(y))
        m = z0.clone().scatter_add_(0, i, y) / cnt.clamp_min(1)
        v = z0.clone().scatter_add_(0, i, y * y) / cnt.clamp_min(1) - m ** 2
        few = cnt < min_count
        s.mean = torch.where(few, y.mean(), m)
        s.sd = torch.where(few, y.std(), v.clamp_min(0).sqrt()).clamp_min(1e-4)
        s.sparse_bins = int(few.sum())

    def ids(s, f):
        idx = torch.zeros(len(f), dtype=torch.long, device=DEV)
        for j, nb in enumerate(s.nb):
            idx = idx * nb + torch.bucketize(f[:, j].contiguous(), s.edges[j])
        return idx

    def z(s, f, score):
        i = s.ids(f)
        return (score.double() - s.mean[i]) / s.sd[i]

    def p(s, f, score):
        return torch.special.ndtr(-s.z(f, score))


def psnr(a, b):
    return float(10 * torch.log10(1 / ((a - b) ** 2).mean()))


# method -> (statistic family, score, context bins)
METHODS = {"Q-raw": ("raw", "Q", (10, 10, 4)), "Q-dn": ("dn", "Q", (10, 10, 4)),
           "D-dn": ("dn", "D", (10, 10, 4)), "Q-dn-global": ("dn", "Q", (1, 1, 1))}


def pv(nulls, m, d):
    stat, key, _ = METHODS[m]
    return nulls[m].p(d[stat]["f"], d[stat][key])


def main(a):
    torch.backends.cudnn.benchmark = True
    meta = json.load(open(os.path.join(ROOT, "data", "metadata", "dataset_v2.json")))
    tr = sorted(glob.glob(os.path.join(ROOT, "data", "liver", "train", "*.npy")))
    split = os.path.join(a.run_dir, "liver_split.json")
    if os.path.exists(split):
        # runs since 2026-10-02 record exactly which volumes they trained on
        seen = set(json.load(open(split))["train"])
        tr_unseen = [f for f in tr if os.path.basename(f)[:-4] not in seen]
    else:
        # older runs trained on the first --limit sorted volumes; 0 meant all
        tr_unseen = tr[a.trained_on or len(tr):]
    unseen = tr_unseen + sorted(glob.glob(os.path.join(ROOT, "data", "liver", "val", "*.npy")))
    order = np.random.default_rng(0).permutation(len(unseen))
    fit = [unseen[i] for i in order[:a.n_fit]]
    cal = [unseen[i] for i in order[a.n_fit:a.n_fit + a.n_cal]]
    test = [unseen[i] for i in order[a.n_fit + a.n_cal:]]
    test = test[:a.n_test] if a.n_test else test
    mm = lambda f: meta[os.path.basename(f)[:-4]]["organs"]["liver"]["mm_per_voxel"]
    load = lambda f: np.load(f).astype(np.float32)
    print(f"{len(unseen)} unseen liver volumes -> fit {len(fit)}, calibrate {len(cal)}, test {len(test)}")
    t0 = time.time()
    out = {"settings": vars(a), "n": {"fit": len(fit), "cal": len(cal), "test": len(test)}, "ckpt": {}}

    for tag in a.ckpts.split(","):
        G, E, _ = load_generator(os.path.join(a.run_dir, f"liver_{tag}.pt"), DEV)
        res = out["ckpt"][tag] = {}
        # ---- 1. context null on the fit split
        smp = {(st, k): [] for st in ("raw", "dn") for k in ("f", "Q", "D")}
        for f in fit:
            d = prep(load(f), mm(f), G, E, a)
            k = torch.randperm(len(d["raw"]["Q"]), device=DEV)[:a.per_subject]
            for (st, key), lst in smp.items():
                lst.append(d[st][key][k])
        smp = {k: torch.cat(v) for k, v in smp.items()}
        nulls = {m: ContextNull(smp[(st, "f")], smp[(st, key)], nb) for m, (st, key, nb) in METHODS.items()}
        res["fit_median_Q"] = {st: float(torch.tanh(-smp[(st, "Q")].median())) for st in ("raw", "dn")}
        print(f"[{tag}] fit: median Q(x, G(E(x))) raw {res['fit_median_Q']['raw']:.3f}, "
              f"denoised {res['fit_median_Q']['dn']:.3f}; sparse bins "
              + ", ".join(f"{m} {n.sparse_bins}" for m, n in nulls.items())
              + f"  [{time.time()-t0:.0f}s]", flush=True)
        del smp

        # ---- 2. conformal extent threshold on the calibration split
        cal_max = {m: [] for m in METHODS}
        for f in cal:
            d = prep(load(f), mm(f), G, E, a)
            for m in METHODS:
                cal_max[m].append(max_cluster(pv(nulls, m, d), d["mask_np"], a.q))
        th = {m: extent_threshold(cal_max[m], a.alpha, "order") for m in METHODS}
        res["threshold"] = {m: th[m][0] for m in th}
        res["cal_max_median"] = {m: float(np.median(v)) for m, v in cal_max.items()}
        print(f"[{tag}] conformal extent thresholds (keep clusters larger than): "
              + ", ".join(f"{m} {th[m][0]:g}" for m in METHODS) + f"  [{time.time()-t0:.0f}s]", flush=True)

        # ---- 3a. family-wise error on lesion-free test patients
        fp = {m: 0 for m in METHODS}
        fp["paper-null"] = 0
        n_paper, flagged = 0, []
        gen = torch.Generator(device=DEV).manual_seed(1)
        for i, f in enumerate(test):
            d = prep(load(f), mm(f), G, E, a)
            for m in METHODS:
                fp[m] += int(anomaly_set(pv(nulls, m, d), d["mask_np"], a.q, *th[m]).any())
            if i < a.n_paper:
                win = d["raw"]["win"]
                pn = NullModel([win.q(corrupt(d["x"], d["sp"], gen)) for _ in range(19)], d["mask"])
                ms = [max_cluster(pn.pvalues(z, "phi"), d["mask_np"], a.q) for z in pn.z_in]
                A = anomaly_set(pn.pvalues(pn.z(win.q(d["r"])), "phi"), d["mask_np"], a.q,
                                *extent_threshold(ms, a.alpha, "quantile"))
                fp["paper-null"] += int(A.any())
                flagged.append(float(A.sum() / d["mask_np"].sum()))
                n_paper += 1
        res["fwer"] = {m: fp[m] / (n_paper if m == "paper-null" else len(test)) for m in fp}
        res["fwer_n"] = {"paper-null": n_paper, "others": len(test)}
        res["paper_null_flagged_frac"] = float(np.mean(flagged)) if flagged else float("nan")
        print(f"[{tag}] FWER on {len(test)} lesion-free unseen patients (nominal {a.alpha}): "
              + ", ".join(f"{m} {v:.3f}" for m, v in res["fwer"].items())
              + f"; paper-null flags {100 * res['paper_null_flagged_frac']:.1f}% of tissue"
              + f"  [{time.time()-t0:.0f}s]", flush=True)

        # ---- 3b. lesions inserted into the input, erased by the generator
        les = {}
        for f in test[:a.n_lesion]:
            x_np, s = load(f), mm(f)
            mask_np = tissue_mask(x_np)
            box = np.zeros_like(mask_np)
            box[32:96, 32:96, 32:96] = True
            edt = ndimage.distance_transform_edt(mask_np, sampling=(s, s, s)) * box
            c = np.unravel_index(int(np.argmax(edt)), edt.shape)
            base = prep(x_np, s, G, E, a, mask_np)
            for r_mm in (6.0, 10.0, 15.0):
                if edt[c] < r_mm + 3:
                    continue
                for delta in (-0.1, -0.2, -0.3):
                    off, T = lesion(x_np.shape, c, r_mm, delta, (s, s, s), DEV)
                    x2 = (base["x"] + off).clamp(0, 1)
                    d = prep(x2.cpu().numpy(), s, G, E, a, mask_np)
                    tt = T & base["mask"]
                    T_np = tt.cpu().numpy()
                    row = {"reproduced": float((d["r"] - base["r"])[tt].mean() / (x2 - base["x"])[tt].mean()),
                           "dpsnr": psnr(x2, d["r"]) - psnr(base["x"], base["r"])}
                    for m in METHODS:
                        A = anomaly_set(pv(nulls, m, d), mask_np, a.q, *th[m])
                        row[m] = detection(A, T_np, (s, s, s))
                    les.setdefault(f"r{r_mm:g}_d{delta:g}", []).append(row)
        summ = res["lesions"] = {}
        for cfg, rows in les.items():
            summ[cfg] = {"n": len(rows), "reproduced": float(np.mean([r["reproduced"] for r in rows])),
                         "dpsnr": float(np.mean([r["dpsnr"] for r in rows]))}
            for m in METHODS:
                ratio = [r[m]["ratio"] for r in rows if r[m]["size"]]
                summ[cfg][m] = {"detected": float(np.mean([r[m]["detected"] for r in rows])),
                                "dice": float(np.mean([r[m]["dice"] for r in rows])),
                                "ratio": float(np.median(ratio)) if ratio else float("nan")}
        print(f"[{tag}] lesions done  [{time.time()-t0:.0f}s]", flush=True)
        del G, E
        torch.cuda.empty_cache()

    for tag, res in out["ckpt"].items():
        print(f"\n===== generator {tag}: FWER " + ", ".join(f"{m} {v:.3f}" for m, v in res["fwer"].items())
              + f"  (nominal {a.alpha})")
        print(f"{'lesion':>11} {'n':>3} {'kept':>5} {'dPSNR':>7} | " + " | ".join(
            f"{m:>11} det  Dice  |A|/|T|" for m in METHODS))
        for cfg, v in res["lesions"].items():
            print(f"{cfg:>11} {v['n']:3d} {v['reproduced']:5.2f} {v['dpsnr']:+7.3f} | " + " | ".join(
                f"{'':>11} {v[m]['detected']:3.2f} {v[m]['dice']:5.3f} {v[m]['ratio']:7.2f}" for m in METHODS))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "generator_null.json"), "w"), indent=1)
    print(f"\nwrote results/generator_null.json  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", default=os.path.join(ROOT, "runs", "liver"),
                   help="training run folder, e.g. ../runs_r2/liver_adam")
    p.add_argument("--ckpts", default="epoch300,epoch50", help="liver_<tag>.pt in --run_dir")
    p.add_argument("--trained_on", type=int, default=140,
                   help="the run's --limit (0 = all); ignored when --run_dir "
                        "holds liver_split.json")
    p.add_argument("--n_fit", type=int, default=250)
    p.add_argument("--n_cal", type=int, default=250)
    p.add_argument("--n_test", type=int, default=0, help="cap on test patients (0 = all)")
    p.add_argument("--n_lesion", type=int, default=60)
    p.add_argument("--n_paper", type=int, default=30)
    p.add_argument("--per_subject", type=int, default=30000)
    p.add_argument("--sigma", type=float, default=4.0)
    p.add_argument("--denoise", type=float, default=2.0, help="pre-smoothing (mm) for the dn statistic")
    p.add_argument("--q", type=float, default=0.05)
    p.add_argument("--alpha", type=float, default=0.05)
    main(p.parse_args())
