"""
Q*-G: Q* on real generator output, calibrated against the generator's own
errors on patients it never saw (the revised Sec. VI-I).

For a reference x and its reconstruction r = G(E(x)), the score at each
voxel of the analysis region R is either
  Q-dn  the local similarity of the two (Eq. 5) after smoothing both at
        2 mm, because no generator reproduces a scan's noise realisation, or
  D-dn  the log absolute difference of their local means (in the organ's
        HU window), which SSIM's relative luminance term understates.
A context null (mean and SD of the score within bins of window truncation
n_eff and of the generator's local SD and mean), fitted on one set of unseen
patients, turns scores into z. Clusters are formed at p < 0.001 and kept if
larger than c, the ceil((n+1)(1-alpha))-th smallest largest-cluster size over
a second, calibration set of unseen patients: split conformal, so for a new
exchangeable patient P(any false cluster) <= alpha whatever the generator's
error distribution, and however rough the context model is (that only costs
power). A third set is tested:

  lesion-free   the measured patient-level false-cluster rate
  omission      a lesion inserted into x, which the generator erases
  commission    a blob added to r that the generator did not produce
  flattening    r replaced by its 6 mm local mean inside a sphere: anatomy
                the generator should have drawn is missing

With few unseen patients the three roles rotate over three folds, so every
patient is tested once. The draft's corruption-model null (published rule)
is applied to the same reconstructions for contrast.

    python study_generator.py --organ liver --tag r2_liver_adam \
        --weights ../weights/r2_liver_adam_best.pt --split ../data/splits/r2_liver_adam.json \
        --data_root <folder holding liver/{train,val}> --folds 3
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
from qstar import Window, blur, lesion, largest_component  # noqa: E402
from exp_generator_null import ContextNull, smooth  # noqa: E402
from study_native import (LooNull, Rules, Clusters, order_threshold, detection_metrics,  # noqa: E402
                          near_lesion, draw, seed_for, P_CF, ALPHA, N_NULL)
from dggan3d import load_generator  # noqa: E402

DEV = "cuda"
SIGMA = 4.0
DENOISE_MM = 2.0
NBINS = (10, 10, 4)
PER_SUBJECT = 30000
# analysis region: body tissue (HU > -20) for the abdominal crops, the brain
# itself for the skull-stripped brain crops
REGION = {"liver": 0.25, "spine": 0.10, "brain": 0.10}
# omission lesions follow each organ's typical pathology: hypodense liver
# lesions, lytic (hypodense) vertebral lesions, hyperdense (haemorrhage) brain
OMISSION_SIGN = {"liver": -1.0, "spine": -1.0, "brain": 1.0}
RADII = (6.0, 10.0, 15.0)
# contrasts in the organ's [0,1] window (liver: x 320 HU). The weaker ones
# are within a typical generator's normal local error, so the sweep extends
# far enough to find the smallest failure each generator lets Q*-G detect.
OMISSION_DELTAS = (0.10, 0.20, 0.30, 0.50)
COMMISSION_DELTAS = (0.10, 0.20, 0.30, 0.50, 0.80)
FLAT_RADII = (10.0, 15.0, 20.0)


def region_mask(x_np, organ):
    return largest_component(ndimage.binary_opening(x_np > REGION[organ], iterations=1))


@torch.no_grad()
def reconstruct(G, E, x):
    return ((G(E((x * 2 - 1)[None, None])) + 1) / 2)[0, 0]


def scores(x, r, mask, sp):
    """Q-dn and D-dn scores (larger = worse) and context features in R."""
    xs, rs = smooth(x, DENOISE_MM, sp), smooth(r, DENOISE_MM, sp)
    win = Window(xs, mask, sp, SIGMA)
    q, mg, vg = win.q_moments(rs)
    f = torch.stack([win.neff[mask], vg[mask].sqrt(), mg[mask]], 1)
    return {"Q-dn": -torch.atanh(q[mask].clamp(-0.999, 0.999)),
            "D-dn": torch.log((win.mr - mg)[mask].abs() + 1e-3)}, f, float(q[mask].mean())


def psnr(a, b):
    return float(10 * torch.log10(1 / ((a - b) ** 2).mean()))


def site(mask_np, sp, r_mm, rng):
    box = np.zeros_like(mask_np)
    box[32:96, 32:96, 32:96] = True
    edt = ndimage.distance_transform_edt(mask_np, sampling=sp) * box
    cand = np.argwhere(edt >= r_mm + 3.0)
    if len(cand) == 0:
        c = np.unravel_index(int(np.argmax(edt)), edt.shape)
    else:
        c = cand[rng.integers(len(cand))]
    return tuple(int(v) for v in c)


class Patient:
    def __init__(self, path, organ, mm, G, E):
        self.sid = os.path.basename(path)[:-4]
        x_np = np.load(path).astype(np.float32)
        self.sp = (mm, mm, mm)
        self.mask_np = region_mask(x_np, organ)
        self.mask = torch.from_numpy(self.mask_np).to(DEV)
        self.x = torch.from_numpy(x_np).to(DEV)
        self.r = reconstruct(G, E, self.x)
        self.s, self.f, self.qmean = scores(self.x, self.r, self.mask, self.sp)


def fold_roles(n_items, folds, rng):
    order = rng.permutation(n_items)
    parts = np.array_split(order, folds)
    if folds == 1:
        raise ValueError("use --sizes for a single split")
    for i in range(folds):
        yield parts[i], parts[(i + 1) % folds], parts[(i + 2) % folds]


def main(a):
    torch.backends.cudnn.benchmark = True
    meta = json.load(open(os.path.join(ROOT, "data", "metadata", "dataset_v2.json")))
    mm = lambda f: meta[os.path.basename(f)[:-4]]["organs"][a.organ]["mm_per_voxel"]
    tr = sorted(glob.glob(os.path.join(a.data_root, a.organ, "train", "*.npy")))
    va = sorted(glob.glob(os.path.join(a.data_root, a.organ, "val", "*.npy")))
    if a.split:
        seen = set(json.load(open(a.split))["train"])
        unseen = [f for f in tr if os.path.basename(f)[:-4] not in seen] + va
    else:
        unseen = tr[a.trained_on:] + va
    G, E, ck = load_generator(a.weights, DEV)
    rng = np.random.default_rng(seed_for(a.tag, "roles"))
    if a.folds > 1:
        roles = list(fold_roles(len(unseen), a.folds, rng))
    else:
        o = rng.permutation(len(unseen))
        nf, nc = a.sizes
        roles = [(o[nf + nc:], o[:nf], o[nf:nf + nc])]
    print(f"{a.tag}: {len(unseen)} unseen {a.organ} patients, {len(roles)} fold(s); "
          f"weights epoch {ck.get('epoch', -1) + 1}", flush=True)
    t0 = time.time()

    def patient(i):
        return Patient(unseen[i], a.organ, mm(unseen[i]), G, E)

    out = {"tag": a.tag, "organ": a.organ, "weights": os.path.basename(a.weights),
           "n_unseen": len(unseen), "folds": [], "patients": []}
    sign = OMISSION_SIGN[a.organ]
    for fi, (test, fit, cal) in enumerate(roles):
        # 1. context null on the fit set
        fs, ss = [], {k: [] for k in ("Q-dn", "D-dn")}
        for i in fit:
            p = patient(i)
            k = torch.randperm(len(p.f), device=DEV)[:PER_SUBJECT]
            fs.append(p.f[k])
            for key in ss:
                ss[key].append(p.s[key][k])
        fs = torch.cat(fs)
        nulls = {key: ContextNull(fs, torch.cat(v), NBINS) for key, v in ss.items()}
        del fs, ss
        # 2. split-conformal extent threshold on the calibration set
        cmax = {key: [] for key in nulls}
        for i in cal:
            p = patient(i)
            cl = Clusters(p.mask_np)
            for key, n_ in nulls.items():
                cmax[key].append(cl.max_size(n_.p(p.f, p.s[key]) < P_CF))
        c = {key: order_threshold(v) for key, v in cmax.items()}
        out["folds"].append({"fit": len(fit), "cal": len(cal), "test": len(test), "c": c})
        print(f"[fold {fi}] fit {len(fit)} cal {len(cal)} test {len(test)}  c = {c}  "
              f"[{time.time() - t0:.0f}s]", flush=True)
        torch.cuda.empty_cache()

        def anomaly(p, s, f, key, cl):
            return cl.keep(nulls[key].p(f, s[key]) < P_CF, c[key], "gt")

        # 3. test set
        for ti, i in enumerate(test[:a.max_test] if a.max_test else test):
            p = patient(i)
            cl = Clusters(p.mask_np)
            rr = np.random.default_rng(seed_for(a.tag, p.sid, "site"))
            row = {"sid": p.sid, "fold": fi, "qmean": p.qmean,
                   "psnr": psnr(p.x, p.r), "null": {}}
            for key in nulls:
                A = anomaly(p, p.s, p.f, key, cl)
                row["null"][key] = {"any": bool(A.any()), "size": int(A.sum())}
            if ti < a.n_published:
                # the draft's corruption null on this patient's reconstruction
                gen = torch.Generator(device=DEV).manual_seed(seed_for(p.sid, "corruption"))
                win = Window(p.x, p.mask, p.sp, SIGMA)
                n_ = LooNull([-win.q(draw(p.x, p.sp, gen)) for _ in range(N_NULL)], p.mask)
                A = Rules(n_, cl, need=("pub",)).published(n_.z(-win.q(p.r)))
                row["null"]["published"] = {"any": bool(A.any()),
                                            "frac": float(A.sum() / p.mask_np.sum())}
            fails = {}
            c0 = site(p.mask_np, p.sp, max(FLAT_RADII), rr)
            for r_mm in RADII:
                for d in OMISSION_DELTAS:
                    # omission: the lesion is in x; does the generator draw it?
                    off, T = lesion(p.x.shape, c0, r_mm, sign * d, p.sp, DEV)
                    T_np = T.cpu().numpy() & p.mask_np
                    near = near_lesion(T_np, p.sp)
                    x2 = (p.x + off).clamp(0, 1)
                    r2 = reconstruct(G, E, x2)
                    s2, f2, q2 = scores(x2, r2, p.mask, p.sp)
                    kept = float((r2 - p.r)[T].mean() / (x2 - p.x)[T].mean())
                    fails[f"omission_r{r_mm:g}_d{d:g}"] = {
                        "kept": kept, "dpsnr": psnr(x2, r2) - row["psnr"], "dq": q2 - p.qmean,
                        **{key: detection_metrics(anomaly(p, s2, f2, key, cl), T_np, near, p.sp)
                           for key in nulls}}
                for d in COMMISSION_DELTAS:
                    # commission: a blob in r that the reference does not have
                    off, T = lesion(p.x.shape, c0, r_mm, d, p.sp, DEV)
                    T_np = T.cpu().numpy() & p.mask_np
                    near = near_lesion(T_np, p.sp)
                    r3 = (p.r + off).clamp(0, 1)
                    s3, f3, q3 = scores(p.x, r3, p.mask, p.sp)
                    fails[f"commission_r{r_mm:g}_d{d:g}"] = {
                        "dpsnr": psnr(p.x, r3) - row["psnr"], "dq": q3 - p.qmean,
                        **{key: detection_metrics(anomaly(p, s3, f3, key, cl), T_np, near, p.sp)
                           for key in nulls}}
            for r_mm in FLAT_RADII:
                w, T = lesion(p.x.shape, c0, r_mm, 1.0, p.sp, DEV)
                T_np = T.cpu().numpy() & p.mask_np
                near = near_lesion(T_np, p.sp)
                r4 = p.r * (1 - w) + w * smooth(p.r, 6.0, p.sp)
                s4, f4, q4 = scores(p.x, r4, p.mask, p.sp)
                fails[f"flattening_r{r_mm:g}"] = {
                    "dpsnr": psnr(p.x, r4) - row["psnr"], "dq": q4 - p.qmean,
                    **{key: detection_metrics(anomaly(p, s4, f4, key, cl), T_np, near, p.sp)
                       for key in nulls}}
            row["failures"] = fails
            out["patients"].append(row)
            if ti % 10 == 0:
                print(f"  [fold {fi}] {ti + 1}/{len(test)} {p.sid}  [{time.time() - t0:.0f}s]", flush=True)
            del p
        torch.cuda.empty_cache()

    pts = out["patients"]
    out["fwer"] = {key: float(np.mean([r["null"][key]["any"] for r in pts])) for key in ("Q-dn", "D-dn")}
    pub = [r["null"]["published"] for r in pts if "published" in r["null"]]
    if pub:
        out["fwer"]["published"] = float(np.mean([x["any"] for x in pub]))
        out["published_flagged_frac"] = float(np.mean([x["frac"] for x in pub]))
    os.makedirs(os.path.join(HERE, "results", "generator"), exist_ok=True)
    path = os.path.join(HERE, "results", "generator", f"{a.tag}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"false-cluster rate on {len(pts)} lesion-free unseen patients: {out['fwer']}"
          + (f"; the published rule flags {100 * out['published_flagged_frac']:.0f}% of R" if pub else ""))
    for kind in ("omission_r15_d0.5", "commission_r10_d0.5", "commission_r15_d0.8", "flattening_r20"):
        rows = [r["failures"][kind] for r in pts]
        print(f"  {kind:22s} " + "  ".join(
            f"{key} det {np.mean([x[key]['det'] for x in rows]):.2f}" for key in ("Q-dn", "D-dn"))
            + f"  dPSNR {np.mean([x['dpsnr'] for x in rows]):+.3f} dB")
    print(f"wrote {path}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--organ", required=True, choices=("liver", "spine", "brain"))
    p.add_argument("--tag", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--split", default=None, help="the run's <organ>_split.json (preferred)")
    p.add_argument("--trained_on", type=int, default=0,
                   help="without --split: the run trained on the first N sorted volumes")
    p.add_argument("--data_root", default=os.path.join(ROOT, "data"))
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--sizes", type=int, nargs=2, default=(250, 250),
                   help="with --folds 1: fit and calibration set sizes; the rest is tested")
    p.add_argument("--n_published", type=int, default=20,
                   help="test patients that also get the draft's corruption null")
    p.add_argument("--max_test", type=int, default=0, help="cap on test patients per fold (smoke tests)")
    main(p.parse_args())
