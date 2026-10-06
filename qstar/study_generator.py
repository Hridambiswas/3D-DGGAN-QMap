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
n_eff and of local SD and mean), fitted on one set of unseen patients, turns
scores into z, which is then re-standardized by the patient's own median and
MAD (some patients are reconstructed uniformly worse). The context comes
from the generator's output for the omission test and from the reference
for the commission test (see METHODS). Clusters are formed at p < 0.001 and kept if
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
    python study_generator.py --organ liver --tag maisi_gen --pairs <maisi work>/pairs_gen --folds 3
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
    """Q-dn and D-dn scores (larger = worse) in R, and two context feature
    sets: the generator's local SD and mean ("gen") and the reference's ("ref"),
    each with n_eff."""
    xs, rs = smooth(x, DENOISE_MM, sp), smooth(r, DENOISE_MM, sp)
    win = Window(xs, mask, sp, SIGMA)
    q, mg, vg = win.q_moments(rs)
    ne = win.neff[mask]
    f = {"gen": torch.stack([ne, vg[mask].sqrt(), mg[mask]], 1),
         "ref": torch.stack([ne, win.vr[mask].sqrt(), win.mr[mask]], 1)}
    return {"Q-dn": -torch.atanh(q[mask].clamp(-0.999, 0.999)),
            "D-dn": torch.log((win.mr - mg)[mask].abs() + 1e-3)}, f, float(q[mask].mean())


# method -> (score, contexts whose z is maximized, two-sided). Two directional
# tests, each calibrated on its own:
#   D-gen  conditioned on the generator's appearance: targets OMISSION (the
#          scan has something the generator did not draw; the generator's
#          own context describes the tissue that should be there)
#   D-ref  conditioned on the reference's appearance: targets COMMISSION (the
#          generator drew something the scan does not have, which cannot
#          change the reference's context)
#   Q-dn   structural similarity after 2 mm smoothing, generator context
# Tried and dropped (null clusters of thousands of voxels, i.e. no power):
# the maximum over both contexts, a signed difference, and a 4-minus-25 mm
# band-pass of it; this generator's errors are regional biases and errors
# along edges, which those statistics pick up in every lesion-free patient.
METHODS = {"D-gen": ("D-dn", ("gen",), False), "D-ref": ("D-dn", ("ref",), False),
           "Q-dn": ("Q-dn", ("gen",), False)}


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
    """A reference x and the generator's output r: G(E(x)) for our
    generators, or a precomputed pair (x, r, mm) from an external generator
    (--pairs, e.g. maisi_pairs.py)."""

    def __init__(self, path, organ, mm, G, E):
        if path.endswith(".npz"):
            d = np.load(path)
            self.sid = os.path.basename(path)[:-4]
            x_np, r_np, mm = d["x"].astype(np.float32), d["r"].astype(np.float32), float(d["mm"])
        else:
            self.sid = os.path.basename(path)[:-4]
            x_np, r_np = np.load(path).astype(np.float32), None
        self.sp = (mm, mm, mm)
        self.mask_np = region_mask(x_np, organ)
        self.mask = torch.from_numpy(self.mask_np).to(DEV)
        self.x = torch.from_numpy(x_np).to(DEV)
        self.r = reconstruct(G, E, self.x) if r_np is None else torch.from_numpy(r_np).to(DEV)
        self.s, self.f, self.qmean = scores(self.x, self.r, self.mask, self.sp)


def context_nulls(fit_patients):
    """One context null per (score, context), fitted on the fit set."""
    fs = {ctx: [] for ctx in ("gen", "ref")}
    ss = {k: [] for k in ("Q-dn", "D-dn")}
    for p in fit_patients:
        k = torch.randperm(len(p.s["Q-dn"]), device=DEV)[:PER_SUBJECT]
        for ctx in fs:
            fs[ctx].append(p.f[ctx][k])
        for key in ss:
            ss[key].append(p.s[key][k])
    fs = {ctx: torch.cat(v) for ctx, v in fs.items()}
    ss = {key: torch.cat(v) for key, v in ss.items()}
    return {(key, ctx): ContextNull(fs[ctx], ss[key], NBINS) for key in ss for ctx in fs}


def pvalue(nulls, m, s, f):
    """Each context's z map is re-standardized by the patient's own median
    and MAD: generators reconstruct some patients uniformly worse than
    others, and a failure is a LOCAL deviation from the patient's own
    quality. Contexts combine by maximum, p-values by Bonferroni; the
    conformal threshold keeps the result valid."""
    key, ctxs, two = METHODS[m]
    zs = []
    for ctx in ctxs:
        z = nulls[(key, ctx)].z(f[ctx], s[key]).float()
        med = z.median()
        mad = (z - med).abs().median().clamp_min(1e-6) * 1.4826
        z = (z - med) / mad
        zs.append(z.abs() if two else z)
    z = torch.stack(zs).amax(0)
    return (torch.special.ndtr(-z) * len(zs) * (2 if two else 1)).clamp(max=1.0)


def null_repeats(a, unseen, patient):
    """The patient-level false-cluster rate over many random assignments of
    the unseen patients to fit, calibration and test sets (no failures
    injected): the guarantee is marginal over these assignments, and one
    assignment's rate varies with its calibration set."""
    out = {"tag": a.tag, "organ": a.organ, "n_unseen": len(unseen), "folds": a.folds, "repeats": []}
    t0 = time.time()
    for rep in range(a.null_repeats):
        rng = np.random.default_rng(seed_for(a.tag, "null-repeat", rep))
        hits, n = {m: 0 for m in METHODS}, 0
        for test, fit, cal in fold_roles(len(unseen), a.folds, rng):
            nulls = context_nulls(patient(i) for i in fit)
            cmax = {m: [] for m in METHODS}
            for i in cal:
                p = patient(i)
                cl = Clusters(p.mask_np)
                for m in METHODS:
                    cmax[m].append(cl.max_size(pvalue(nulls, m, p.s, p.f) < P_CF))
            c = {m: order_threshold(v) for m, v in cmax.items()}
            for i in test:
                p = patient(i)
                cl = Clusters(p.mask_np)
                for m in METHODS:
                    hits[m] += bool(cl.keep(pvalue(nulls, m, p.s, p.f) < P_CF, c[m], "gt").any())
                n += 1
            del nulls
            torch.cuda.empty_cache()
        out["repeats"].append({"n": n, **hits})
        print(f"[null repeat {rep + 1}/{a.null_repeats}] " + ", ".join(f"{m} {hits[m]}/{n}" for m in METHODS)
              + f"  [{time.time() - t0:.0f}s]", flush=True)
    path = os.path.join(HERE, "results", "generator", f"{a.tag}_null.json")
    json.dump(out, open(path, "w"), indent=1)
    tot = {m: sum(r[m] for r in out["repeats"]) / sum(r["n"] for r in out["repeats"]) for m in METHODS}
    print(f"mean false-cluster rate over {a.null_repeats} assignments: {tot} -> {path}")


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
    mm = lambda f: meta[os.path.basename(f)[:-4]]["organs"][a.organ]["mm_per_voxel"] if f.endswith(".npy") else 0
    if a.pairs:
        # an external generator: its outputs are given, so an omission is a
        # lesion in the scan that the output lacks by construction (MAISI
        # generates from anatomy labels, which do not contain the lesion)
        unseen = sorted(glob.glob(os.path.join(a.pairs, "*.npz")))
        G = E = None
        ck = {"epoch": -1}
    else:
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

    if a.null_repeats:
        return null_repeats(a, unseen, patient)

    out = {"tag": a.tag, "organ": a.organ,
           "weights": os.path.basename(a.weights) if a.weights else os.path.abspath(a.pairs),
           "n_unseen": len(unseen), "folds": [], "patients": []}
    sign = OMISSION_SIGN[a.organ]
    for fi, (test, fit, cal) in enumerate(roles):
        # 1. context nulls on the fit set, one per (score, context)
        nulls = context_nulls(patient(i) for i in fit)

        def pval(m, s, f):
            return pvalue(nulls, m, s, f)

        # 2. split-conformal extent threshold on the calibration set
        cmax = {m: [] for m in METHODS}
        for i in cal:
            p = patient(i)
            cl = Clusters(p.mask_np)
            for m in METHODS:
                cmax[m].append(cl.max_size(pval(m, p.s, p.f) < P_CF))
        c = {m: order_threshold(v) for m, v in cmax.items()}
        out["folds"].append({"fit": len(fit), "cal": len(cal), "test": len(test), "c": c})
        print(f"[fold {fi}] fit {len(fit)} cal {len(cal)} test {len(test)}  c = {c}  "
              f"[{time.time() - t0:.0f}s]", flush=True)
        torch.cuda.empty_cache()

        def anomaly(p, s, f, m, cl):
            return cl.keep(pval(m, s, f) < P_CF, c[m], "gt")

        # 3. test set
        for ti, i in enumerate(test[:a.max_test] if a.max_test else test):
            p = patient(i)
            cl = Clusters(p.mask_np)
            rr = np.random.default_rng(seed_for(a.tag, p.sid, "site"))
            row = {"sid": p.sid, "fold": fi, "qmean": p.qmean,
                   "psnr": psnr(p.x, p.r), "null": {}}
            for m in METHODS:
                A = anomaly(p, p.s, p.f, m, cl)
                row["null"][m] = {"any": bool(A.any()), "size": int(A.sum())}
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
                    r2 = p.r if G is None else reconstruct(G, E, x2)
                    s2, f2, q2 = scores(x2, r2, p.mask, p.sp)
                    kept = 0.0 if G is None else float((r2 - p.r)[T].mean() / (x2 - p.x)[T].mean())
                    fails[f"omission_r{r_mm:g}_d{d:g}"] = {
                        "kept": kept, "dpsnr": psnr(x2, r2) - row["psnr"], "dq": q2 - p.qmean,
                        **{m: detection_metrics(anomaly(p, s2, f2, m, cl), T_np, near, p.sp)
                           for m in METHODS}}
                for d in COMMISSION_DELTAS:
                    # commission: a blob in r that the reference does not have
                    off, T = lesion(p.x.shape, c0, r_mm, d, p.sp, DEV)
                    T_np = T.cpu().numpy() & p.mask_np
                    near = near_lesion(T_np, p.sp)
                    r3 = (p.r + off).clamp(0, 1)
                    s3, f3, q3 = scores(p.x, r3, p.mask, p.sp)
                    fails[f"commission_r{r_mm:g}_d{d:g}"] = {
                        "dpsnr": psnr(p.x, r3) - row["psnr"], "dq": q3 - p.qmean,
                        **{m: detection_metrics(anomaly(p, s3, f3, m, cl), T_np, near, p.sp)
                           for m in METHODS}}
            for r_mm in FLAT_RADII:
                w, T = lesion(p.x.shape, c0, r_mm, 1.0, p.sp, DEV)
                T_np = T.cpu().numpy() & p.mask_np
                near = near_lesion(T_np, p.sp)
                r4 = p.r * (1 - w) + w * smooth(p.r, 6.0, p.sp)
                s4, f4, q4 = scores(p.x, r4, p.mask, p.sp)
                fails[f"flattening_r{r_mm:g}"] = {
                    "dpsnr": psnr(p.x, r4) - row["psnr"], "dq": q4 - p.qmean,
                    **{m: detection_metrics(anomaly(p, s4, f4, m, cl), T_np, near, p.sp)
                       for m in METHODS}}
            row["failures"] = fails
            out["patients"].append(row)
            if ti % 10 == 0:
                print(f"  [fold {fi}] {ti + 1}/{len(test)} {p.sid}  [{time.time() - t0:.0f}s]", flush=True)
            del p
        torch.cuda.empty_cache()

    pts = out["patients"]
    out["fwer"] = {m: float(np.mean([r["null"][m]["any"] for r in pts])) for m in METHODS}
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
            f"{m} det {np.mean([x[m]['det'] for x in rows]):.2f}" for m in METHODS)
            + f"  dPSNR {np.mean([x['dpsnr'] for x in rows]):+.3f} dB")
    print(f"wrote {path}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--organ", required=True, choices=("liver", "spine", "brain"))
    p.add_argument("--tag", required=True)
    p.add_argument("--weights", default=None, help="one of our generators (G and E)")
    p.add_argument("--pairs", default=None,
                   help="or a folder of precomputed <sid>.npz pairs (x, r, mm) from an external generator")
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
    p.add_argument("--null_repeats", type=int, default=0,
                   help="only the false-cluster rate, over this many random role assignments")
    main(p.parse_args())
