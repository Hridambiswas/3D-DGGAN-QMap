"""
Candidate B, part 2 -- does Q*-G have POWER once the generator is good?

The liver generator of ../runs/liver is too far from its data for any
localised claim (its normal local error, ~40 HU of bias, is as large as the
lesions; see exp_generator_null.py). The brain generator is much closer, and
the brain mask is exact (skull-stripped CT, background 0). Only 11 brains
were never seen by it (data/brain/val), so this is a leave-one-out
study: each held-out brain is the test patient once; the context null is fit
and the conformal extent threshold calibrated on the other 10 (attainable
level alpha = 1/11 with 10 calibration patients). The strictly split version
with hundreds of patients is the liver run in exp_generator_null.py.

Lesions: hyperdense spheres (haemorrhage-like) of +0.1/+0.2/+0.3 (20/40/60 HU
in the -50..150 HU brain window), radius 6/10/15 mm, at the deepest point of
the brain, inserted into the INPUT of G(E(.)).

    python exp_generator_null_brain.py      # ~5-10 min
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))
from qstar import (NullModel, corrupt, lesion, detection, deepest_point,  # noqa: E402
                   largest_component, max_cluster, extent_threshold, anomaly_set)
from exp_generator_null import prep, ContextNull, METHODS, pv, psnr, DEV  # noqa: E402
from dggan3d import load_generator  # noqa: E402


def brain_mask(x_np):
    return largest_component(x_np > 0.1)


def main(a):
    torch.backends.cudnn.benchmark = True
    meta = json.load(open(os.path.join(ROOT, "data", "metadata", "dataset_v2.json")))
    val = sorted(glob.glob(os.path.join(ROOT, "data", "brain", "val", "*.npy")))
    mm = lambda f: meta[os.path.basename(f)[:-4]]["organs"]["brain"]["mm_per_voxel"]
    t0 = time.time()
    out = {"settings": vars(a), "n_val": len(val), "ckpt": {}}
    alpha = 1.0 / (len(val))           # best attainable with len(val)-1 calibration patients
    for tag in a.ckpts.split(","):
        G, E, _ = load_generator(os.path.join(ROOT, "runs", "brain", f"brain_{tag}.pt"), DEV)
        subj = []
        for f in val:
            x_np = np.load(f).astype(np.float32)
            m_np = brain_mask(x_np)
            d = prep(x_np, mm(f), G, E, a, m_np)
            k = torch.randperm(len(d["raw"]["Q"]), device=DEV)[:a.per_subject]
            d["sample"] = {st: (d[st]["f"][k], {key: d[st][key][k] for key in ("Q", "D")}) for st in ("raw", "dn")}
            d["x_np"], d["s"] = x_np, mm(f)
            subj.append(d)
        res = out["ckpt"][tag] = {"fwer": {}, "lesions": {}}
        fp = {m: 0 for m in METHODS}
        fp["paper-null"] = 0
        les = {}
        gen = torch.Generator(device=DEV).manual_seed(2)
        for t, dt in enumerate(subj):
            others = [d for i, d in enumerate(subj) if i != t]
            nulls = {}
            for m, (st, key, nb) in METHODS.items():
                nulls[m] = ContextNull(torch.cat([d["sample"][st][0] for d in others]),
                                       torch.cat([d["sample"][st][1][key] for d in others]), nb)
            th = {m: extent_threshold([max_cluster(pv(nulls, m, d), d["mask_np"], a.q) for d in others],
                                      alpha, "order") for m in METHODS}
            for m in METHODS:
                fp[m] += int(anomaly_set(pv(nulls, m, dt), dt["mask_np"], a.q, *th[m]).any())
            win = dt["raw"]["win"]
            pn = NullModel([win.q(corrupt(dt["x"], dt["sp"], gen)) for _ in range(19)], dt["mask"])
            ms = [max_cluster(pn.pvalues(z, "phi"), dt["mask_np"], a.q) for z in pn.z_in]
            fp["paper-null"] += int(anomaly_set(pn.pvalues(pn.z(win.q(dt["r"])), "phi"), dt["mask_np"], a.q,
                                                *extent_threshold(ms, 0.05, "quantile")).any())
            c, depth = deepest_point(dt["mask_np"], dt["sp"])
            for r_mm in (6.0, 10.0, 15.0):
                for delta in (0.1, 0.2, 0.3):
                    off, T = lesion(dt["x_np"].shape, c, r_mm, delta, dt["sp"], DEV)
                    x2 = (dt["x"] + off * dt["mask"]).clamp(0, 1)
                    d2 = prep(x2.cpu().numpy(), dt["s"], G, E, a, dt["mask_np"])
                    tt = T & dt["mask"]
                    row = {"reproduced": float((d2["r"] - dt["r"])[tt].mean() / (x2 - dt["x"])[tt].mean()),
                           "dpsnr": psnr(x2, d2["r"]) - psnr(dt["x"], dt["r"])}
                    for m in METHODS:
                        A = anomaly_set(pv(nulls, m, d2), dt["mask_np"], a.q, *th[m])
                        row[m] = detection(A, tt.cpu().numpy(), dt["sp"])
                    les.setdefault(f"r{r_mm:g}_d+{delta:g}", []).append(row)
            print(f"[{tag}] fold {t + 1}/{len(subj)} done  [{time.time()-t0:.0f}s]", flush=True)
        res["fwer"] = {m: v / len(subj) for m, v in fp.items()}
        for cfg, rows in les.items():
            res["lesions"][cfg] = {"n": len(rows), "reproduced": float(np.mean([r["reproduced"] for r in rows])),
                                   "dpsnr": float(np.mean([r["dpsnr"] for r in rows]))}
            for m in METHODS:
                ratio = [r[m]["ratio"] for r in rows if r[m]["size"]]
                cen = [r[m]["centroid_mm"] for r in rows if r[m]["detected"]]
                res["lesions"][cfg][m] = {"detected": float(np.mean([r[m]["detected"] for r in rows])),
                                          "dice": float(np.mean([r[m]["dice"] for r in rows])),
                                          "ratio": float(np.median(ratio)) if ratio else float("nan"),
                                          "centroid_mm": float(np.median(cen)) if cen else float("nan")}
        del G, E, subj
        torch.cuda.empty_cache()

    for tag, res in out["ckpt"].items():
        print(f"\n===== brain generator {tag}: FWER over {len(val)} held-out brains "
              f"(attainable level 1/{len(val)} = {1/len(val):.3f}): "
              + ", ".join(f"{m} {v:.3f}" for m, v in res["fwer"].items()))
        print(f"{'lesion':>11} {'kept':>5} {'dPSNR':>7} | " + " | ".join(f"{m:>11} det  Dice |A|/|T|" for m in METHODS))
        for cfg, v in res["lesions"].items():
            print(f"{cfg:>11} {v['reproduced']:5.2f} {v['dpsnr']:+7.3f} | " + " | ".join(
                f"{'':>11} {v[m]['detected']:3.2f} {v[m]['dice']:5.3f} {v[m]['ratio']:6.2f}" for m in METHODS))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "generator_null_brain.json"), "w"), indent=1)
    print(f"\nwrote results/generator_null_brain.json  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", default="epoch350,epoch100", help="brain_<tag>.pt in ../runs/brain")
    p.add_argument("--per_subject", type=int, default=40000)
    p.add_argument("--sigma", type=float, default=4.0)
    p.add_argument("--denoise", type=float, default=2.0)
    p.add_argument("--q", type=float, default=0.05)
    main(p.parse_args())
