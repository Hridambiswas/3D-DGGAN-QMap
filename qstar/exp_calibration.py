"""
Candidate A -- is Q*'s null actually calibrated, and does a repair work?

Repeats the measurement behind the paper's Table VI (empirical / nominal
exceedance on pure-null input, interior vs four-voxel border shell) and adds
the cluster-level family-wise error on fresh null volumes, for three rules:

  paper   p = 1 - Phi(z); c_alpha = 0.95-quantile of the max cluster size of
          the null realisations' own (in-sample) z maps; clusters >= c kept
  pred_t  p from the Student predictive law sqrt(1+1/N) t_{N-1};
          c_alpha from leave-one-out null maps, order-statistic rule
  loo     p = rank of z among pooled leave-one-out null z (empirical);
          c_alpha as pred_t

and checks whether M4 (Eq. 8) changes z at all, and what each rule costs in
detection power on the paper's synthetic lesions.

Data: skull-stripped brain CT cubes (data/brain), whose brain mask is
exact (background is 0), at their own isotropic mm_per_voxel (1.2-1.6 mm,
close to the 1.5 mm of the paper's native-resolution analysis).

    python exp_calibration.py                 # ~5-10 min on the RTX A2000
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
sys.path.insert(0, HERE)
from qstar import (Window, NullModel, corrupt, lesion, deepest_point, detection,  # noqa: E402
                   largest_component, max_cluster, extent_threshold, anomaly_set)

RULES = ("paper", "pred_t", "loo")
PRULE = {"paper": "phi", "pred_t": "pred_t", "loo": "loo"}


def thresholds(null, mask_np, q, alpha):
    """c_alpha per rule from the null realisations."""
    out = {}
    ms = [max_cluster(null.pvalues(z, "phi"), mask_np, q) for z in null.z_in]
    out["paper"] = extent_threshold(ms, alpha, "quantile")
    for r in ("pred_t", "loo"):
        ms = [max_cluster(null.pvalues(z, PRULE[r]), mask_np, q) for z in null.z_loo]
        out[r] = extent_threshold(ms, alpha, "order")
    return out


def main(a):
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    root = os.path.join(HERE, "..")
    meta = json.load(open(os.path.join(root, "data", "metadata", "dataset_v2.json")))
    files = sorted(glob.glob(os.path.join(root, "data", "brain", "train", "*.npy")))
    files = [files[i] for i in np.linspace(0, len(files) - 1, a.subjects).round().astype(int)]
    gen = torch.Generator(device=dev).manual_seed(0)
    res = {"settings": vars(a), "subjects": [], "exceed": {}, "fwer": {}, "m4": [], "power": {}}
    acc = {}       # (setting, rule, region) -> [n<0.01, n<0.001, n]
    fw = {}        # (setting, rule) -> [false-positive volumes, volumes]
    t0 = time.time()

    for si, f in enumerate(files):
        sid = os.path.basename(f)[:-4]
        s = meta[sid]["organs"]["brain"]["mm_per_voxel"]
        sp = (s, s, s)
        ref = torch.from_numpy(np.load(f)).to(dev)
        mask_np = largest_component(ref.cpu().numpy() > 0.1)
        mask = torch.from_numpy(mask_np).to(dev)
        edt = ndimage.distance_transform_edt(mask_np)
        border = torch.from_numpy(edt[mask_np] <= 4).to(dev)
        regions = {"overall": torch.ones_like(border), "interior": ~border, "border": border}
        res["subjects"].append({"id": sid, "mm": s, "voxels": int(mask_np.sum()),
                                "border_frac": float(border.float().mean())})
        print(f"[{time.time()-t0:5.0f}s] {sid}: {mask_np.sum()} brain voxels at {s:.2f} mm", flush=True)

        settings = [(f"tau0_N{n}", n, 0.0, 0.0, a.M) for n in (12, 32)]
        if si < a.tau_subjects:
            settings += [(f"tau3_warp2_N{n}", n, 3.0, 2.0, a.M_tau) for n in (12, 32)]
        for name, N, tau, warp_mm, M in settings:
            win = Window(ref, mask, sp, a.sigma)
            raw = [win.q_tau(corrupt(ref, sp, gen, warp_mm=warp_mm), tau)[0] for _ in range(N)]
            null = NullModel([win.upper(q) for q in raw], mask)
            null_nom4 = NullModel(raw, mask) if name == "tau0_N32" else None
            th = thresholds(null, mask_np, a.q, a.alpha)
            for _ in range(M):
                qt = win.q_tau(corrupt(ref, sp, gen, warp_mm=warp_mm), tau)[0]
                z = null.z(win.upper(qt))
                for r in RULES:
                    p = null.pvalues(z, PRULE[r])
                    for g, reg in regions.items():
                        c = acc.setdefault((name, r, g), [0, 0, 0])
                        pr = p[reg]
                        c[0] += int((pr < 0.01).sum())
                        c[1] += int((pr < 0.001).sum())
                        c[2] += int(reg.sum())
                    cth, op = th[r]
                    A = anomaly_set(p, mask_np, a.q, cth, op)
                    e = fw.setdefault((name, r), [0, 0])
                    e[0] += int(A.any())
                    e[1] += 1
                if null_nom4 is not None:
                    z0 = null_nom4.z(qt)
                    res["m4"].append({"corr": float(torch.corrcoef(torch.stack([z, z0]))[0, 1]),
                                      "mean_abs_dz": float((z - z0).abs().mean()),
                                      "p99_abs_dz": float((z - z0).abs().quantile(0.99))})
            print(f"   {name}: thresholds " + ", ".join(f"{r} {th[r][0]:g}" for r in RULES)
                  + f"  [{time.time()-t0:.0f}s]", flush=True)

        # ---- power on the paper's lesions (N=32, tau=0), same rules
        win = Window(ref, mask, sp, a.sigma)
        null = NullModel([win.upper(win.q(corrupt(ref, sp, gen))) for _ in range(32)], mask)
        th = thresholds(null, mask_np, a.q, a.alpha)
        c, depth = deepest_point(mask_np, sp)
        for r_mm in (6.0, 10.0):
            for delta in (0.05, 0.10):
                off, T = lesion(ref.shape, c, r_mm, delta, sp, dev)
                T_np = T.cpu().numpy() & mask_np
                for _ in range(a.lesion_reps):
                    zt = null.z(win.upper(win.q(corrupt(ref + off, sp, gen))))
                    for r in RULES:
                        A = anomaly_set(null.pvalues(zt, PRULE[r]), mask_np, a.q, *th[r])
                        d = detection(A, T_np, sp)
                        res["power"].setdefault(f"r{r_mm:g}_d{delta:g}|{r}", []).append(d)
        print(f"   lesions done (depth {depth:.1f} mm)  [{time.time()-t0:.0f}s]", flush=True)

    # ---- summarise
    print("\n=== voxel-level calibration: empirical / nominal exceedance (Table VI style) ===")
    print(f"{'setting':>17} {'rule':>7} | {'overall .01':>11} {'.001':>6} | {'interior .01':>12} {'.001':>6} | {'border .01':>10} {'.001':>6}")
    for (name, r, g), (c1, c2, n) in sorted(acc.items()):
        res["exceed"].setdefault(name, {}).setdefault(r, {})[g] = {"p01": c1 / n / 0.01, "p001": c2 / n / 0.001}
    for name in res["exceed"]:
        for r in RULES:
            e = res["exceed"][name][r]
            print(f"{name:>17} {r:>7} | {e['overall']['p01']:10.2f}x {e['overall']['p001']:5.2f}x | "
                  f"{e['interior']['p01']:11.2f}x {e['interior']['p001']:5.2f}x | "
                  f"{e['border']['p01']:9.2f}x {e['border']['p001']:5.2f}x")
    print(f"\n=== cluster-level family-wise error on pure-null volumes (nominal {a.alpha}) ===")
    for (name, r), (k, n) in sorted(fw.items()):
        res["fwer"].setdefault(name, {})[r] = {"fwer": k / n, "volumes": n}
        print(f"{name:>17} {r:>7} | FWER {k / n:.3f}  ({k}/{n} null volumes with a false cluster)")
    if res["m4"]:
        m = res["m4"]
        print(f"\n=== M4 (Eq. 8) on vs off, same null draws: corr(z) {np.mean([x['corr'] for x in m]):.6f}, "
              f"mean |dz| {np.mean([x['mean_abs_dz'] for x in m]):.4f}, "
              f"99th pct |dz| {np.mean([x['p99_abs_dz'] for x in m]):.4f}")
    print("\n=== detection power on synthetic lesions (sigma 4 mm, N=32, tau 0) ===")
    print(f"{'lesion':>12} {'rule':>7} | {'detected':>8} {'Dice':>6} {'|A|/|T|':>8}")
    summ = {}
    for k, lst in res["power"].items():
        cfg, r = k.split("|")
        summ[k] = {"detected": float(np.mean([d["detected"] for d in lst])),
                   "dice": float(np.mean([d["dice"] for d in lst])),
                   "ratio": float(np.nanmean([d["ratio"] if d["size"] else np.nan for d in lst]))
                   if any(d["size"] for d in lst) else float("nan")}
        print(f"{cfg:>12} {r:>7} | {summ[k]['detected']:8.2f} {summ[k]['dice']:6.3f} {summ[k]['ratio']:8.2f}")
    res["power_summary"] = summ
    res.pop("power")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", "calibration.json"), "w"), indent=1)
    print(f"\nwrote results/calibration.json  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", type=int, default=6)
    p.add_argument("--tau_subjects", type=int, default=3)
    p.add_argument("--M", type=int, default=100, help="fresh null volumes per subject")
    p.add_argument("--M_tau", type=int, default=40)
    p.add_argument("--lesion_reps", type=int, default=8)
    p.add_argument("--sigma", type=float, default=4.0)
    p.add_argument("--q", type=float, default=0.05)
    p.add_argument("--alpha", type=float, default=0.05)
    main(p.parse_args())
