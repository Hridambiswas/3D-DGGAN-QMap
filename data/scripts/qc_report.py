"""
Final quality check on the v2 training set.

Run this before starting a multi-day training job. It is the last gate: a
defect that reaches the GAN costs days, and most of these defects are
invisible when flicking through a few slices by eye.

Checks performed, each with a pass/fail:
  * volume count and the train/val split
  * shape, dtype and value range
  * non-finite values
  * intensity consistency across subjects (the v1 failure mode)
  * saturation, i.e. detail destroyed by clipping
  * per-volume contrast, and outliers on it
  * near-duplicate volumes, which would bias both training and any
    later memorization analysis
  * an overall montage for visual inspection

Usage (from data/scripts, or just run RUN_QC.bat):
    python qc_report.py --root .. --organ liver
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_all(root, organ, split, sub=3):
    files = sorted(glob.glob(os.path.join(root, organ, split, "*.npy")))
    vols = [np.load(f, mmap_mode="r") for f in files]
    small = [np.asarray(v[::sub, ::sub, ::sub], dtype=np.float32) for v in vols]
    return files, vols, small


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:34s} {detail}")
    return ok


def main(a):
    print(f"\n{'='*76}\nQC report: {a.root}/{a.organ}\n{'='*76}")
    ftr, vtr, str_ = load_all(a.root, a.organ, "train")
    fva, vva, sva = load_all(a.root, a.organ, "val")
    if not ftr:
        raise SystemExit(f"no training volumes under {a.root}/{a.organ}/train")

    alls = str_ + sva
    results = []

    n = len(ftr) + len(fva)
    results.append(check("volume count", len(ftr) >= 100,
                         f"{len(ftr)} train + {len(fva)} val = {n}"))
    frac = len(fva) / max(n, 1)
    results.append(check("train/val split", 0.05 <= frac <= 0.20,
                         f"val is {frac*100:.1f}% of the data"))

    shapes = {v.shape for v in vtr + vva}
    results.append(check("uniform shape", len(shapes) == 1, f"{shapes}"))
    dtypes = {v.dtype for v in vtr + vva}
    results.append(check("uniform dtype", dtypes == {np.dtype('float32')}, f"{dtypes}"))

    mn = min(float(s.min()) for s in alls)
    mx = max(float(s.max()) for s in alls)
    results.append(check("value range in [0,1]", mn >= -1e-6 and mx <= 1 + 1e-6,
                         f"{mn:.4f} .. {mx:.4f}"))
    finite = all(np.isfinite(s).all() for s in alls)
    results.append(check("all finite", finite, "no NaN or Inf" if finite else "NaN/Inf present"))

    means = np.array([float(s.mean()) for s in alls])
    stds = np.array([float(s.std()) for s in alls])
    sats = np.array([float((s >= 0.999).mean()) for s in alls])

    results.append(check("intensity consistency", means.std() < 0.10,
                         f"spread of per-volume means = {means.std():.4f} "
                         f"(v1 brain was 0.20 and unusable)"))
    results.append(check("saturation", sats.mean() < 0.02,
                         f"{sats.mean()*100:.2f}% of voxels clipped at 1.0"))
    results.append(check("contrast", stds.mean() > 0.05,
                         f"mean within-volume std = {stds.mean():.4f}"))

    # An unusual volume is not a broken one. Reviewing the first spine
    # flag showed s1194 to be a cervical/neck scan among thoracolumbar
    # ones -- real anatomy, higher contrast because of the air around the
    # neck -- and the tail was continuous (z = 4.15, 3.57, 3.44) rather
    # than a detached outlier. So statistical outliers are reported for
    # review, and only genuinely degenerate volumes fail the gate.
    z = np.abs(stds - stds.mean()) / (stds.std() + 1e-9)
    odd = np.nonzero(z > 4)[0]
    names_all = [os.path.basename(f) for f in ftr + fva]
    if len(odd):
        print(f"  [note] {len(odd)} unusual-contrast volume(s) for review: "
              + ", ".join(f"{names_all[i]} (z={z[i]:.1f})" for i in odd[:5]))
    broken = int((stds < 0.02).sum())
    results.append(check("no degenerate volumes", broken == 0,
                         f"{broken} volumes with contrast below 0.02"))

    # near-duplicate detection on coarse signatures
    sig = np.stack([s.ravel()[::17] for s in alls])
    sig = (sig - sig.mean(1, keepdims=True)) / (sig.std(1, keepdims=True) + 1e-9)
    corr = sig @ sig.T / sig.shape[1]
    np.fill_diagonal(corr, 0)
    dup = int((corr > 0.995).sum() // 2)
    results.append(check("no near-duplicates", dup == 0,
                         f"{dup} pairs with correlation > 0.995"))

    names = [os.path.basename(f) for f in ftr + fva]
    results.append(check("unique subject ids", len(set(names)) == len(names),
                         f"{len(set(names))} unique of {len(names)}"))

    meta_path = os.path.join(a.root, "metadata", "dataset_v2.json")
    if os.path.exists(meta_path):
        try:
            meta = json.load(open(meta_path))
            mmv = [r["organs"][a.organ]["mm_per_voxel"] for r in meta.values()
                   if a.organ in r.get("organs", {})]
            if mmv:
                print(f"\n  scale: {min(mmv):.2f}-{max(mmv):.2f} mm/voxel "
                      f"(median {np.median(mmv):.2f}) - recorded per subject, "
                      f"so true anatomical size is recoverable")
        except Exception as e:
            print(f"  (metadata unreadable: {e})")

    fig, ax = plt.subplots(3, 6, figsize=(17, 8.5))
    idx = np.linspace(0, len(str_) - 1, 6).astype(int)
    for c, i in enumerate(idx):
        v = np.asarray(vtr[i])
        for r, sl in enumerate((v[64], v[:, 64], v[:, :, 64])):
            ax[r, c].imshow(sl, cmap="gray", vmin=0, vmax=1, origin="lower")
            ax[r, c].axis("off")
        ax[0, c].set_title(os.path.basename(ftr[i]), fontsize=8)
    for r, nm in enumerate(("axial", "coronal", "sagittal")):
        ax[r, 0].set_ylabel(nm)
    fig.suptitle(f"{a.organ}: {len(ftr)} training volumes, 6 sampled")
    fig.tight_layout()
    out = os.path.join(a.root, "metadata", f"qc_{a.organ}.png")
    fig.savefig(out, dpi=110)

    print(f"\n  montage -> {out}")
    n_fail = sum(1 for r in results if not r)
    print(f"\n{'='*76}")
    if n_fail == 0:
        print(f"ALL {len(results)} CHECKS PASSED - safe to start training")
    else:
        print(f"{n_fail} of {len(results)} CHECKS FAILED - do not start training yet")
    print(f"{'='*76}\n")
    return n_fail


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="..")
    p.add_argument("--organ", default="liver")
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
