"""
Judge training on reconstruction quality and images, not on loss scale.

A large WGAN critic value is not by itself divergence. What cannot mislead
is whether G(E(x)) is getting closer to x, measured on held-out volumes the
model never trained on, and whether the pictures look better.

Compares the run's latest checkpoint against a reference checkpoint
(default: the newest archived <organ>_epochN.pt in the same run, else
nothing) and writes a picture of real vs reconstruction vs samples.

Samples are drawn the way the model generates, z = 0.5 n + 0.5 E(x) with x
a held-out volume. G(N(0, I)) is not shown: G never sees pure noise in
training and its output there is measurably out of distribution.

Usage:
    python check_progress.py --organ liver --run_dir ../runs_r2/liver
    python check_progress.py --ckpt ../runs/liver/liver_latest.pt \
                             --ref  ../weights/r2_liver_rmsprop_best.pt
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
from dggan3d import load_generator, data_guided_sample  # noqa: E402

# Plane cuts of a TotalSegmentator RAS array (axis 0 L-R, 1 P-A, 2 I-S).
PLANES = {"axial": lambda v: np.rot90(v[:, :, v.shape[2] // 2]),
          "coronal": lambda v: np.rot90(v[:, v.shape[1] // 2, :]),
          "sagittal": lambda v: np.rot90(v[v.shape[0] // 2, :, :])}


def evaluate(G, E, vols):
    """Reconstruction error and sample diversity on volumes never trained on."""
    maes, mses, samples = [], [], []
    torch.manual_seed(0)
    with torch.no_grad():
        for v in vols:
            x = torch.from_numpy(v * 2 - 1).unsqueeze(0).unsqueeze(0)
            r = G(E(x))
            maes.append(float((r - x).abs().mean()))
            mses.append(float(((r - x) ** 2).mean()))
            samples.append(data_guided_sample(G, E, x).numpy()[0, 0])
    g = np.stack(samples)
    # diversity: mean pairwise distance between generated samples
    d = [float(np.abs(g[i] - g[j]).mean())
         for i in range(len(g)) for j in range(i + 1, len(g))]
    return np.mean(maes), np.mean(mses), float(np.mean(d)), g


def newest_archive(run_dir, organ):
    found = []
    for p in glob.glob(os.path.join(run_dir, f"{organ}_epoch*.pt")):
        m = re.search(r"_epoch(\d+)\.pt$", p)
        if m:
            found.append((int(m.group(1)), p))
    return max(found)[1] if found else ""


def main(a):
    run_dir = a.run_dir or os.path.join(HERE, "..", "runs", a.organ)
    a.ckpt = a.ckpt or os.path.join(run_dir, f"{a.organ}_latest.pt")
    a.ref = a.ref if a.ref is not None else newest_archive(run_dir, a.organ)
    a.val_dir = a.val_dir or os.path.join(HERE, "..", "data", a.organ, "val")
    a.out = a.out or os.path.join(run_dir, "progress_check.png")

    val = sorted(glob.glob(os.path.join(a.val_dir, "*.npy")))[:a.n]
    if not val:
        raise SystemExit(f"no volumes in {a.val_dir}")
    vols = [np.load(f) for f in val]
    print(f"evaluating on {len(vols)} HELD-OUT volumes (never trained on)\n")

    rows = []
    for tag, path in (("reference", a.ref), ("current", a.ckpt)):
        if not path or not os.path.exists(path):
            print(f"  {tag}: {path or '(none)'} missing, skipped")
            continue
        G, E, ck = load_generator(path)
        ep = ck.get("epoch", -1) + 1
        mae, mse, div, g = evaluate(G, E, vols)
        rows.append((tag, ep, mae, mse, div, g, G, E))
        print(f"  {tag:10s} epoch {ep:4d}  recon MAE {mae:.4f}  "
              f"MSE {mse:.4f}  sample diversity {div:.4f}")
    if not rows:
        raise SystemExit("no checkpoint found - has training saved yet?")

    if len(rows) == 2:
        (_, e0, m0, _, d0, *_), (_, e1, m1, _, d1, *_) = rows
        print(f"\n  epoch {e0} -> {e1}:")
        print(f"    MAE       {m0:.4f} -> {m1:.4f}   "
              f"({'IMPROVED' if m1 < m0 else 'WORSE'} by {abs(m1-m0)/m0*100:.1f}%)")
        print(f"    diversity {d0:.4f} -> {d1:.4f}   "
              f"({'ok' if d1 > 0.02 else 'COLLAPSING'})")

    real = vols[0]
    names = list(PLANES)
    fig, ax = plt.subplots(len(names), len(rows) + 2, figsize=(4 * (len(rows) + 2), 4 * len(names)))
    with torch.no_grad():
        recs = [(G(E(torch.from_numpy(real * 2 - 1)[None, None])).numpy()[0, 0] + 1) / 2
                for (_, _, _, _, _, _, G, E) in rows]
    sample = (rows[-1][5][1 if len(vols) > 1 else 0] + 1) / 2
    for r_, pname in enumerate(names):
        cut = PLANES[pname]
        ax[r_, 0].imshow(cut(real), cmap="gray", vmin=0, vmax=1)
        ax[r_, 0].set_title(f"REAL (held out) {pname}", fontsize=10)
        for c, ((tag, ep, mae, *_), rec) in enumerate(zip(rows, recs), start=1):
            ax[r_, c].imshow(cut(rec), cmap="gray", vmin=0, vmax=1)
            ax[r_, c].set_title(f"recon ep{ep} (MAE {mae:.3f}) {pname}", fontsize=10)
        ax[r_, -1].imshow(cut(sample), cmap="gray", vmin=0, vmax=1)
        ax[r_, -1].set_title(f"sample 0.5n+0.5E(x) {pname}", fontsize=10)
    for x_ in ax.ravel():
        x_.axis("off")
    fig.suptitle("Reconstruction of a held-out volume: is it getting closer to real?")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print(f"\n  saved {a.out}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--organ", default="liver")
    p.add_argument("--run_dir", default=None, help="default: ../runs/<organ>")
    p.add_argument("--ckpt", default=None, help="default: <run_dir>/<organ>_latest.pt")
    p.add_argument("--ref", default=None,
                   help="default: newest <organ>_epochN.pt archive in the run")
    p.add_argument("--val_dir", default=None, help="default: ../data/<organ>/val")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--out", default=None)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
