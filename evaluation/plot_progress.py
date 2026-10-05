"""
Plot training curves from the history written by train_local.py.

Run it any time, including while training is still going, to see whether
the run is healthy. It also prints the diagnostic checks that the first
8-epoch trial failed, so a bad run is obvious early instead of after days.

Usage:
    python plot_progress.py --organ liver --out_dir ../runs/liver
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def trend(vals, frac=0.25):
    """Mean of the last `frac` minus mean of the first `frac`."""
    n = max(int(len(vals) * frac), 1)
    return float(np.mean(vals[-n:]) - np.mean(vals[:n]))


def main(a):
    a.out_dir = a.out_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "runs", a.organ)
    path =os.path.join(a.out_dir, f"{a.organ}_history.json")
    h = json.load(open(path))
    if not h:
        raise SystemExit("history is empty")
    step = [r["step"] for r in h]
    get = lambda k: [r[k] for r in h]
    vpath = os.path.join(a.out_dir, f"{a.organ}_val.json")
    val = json.load(open(vpath)) if os.path.exists(vpath) else []

    fig, ax = plt.subplots(2, 4 if val else 3, figsize=(20 if val else 15, 7))
    panels = [("d", "critic loss (Wasserstein estimate)", False),
              ("adv", "generator adversarial term", False),
              ("L_dist", "L1 reconstruction (train)", True),
              ("L_sim", "1 - SSIM (train)", True),
              ("L_cont", "continuity", True),
              ("fake_std", "std of G(z)", False)]
    if val:
        vs = [r["step"] for r in val]
        for axis, key, title in ((ax[0, 3], "ssim_fg", "HELD-OUT in-body SSIM (higher = better)"),
                                 (ax[1, 3], "mae_fg", "HELD-OUT in-body MAE (lower = better)")):
            for tag, col in (("raw", "grey"), ("ema", "crimson")):
                if f"{tag}_{key}" in val[0]:
                    axis.plot(vs, [r[f"{tag}_{key}"] for r in val], lw=1.5, color=col, label=tag)
            axis.set_title(title, fontsize=10)
            axis.set_xlabel("step")
            axis.grid(alpha=0.25)
            axis.legend(fontsize=8)
    for axis, (key, title, lower_better) in zip([x for x in ax.ravel()
                                                 if not x.get_title()], panels):
        y = get(key)
        axis.plot(step, y, lw=0.9)
        if len(y) > 20:                       # running mean
            w = max(len(y) // 20, 2)
            axis.plot(step[w-1:], np.convolve(y, np.ones(w)/w, "valid"),
                      lw=2, color="crimson")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("step")
        axis.grid(alpha=0.25)
    fig.suptitle(f"{a.organ}: {len(h)} log points, "
                 f"{h[-1]['epoch']+1} epochs, {h[-1].get('hours',0):.1f} h")
    fig.tight_layout()
    out = os.path.join(a.out_dir, f"{a.organ}_progress.png")
    fig.savefig(out, dpi=130)
    print("saved", out)

    # ---- health checks ------------------------------------------------
    print(f"\nafter {h[-1]['epoch']+1} epochs / {h[-1]['step']} steps:")
    checks = []
    d_last = np.mean(get("d")[-max(len(h)//10, 1):])
    checks.append(("critic bounded", abs(d_last) < 50,
                   f"|d| = {abs(d_last):.1f} (diverging if it grows without limit)"))
    t_dist = trend(get("L_dist"))
    checks.append(("L_dist falling", t_dist < 0,
                   f"change = {t_dist:+.4f}"))
    t_sim = trend(get("L_sim"))
    checks.append(("L_sim falling", t_sim < 0,
                   f"change = {t_sim:+.4f}  (1 - SSIM; 1.0 means no similarity)"))
    sd = get("fake_std")
    checks.append(("no mode collapse", sd[-1] > 0.05,
                   f"std of G(z) = {sd[-1]:.3f}"))
    if val:
        k = "ema_ssim_fg" if "ema_ssim_fg" in val[0] else "raw_ssim_fg"
        best = max(val, key=lambda r: r[k])
        recent = val[-max(len(val) // 4, 1):]
        checks.append(("held-out improving", best in recent,
                       f"best in-body SSIM {best[k]:.4f} at step {best['step']} "
                       f"(latest {val[-1][k]:.4f}); <organ>_best.pt holds the best"))
    for name, ok, detail in checks:
        print(f"  [{'OK ' if ok else 'BAD'}] {name:18s} {detail}")
    if all(c[1] for c in checks):
        print("\nrun looks healthy.")
    else:
        print("\nsomething is off - see the failed checks above.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--organ", default="liver")
    p.add_argument("--out_dir", default=None, help="default: ../runs/<organ>")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
