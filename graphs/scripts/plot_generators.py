"""
Held-out reconstruction quality of every generator run, by training epoch,
one panel per organ (liver, spine, brain). Every point is evaluate.py's
score on all held-out patients of that organ, so runs are compared on the
same patients; the mean training volume is drawn as a reference.

    python plot_generators.py
writes graphs/<organ>/heldout_<metric>_by_epoch.png for each organ and
paper/revision/figures/generators_heldout.pdf
"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt

from style import (setup, save, ref_line, fit_ylim, marker_kw, ROOT, BLUE, ORANGE, AQUA, YELLOW, INK2,
                   ORGAN_TITLE)

HU = {"liver": 320, "spine": 1400, "brain": 200}
# run label -> (results folder, colour); fixed order and colour per run
RUNS = {
    "liver": [("first run (140 vol., sagittal)", "v1/liver", AQUA),
              ("r2 RMSprop", "r2/liver_rmsprop", ORANGE),
              ("r2 Adam", "r2/liver_adam", BLUE)],
    "spine": [("first run (128 vol., sagittal)", "v1/spine", AQUA),
              ("r2 Adam", "r2/spine_adam", BLUE)],
    "brain": [("first run (105 vol., sagittal)", "v1/brain", AQUA),
              ("r2 RMSprop", "r2/brain_rmsprop", ORANGE),
              ("r2 Adam", "r2/brain_adam", BLUE),
              ("r2 RMSprop, 52 vol.", "r2/brain_rmsprop_half", YELLOW)]}
METRICS = {"ssim_fg": ("held-out in-body SSIM", 1.0), "mae_fg": ("held-out in-body MAE (HU)", None)}


def load(organ):
    out = []
    for label, folder, color in RUNS[organ]:
        p = os.path.join(ROOT, "results", *folder.split("/"), "eval", "eval.json")
        if not os.path.exists(p):
            continue
        e = json.load(open(p))
        pts = sorted((c["epoch"], c["val"]) for t, c in e["ckpt"].items() if t.startswith("ep"))
        out.append((label, color, pts, e))
    return out


def scale(organ, metric, v):
    return v * HU[organ] if metric == "mae_fg" else v


def panel(ax, organ, metric, runs):
    better = max if metric == "ssim_fg" else min
    ys, ends = [], []
    for label, color, pts, e in runs:
        x = [p[0] for p in pts]
        y = [scale(organ, metric, p[1][metric]) for p in pts]
        ax.plot(x, y, color=color, label=label, **marker_kw(color))
        ys += y
        ends.append((y[-1], x[-1]))
    if runs:
        # label only the best final value; the legend carries the others
        yb, xb = better(ends)
        ax.annotate(f"{yb:.3f}" if metric == "ssim_fg" else f"{yb:.0f} HU", xy=(xb, yb),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK2)
        b = scale(organ, metric, runs[-1][3]["baseline_mean"][metric])
        # the label goes on the side of the line where the curves end up not being
        above_end = sum(y_ > b for y_, _ in ends) > len(ends) / 2
        ref_line(ax, b, "mean training volume", where="right-below" if above_end else "right-above")
        fit_ylim(ax, ys + [b])
    ax.set_title(ORGAN_TITLE[organ], loc="left")
    ax.set_xlabel("epoch")
    ax.set_xlim(30, 440)
    ax.set_xticks([50, 100, 200, 300, 400])


def main():
    setup()
    data = {o: load(o) for o in RUNS}
    for metric, (ylabel, _) in METRICS.items():
        for organ, runs in data.items():
            fig, ax = plt.subplots(figsize=(3.4, 2.4))
            panel(ax, organ, metric, runs)
            ax.set_ylabel(ylabel)
            ax.legend(loc="lower right" if metric == "ssim_fg" else "upper right")
            save(fig, f"heldout_{metric}_by_epoch", os.path.join(ROOT, "graphs", organ))
    # manuscript: SSIM for the three organs side by side
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55))
    for ax, (organ, runs) in zip(axes, data.items()):
        panel(ax, organ, "ssim_fg", runs)
    axes[0].set_ylabel("held-out in-body SSIM")
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l.split(" (")[0], h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "generators_heldout", os.path.join(ROOT, "graphs", "generators"), paper=True)
    print("wrote held-out curves for", ", ".join(o for o, r in data.items() if r))


if __name__ == "__main__":
    main()
