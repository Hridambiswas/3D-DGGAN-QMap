"""
Q*-G on real generator output (qstar/study_generator.py):

  qstarg_fwer       share of lesion-free unseen patients with any reported
                    cluster: the draft's corruption null against the two
                    directional Q*-G tests (exact 95% intervals, 5% target)
  qstarg_power      detection rate against failure contrast, one line per
                    failure radius: omission (generator-context test) and
                    commission (reference-context test)

    python plot_generator_null.py --tag r2_liver_adam
"""
import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from style import setup, save, bar, whisker, marker_kw, ROOT, BLUE, ORANGE, AQUA, DEEMPH, MUTED, INK2

HU = {"liver": 320, "spine": 1400, "brain": 200}   # width of each organ's intensity window
LABEL = {"r2_liver_adam": "liver, r2 Adam", "v1_liver": "liver, first run",
         "r2_spine_adam": "spine, r2 Adam", "r2_brain_rmsprop_half": "brain, r2 RMSprop (52)"}


def cp(k, n):
    return (stats.beta.ppf(0.025, k, n - k + 1) if k else 0.0,
            stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


def main(a):
    setup()
    R = json.load(open(os.path.join(ROOT, "qstar", "results", "generator", f"{a.tag}.json")))
    pts = R["patients"]
    out = os.path.join(ROOT, "graphs", "generator_null")
    title = LABEL.get(a.tag, a.tag)

    # ---- false-cluster rates
    tests = [("published", "corruption\nnull", DEEMPH),
             ("D-gen", "Q*-G\nomission", BLUE),
             ("D-ref", "Q*-G\ncommission", BLUE),
             ("Q-dn", "local SSIM\n(2 mm)", DEEMPH)]
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.set_xlim(-0.6, len(tests) - 0.4)
    ax.set_ylim(0, 1.3)
    for i, (key, name, color) in enumerate(tests):
        flags = [p["null"][key]["any"] for p in pts if key in p["null"]]
        if not flags:
            continue
        k, n = int(sum(flags)), len(flags)
        bar(ax, i, max(k / n, 0.004), 0.56, color)
        lo, hi = cp(k, n)
        whisker(ax, i, lo, hi)
        ax.annotate(f"{100 * k / n:.1f}%\n(n={n})", xy=(i, hi), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.axhline(0.05, color=MUTED, lw=0.8)
    ax.set_yticks([0.05, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xticks(range(len(tests)))
    ax.set_xticklabels([t[1] for t in tests], fontsize=7)
    ax.set_ylabel("lesion-free patients with a\nreported cluster (target 5%)")
    ax.set_title(f"Real generator output: {title}", loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, f"qstarg_fwer_{a.tag}", out, paper=(a.tag == "r2_liver_adam"))

    # ---- detection against contrast
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4), sharey=True)
    for ax, (kind, key, deltas, name) in zip(axes, (
            ("omission", "D-gen", (0.1, 0.2, 0.3, 0.5), "omission: lesion in the scan, erased by G"),
            ("commission", "D-ref", (0.1, 0.2, 0.3, 0.5, 0.8), "commission: blob added to G's output"))):
        for r, color in zip((6, 10, 15), (AQUA, ORANGE, BLUE)):
            y = [np.mean([p["failures"][f"{kind}_r{r}_d{d:g}"][key]["det"] for p in pts]) for d in deltas]
            ax.plot(deltas, y, color=color, label=f"radius {r} mm", **marker_kw(color))
        ax.set_title(name, loc="left", fontsize=7.5)
        ax.set_xlabel(f"contrast Δ (window units; ×{HU[R['organ']]} HU)")
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("patients where it is found")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    save(fig, f"qstarg_power_{a.tag}", out, paper=(a.tag == "r2_liver_adam"))
    print("wrote Q*-G figures for", a.tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="r2_liver_adam")
    main(p.parse_args())
