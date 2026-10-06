"""
Figures of the Q* studies on native-resolution crops (qstar/study_native.py):

  calibration_fwer        false-cluster rate on lesion-free volumes per rule
                          and organ, 95% intervals over subjects, 5% target
                          (_warp: 2 mm warp; _replication: five null sets)
  calibration_subjects    each subject's false-cluster rate over all its null
                          sets, published rule against Q*, with the range a
                          rule exactly at 5% would show
  detection_by_contrast   detection rate and Dice against lesion contrast:
                          SSIM, local difference, both combined, published
  structure               detection of failures that keep the local mean
  misalignment            detected-to-true volume ratio under a 2 mm warp

Each is written per organ to graphs/<organ>/ where it makes sense, and as
one multi-organ figure to graphs/qstar/ and the manuscript.

    python plot_qstar.py
"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt

from style import (setup, save, ref_line, marker_kw, whisker, bar, ROOT, BLUE, ORANGE, AQUA,
                   YELLOW, DEEMPH, INK2, MUTED, ORGAN_TITLE)

ORGANS = ("liver", "spine", "brain")
NATIVE = os.path.join(ROOT, "qstar", "results", "native")
OUT = os.path.join(ROOT, "graphs", "qstar")
RULES = [("cluster", "Q* (cluster rule)"), ("maxstat", "voxel max-statistic"),
         ("corrected", "BH-formed, corrected"), ("bh_only", "BH only"),
         ("published", "parametric (6 maps)")]


def summary():
    p = os.path.join(NATIVE, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def records(study, organ):
    p = os.path.join(NATIVE, f"{study}_{organ}.jsonl")
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def complete_replication(S, o):
    """The replication summary once it covers every calibration subject."""
    r = S[o].get("replication", {})
    return r if r and r.get("subjects") == S[o]["calibration"].get("subjects") else {}


def fig_calibration(S):
    """Intervals resample subjects (a null set's test volumes share its
    threshold); the replication panel pools every null set of a subject."""
    blocks = [("tau0", "", lambda o: S[o]["calibration"].get("tau0", {}).get("fwer", {}), RULES),
              ("tau3_warp2", "_warp", lambda o: S[o]["calibration"].get("tau3_warp2", {}).get("fwer", {}),
               RULES),
              ("replication", "_replication", lambda o: complete_replication(S, o),
               [r for r in RULES if r[0] in ("cluster", "maxstat", "published")])]
    for cond, tag, get, rules in blocks:
        organs = [o for o in ORGANS if S.get(o, {}).get("calibration", {}).get("tau0") and get(o)]
        if not organs:
            continue
        fig, axes = plt.subplots(1, len(organs), figsize=(2.4 * len(organs) + 0.9, 2.3), sharey=True,
                                 squeeze=False)
        for ax, o in zip(axes[0], organs):
            f = get(o)
            ax.set_xlim(-0.6, len(rules) - 0.4)
            ax.set_ylim(0, 0.32)
            for i, (key, _) in enumerate(rules):
                if key not in f:
                    continue
                r = f[key]
                bar(ax, i, r["rate"], 0.56, BLUE if key == "cluster" else DEEMPH)
                lo, hi = r.get("subject_boot", r["cp"])
                whisker(ax, i, lo, min(hi, 0.32))
            ax.axhline(0.05, color=MUTED, lw=0.8, zorder=1)
            ax.set_yticks([0, 0.05, 0.1, 0.2, 0.3])
            ax.set_xticks(range(len(rules)))
            ax.set_xticklabels([n for _, n in rules], rotation=35, ha="right")
            n = f.get("cluster", {}).get("n", 0)
            ax.set_title(f"{ORGAN_TITLE[o]}  ({n:,} lesion-free volumes)", loc="left")
            ax.grid(axis="x", visible=False)
        axes[0][0].set_ylabel("volumes with a false cluster\n(target 5%)")
        axes[0][0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        fig.tight_layout()
        save(fig, f"calibration_fwer{tag}", OUT)


def subject_sets(o):
    """Each subject's null sets at tau 0: the calibration's own and, once the
    replication covers every subject, the replication's."""
    cal = {r["sid"]: r["conditions"]["tau0"]["fwer"] for r in records("calibration", o)}
    rep = {r["sid"]: [s["fwer"] for s in r["sets"]] for r in records("replication", o)}
    if cal and set(rep) >= set(cal):
        return {sid: [f] + rep[sid] for sid, f in cal.items()}
    return {sid: [f] for sid, f in cal.items()}


def exact_rule_band(n_sets, tests=10, n_null=39, alpha=0.05, q=(0.05, 0.95), draws=200_000):
    """Range of a subject's rate for a rule exactly at alpha whose threshold
    is the order statistic of n_null maps: each null set's conditional rate
    is Beta(N + 1 - k, k), its test volumes binomial given it."""
    k = int(np.ceil((n_null + 1) * (1 - alpha)))
    rng = np.random.default_rng(1)
    F = rng.beta(n_null + 1 - k, k, (draws, n_sets))
    rate = rng.binomial(tests, F).sum(1) / (tests * n_sets)
    return np.quantile(rate, q)


def fig_subjects():
    data = {o: subject_sets(o) for o in ORGANS}
    data = {o: d for o, d in data.items() if d}
    if not data:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    rng = np.random.default_rng(0)
    xt, xl = [], []
    for j, (o, subj) in enumerate(data.items()):
        n_sets = len(next(iter(subj.values())))
        for k, (key, color, name) in enumerate((("published", DEEMPH, "parametric"),
                                                ("cluster", BLUE, "Q*"))):
            v = np.array([np.mean([f for s in sets for f in s[key]]) for sets in subj.values()])
            x = j * 2.6 + k
            if key == "cluster":
                lo, hi = exact_rule_band(n_sets)
                ax.fill_between([x - 0.4, x + 0.4], lo, hi, color=DEEMPH, alpha=0.35, linewidth=0,
                                zorder=1, label="exact 5% rule, 90% range" if j == 0 else None)
            ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=14, color=color,
                       edgecolor="#fcfcfb", linewidth=0.6, zorder=3,
                       label=name if j == 0 else None)
            xt.append(x)
            xl.append(f"{ORGAN_TITLE[o]}\n{name}")
    ax.axhline(0.05, color=MUTED, lw=0.8, zorder=2, label="5% target")
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=6.5)
    ax.set_ylabel("false-cluster rate per subject")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    h, l = ax.get_legend_handles_labels()
    order = [l.index(n) for n in ("parametric", "Q*", "exact 5% rule, 90% range", "5% target")]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=2, fontsize=6.5, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "calibration_subjects", OUT, paper=True)


DET = [("q*_4mm", "Q* (SSIM), 4 mm", BLUE), ("difference_4mm", "local difference, 4 mm", ORANGE),
       ("combined_4mm", "both, calibrated maximum", AQUA), ("published_4mm", "parametric, 4 mm", DEEMPH)]


def fig_detection(S, metrics=("detection", "dice"), name="detection_by_contrast", paper=False):
    """One row per metric, one panel per organ; the manuscript uses the
    detection row alone (its Dice is in the detection table)."""
    organs = [o for o in ORGANS if S.get(o, {}).get("detection")]
    if not organs:
        return
    deltas = ("0.05", "0.1", "0.2")
    rows = len(metrics)
    fig, axes = plt.subplots(rows, len(organs), figsize=(2.4 * len(organs) + 0.6, 1.9 * rows + 0.5),
                             sharex=True, sharey="row", squeeze=False)
    for j, o in enumerate(organs):
        # the combined study repeats the detection draws and adds the combination
        pc = {**S[o].get("combined", {}).get("per_config", {}), **S[o]["detection"]["per_config"]}
        for key, label, color in DET:
            if key not in pc:
                continue
            for i, m in enumerate(metrics):
                y = [np.mean([pc[key][f"r{r}_d{d}"]["detection"]["rate"] if m == "detection"
                              else pc[key][f"r{r}_d{d}"]["dice"]["mean"] for r in ("4", "6", "10")])
                     for d in deltas]
                axes[i][j].plot([float(d) for d in deltas], y, color=color, label=label, **marker_kw(color))
        axes[0][j].set_title(ORGAN_TITLE[o], loc="left")
        axes[-1][j].set_xlabel("lesion contrast Δ (window units)")
        axes[-1][j].set_xticks([0.05, 0.1, 0.2])
    for i, m in enumerate(metrics):
        if m == "detection":
            axes[i][0].set_ylim(-0.03, 1.03)
            axes[i][0].set_ylabel("detection rate")
            axes[i][0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        else:
            axes[i][0].set_ylim(-0.02, max(0.6, max(a.get_ylim()[1] for a in axes[i])))
            axes[i][0].set_ylabel("Dice")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.14 if rows == 1 else 0.06, 1, 1))
    save(fig, name, OUT, paper=paper)


STRUCT = [("flatten_r6", "texture\n6 mm"), ("flatten_r10", "texture\n10 mm"),
          ("checker_r6_a0.02", "checker .02\n6 mm"), ("checker_r10_a0.02", "checker .02\n10 mm"),
          ("checker_r6_a0.05", "checker .05\n6 mm"), ("checker_r10_a0.05", "checker .05\n10 mm")]


def fig_structure(S):
    organs = [o for o in ORGANS if S.get(o, {}).get("structure")]
    if not organs:
        return
    fig, axes = plt.subplots(1, len(organs), figsize=(2.6 * len(organs) + 0.6, 2.5), sharey=True,
                             squeeze=False)
    dets = DET[:3]
    w = 0.26
    for ax, o in zip(axes[0], organs):
        pc = S[o]["structure"]["per_config"]
        for i, (cfg, _) in enumerate(STRUCT):
            for k, (key, name, color) in enumerate(dets):
                if key in pc and cfg in pc[key]:
                    ax.bar(i + (k - 1) * w, pc[key][cfg]["detection"]["rate"], w * 0.92, color=color,
                           linewidth=0, label=name if i == 0 else None)
        ax.set_xticks(range(len(STRUCT)))
        ax.set_xticklabels([n for _, n in STRUCT], fontsize=6)
        ax.set_ylim(0, 1.04)
        ax.set_title(ORGAN_TITLE[o], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("share detected")
    axes[0][0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "structure", OUT)


MIS = [("published_warpfree_tau0", "parametric,\nwarp-free null"), ("warpfree_tau0", "Q* rule,\nwarp-free null"),
       ("matched_tau0", "matched null,\nτ = 0"), ("matched_tau3", "matched null,\nτ = 3 mm")]


def fig_misalignment(S):
    organs = [o for o in ORGANS if S.get(o, {}).get("misalignment")]
    if not organs:
        return
    fig, axes = plt.subplots(1, len(organs), figsize=(2.4 * len(organs) + 0.6, 2.4), sharey=True,
                             squeeze=False)
    for ax, o in zip(axes[0], organs):
        m = S[o]["misalignment"]["r10_d0.2"]
        vals = [m[k]["ratio"]["median"] if k in m else np.nan for k, _ in MIS]
        ax.set_xlim(-0.6, len(MIS) - 0.4)
        ax.set_yscale("log")
        ax.set_ylim(0.3, 3000)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(plt.NullLocator())
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.bar(i, v, 0.56, color=BLUE if i == 3 else DEEMPH, linewidth=0)
                ax.annotate(f"{v:.1f}", xy=(i, v), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.5, color=INK2)
        ax.axhline(1, color=MUTED, lw=0.8)
        ax.set_xticks(range(len(MIS)))
        ax.set_xticklabels([n for _, n in MIS], fontsize=6.5, rotation=30, ha="right")
        ax.set_title(ORGAN_TITLE[o], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("detected / true volume")
    fig.tight_layout()
    save(fig, "misalignment", OUT)


def main():
    setup()
    S = summary()
    fig_calibration(S)
    fig_subjects()
    fig_detection(S)
    fig_detection(S, ("detection",), "detection_rate", paper=True)
    fig_structure(S)
    fig_misalignment(S)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
