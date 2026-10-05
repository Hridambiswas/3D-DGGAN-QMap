"""
TOPSIS closeness of the published 3D GANs per organ (equal weights), with the
method of interest emphasised; one panel per organ.

    python plot_topsis.py      # -> graphs/topsis/literature_closeness.png
"""
import csv
import os

import numpy as np
import matplotlib.pyplot as plt

from style import setup, save, bar, ROOT, BLUE, DEEMPH, INK2, ORGAN_TITLE

SRC = os.path.join(ROOT, "topsis", "outputs", "literature_ranking.csv")


def main():
    setup()
    rows = list(csv.DictReader(open(SRC)))
    organs = ["liver", "spine", "brain"]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.4), sharey=True)
    for ax, organ in zip(axes, organs):
        R = sorted((r for r in rows if r["organ"] == organ), key=lambda r: -float(r["closeness_equal"]))
        ax.set_xlim(-0.6, len(R) - 0.4)
        ax.set_ylim(0, 1.12)
        for i, r in enumerate(R):
            c = float(r["closeness_equal"])
            bar(ax, i, c, 0.56, BLUE if r["method"] == "3D-DGGAN" else DEEMPH)
            ax.annotate(f"{c:.2f}", xy=(i, c), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.5, color=INK2)
        ax.set_xticks(range(len(R)))
        ax.set_xticklabels([r["method"].replace("3D-alpha-WGAN", "3D-α-WGAN") for r in R],
                           rotation=35, ha="right", fontsize=7)
        ax.set_title(ORGAN_TITLE[organ], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("TOPSIS closeness (equal weights)")
    fig.tight_layout()
    save(fig, "literature_closeness", os.path.join(ROOT, "graphs", "topsis"))
    print("wrote graphs/topsis/literature_closeness.png")


if __name__ == "__main__":
    main()
