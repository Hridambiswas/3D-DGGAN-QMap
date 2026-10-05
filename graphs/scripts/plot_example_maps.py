"""
The problem Q* solves, on one scan (the manuscript's first figure): the draft's
liver subject s0011 with a 10 mm lesion of contrast 0.10 (32 HU), after the
corruption model. Top row: the uncalibrated map 1 - Q (sigma = 4 mm), colour
everywhere. Bottom row: Q*'s two-stage anomaly set, coloured by z, colour only
where a claim is made. Three orthogonal planes through the lesion centre;
organ outline in ink, lesion outline in orange.

    python plot_example_maps.py      # needs the native crops (data/native)
"""
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage

from style import setup, save, ROOT, ORANGE, INK, INK2

sys.path.insert(0, os.path.join(ROOT, "qstar"))
from qstar import Window, lesion, bh, SIX  # noqa: E402
from study_native import (load, draw, LooNull, Rules, Clusters, lesion_centre,  # noqa: E402
                          seed_for, N_NULL, QFDR, DEV)

SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
# the anomaly set is drawn opaque with the dark half of the same ramp, so it
# stays visible over grayscale CT
SEQ_DARK = LinearSegmentedColormap.from_list("seq_blue_dark", ["#3987e5", "#256abf", "#184f95", "#0d366b"])
HALF_FIELD_MM = 60.0


def planes(v, c, half):
    """Axial (axis 2), coronal (axis 1) and sagittal (axis 0) slices through c,
    cropped to +-half voxels around c, in radiological convention: superior or
    anterior up, the patient's right (axial, coronal) or anterior (sagittal)
    on the viewer's left. Arrays are RAS: axis 0 L-R, axis 1 P-A, axis 2 I-S."""
    def crop(img, a, b):
        return img[max(a - half, 0):a + half, max(b - half, 0):b + half]
    ax_ = crop(v[:, :, c[2]], c[0], c[1])
    co_ = crop(v[:, c[1], :], c[0], c[2])
    sa_ = crop(v[c[0], :, :], c[1], c[2])
    return [np.fliplr(np.flipud(ax_.T)), np.fliplr(np.flipud(co_.T)), np.fliplr(np.flipud(sa_.T))]


def main():
    setup()
    organ, sid = "liver", "s0011"
    ref, mask_np, sp = load(organ, sid)
    mask = torch.from_numpy(mask_np).to(DEV)
    cl = Clusters(mask_np)
    gen = torch.Generator(device=DEV).manual_seed(seed_for(sid, "figure1"))
    wins = {s: Window(ref, mask, sp, s) for s in (2.5, 4.0, 6.0)}
    S = {s: [] for s in wins}
    for _ in range(N_NULL):
        v = draw(ref, sp, gen)
        for s in wins:
            S[s].append(-wins[s].q(v))
    nulls = {s: LooNull(S[s], mask) for s in wins}
    rule6 = Rules(nulls[6.0], cl, need=("clu",))
    centre, _ = lesion_centre(mask_np, sp, 10.0, np.random.default_rng(seed_for(sid, "centre")))
    off, T = lesion(ref.shape, centre, 10.0, 0.10, sp, DEV)
    test = draw(ref + off, sp, gen)
    q4 = wins[4.0].q(test)
    z = {s: nulls[s].z(-wins[s].q(test)) for s in wins}
    A6 = rule6.cluster(z[6.0])
    reg = ndimage.binary_dilation(A6, SIX, iterations=2) & mask_np
    A = np.zeros_like(mask_np)
    if reg.any():
        rv = torch.from_numpy(reg[mask_np]).to(DEV)
        sel = torch.zeros_like(rv)
        sel[rv] = bh(nulls[2.5].p(z[2.5], "loo")[rv], QFDR)
        A = cl.volume(sel)
    zvol = np.zeros(mask_np.shape, np.float32)
    zvol[mask_np] = z[2.5].cpu().numpy()
    T_np = T.cpu().numpy() & mask_np
    inter = int((A & T_np).sum())
    dice = 2 * inter / max(A.sum() + T_np.sum(), 1)

    img = test.cpu().numpy()
    one_minus_q = np.where(mask_np, 1 - q4.cpu().numpy(), np.nan)
    zshow = np.where(A, zvol, np.nan)
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 5.0))
    names = ("axial", "coronal", "sagittal")
    half = int(round(HALF_FIELD_MM / sp[0]))
    vmax_q = np.nanpercentile(one_minus_q, 99)
    layers = ((one_minus_q, SEQ, 0, vmax_q, 0.85),
              (zshow, SEQ_DARK, 2, max(4, np.nanmax(zshow) if A.any() else 4), 1.0))
    for row, (layer, cmap, vmin, vmax, alpha) in enumerate(layers):
        for col, (g, m, t, lay) in enumerate(zip(planes(img, centre, half),
                                                 planes(mask_np.astype(float), centre, half),
                                                 planes(T_np.astype(float), centre, half),
                                                 planes(layer, centre, half))):
            ax = axes[row][col]
            ax.imshow(g, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            im = ax.imshow(lay, cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha, interpolation="nearest")
            ax.contour(m, levels=[0.5], colors=[INK], linewidths=0.5)
            ax.contour(t, levels=[0.5], colors=[ORANGE], linewidths=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if row == 0:
                ax.set_title(names[col], loc="left")
        cb = fig.colorbar(im, ax=axes[row].tolist(), fraction=0.025, pad=0.01)
        cb.set_label("1 − Q (uncalibrated)" if row == 0 else "z on the anomaly set", color=INK2)
        cb.outline.set_visible(False)
    axes[0][0].set_ylabel("uncalibrated map", color=INK2)
    axes[1][0].set_ylabel("Q* anomaly set", color=INK2)
    fig.suptitle(f"Liver s0011, lesion r = 10 mm, Δ = 0.10 (32 HU): "
                 f"anomaly set {int(A.sum())} voxels, lesion {int(T_np.sum())}, Dice {dice:.2f}",
                 x=0.01, ha="left", fontsize=8, color=INK)
    save(fig, "example_maps", os.path.join(ROOT, "graphs", "qstar"), paper=True)
    print(f"anomaly set {int(A.sum())} voxels, lesion {int(T_np.sum())}, Dice {dice:.3f}")


if __name__ == "__main__":
    main()
