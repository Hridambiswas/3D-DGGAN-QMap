"""
The problem Q* solves, on one scan (the manuscript's first figure): the draft's
liver subject s0011 with a 10 mm lesion of contrast 0.10 (32 HU), after the
corruption model. Columns: the uncalibrated map 1 - Q (sigma = 4 mm), colour
everywhere; Q*'s anomaly set from local SSIM alone; and from SSIM and the
local intensity difference combined by the calibrated maximum. Anomaly sets
are coloured by z, and only where a claim is made. Rows: axial and coronal
planes through the lesion centre; organ outline in ink, lesion in orange.

    python plot_example_maps.py      # needs the native crops (data/native)
"""
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from style import setup, save, ROOT, ORANGE, INK, INK2

sys.path.insert(0, os.path.join(ROOT, "qstar"))
from qstar import Window, lesion  # noqa: E402
from study_native import (load, draw, LooNull, Rules, Clusters, MaxRule, lesion_centre,  # noqa: E402
                          seed_for, N_NULL, DEV)

SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
# anomaly sets are drawn opaque with the dark half of the same ramp, so they
# stay visible over grayscale CT
SEQ_DARK = LinearSegmentedColormap.from_list("seq_blue_dark", ["#3987e5", "#256abf", "#184f95", "#0d366b"])
HALF_FIELD_MM = 50.0
Z_CAP = 20.0


def planes(v, c, half):
    """Axial (axis 2) and coronal (axis 1) slices through c, cropped to +-half
    voxels around c, in radiological convention: superior or anterior up, the
    patient's right on the viewer's left. Arrays are RAS: axis 0 L-R, axis 1
    P-A, axis 2 I-S."""
    def crop(img, a, b):
        return img[max(a - half, 0):a + half, max(b - half, 0):b + half]
    ax_ = crop(v[:, :, c[2]], c[0], c[1])
    co_ = crop(v[:, c[1], :], c[0], c[2])
    return [np.fliplr(np.flipud(ax_.T)), np.fliplr(np.flipud(co_.T))]


def dice(A, T):
    return 2 * int((A & T).sum()) / max(int(A.sum() + T.sum()), 1)


def main():
    setup()
    organ, sid = "liver", "s0011"
    ref, mask_np, sp = load(organ, sid)
    mask = torch.from_numpy(mask_np).to(DEV)
    cl = Clusters(mask_np)
    gen = torch.Generator(device=DEV).manual_seed(seed_for(sid, "figure1"))
    win = Window(ref, mask, sp, 4.0)
    S, Sd = [], []
    for _ in range(N_NULL):
        v = draw(ref, sp, gen)
        S.append(-win.q(v))
        Sd.append((win.avg(v) - win.mr).abs())
    null, nulld = LooNull(S, mask), LooNull(Sd, mask)
    rq = Rules(null, cl, need=("clu",))
    mx = MaxRule((null, nulld), cl)
    centre, _ = lesion_centre(mask_np, sp, 10.0, np.random.default_rng(seed_for(sid, "centre")))
    off, T = lesion(ref.shape, centre, 10.0, 0.10, sp, DEV)
    test = draw(ref + off, sp, gen)
    q = win.q(test)
    z, zd = null.z(-q), nulld.z((win.avg(test) - win.mr).abs())
    Aq = rq.cluster(z)
    Ac, zm = mx.cluster([z, zd])
    T_np = T.cpu().numpy() & mask_np

    def on_set(A, zv):
        vol = np.full(mask_np.shape, np.nan, np.float32)
        vol[mask_np] = zv.cpu().numpy()
        return np.where(A, vol, np.nan)

    img = test.cpu().numpy()
    one_minus_q = np.where(mask_np, 1 - q.cpu().numpy(), np.nan)
    zq, zc = on_set(Aq, z), on_set(Ac, zm)
    # the difference statistic's z runs far higher than SSIM's; a capped scale
    # (marked on the colour bar) keeps SSIM's set readable
    zmax = Z_CAP
    cols = [(one_minus_q, SEQ, 0, float(np.nanpercentile(one_minus_q, 99)), 0.85,
             "uncalibrated 1 − Q"),
            (zq, SEQ_DARK, 2, zmax, 1.0, f"Q*, SSIM (Dice {dice(Aq, T_np):.2f})"),
            (zc, SEQ_DARK, 2, zmax, 1.0, f"Q*, SSIM + difference (Dice {dice(Ac, T_np):.2f})")]
    half = int(round(HALF_FIELD_MM / sp[0]))
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 5.3))
    ims = []
    for col, (layer, cmap, vmin, vmax, alpha, title) in enumerate(cols):
        for row, (g, m, t, lay) in enumerate(zip(planes(img, centre, half),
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
                ax.set_title(title, loc="left", fontsize=7.5)
        ims.append(im)
    axes[0][0].set_ylabel("axial", color=INK2)
    axes[1][0].set_ylabel("coronal", color=INK2)
    for im, axs, label, ext in ((ims[0], axes[:, 0].tolist(), "1 − Q (uncalibrated)", "neither"),
                                (ims[2], axes[:, 1:].ravel().tolist(), "z on the anomaly set", "max")):
        cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=0.04, pad=0.03, aspect=30,
                          extend=ext)
        cb.set_label(label, color=INK2)
        cb.outline.set_visible(False)
    save(fig, "example_maps", os.path.join(ROOT, "graphs", "qstar"), paper=True)
    print(f"lesion {int(T_np.sum())} voxels; SSIM set {int(Aq.sum())} (Dice {dice(Aq, T_np):.3f}); "
          f"combined set {int(Ac.sum())} (Dice {dice(Ac, T_np):.3f})")


if __name__ == "__main__":
    main()
