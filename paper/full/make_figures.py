"""
Every figure of the full-length paper (paper/full), written as PDF to
paper/full/figures. Nothing is drawn by hand.

    python paper/full/make_figures.py              # every figure
    python paper/full/make_figures.py organs_3d    # some figures, by name

Three kinds of figure:
  * the graphs of graphs/scripts (calibration, detection, structural
    failures, misalignment, generators, Q*-G), re-rendered as vector PDF;
  * new graphs from the result files: the beta-binomial check of the
    replication, voxel-level exceedance, Q*-G with local SSIM against the
    intensity tests, the noise ceiling, organ geometry, MAISI statistics;
  * images and 3D renderings from the data: organ surfaces, CT planes, the
    effective sample size of the window, the corruption model, lesions,
    structural failures, leave-one-out null maps, anomaly sets in 3D, the
    recovered displacement field, generator reconstructions in 2D and 3D,
    and MAISI's conditioning labels and outputs.

Needs the native crops (data/native) and the generator weights (weights/);
the generator and MAISI images also need the training data folder, given by
the environment variable QSTAR_TRAINING (default: the path used on the
machine that trained the models).
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from scipy import ndimage, stats  # noqa: E402
from skimage import measure  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "figures")
CACHE = os.path.join(HERE, "cache")
TRAIN = os.environ.get("QSTAR_TRAINING",
                       r"C:\Users\KIIT\Desktop\QStar_DGGAN_Training\QStar_DGGAN_Training")
sys.path[:0] = [os.path.join(ROOT, "graphs", "scripts"), os.path.join(ROOT, "qstar"),
                os.path.join(ROOT, "model")]

import style  # noqa: E402


def pdf_save(fig, name, folder=None, paper=False):
    """style.save for this paper: PDF into paper/full/figures only (the PNGs
    in graphs/ are left as they are). Per-organ figures keep their organ."""
    tag = os.path.basename(os.path.normpath(folder)) if folder else ""
    if tag in ("liver", "spine", "brain"):
        name = f"{name}_{tag}"
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("  wrote", name)


style.save = pdf_save
from style import (setup, bar, whisker, marker_kw, ref_line, BLUE, ORANGE, AQUA, YELLOW, SERIES,  # noqa: E402
                   INK, INK2, MUTED, DEEMPH, GRID, SURFACE)

SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#6da7ec", "#e1e0d9", "#f0a07a", "#c4441c"])
ORGANS = ("liver", "spine", "brain")
TITLE = {"liver": "Liver", "spine": "Spine", "brain": "Brain"}
EXAMPLE = {"liver": "s0011", "spine": "s0011", "brain": "s1206"}
HU = {"liver": 320, "spine": 1400, "brain": 200}
TISSUE = {"liver": "#a8524a", "spine": "#d9c9a3", "brain": "#d4a59a"}
GEN_TAGS = ("r2_liver_adam", "v1_liver", "r2_spine_adam", "r2_brain_rmsprop_half", "maisi_ae", "maisi_gen")
GEN_LABEL = {"r2_liver_adam": "Liver, Adam", "v1_liver": "Liver, first run", "r2_spine_adam": "Spine, Adam",
             "r2_brain_rmsprop_half": "Brain, RMSprop (52)", "maisi_ae": "MAISI autoencoder",
             "maisi_gen": "MAISI from labels"}
GEN_SHORT = {"r2_liver_adam": "Liver\nAdam", "v1_liver": "Liver\nfirst run", "r2_spine_adam": "Spine\nAdam",
             "r2_brain_rmsprop_half": "Brain\nRMSprop (52)", "maisi_ae": "MAISI\nautoencoder",
             "maisi_gen": "MAISI\nfrom labels"}


# ----------------------------------------------------------------- helpers
def planes(v, c):
    """Axial, coronal and sagittal planes through c of a RAS array (axis 0
    L-R, 1 P-A, 2 I-S), radiological: superior/anterior up, the patient's
    right on the viewer's left."""
    ax_ = np.fliplr(np.flipud(v[:, :, c[2]].T))
    co_ = np.fliplr(np.flipud(v[:, c[1], :].T))
    sa_ = np.fliplr(np.flipud(v[c[0], :, :].T))
    return ax_, co_, sa_


def crop2(img, box):
    (r0, r1), (c0, c1) = box
    return img[r0:r1, c0:c1]


def bbox2(mask2d, pad):
    rr, cc = np.nonzero(mask2d)
    if not len(rr):
        return (0, mask2d.shape[0]), (0, mask2d.shape[1])
    return ((max(rr.min() - pad, 0), min(rr.max() + pad + 1, mask2d.shape[0])),
            (max(cc.min() - pad, 0), min(cc.max() + pad + 1, mask2d.shape[1])))


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s_ in ax.spines.values():
        s_.set_visible(False)


def scalebar(ax, mm, sp, label=True):
    px = mm / sp
    x0, y0 = 0.06, 0.07
    w = px / ax.get_xlim()[1] if ax.get_xlim()[1] else 0
    ax.plot([x0, x0 + w], [y0, y0], transform=ax.transAxes, color="white", lw=1.6, solid_capstyle="butt")
    if label:
        ax.text(x0 + w / 2, y0 + 0.03, f"{mm:g} mm", transform=ax.transAxes, color="white",
                ha="center", va="bottom", fontsize=6)


def mesh(ax, vol, level, sp, color, alpha=1.0, step=2, smooth=1.0, light=(0.35, -0.75, 0.6)):
    """Shaded isosurface of vol at level (marching cubes), added to a 3D axis."""
    v = ndimage.gaussian_filter(vol.astype(np.float32), smooth) if smooth else vol.astype(np.float32)
    if not (v.min() < level < v.max()):
        return np.zeros((0, 3))
    verts, faces, _, _ = measure.marching_cubes(v, level, spacing=sp, step_size=step)
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    shade = 0.32 + 0.68 * np.abs(n @ L)
    rgb = np.asarray(to_rgb(color))[None] * shade[:, None]
    pc = Poly3DCollection(tri, facecolors=np.c_[np.clip(rgb, 0, 1), np.full(len(rgb), alpha)],
                          edgecolors="none", linewidths=0)
    ax.add_collection3d(pc)
    return verts


def frame3d(ax, verts, elev, azim, title=None, zoom=1.35):
    lo, hi = verts.min(0), verts.max(0)
    mid, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.02
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_facecolor(SURFACE)
    ax.set_rasterized(True)
    if title:
        ax.set_title(title, fontsize=8, loc="center", pad=-2)


def load_native(organ, sid=None):
    from study_native import load
    return load(organ, sid or EXAMPLE[organ])


# ---------------------------------------------------- re-rendered graphs
def existing_graphs():
    """The graphs of graphs/scripts, as vector PDF."""
    import plot_qstar
    import plot_generators
    import plot_generator_null
    plot_qstar.main()
    plot_generators.main()
    for tag in GEN_TAGS:
        plot_generator_null.main(argparse.Namespace(tag=tag))
    for name in ("example_maps.pdf", "pipeline.tex"):
        shutil.copy(os.path.join(ROOT, "paper", "revision", "figures", name), os.path.join(OUT, name))
        print("  copied", name)


# ------------------------------------------------------------- data figures
def organs_3d():
    setup()
    fig = plt.figure(figsize=(7.1, 2.9))
    views = {"liver": (12, 70), "spine": (8, 160), "brain": (12, 175)}
    for i, organ in enumerate(ORGANS):
        _, mask_np, sp = load_native(organ)
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        verts = mesh(ax, mask_np, 0.5, sp, TISSUE[organ], step=2, smooth=1.0)
        vol = mask_np.sum() * np.prod(sp) / 1000
        frame3d(ax, verts, *views[organ], f"{TITLE[organ]} ({EXAMPLE[organ]}, {vol:.0f} mL)")
    fig.subplots_adjust(wspace=0.0, left=0, right=1, top=0.92, bottom=0)
    style.save(fig, "organs_3d")


def organ_planes():
    setup()
    fig, axes = plt.subplots(3, 3, figsize=(7.1, 7.0))
    for i, organ in enumerate(ORGANS):
        ref, mask_np, sp = load_native(organ)
        v = ref.cpu().numpy()
        c = [int(x) for x in np.round(ndimage.center_of_mass(mask_np))]
        for j, (img, m, name) in enumerate(zip(planes(v, c), planes(mask_np.astype(float), c),
                                                 ("axial", "coronal", "sagittal"))):
            box = bbox2(m > 0.5, int(15 / sp[0]))
            ax = axes[i][j]
            ax.imshow(crop2(img, box), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.contour(crop2(m, box), levels=[0.5], colors=[ORANGE], linewidths=0.6)
            clean(ax)
            scalebar(ax, 20, sp[0])
            if i == 0:
                ax.set_title(name, fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{TITLE[organ]} ({EXAMPLE[organ]})", color=INK2)
    fig.tight_layout(h_pad=0.4, w_pad=0.2)
    style.save(fig, "organ_planes")


def neff_maps():
    from qstar import Window
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.7))
    for ax, organ in zip(axes, ORGANS):
        ref, mask_np, sp = load_native(organ)
        mask = torch.from_numpy(mask_np).to(ref.device)
        win = Window(ref, mask, sp, 2.5)
        ne = win.neff.float().cpu().numpy() if torch.is_tensor(win.neff) else np.asarray(win.neff)
        if ne.shape != mask_np.shape:
            full = np.zeros(mask_np.shape, np.float32)
            full[mask_np] = ne
            ne = full
        rel = np.where(mask_np, ne / ne[mask_np].max(), np.nan)
        c = [int(x) for x in np.round(ndimage.center_of_mass(mask_np))]
        img, m = planes(rel, c)[0], planes(mask_np.astype(float), c)[0]
        box = bbox2(m > 0.5, 4)
        im = ax.imshow(crop2(img, box), cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
        ax.contour(crop2(m, box), levels=[0.5], colors=[INK], linewidths=0.5)
        clean(ax)
        ax.set_title(f"{TITLE[organ]}: median {np.nanmedian(ne[mask_np]):.0f} voxels", fontsize=8)
    cb = fig.colorbar(im, ax=axes.tolist(), orientation="horizontal", fraction=0.05, pad=0.04, aspect=40)
    cb.set_label(r"$n_\mathrm{eff}$ of the 2.5 mm window, relative to an untruncated window", color=INK2)
    cb.outline.set_visible(False)
    style.save(fig, "neff_maps")


def corruption():
    from study_native import draw, seed_for
    setup()
    ref, mask_np, sp = load_native("liver")
    gen = torch.Generator(device=ref.device).manual_seed(seed_for("figure", "corruption"))
    c = [int(x) for x in np.round(ndimage.center_of_mass(mask_np))]
    v1 = draw(ref, sp, gen).cpu().numpy()
    v2 = draw(ref, sp, gen, 2.0).cpu().numpy()
    r = ref.cpu().numpy()
    panels = [(r, "gray", 0, 1, "reference $V_\\mathrm{ref}$"),
              (v1, "gray", 0, 1, "corrupted $\\mathcal{C}(V_\\mathrm{ref})$"),
              (np.abs(v1 - r), SEQ, 0, 0.25, "$|\\mathcal{C}(V)-V|$"),
              (v2, "gray", 0, 1, "with a 2 mm elastic warp"),
              (np.abs(v2 - r), SEQ, 0, 0.25, "$|$warped $-V|$")]
    m = planes(mask_np.astype(float), c)[0]
    box = bbox2(m > 0.5, 6)
    fig, axes = plt.subplots(1, 5, figsize=(7.1, 1.9))
    for ax, (vol, cmap, lo, hi, title) in zip(axes, panels):
        ax.imshow(crop2(planes(vol, c)[0], box), cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.contour(crop2(m, box), levels=[0.5], colors=[ORANGE], linewidths=0.4)
        clean(ax)
        ax.set_title(title, fontsize=7)
    scalebar(axes[0], 30, sp[0])
    fig.tight_layout(w_pad=0.2)
    style.save(fig, "corruption_model")


def lesion_grid():
    from study_native import draw, lesion_centre, seed_for
    from qstar import lesion
    setup()
    ref, mask_np, sp = load_native("liver")
    gen = torch.Generator(device=ref.device).manual_seed(seed_for("figure", "lesions"))
    centre, _ = lesion_centre(mask_np, sp, 10.0, np.random.default_rng(seed_for("s0011", "centre")))
    half = int(round(28 / sp[0]))
    fig, axes = plt.subplots(3, 3, figsize=(5.2, 5.4))
    for i, r_mm in enumerate((4.0, 6.0, 10.0)):
        for j, delta in enumerate((0.05, 0.10, 0.20)):
            off, T = lesion(ref.shape, centre, r_mm, delta, sp, ref.device)
            v = draw(ref + off, sp, gen).cpu().numpy()
            T_np = T.cpu().numpy() & mask_np
            img, t = planes(v, centre)[0], planes(T_np.astype(float), centre)[0]
            cy, cx = np.argwhere(t > 0.5).mean(0).astype(int) if t.any() else (img.shape[0] // 2, img.shape[1] // 2)
            box = ((max(cy - half, 0), cy + half), (max(cx - half, 0), cx + half))
            ax = axes[i][j]
            ax.imshow(crop2(img, box), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.contour(crop2(t, box), levels=[0.5], colors=[ORANGE], linewidths=0.7)
            clean(ax)
            if i == 0:
                ax.set_title(f"$\\Delta$ = {delta:g} ({delta * HU['liver']:.0f} HU)", fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"radius {r_mm:g} mm", color=INK2)
    fig.tight_layout(h_pad=0.3, w_pad=0.2)
    style.save(fig, "lesion_grid")


def structural_failures():
    from study_native import draw, lesion_centre, seed_for, smooth, checkerboard, FLAT_MM
    from qstar import lesion
    setup()
    ref, mask_np, sp = load_native("liver")
    gen = torch.Generator(device=ref.device).manual_seed(seed_for("figure", "structure"))
    centre, _ = lesion_centre(mask_np, sp, 10.0, np.random.default_rng(seed_for("s0011", "structure", "centre")))
    w, T = lesion(ref.shape, centre, 10.0, 1.0, sp, ref.device)
    base = draw(ref, sp, gen)
    cb = checkerboard(ref.shape)
    cases = [("corrupted, no failure", base),
             ("lost texture (2 mm smoothing)", base + w * (smooth(base, sp, FLAT_MM) - base)),
             ("checkerboard, a = 0.02", base + w * 0.02 * cb),
             ("checkerboard, a = 0.05", base + w * 0.05 * cb)]
    half = int(round(20 / sp[0]))
    T_np = T.cpu().numpy() & mask_np
    t = planes(T_np.astype(float), centre)[0]
    cy, cx = np.argwhere(t > 0.5).mean(0).astype(int)
    box = ((max(cy - half, 0), cy + half), (max(cx - half, 0), cx + half))
    b0 = base.cpu().numpy()
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.8))
    for j, (name, v) in enumerate(cases):
        vn = v.cpu().numpy()
        axes[0][j].imshow(crop2(planes(vn, centre)[0], box), cmap="gray", vmin=0.2, vmax=0.8, interpolation="nearest")
        axes[0][j].contour(crop2(t, box), levels=[0.5], colors=[ORANGE], linewidths=0.6)
        axes[0][j].set_title(name, fontsize=7)
        axes[1][j].imshow(crop2(planes(np.abs(vn - b0), centre)[0], box), cmap=SEQ, vmin=0, vmax=0.06,
                          interpolation="nearest")
        for r_ in (0, 1):
            clean(axes[r_][j])
    axes[0][0].set_ylabel("volume", color=INK2)
    axes[1][0].set_ylabel("change", color=INK2)
    fig.tight_layout(h_pad=0.3, w_pad=0.2)
    style.save(fig, "structural_failures")


def _q_example():
    """The computation behind Fig. 2 of the JBHI paper (liver s0011, 10 mm
    lesion, contrast 0.10), cached so the null-map and 3D figures share it."""
    path = os.path.join(CACHE, "q_example.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    from qstar import Window, lesion
    from study_native import draw, LooNull, Rules, Clusters, MaxRule, lesion_centre, seed_for, N_NULL, DEV
    ref, mask_np, sp = load_native("liver")
    mask = torch.from_numpy(mask_np).to(DEV)
    cl = Clusters(mask_np)
    gen = torch.Generator(device=DEV).manual_seed(seed_for("s0011", "figure1"))
    win = Window(ref, mask, sp, 4.0)
    S, Sd = [], []
    for _ in range(N_NULL):
        v = draw(ref, sp, gen)
        S.append(-win.q(v))
        Sd.append((win.avg(v) - win.mr).abs())
    null, nulld = LooNull(S, mask), LooNull(Sd, mask)
    rq = Rules(null, cl, need=("clu",))
    mx = MaxRule((null, nulld), cl)
    centre, _ = lesion_centre(mask_np, sp, 10.0, np.random.default_rng(seed_for("s0011", "centre")))
    off, T = lesion(ref.shape, centre, 10.0, 0.10, sp, DEV)
    test = draw(ref + off, sp, gen)
    q = win.q(test)
    z, zd = null.z(-q), nulld.z((win.avg(test) - win.mr).abs())
    Aq = rq.cluster(z)
    Ac, zm = mx.cluster([z, zd])

    def vol(vec):
        out = np.full(mask_np.shape, np.nan, np.float32)
        out[mask_np] = vec.float().cpu().numpy()
        return out

    loo = np.stack([vol(null.z_loo[k]) for k in range(4)])
    res = dict(ref=ref.cpu().numpy(), test=test.cpu().numpy(), mask=mask_np, sp=np.array(sp),
               centre=np.array(centre), T=T.cpu().numpy() & mask_np, Aq=np.asarray(Aq), Ac=np.asarray(Ac),
               z=vol(z), zc=vol(zm), loo=loo)
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(path, **res)
    return res


def null_maps():
    setup()
    r = _q_example()
    c = [int(x) for x in r["centre"]]
    m = planes(r["mask"].astype(float), c)[0]
    t = planes(r["T"].astype(float), c)[0]
    box = bbox2(m > 0.5, 4)
    maps = [(r["loo"][k], f"leave-one-out $z^{{(-{k + 1})}}$") for k in range(3)] + [(r["z"], "assessed volume $z$")]
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.4))
    for ax, (vol, title) in zip(axes, maps):
        im = ax.imshow(crop2(planes(vol, c)[0], box), cmap=DIV, vmin=-5, vmax=5, interpolation="nearest")
        ax.contour(crop2(m, box), levels=[0.5], colors=[INK], linewidths=0.4)
        ax.contour(crop2(t, box), levels=[0.5], colors=[ORANGE], linewidths=0.8)
        clean(ax)
        ax.set_title(title, fontsize=7.5)
    cb = fig.colorbar(im, ax=axes.tolist(), orientation="horizontal", fraction=0.05, pad=0.04, aspect=40, extend="both")
    cb.set_label("standardized local SSIM score $z$ (4 mm window)", color=INK2)
    cb.outline.set_visible(False)
    style.save(fig, "null_maps")


def anomaly_3d():
    setup()
    r = _q_example()
    sp = tuple(r["sp"])
    c = [int(x) for x in r["centre"]]
    h = int(round(22 / sp[0]))
    box = tuple(slice(max(ci - h, 0), ci + h) for ci in c)
    fig = plt.figure(figsize=(7.1, 6.4))
    for i, (key, title) in enumerate((("Aq", "local SSIM alone"), ("Ac", "SSIM and intensity difference"))):
        A, T = r[key].astype(bool), r["T"].astype(bool)
        d = 2 * (A & T).sum() / max(A.sum() + T.sum(), 1)
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        verts = mesh(ax, r["mask"], 0.5, sp, "#c9c6bd", alpha=0.10, step=3, smooth=1.5)
        mesh(ax, r[key], 0.5, sp, BLUE, alpha=0.95, step=1, smooth=0.6)
        mesh(ax, r["T"], 0.5, sp, ORANGE, alpha=0.55, step=1, smooth=0.6)
        frame3d(ax, verts, 18, 65, f"{title} (Dice {d:.2f})")
        # close-up of the lesion region: lesion opaque, anomaly set translucent over it
        ax = fig.add_subplot(2, 2, i + 3, projection="3d")
        vt = mesh(ax, r["T"][box], 0.5, sp, ORANGE, alpha=1.0, step=1, smooth=0.6)
        va = mesh(ax, r[key][box], 0.5, sp, BLUE, alpha=0.35, step=1, smooth=0.6)
        frame3d(ax, np.concatenate([v for v in (vt, va) if len(v)]), 18, 65, "close-up", zoom=1.2)
    fig.subplots_adjust(wspace=0, hspace=0.04, left=0, right=1, top=0.96, bottom=0)
    style.save(fig, "anomaly_3d")


def displacement_field():
    from qstar import Window, lesion
    from study_native import draw, warp_field, q_tau_refined, lesion_centre, seed_for, DEV
    setup()
    ref, mask_np, sp = load_native("liver")
    mask = torch.from_numpy(mask_np).to(DEV)
    gen = torch.Generator(device=DEV).manual_seed(seed_for("s0011", "figure", "warp"))
    win = Window(ref, mask, sp, 4.0)
    v = draw(ref, sp, gen)
    v, d_true = warp_field(v, sp, gen, 2.0)
    _, dstar, binds = q_tau_refined(win, v, 3.0, sp)
    true = (-d_true.permute(1, 2, 3, 0)).cpu().numpy()      # (axis0, axis1, axis2, 3) in mm
    rec = dstar.cpu().numpy()
    c = [int(x) for x in np.round(ndimage.center_of_mass(mask_np))]
    sl = (slice(None), slice(None), c[2])
    m2 = mask_np[sl]                                        # (L-R, P-A)
    W_, H_ = m2.shape
    # radiological display, as planes(): column = W-1-i (patient's right on the
    # left), row = H-1-j (anterior up); a displacement (d0, d1) is drawn as
    # (-d0, -d1) in image coordinates, whose y axis points down
    ii, jj = np.meshgrid(np.arange(W_), np.arange(H_), indexing="ij")
    step = 6
    keep = m2 & (ii % step == 0) & (jj % step == 0)
    cols, rows = W_ - 1 - ii[keep], H_ - 1 - jj[keep]
    cos = (true[sl] * rec[sl]).sum(-1) / (np.linalg.norm(true[sl], axis=-1) * np.linalg.norm(rec[sl], axis=-1) + 1e-9)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    disp = lambda a: np.fliplr(np.flipud(a.T))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.8))
    for ax, (f, title, col) in zip(axes[:2], ((true[sl], "applied warp (2 mm maximum)", INK2),
                                              (rec[sl], "recovered $d^*$ ($\\tau$ = 3 mm)", BLUE))):
        ax.imshow(disp(m2.astype(float)), cmap="Greys", vmin=0, vmax=5, interpolation="nearest")
        ax.quiver(cols, rows, -f[..., 0][keep], -f[..., 1][keep], color=col, angles="xy",
                  scale_units="xy", scale=0.12, width=0.005, headwidth=3.5, headlength=4)
        clean(ax)
        ax.set_title(title, fontsize=7.5)
    big = m2 & (np.linalg.norm(true[sl], axis=-1) > 0.5)
    im = axes[2].imshow(disp(np.where(big, ang, np.nan)), cmap=SEQ, vmin=0, vmax=90, interpolation="nearest")
    axes[2].contour(disp(m2.astype(float)), levels=[0.5], colors=[INK], linewidths=0.4)
    clean(axes[2])
    axes[2].set_title(f"angle error, median {np.nanmedian(np.where(big, ang, np.nan)):.0f}$^\\circ$", fontsize=7.5)
    cb = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.02)
    cb.set_label("degrees", color=INK2)
    cb.outline.set_visible(False)
    fig.tight_layout(w_pad=0.3)
    style.save(fig, "displacement_field")


# --------------------------------------------------------------- generators
GEN_RUNS = {"liver": "r2_liver_adam", "spine": "r2_spine_adam", "brain": "r2_brain_rmsprop"}


def _reconstruct(organ):
    from dggan3d import load_generator
    f = sorted(glob.glob(os.path.join(TRAIN, "02_datasets", organ, "val", "*.npy")))[0]
    x = np.load(f).astype(np.float32)
    G, E, _ = load_generator(os.path.join(ROOT, "weights", f"{GEN_RUNS[organ]}_best.pt"), "cuda")
    with torch.no_grad():
        xt = torch.from_numpy(x)[None, None].cuda()
        r = ((G(E(xt * 2 - 1)) + 1) / 2)[0, 0].float().cpu().numpy()
    del G, E
    torch.cuda.empty_cache()
    return os.path.basename(f)[:-4], x, np.clip(r, 0, 1)


def gen_planes(v):
    m = v.shape[0] // 2
    return [np.rot90(v[:, :, m]), np.rot90(v[:, m, :]), np.rot90(v[m, :, :])]


def recon_slices():
    setup()
    vmax = {"liver": 1.0, "spine": 0.6, "brain": 1.0}     # display window within the training window
    fig, axes = plt.subplots(3, 6, figsize=(7.1, 3.9))
    for i, organ in enumerate(ORGANS):
        sid, x, r = _reconstruct(organ)
        for j, (img, name) in enumerate(((x, "held-out scan"), (r, "$G(E(x))$"))):
            for k, pl in enumerate(gen_planes(img)[:2]):
                ax = axes[i][j * 2 + k]
                ax.imshow(pl, cmap="gray", vmin=0, vmax=vmax[organ], interpolation="nearest")
                clean(ax)
                if i == 0:
                    ax.set_title(f"{name}, {('axial', 'coronal')[k]}", fontsize=6.5)
        for k, pl in enumerate(gen_planes(np.abs(r - x))[:2]):
            ax = axes[i][4 + k]
            ax.imshow(pl, cmap=SEQ, vmin=0, vmax=0.4, interpolation="nearest")
            clean(ax)
            if i == 0:
                ax.set_title(f"$|G(E(x))-x|$, {('axial', 'coronal')[k]}", fontsize=6.5)
        axes[i][0].set_ylabel(f"{TITLE[organ]} {sid}", color=INK2, fontsize=7)
    fig.tight_layout(h_pad=0.2, w_pad=0.1)
    style.save(fig, "recon_slices")


def recon_3d():
    setup()
    fig = plt.figure(figsize=(7.1, 5.6))
    cases = (("spine", 0.22, "#d9c9a3", (10, 200), "bone surface (150 HU)"),
             ("brain", 0.10, "#d4a59a", (20, 140), "brain surface"))
    for i, (organ, level, col, view, what) in enumerate(cases):
        sid, x, r = _reconstruct(organ)
        for j, (vol, name) in enumerate(((x, "held-out scan"), (r, "reconstruction $G(E(x))$"))):
            ax = fig.add_subplot(2, 2, i * 2 + j + 1, projection="3d")
            verts = mesh(ax, vol, level, (1.0, 1.0, 1.0), col, step=1, smooth=0.8)
            frame3d(ax, verts, *view, f"{TITLE[organ]} {sid}, {name}: {what}")
    fig.subplots_adjust(wspace=0, hspace=0.05, left=0, right=1, top=0.95, bottom=0)
    style.save(fig, "recon_3d")


# -------------------------------------------------------------------- MAISI
def maisi_slices():
    setup()
    W = os.path.join(TRAIN, "maisi", "work")
    sid = "s0011"
    a = np.load(os.path.join(W, "pairs_recon", f"{sid}.npz"))
    b = np.load(os.path.join(W, "pairs_gen", f"{sid}.npz"))
    vols = [(a["x"], "scan"), (a["r"], "MAISI autoencoder (A)"), (b["r"], "MAISI from labels (B)")]
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.8))
    for j, (v, name) in enumerate(vols):
        for k, pl in enumerate(gen_planes(v)[:2]):
            ax = axes[k][j]
            ax.imshow(pl, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            clean(ax)
            if k == 0:
                ax.set_title(name, fontsize=8)
        axes[0][0].set_ylabel("axial", color=INK2)
        axes[1][0].set_ylabel("coronal", color=INK2)
    fig.tight_layout(h_pad=0.3, w_pad=0.2)
    style.save(fig, "maisi_slices")


def maisi_3d():
    setup()
    W = os.path.join(TRAIN, "maisi", "work")
    sid = "s0011"
    d = np.load(os.path.join(W, "data", f"{sid}.npz"))
    g = np.load(os.path.join(W, "gen", f"{sid}.npz"))
    names = {v: k for k, v in json.load(open(os.path.join(TRAIN, "maisi", "configs", "label_dict.json"))).items()}
    lab = d["label"]
    sp = (float(d["spacing"]),) * 3
    # abdominal organs of the label map (the body label, 200, and the lungs
    # would hide them)
    want = ("liver", "spleen", "stomach", "heart", "right kidney", "left kidney", "small bowel", "colon")
    ids = {k: v for v, k in names.items()}
    order = [ids[n] for n in want if n in ids and (lab == ids[n]).any()]
    fig = plt.figure(figsize=(7.1, 3.2))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    allv = []
    cols = SERIES[:len(order)]
    for lid, col in zip(order, cols):
        v = mesh(ax, lab == lid, 0.5, sp, col, step=2, smooth=1.0)
        if len(v):
            allv.append(v)
    frame3d(ax, np.concatenate(allv), 10, 70, "conditioning labels (abdomen)")
    handles = [plt.Line2D([], [], color=c, marker="s", ls="", markersize=5) for c in cols]
    fig.legend(handles, [names[i] for i in order], loc="lower left", fontsize=6, ncol=2,
               bbox_to_anchor=(0.01, 0.0), handletextpad=0.3, columnspacing=0.8)
    for j, (ct, title) in enumerate(((d["ct"], "scan: bone above 200 HU"),
                                     (g["ct"], "MAISI from labels: bone above 200 HU"))):
        ax = fig.add_subplot(1, 3, j + 2, projection="3d")
        verts = mesh(ax, (ct > 200).astype(np.float32), 0.5, sp, "#d9c9a3", step=2, smooth=0.8)
        frame3d(ax, verts, 10, 70, title)
    fig.subplots_adjust(wspace=0, left=0, right=1, top=0.92, bottom=0.12)
    style.save(fig, "maisi_3d")


def maisi_stats():
    setup()
    s = json.load(open(os.path.join(ROOT, "qstar", "results", "generator", "maisi_stats.json")))
    P = s["patients"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6))
    groups = [("scan_sd", "scan", DEEMPH), ("recon_sd", "autoencoder (A)", BLUE), ("gen_sd", "from labels (B)", ORANGE)]
    for ax, keys, title, ylab in ((axes[0], groups, "texture inside the liver", "liver SD (HU)"),
                                  (axes[1], groups[1:], "error against the scan", "liver MAE to the scan (HU)")):
        for i, (k, name, col) in enumerate(keys):
            vals = np.array([p[k.replace("_sd", "_mae") if "MAE" in ylab else k] for p in P])
            jitter = np.random.default_rng(i).uniform(-0.18, 0.18, len(vals))
            ax.scatter(i + jitter, vals, s=5, color=col, alpha=0.55, linewidths=0)
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            ax.plot([i - 0.28, i + 0.28], [med, med], color=INK, lw=1.4)
            ax.plot([i, i], [q1, q3], color=INK, lw=0.8)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([k[1] for k in keys])
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    if "example_mask_gen_liver_sd" in s:
        ref_line(axes[0], s["example_mask_gen_liver_sd"], "B from MAISI's own example labels", "left-above")
    fig.tight_layout()
    style.save(fig, "maisi_stats")


# ------------------------------------------------------------ result graphs
def betabinom():
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.4), sharey=True)
    pmf = stats.betabinom.pmf(np.arange(11), 10, 2, 38)
    for ax, organ in zip(axes, ORGANS):
        counts = {"cluster": [], "published": []}
        base = os.path.join(ROOT, "qstar", "results", "native")
        for line in open(os.path.join(base, f"calibration_{organ}.jsonl")):
            f = json.loads(line)["conditions"]["tau0"]["fwer"]
            for k in counts:
                counts[k].append(int(sum(f[k])))
        for line in open(os.path.join(base, f"replication_{organ}.jsonl")):
            for s_ in json.loads(line)["sets"]:
                for k in counts:
                    counts[k].append(int(sum(s_["fwer"][k])))
        n = len(counts["cluster"])
        ks = np.arange(0, 7)
        for off, (k, name, col) in zip((-0.2, 0.2), (("cluster", "Q*", BLUE), ("published", "parametric", DEEMPH))):
            h = np.array([sum(c == kk for c in counts[k]) for kk in ks]) / n
            ax.bar(ks + off, h, width=0.38, color=col, label=name, zorder=2)
        ax.plot(ks, pmf[:7], color=INK, lw=0, label="BetaBin(10; 2, 38)", **marker_kw(INK))
        ax.set_title(f"{TITLE[organ]} ({n} null sets)", loc="left")
        ax.set_xlabel("volumes with a false cluster, of 10")
        ax.set_xticks(ks)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("share of null sets")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[2].legend(loc="upper right")
    fig.tight_layout()
    style.save(fig, "betabinom")


def exceedance():
    setup()
    S = json.load(open(os.path.join(ROOT, "qstar", "results", "native", "summary.json")))
    series = [("phi_full", "parametric", DEEMPH), ("loo", "empirical", BLUE),
              ("loo_strat", "empirical, stratified by $n_\\mathrm{eff}$", AQUA),
              ("loo_unmasked", "empirical, unmasked window", ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True)
    for ax, organ in zip(axes, ORGANS):
        ex = S[organ]["calibration"]["tau0"]["exceed"]
        for gi, g in enumerate(("overall", "interior", "border")):
            for si, (key, name, col) in enumerate(series):
                ax.bar(gi + (si - 1.5) * 0.2, ex[key][g]["p001"]["value"], width=0.18, color=col,
                       label=name if gi == 0 else None, zorder=2)
        ax.axhline(1.0, color=INK2, lw=0.8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["all", "interior", "border"])
        ax.set_title(TITLE[organ], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("exceedance at $p<10^{-3}$\n(observed / nominal)")
    axes[0].legend(loc="upper left", fontsize=6.3)
    fig.tight_layout()
    style.save(fig, "exceedance")


def qstarg_ssim():
    setup()
    kinds = [("omission_r15_d0.5", "D-gen", "omission, 15 mm, 0.5"), ("omission_r10_d0.5", "D-gen", "omission, 10 mm, 0.5"),
             ("commission_r15_d0.8", "D-ref", "commission, 15 mm, 0.8"), ("commission_r10_d0.5", "D-ref", "commission, 10 mm, 0.5")]
    G = {t: json.load(open(os.path.join(ROOT, "qstar", "results", "generator", f"{t}.json")))["patients"] for t in GEN_TAGS}
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.6), sharey=True)
    for ax, (kind, test, title) in zip(axes.ravel(), kinds):
        for i, t in enumerate(GEN_TAGS):
            f = [p["failures"][kind] for p in G[t] if kind in p["failures"]]
            for off, (m, col, name) in zip((-0.19, 0.19), ((test, BLUE, "reported test (intensity)"),
                                                           ("Q-dn", ORANGE, "local SSIM (2 mm)"))):
                ax.bar(i + off, np.mean([x[m]["det"] for x in f]), width=0.36, color=col,
                       label=name if i == 0 else None, zorder=2)
        ax.set_xticks(range(len(GEN_TAGS)))
        ax.set_xticklabels([GEN_SHORT[t] for t in GEN_TAGS], fontsize=6)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("patients where it is found")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0][1].legend(loc="upper right")
    fig.tight_layout()
    style.save(fig, "qstarg_ssim_vs_intensity")


def qstarg_repeats():
    setup()
    fig, ax = plt.subplots(figsize=(7.1, 2.5))
    tags = ("r2_liver_adam", "r2_spine_adam", "r2_brain_rmsprop_half", "maisi_ae", "maisi_gen")
    tests = (("D-gen", "omission test", BLUE), ("D-ref", "commission test", AQUA), ("Q-dn", "local SSIM", ORANGE))
    for i, t in enumerate(tags):
        R = json.load(open(os.path.join(ROOT, "qstar", "results", "generator", f"{t}_null.json")))["repeats"]
        for j, (m, name, col) in enumerate(tests):
            rates = np.array([x[m] / x["n"] for x in R])
            xpos = i + (j - 1) * 0.25
            ax.scatter(xpos + np.random.default_rng(j).uniform(-0.05, 0.05, len(rates)), rates, s=7, color=col,
                       alpha=0.6, linewidths=0, label=name if i == 0 else None, zorder=3)
            ax.plot([xpos - 0.09, xpos + 0.09], [rates.mean()] * 2, color=INK, lw=1.3, zorder=4)
    ref_line(ax, 0.05, "nominal 5%", "right-above")
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels([GEN_LABEL[t] for t in tags], fontsize=7)
    ax.set_ylabel("lesion-free patients with a\nfalse cluster, per assignment")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    style.save(fig, "qstarg_repeats")


def noise_ceiling():
    setup()
    N = json.load(open(os.path.join(ROOT, "qstar", "results", "native", "noise.json")))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.4), sharey=True)
    for ax, organ in zip(axes, ORGANS):
        rows = N[organ]["rows"]
        hu = [r["noise_hu"] for r in rows]
        ax.scatter(hu, [r["q_raw"] for r in rows], s=10, color=ORANGE, label="raw", linewidths=0)
        ax.scatter(hu, [r["q_smoothed_2mm"] for r in rows], s=10, color=BLUE, label="both smoothed at 2 mm", linewidths=0)
        ax.set_title(TITLE[organ], loc="left")
        ax.set_xlabel("noise level of the scan (HU)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("median local SSIM of two\nnoise realizations")
    axes[0].legend(loc="center right")
    fig.tight_layout()
    style.save(fig, "noise_ceiling")


def geometry():
    setup()
    base = os.path.join(ROOT, "qstar", "results", "native")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3))
    metrics = (("volume_ml", "organ volume (mL)", 1), ("surface_frac", "voxels on the surface (%)", 100),
               ("neff", "median $n_\\mathrm{eff}$, 2.5 mm window", 1))
    for ax, (key, label, scale) in zip(axes, metrics):
        for i, organ in enumerate(ORGANS):
            rows = [json.loads(line) for line in open(os.path.join(base, f"geometry_{organ}.jsonl"))]
            vals = np.array([r[key]["2.5"]["median"] if key == "neff" else r[key] for r in rows]) * scale
            ax.scatter(i + np.random.default_rng(i).uniform(-0.17, 0.17, len(vals)), vals, s=8,
                       color=SERIES[i], alpha=0.75, linewidths=0)
            ax.plot([i - 0.26, i + 0.26], [np.median(vals)] * 2, color=INK, lw=1.3)
        ax.set_xticks(range(3))
        ax.set_xticklabels([TITLE[o] for o in ORGANS])
        ax.set_title(label, loc="left", fontsize=7.5)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    style.save(fig, "geometry")


def shared():
    """numbers.tex, the generated tables and the bibliography, copied from the
    JBHI version (paper/revision), which generates them, so both papers quote
    the same numbers."""
    src = os.path.join(ROOT, "paper", "revision")
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    for f in ["numbers.tex", "references.bib"] + [os.path.join("tables", os.path.basename(t))
                                                  for t in glob.glob(os.path.join(src, "tables", "*.tex"))]:
        shutil.copy(os.path.join(src, f), os.path.join(HERE, f))
    print("  copied numbers.tex, references.bib and", len(glob.glob(os.path.join(src, "tables", "*.tex"))), "tables")


FIGS = {"shared": shared, "existing": existing_graphs, "organs_3d": organs_3d, "organ_planes": organ_planes,
        "neff_maps": neff_maps, "corruption": corruption, "lesion_grid": lesion_grid,
        "structural_failures": structural_failures, "null_maps": null_maps, "anomaly_3d": anomaly_3d,
        "displacement_field": displacement_field, "recon_slices": recon_slices, "recon_3d": recon_3d,
        "maisi_slices": maisi_slices, "maisi_3d": maisi_3d, "maisi_stats": maisi_stats,
        "betabinom": betabinom, "exceedance": exceedance, "qstarg_ssim": qstarg_ssim,
        "qstarg_repeats": qstarg_repeats, "noise_ceiling": noise_ceiling, "geometry": geometry}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name in (sys.argv[1:] or list(FIGS)):
        print(name)
        FIGS[name]()
