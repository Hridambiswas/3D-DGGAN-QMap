"""
Held-out evaluation of a finished (or running) run, for reporting.

For every checkpoint (archives, best, latest) it measures the reconstruction
G(E(x)) on ALL held-out volumes and on the training volumes, against two
baselines that need no training:

  mean-vol    predict the mean training volume for every subject
  nearest-tr  retrieve the closest training volume (the best a lookup
              table could do; a model that does not beat it has memorised)

and, for the selected checkpoint, the data-guided samples
G(0.5 n + 0.5 E(x)): intensity-histogram W1 and MMD^2 against the held-out
set, diversity, and nearest-training-volume distance (copying check).

Metrics are on the dataset's [0,1] scale. "fg" = voxels the real volume has
above background (the body, or the brain). ssim_fg is the 3D Gaussian-window
SSIM averaged over fg: the same statistic training validation selects on.

Usage:
    python evaluate.py --organ liver --run_dir ../runs_r2/liver
    python evaluate.py --organ brain --run_dir ../runs/brain --limit 0
Writes <run_dir>/eval/{eval.json, eval.md, recon.png, samples.png}.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
from dggan3d import Z_DIM, LAMBDA_NOISE, LAMBDA_CODE, load_generator  # noqa: E402
from losses import ssim3d  # noqa: E402

BS = 4
PLANES = {"axial": lambda v: np.rot90(v[:, :, v.shape[2] // 2]),
          "coronal": lambda v: np.rot90(v[:, v.shape[1] // 2, :]),
          "sagittal": lambda v: np.rot90(v[v.shape[0] // 2, :, :])}


def load(files):
    return torch.from_numpy(np.stack([np.load(f) for f in files]))[:, None]


@torch.no_grad()
def pair_metrics(x, r):
    err = (r - x).abs()
    fg = (x > 0.02).float()
    nfg = fg.sum((1, 2, 3, 4)).clamp(min=1)
    s = ssim3d(x, r)
    return {"mae": err.mean((1, 2, 3, 4)),
            "mae_fg": (err * fg).sum((1, 2, 3, 4)) / nfg,
            "psnr": 10 * torch.log10(1 / ((r - x) ** 2).mean((1, 2, 3, 4)).clamp(min=1e-10)),
            "ssim_fg": (s * fg).sum((1, 2, 3, 4)) / nfg}


def cat(lst):
    return {k: torch.cat([d[k] for d in lst]).cpu().numpy() for k in lst[0]}


@torch.no_grad()
def recon(G, E, X, dev):
    return cat([pair_metrics(X[i:i + BS].to(dev),
                             (G(E(X[i:i + BS].to(dev) * 2 - 1)) + 1) / 2)
                for i in range(0, len(X), BS)])


@torch.no_grad()
def baselines(Xtr, Xva, dev):
    mean_vol = Xtr.mean(0, keepdim=True).to(dev)
    mb, nb = [], []
    for i in range(len(Xva)):
        x = Xva[i:i + 1].to(dev)
        mb.append(pair_metrics(x, mean_vol))
        d = torch.cat([(Xtr[j:j + 64].to(dev) - x).abs().mean((1, 2, 3, 4))
                       for j in range(0, len(Xtr), 64)])
        nb.append(pair_metrics(x, Xtr[int(d.argmin())][None].to(dev)))
    return cat(mb), cat(nb)


@torch.no_grad()
def nn_dist(S, Xtr, dev):
    out = []
    for i in range(len(S)):
        s = S[i:i + 1].to(dev)
        out.append(min(float((Xtr[j:j + 64].to(dev) - s).abs().mean((1, 2, 3, 4)).min())
                       for j in range(0, len(Xtr), 64)))
    return np.array(out)


@torch.no_grad()
def mmd2(A, B, dev):
    a = F.avg_pool3d(A.to(dev), 4).flatten(1)
    b = F.avg_pool3d(B.to(dev), 4).flatten(1)
    z = torch.cat([a, b])
    D = torch.cdist(z, z) ** 2
    K = torch.exp(-D / D[D > 0].median())
    n, m = len(a), len(b)
    kaa = (K[:n, :n].sum() - K[:n, :n].diag().sum()) / (n * (n - 1))
    kbb = (K[n:, n:].sum() - K[n:, n:].diag().sum()) / (m * (m - 1))
    return float(kaa + kbb - 2 * K[:n, n:].mean())


def hist_w1(A, B, bins=100):
    ha = torch.histc(A.float(), bins, 0, 1).numpy()
    hb = torch.histc(B.float(), bins, 0, 1).numpy()
    return float(np.abs(np.cumsum(ha / ha.sum()) - np.cumsum(hb / hb.sum())).sum() / bins)


@torch.no_grad()
def diversity(S, dev):
    S = S.to(dev)
    return float(np.mean([float((S[i] - S[j]).abs().mean())
                          for i in range(len(S)) for j in range(i + 1, len(S))]))


def checkpoints(run_dir, organ):
    found = []
    for p in glob.glob(os.path.join(run_dir, f"{organ}_epoch*.pt")):
        m = re.search(r"_epoch(\d+)\.pt$", p)
        if m:
            found.append((int(m.group(1)), f"ep{m.group(1)}", p))
    found = [(t, p) for _, t, p in sorted(found)]
    for tag in ("best", "latest"):
        p = os.path.join(run_dir, f"{organ}_{tag}.pt")
        if os.path.exists(p):
            found.append((tag, p))
    return found


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    out_dir = os.path.join(a.run_dir, "eval")
    os.makedirs(out_dir, exist_ok=True)
    ftr = sorted(glob.glob(os.path.join(HERE, "..", "data", a.organ, "train", "*.npy")))
    ftr = ftr[:a.limit] if a.limit else ftr
    fva = sorted(glob.glob(os.path.join(HERE, "..", "data", a.organ, "val", "*.npy")))
    Xtr, Xva = load(ftr), load(fva)
    Xtr_eval = Xtr[np.linspace(0, len(Xtr) - 1, min(a.n_train, len(Xtr))).round().astype(int)]
    print(f"{a.organ}: {len(ftr)} training volumes (gap measured on {len(Xtr_eval)}), "
          f"{len(fva)} held-out")
    res = {"organ": a.organ, "run_dir": os.path.abspath(a.run_dir),
           "n_train": len(ftr), "n_val": len(fva), "ckpt": {}}
    mb, nb = baselines(Xtr, Xva, dev)
    res["baseline_mean"] = {k: float(v.mean()) for k, v in mb.items()}
    res["baseline_nn"] = {k: float(v.mean()) for k, v in nb.items()}

    keys = ("mae", "mae_fg", "psnr", "ssim_fg")
    lines = ["| model | val MAE | val in-body MAE | val PSNR | val in-body SSIM | train PSNR | train-val gap (dB) |",
             "|---|---|---|---|---|---|---|"]
    for tag, k in (("mean training volume", res["baseline_mean"]),
                   ("nearest training volume", res["baseline_nn"])):
        lines.append(f"| {tag} | {k['mae']:.4f} | {k['mae_fg']:.4f} | {k['psnr']:.2f} | {k['ssim_fg']:.4f} | | |")
    per_vol = {}
    for tag, path in checkpoints(a.run_dir, a.organ):
        G, E, ck = load_generator(path, dev)
        v, t = recon(G, E, Xva, dev), recon(G, E, Xtr_eval, dev)
        per_vol[tag] = v
        res["ckpt"][tag] = {"epoch": ck.get("epoch", -1) + 1, "path": path,
                            "val": {k: float(v[k].mean()) for k in keys},
                            "val_sd": {k: float(v[k].std()) for k in keys},
                            "train": {k: float(t[k].mean()) for k in keys}}
        gap = t["psnr"].mean() - v["psnr"].mean()
        lines.append(f"| {tag} (epoch {ck.get('epoch', -1) + 1}) | {v['mae'].mean():.4f} | "
                     f"{v['mae_fg'].mean():.4f} | {v['psnr'].mean():.2f} | {v['ssim_fg'].mean():.4f} | "
                     f"{t['psnr'].mean():.2f} | {gap:+.2f} |")
        print(lines[-1])
        del G, E
    if not per_vol:
        raise SystemExit(f"no checkpoints in {a.run_dir}")

    sel = a.select if a.select in per_vol else ("best" if "best" in per_vol else list(per_vol)[-1])
    fin = per_vol[sel]
    res["selected"] = sel
    res["frac_beats_nn"] = {"mae_fg": float((fin["mae_fg"] < nb["mae_fg"]).mean()),
                            "ssim_fg": float((fin["ssim_fg"] > nb["ssim_fg"]).mean())}
    res["frac_beats_mean"] = {"mae_fg": float((fin["mae_fg"] < mb["mae_fg"]).mean()),
                              "ssim_fg": float((fin["ssim_fg"] > mb["ssim_fg"]).mean())}

    # ---- data-guided samples from the selected checkpoint
    G, E, _ = load_generator(res["ckpt"][sel]["path"], dev)
    gen = torch.Generator(device=dev).manual_seed(0)
    n = min(a.n_samples, len(Xva))
    S = []
    with torch.no_grad():
        for i in range(0, n, BS):
            x = Xva[i:i + BS].to(dev) * 2 - 1
            z = LAMBDA_NOISE * torch.randn(len(x), Z_DIM, device=dev, generator=gen) + LAMBDA_CODE * E(x)
            S.append(((G(z) + 1) / 2).cpu())
    S = torch.cat(S)
    rng = np.random.default_rng(0)
    ref_tr = Xtr[rng.choice(len(Xtr), min(n, len(Xtr)), replace=False)]
    nn_val = nn_dist(Xva, Xtr, dev)
    res["samples"] = {
        "generated": {"hist_w1": hist_w1(S, Xva), "mmd2_vs_val": mmd2(S, Xva, dev),
                      "diversity": diversity(S, dev),
                      "nn_train_mean": float(nn_dist(S, Xtr, dev).mean())},
        "real_train_reference": {"hist_w1": hist_w1(ref_tr, Xva), "mmd2_vs_val": mmd2(ref_tr, Xva, dev),
                                 "diversity": diversity(ref_tr, dev)},
        "real_val": {"diversity": diversity(Xva[:n], dev), "nn_train_mean": float(nn_val.mean())}}
    s = res["samples"]
    lines += ["", f"Selected checkpoint: **{sel}**. Beats nearest-training-volume retrieval on "
              f"{res['frac_beats_nn']['ssim_fg']*100:.0f}% of held-out subjects (in-body SSIM) and "
              f"{res['frac_beats_nn']['mae_fg']*100:.0f}% (in-body MAE); beats the mean volume on "
              f"{res['frac_beats_mean']['mae_fg']*100:.0f}% (in-body MAE).", "",
              "| samples G(0.5n+0.5E(x)) | hist W1 vs val | MMD^2 vs val | diversity | mean NN distance to train |",
              "|---|---|---|---|---|",
              f"| generated | {s['generated']['hist_w1']:.4f} | {s['generated']['mmd2_vs_val']:.4f} | "
              f"{s['generated']['diversity']:.4f} | {s['generated']['nn_train_mean']:.4f} |",
              f"| real training volumes (reference) | {s['real_train_reference']['hist_w1']:.4f} | "
              f"{s['real_train_reference']['mmd2_vs_val']:.4f} | {s['real_train_reference']['diversity']:.4f} | 0 |",
              f"| real held-out volumes | 0 | - | {s['real_val']['diversity']:.4f} | {s['real_val']['nn_train_mean']:.4f} |"]
    print("\n".join(lines[-7:]))

    # ---- figures
    show = [0, len(Xva) // 2]
    tags = [t for t in per_vol if t.startswith("ep")]
    tags = (tags[:1] + tags[len(tags) // 2:len(tags) // 2 + 1] if len(tags) > 1 else tags) + [sel]
    recs = {}
    for t in tags:
        Gx, Ex, _ = load_generator(res["ckpt"][t]["path"], dev)
        with torch.no_grad():
            recs[t] = [((Gx(Ex(Xva[i:i + 1].to(dev) * 2 - 1)) + 1) / 2).cpu()[0, 0].numpy() for i in show]
    cols = ["real"] + tags + [f"|err| {sel}"]
    fig, ax = plt.subplots(len(show) * 3, len(cols), figsize=(2.6 * len(cols), 2.6 * len(show) * 3))
    for si, vi in enumerate(show):
        real = Xva[vi, 0].numpy()
        for pi, (pname, cut) in enumerate(PLANES.items()):
            row = si * 3 + pi
            ax[row, 0].imshow(cut(real), cmap="gray", vmin=0, vmax=1)
            for c, t in enumerate(tags, start=1):
                ax[row, c].imshow(cut(recs[t][si]), cmap="gray", vmin=0, vmax=1)
            ax[row, -1].imshow(np.abs(cut(recs[sel][si]) - cut(real)), cmap="magma", vmin=0, vmax=0.5)
            ax[row, 0].set_ylabel(f"{os.path.basename(fva[vi])[:-4]} {pname}", fontsize=8)
    for c, t in enumerate(cols):
        ax[0, c].set_title(t, fontsize=9)
    for x_ in ax.ravel():
        x_.set_xticks([])
        x_.set_yticks([])
    fig.suptitle(f"{a.organ}: held-out reconstruction G(E(x))", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "recon.png"), dpi=80)
    plt.close(fig)

    fig, ax = plt.subplots(6, 6, figsize=(15.6, 15.6))
    for ri, (name, V) in enumerate((("real held-out", Xva), ("generated", S))):
        for pi, (pname, cut) in enumerate(PLANES.items()):
            for c in range(min(6, len(V))):
                ax[ri * 3 + pi, c].imshow(cut(V[c, 0].numpy()), cmap="gray", vmin=0, vmax=1)
            ax[ri * 3 + pi, 0].set_ylabel(f"{name} {pname}", fontsize=8)
    for x_ in ax.ravel():
        x_.set_xticks([])
        x_.set_yticks([])
    fig.suptitle(f"{a.organ}: real vs data-guided samples ({sel})", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "samples.png"), dpi=80)
    plt.close(fig)

    json.dump(res, open(os.path.join(out_dir, "eval.json"), "w"), indent=1)
    open(os.path.join(out_dir, "eval.md"), "w").write(
        f"# {a.organ} evaluation\n\n{len(fva)} held-out volumes; {len(ftr)} training volumes.\n\n"
        + "\n".join(lines) + "\n")
    print(f"\nwrote {out_dir}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--organ", default="liver")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--limit", type=int, default=0,
                   help="training volumes the run used (140 / 128 for the paper-scale runs; 0 = all)")
    p.add_argument("--n_train", type=int, default=48,
                   help="training volumes used to measure the train-val gap")
    p.add_argument("--n_samples", type=int, default=32)
    p.add_argument("--select", default="best", help="checkpoint tag for the sample analysis")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
