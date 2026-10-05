"""
3D-DGGAN training for an unattended multi-day run (GPU or CPU).

This is train_local.py from the original project with the networks and
losses moved to ../model. Checkpoints from the laptop run in
05_checkpoints of the training package and from the first GPU runs still load.

  * resumes automatically from <out_dir>/<organ>_latest.pt after a crash,
    a reboot or a Ctrl+C
  * writes checkpoints atomically, so a kill mid-write cannot corrupt them
  * keeps Windows awake for the duration
  * appends every log line to <out_dir>/train_<organ>.log and the loss
    curve to <out_dir>/<organ>_history.json
  * Ctrl+C saves before exiting, so stopping is always safe
  * validates on held-out volumes every --val_every steps and keeps the best
    weights in <out_dir>/<organ>_best.pt, so a run can be stopped at any
    point and the model to use is already on disk
  * records the volumes it trains on in <out_dir>/<organ>_split.json and
    refuses a resume that would change them
  * exits with code 2 when it refuses a launch's settings, so the launchers
    stop instead of retrying (a crash exits with 1 and is retried)

Settings that differ from a naive reading of the paper, each because a
measured run showed the naive setting failed (details in TRAINING_JOURNAL.md):

  gp_every = 1  The gradient penalty must be applied on every critic step.
      Applying it every 4th step let the critic diverge from +5.3 to -15.9
      in 55 steps.
  gp_all = 1    Penalise all three critics, not only D_vol. Penalising
      D_vol alone let D_slab/D_slice grow without bound (critic -252 by
      epoch 22).
  alpha         The paper writes L_G = -E[D(fake)] + alpha * L_recon but
      never publishes alpha. At alpha = 1 reconstruction never learned.
  adv_norm = 1  The adversarial term is divided by a running mean of its
      own magnitude so alpha keeps a fixed meaning as the critic sharpens;
      with it, alpha = 3 is the setting in the launchers.
  slice_axis = 2  Slabs, slices, L_sim and L_cont run along the axial
      (inferior-superior) axis, which is axis 2 of the RAS arrays. The first
      runs used axis 0, i.e. sagittal slabs (journal, 2026-10-02).

Usage (the .bat launchers fill these in):
    python train.py --organ liver --data_dir ../data/liver/train \
                    --limit 600 --epochs 400 --batch 4 --alpha 3 \
                    --optim adam --lr_g 1e-4 --lr_d 4e-4 --lr_e 1e-5 \
                    --out_dir ../runs_r2/liver_adam
"""
import argparse
import copy
import ctypes
import glob
import json
import os
import signal
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
from dggan3d import (Z_DIM, SLABS, LAMBDA_NOISE, LAMBDA_CODE,  # noqa: E402
                     AXIAL_AXIS, LEGACY_AXIS, ARCHS, build, sample_slab,
                     sample_slice)
from losses import gradient_penalty, recon_loss, ssim3d  # noqa: E402


# -------------------------------------------------------------------- data
class VolumeDS(Dataset):
    """Every *.npy in a folder: float32 128^3 in [0,1], served in [-1,1]."""

    def __init__(s, d, limit=0):
        s.files = sorted(glob.glob(os.path.join(d, "*.npy")))
        if limit:
            s.files = s.files[:limit]
        assert s.files, f"no .npy volumes in {d}"

    def __len__(s):
        return len(s.files)

    def __getitem__(s, i):
        v = np.load(s.files[i], mmap_mode="r")
        v = np.ascontiguousarray(v, dtype=np.float32) * 2.0 - 1.0
        return torch.from_numpy(v).unsqueeze(0)


def load_val(val_dir, n):
    """Up to n held-out volumes, evenly spaced through the sorted list so the
    subset is the same on every launch. Returned in [0,1], on the CPU."""
    files = sorted(glob.glob(os.path.join(val_dir, "*.npy")))
    if not files:
        return None, []
    if n and len(files) > n:
        files = [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]
    X = torch.from_numpy(np.stack([np.load(f) for f in files]))[:, None]
    return X, [os.path.basename(f)[:-4] for f in files]


def mean_volume(files):
    acc = None
    for f in files:
        v = np.load(f).astype(np.float64)
        acc = v if acc is None else acc + v
    return torch.from_numpy((acc / len(files)).astype(np.float32))[None, None]


# ------------------------------------------------------------------- utils
def keep_awake():
    """Stop Windows sleeping mid-run (display may still switch off)."""
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(
                0x80000000 | 0x00000001)          # CONTINUOUS | SYSTEM_REQUIRED
            return True
        except Exception:
            return False
    return False


class Tee:
    """Write to console and to the log file at once."""

    def __init__(s, path):
        s.f = open(path, "a", encoding="utf-8", buffering=1)

    def write(s, m):
        sys.__stdout__.write(m)
        s.f.write(m)

    def flush(s):
        sys.__stdout__.flush()
        s.f.flush()


def refuse(msg):
    """Stop on a settings conflict. Exit code 2 tells the launchers not to
    retry: relaunching with the same settings would only refuse again."""
    print(f"\n[refused] {msg}", flush=True)
    sys.exit(2)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


@torch.no_grad()
def ema_update(ema_m, m, decay):
    for pe, p in zip(ema_m.parameters(), m.parameters()):
        pe.lerp_(p, 1.0 - decay)
    for be, b in zip(ema_m.buffers(), m.buffers()):
        be.copy_(b)


@torch.no_grad()
def mmd2(a, b):
    """Unbiased MMD^2, RBF kernel, median-heuristic bandwidth."""
    z = torch.cat([a, b])
    D = torch.cdist(z, z) ** 2
    K = torch.exp(-D / D[D > 0].median())
    n, m = len(a), len(b)
    kaa = (K[:n, :n].sum() - K[:n, :n].diag().sum()) / (n * (n - 1))
    kbb = (K[n:, n:].sum() - K[n:, n:].diag().sum()) / (m * (m - 1))
    return float(kaa + kbb - 2 * K[:n, n:].mean())


@torch.no_grad()
def recon_metrics(x, r):
    """x, r: (B,1,D,H,W) in [0,1]. Per-volume tensors. 'fg' is the body or
    organ: voxels the real volume has above background."""
    err = (r - x).abs()
    fg = (x > 0.02).float()
    nfg = fg.sum((1, 2, 3, 4)).clamp(min=1)
    s = ssim3d(x, r)
    return {"mae": err.mean((1, 2, 3, 4)),
            "mae_fg": (err * fg).sum((1, 2, 3, 4)) / nfg,
            "psnr": 10 * torch.log10(1 / ((r - x) ** 2).mean((1, 2, 3, 4)).clamp(min=1e-10)),
            "ssim_fg": (s * fg).sum((1, 2, 3, 4)) / nfg}


@torch.no_grad()
def validate(G, E, X, dev, bs=4):
    """Reconstruction G(E(x)) of held-out volumes, plus realism of the
    data-guided samples G(0.5 n + 0.5 E(x)) as MMD^2 on 4x-pooled volumes."""
    out, fk, rl = {}, [], []
    gen = torch.Generator(device=dev).manual_seed(0)
    for i in range(0, len(X), bs):
        x = X[i:i + bs].to(dev)
        code = E(x * 2 - 1)
        for k, v in recon_metrics(x, (G(code) + 1) / 2).items():
            out.setdefault(k, []).append(v)
        n = torch.randn(code.shape, device=dev, generator=gen)
        smp = (G(LAMBDA_NOISE * n + LAMBDA_CODE * code) + 1) / 2
        fk.append(F.avg_pool3d(smp, 4).flatten(1))
        rl.append(F.avg_pool3d(x, 4).flatten(1))
    res = {k: float(torch.cat(v).mean()) for k, v in out.items()}
    res["mmd2"] = mmd2(torch.cat(fk), torch.cat(rl)) if len(X) > 2 else float("nan")
    return res


def main(a):
    os.makedirs(a.out_dir, exist_ok=True)
    sys.stdout = Tee(os.path.join(a.out_dir, f"train_{a.organ}.log"))
    torch.set_num_threads(a.threads)
    torch.backends.cudnn.benchmark = True        # ~30% faster 3D convs here
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "-"
    print(f"\n{'='*70}\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] start "
          f"organ={a.organ} device={dev} ({gpu}) threads={a.threads} "
          f"awake={keep_awake()}")

    data_dir = a.data_dir or os.path.join(HERE, "..", "data", a.organ, "train")
    ds = VolumeDS(data_dir, a.limit)
    nw = 0 if os.name == "nt" else 2
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True,
                    num_workers=nw, pin_memory=(dev == "cuda"))
    print(f"data: {data_dir}  {len(ds)} volumes  {len(dl)} steps/epoch")

    latest = os.path.join(a.out_dir, f"{a.organ}_latest.pt")
    ck = torch.load(latest, map_location=dev, weights_only=False) \
        if os.path.exists(latest) else None
    if ck is not None:
        # A run keeps the family, slicing axis and optimiser it started with;
        # changing any of them mid-run would make it two runs stitched together.
        saved = {"arch": ck.get("arch", "dggan"),
                 "slice_axis": ck.get("slice_axis", LEGACY_AXIS),
                 "optim": ck.get("optim", "rmsprop")}
        for k, v in saved.items():
            if getattr(a, k) != v:
                refuse(f"{latest} was trained with {k}={v}, this launch asks "
                       f"for {k}={getattr(a, k)}.\nResume with --{k} {v}, or "
                       f"start a new run in a different --out_dir.")

    # The volumes this run trains on, recorded at its first launch and checked
    # on every resume: "never trained on" (the held-out metrics, the unseen
    # patients Q*-G is fitted and calibrated on) is only as true as this list.
    split_path = os.path.join(a.out_dir, f"{a.organ}_split.json")
    train_ids = [os.path.basename(f)[:-4] for f in ds.files]
    if os.path.exists(split_path):
        if json.load(open(split_path))["train"] != train_ids:
            refuse(f"{split_path} records a different training set than this "
                   f"launch (--data_dir or --limit changed).\nRelaunch with the "
                   f"original settings, or start a new run in a different --out_dir.")
    else:
        atomic_json({"data_dir": os.path.abspath(data_dir), "limit": a.limit,
                     "train": train_ids}, split_path)
    n_all = len(glob.glob(os.path.join(data_dir, "*.npy")))
    print(f"split: training on {len(train_ids)} of {n_all} volumes; the other "
          f"{n_all - len(train_ids)} and the val folder are never trained on "
          f"({os.path.basename(split_path)})")

    G, E, D_vol, D_slab, D_slice = build(a.organ, dev, a.base_ch, a.arch)

    def make_opt(params, lr):
        if a.optim == "adam":
            return torch.optim.Adam(params, lr=lr, betas=(a.beta1, a.beta2))
        return torch.optim.RMSprop(params, lr=lr)

    opt_g = make_opt(G.parameters(), a.lr_g)
    opt_e = make_opt(E.parameters(), a.lr_e)
    opt_d = make_opt(list(D_vol.parameters()) + list(D_slab.parameters())
                     + list(D_slice.parameters()), a.lr_d)
    G_ema = copy.deepcopy(G).eval() if a.ema else None
    E_ema = copy.deepcopy(E).eval() if a.ema else None
    for m in (G_ema, E_ema):
        if m is not None:
            m.requires_grad_(False)

    hist_path = os.path.join(a.out_dir, f"{a.organ}_history.json")
    val_path = os.path.join(a.out_dir, f"{a.organ}_val.json")
    best_path = os.path.join(a.out_dir, f"{a.organ}_best.pt")
    history = json.load(open(hist_path)) if os.path.exists(hist_path) else []
    val_hist = json.load(open(val_path)) if os.path.exists(val_path) else []
    start_epoch, step = 0, 0
    adv_ema = None
    best = {"score": -1e9, "epoch": -1, "step": -1}
    if ck is not None:
        keep = [("G", G), ("E", E)]
        if not a.reset_critics:
            keep += [("D_vol", D_vol), ("D_slab", D_slab), ("D_slice", D_slice)]
        for k, m in keep:
            m.load_state_dict(ck[k])
        for k, o in (("opt_g", opt_g), ("opt_e", opt_e)):
            o.load_state_dict(ck[k])
        if not a.reset_critics:
            opt_d.load_state_dict(ck["opt_d"])
        if a.ema:
            G_ema.load_state_dict(ck.get("G_ema", ck["G"]))
            E_ema.load_state_dict(ck.get("E_ema", ck["E"]))
        start_epoch, step = ck["epoch"] + 1, ck["step"]
        adv_ema = ck.get("adv_ema")
        best = ck.get("best", best)
        print(f"RESUMED from epoch {start_epoch} (step {step})"
              + ("  [critics reinitialised]" if a.reset_critics else ""))
        del ck
    else:
        print("fresh start")
    n_par = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
    print(f"arch={a.arch} (G {n_par(G):.2f}M, E {n_par(E):.2f}M) "
          f"slice_axis={a.slice_axis} optim={a.optim} ema={a.ema}\n"
          f"alpha={a.alpha} adv_norm={a.adv_norm} gp_every={a.gp_every} "
          f"gp_all={a.gp_all} n_critic={a.n_critic} batch={a.batch} "
          f"lr_g={a.lr_g} lr_d={a.lr_d} lr_e={a.lr_e} "
          f"lr_decay_from={a.lr_decay_from} lr_final={a.lr_final}")

    # ---- held-out set, and what a model that learned nothing scores on it
    val_dir = a.val_dir or os.path.join(HERE, "..", "data", a.organ, "val")
    X_val, val_ids = load_val(val_dir, a.val_n) if a.val_every else (None, [])
    if X_val is not None:
        mv = mean_volume(ds.files).to(dev)
        parts_ = [recon_metrics(X_val[i:i + 4].to(dev),
                                mv.expand(len(X_val[i:i + 4]), -1, -1, -1, -1))
                  for i in range(0, len(X_val), 4)]
        base = {k: float(torch.cat([p[k] for p in parts_]).mean()) for k in parts_[0]}
        del mv, parts_
        print(f"validation: {len(X_val)} held-out volumes every {a.val_every} "
              f"steps, selecting on ssim_fg.\n  baseline 'predict the mean "
              f"training volume': ssim_fg {base['ssim_fg']:.4f}  mae_fg "
              f"{base['mae_fg']:.4f}  psnr {base['psnr']:.2f}")
    print("=" * 70, flush=True)

    def lr_scale(epoch):
        """1 until lr_decay_from * epochs, then linear down to lr_final."""
        if not a.lr_decay_from:
            return 1.0
        start = a.lr_decay_from * a.epochs
        if epoch < start:
            return 1.0
        return 1.0 - (1.0 - a.lr_final) * min((epoch - start) / max(a.epochs - start, 1), 1.0)

    def set_lr(epoch):
        # Set explicitly every epoch: load_state_dict restores the saved lr,
        # so without this a changed --lr_* on resume was silently ignored.
        sc = lr_scale(epoch)
        for o, base_lr in ((opt_g, a.lr_g), (opt_e, a.lr_e), (opt_d, a.lr_d)):
            for pg in o.param_groups:
                pg["lr"] = base_lr * sc
        return sc

    meta = lambda: {"z_dim": Z_DIM, "organ": a.organ, "arch": a.arch,
                    "slice_axis": a.slice_axis, "n_train": len(ds)}

    def save(epoch, step):
        st = {"G": G.state_dict(), "E": E.state_dict(),
              "D_vol": D_vol.state_dict(), "D_slab": D_slab.state_dict(),
              "D_slice": D_slice.state_dict(), "opt_g": opt_g.state_dict(),
              "opt_e": opt_e.state_dict(), "opt_d": opt_d.state_dict(),
              "epoch": epoch, "step": step, "alpha": a.alpha,
              "adv_ema": adv_ema, "optim": a.optim, "best": best, **meta()}
        if a.ema:
            st["G_ema"], st["E_ema"] = G_ema.state_dict(), E_ema.state_dict()
        atomic_save(st, latest)
        atomic_json(history, hist_path)
        atomic_json(val_hist, val_path)
        if (epoch + 1) % a.archive_every == 0:
            arc = {"G": G.state_dict(), "E": E.state_dict(), "epoch": epoch, **meta()}
            if a.ema:
                arc["G_ema"], arc["E_ema"] = G_ema.state_dict(), E_ema.state_dict()
            atomic_save(arc, os.path.join(a.out_dir, f"{a.organ}_epoch{epoch+1}.pt"))

    def run_validation(epoch, step):
        cands = [("raw", G, E)] + ([("ema", G_ema, E_ema)] if a.ema else [])
        row = {"epoch": epoch, "step": step}
        for tag, g_, e_ in cands:
            for k, v in validate(g_, e_, X_val, dev).items():
                row[f"{tag}_{k}"] = v
        tag = max((c[0] for c in cands), key=lambda t: row[f"{t}_ssim_fg"])
        score = row[f"{tag}_ssim_fg"]
        improved = score > best["score"]
        row["best"] = improved
        val_hist.append(row)
        if improved:
            best.update(score=score, epoch=epoch, step=step, weights=tag)
            g_, e_ = (G, E) if tag == "raw" else (G_ema, E_ema)
            atomic_save({"G": g_.state_dict(), "E": e_.state_dict(),
                         "epoch": epoch, "step": step, "weights": tag,
                         "val": {k: v for k, v in row.items() if k.startswith(tag)},
                         "val_ids": val_ids, **meta()}, best_path)
        t = "ema" if a.ema else "raw"
        print(f"[val] step {step} ep {epoch} | {t}: ssim_fg {row[f'{t}_ssim_fg']:.4f} "
              f"mae_fg {row[f'{t}_mae_fg']:.4f} psnr {row[f'{t}_psnr']:.2f} "
              f"mmd2 {row[f'{t}_mmd2']:.4f} | raw ssim_fg {row['raw_ssim_fg']:.4f}"
              + (f"  ** new best ({tag}) **" if improved else
                 f"  (best {best['score']:.4f} at step {best['step']})"), flush=True)

    stop = {"flag": False}

    def on_sigint(sig, frm):
        stop["flag"] = True
        print("\n[interrupt] finishing this step then saving...", flush=True)

    signal.signal(signal.SIGINT, on_sigint)

    t0 = time.time()
    start_step = step
    slab_n = SLABS[a.organ]
    ax = a.slice_axis
    try:
        for epoch in range(start_epoch, a.epochs):
            lr_sc = set_lr(epoch)
            for real in dl:
                real = real.to(dev, non_blocking=True)
                b = real.shape[0]

                for _ in range(a.n_critic):
                    with torch.no_grad():
                        z = (LAMBDA_NOISE * torch.randn(b, Z_DIM, device=dev)
                             + LAMBDA_CODE * E(real))
                        fake = G(z)
                    d = (D_vol(fake).mean() - D_vol(real).mean()
                         + D_slab(sample_slab(fake, slab_n, ax)).mean()
                         - D_slab(sample_slab(real, slab_n, ax)).mean()
                         + D_slice(sample_slice(fake, ax)).mean()
                         - D_slice(sample_slice(real, ax)).mean()) / 3.0
                    if step % a.gp_every == 0:
                        gp = gradient_penalty(D_vol, real, fake)
                        if a.gp_all:
                            gp = gp + gradient_penalty(
                                D_slab, sample_slab(real, slab_n, ax),
                                sample_slab(fake, slab_n, ax))
                            gp = gp + gradient_penalty(
                                D_slice, sample_slice(real, ax),
                                sample_slice(fake, ax))
                            gp = gp / 3.0
                        d = d + a.gp * gp
                    opt_d.zero_grad(set_to_none=True)
                    d.backward()
                    opt_d.step()

                z_code = E(real)
                fake = G(LAMBDA_NOISE * torch.randn(b, Z_DIM, device=dev)
                         + LAMBDA_CODE * z_code)
                v_dec = G(z_code)
                adv = -(D_vol(fake).mean()
                        + D_slab(sample_slab(fake, slab_n, ax)).mean()
                        + D_slice(sample_slice(fake, ax)).mean()) / 3.0
                rec, parts = recon_loss(real, v_dec, axis=ax)

                # Balance the two objectives by SCALE, not by a fixed
                # constant: a WGAN critic's output has no natural scale, so
                # `adv` grows as the critic sharpens (~1 at epoch 0, ~90 by
                # epoch 50 on the laptop run) and would otherwise drown the
                # reconstruction term. Dividing by a running mean of |adv|
                # keeps it at unit scale so `alpha` keeps a fixed meaning.
                adv_now = float(adv.detach().abs())
                adv_ema = (adv_now if adv_ema is None
                           else 0.99 * adv_ema + 0.01 * adv_now)
                if a.adv_norm:
                    g = a.w_adv * adv / (adv_ema + 1e-8) + a.alpha * rec
                else:
                    g = adv + a.alpha * rec
                opt_g.zero_grad(set_to_none=True)
                opt_e.zero_grad(set_to_none=True)
                g.backward()
                opt_g.step()
                opt_e.step()
                if a.ema:
                    # warm-up so the average is not dominated by the random init
                    dk = min(a.ema, (1 + step) / (10 + step))
                    ema_update(G_ema, G, dk)
                    ema_update(E_ema, E, dk)

                if step % a.log_every == 0:
                    el = time.time() - t0
                    # ETA from steps done in THIS launch; the original
                    # divided by the cumulative step count, which made the
                    # estimate absurdly small after every resume.
                    done = max(step - start_step, 1)
                    left = (a.epochs - epoch) * len(dl)
                    eta = left * el / done / 3600
                    rec_ = {"epoch": epoch, "step": step,
                            "d": float(d.detach()), "g": float(g.detach()),
                            "adv": float(adv.detach()), **parts,
                            "fake_std": float(fake.detach().std()),
                            "lr_scale": lr_sc, "hours": round(el / 3600, 3)}
                    mem = ""
                    if dev == "cuda":
                        rec_["gpu_gb"] = round(
                            torch.cuda.max_memory_allocated() / 2**30, 2)
                        mem = f" gpu {rec_['gpu_gb']:.1f}GB"
                    history.append(rec_)
                    h = rec_
                    print(f"[{time.strftime('%H:%M:%S')}] ep {epoch}/{a.epochs} "
                          f"step {step} | d {h['d']:+8.3f} adv {h['adv']:+7.3f} "
                          f"dist {h['L_dist']:.4f} sim {h['L_sim']:.4f} "
                          f"cont {h['L_cont']:.4f} sd {h['fake_std']:.3f} |{mem} "
                          f"{el/3600:.2f}h elapsed, ~{eta:.1f}h left", flush=True)
                if X_val is not None and step % a.val_every == 0 and step > start_step:
                    run_validation(epoch, step)
                step += 1
                if stop["flag"]:
                    break

            if stop["flag"]:
                save(epoch, step)
                print(f"[stopped] saved at epoch {epoch}. Re-run to resume.")
                return
            if (epoch + 1) % a.ckpt_every == 0:
                save(epoch, step)
                print(f"[ckpt] epoch {epoch+1} saved", flush=True)
            if a.max_hours and (time.time() - t0) / 3600 > a.max_hours:
                save(epoch, step)
                print(f"[budget] {a.max_hours}h reached, saved. Re-run to resume.")
                return
        if X_val is not None:
            run_validation(a.epochs - 1, step)
        save(a.epochs - 1, step)
        print(f"[done] {a.epochs} epochs complete in "
              f"{(time.time()-t0)/3600:.1f}h; best ssim_fg {best['score']:.4f} "
              f"at epoch {best['epoch']} ({best.get('weights', '-')} weights) "
              f"-> {best_path}")
    except Exception:
        save(locals().get("epoch", start_epoch), step)
        print("[error] checkpoint saved before raising", flush=True)
        raise


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--organ", default="liver", choices=list(SLABS))
    p.add_argument("--data_dir", default=None,
                   help="default: ../data/<organ>/train")
    p.add_argument("--limit", type=int, default=0,
                   help="cap number of volumes (140 liver / 128 spine = paper scale; 0 = all)")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--arch", default="dggan", choices=ARCHS,
                   help="dggan = base-paper networks; adaptive = smaller "
                        "AdaIN generator + encoder (model/dggan3d.py)")
    p.add_argument("--base_ch", type=int, default=256,
                   help="dggan generator width; changing it makes old checkpoints unloadable")
    p.add_argument("--slice_axis", type=int, default=AXIAL_AXIS, choices=(0, 1, 2),
                   help="array axis that slabs/slices/L_sim/L_cont run along; "
                        "2 = axial for the RAS volumes. Resuming a run made "
                        "before this option needs --slice_axis 0")
    p.add_argument("--alpha", type=float, default=10.0,
                   help="weight on L_recon; unpublished in the paper")
    p.add_argument("--adv_norm", type=int, default=1,
                   help="divide the adversarial term by a running mean of "
                        "|adv| so alpha keeps a fixed meaning as the critic "
                        "sharpens")
    p.add_argument("--w_adv", type=float, default=1.0,
                   help="weight on the scale-normalised adversarial term")
    p.add_argument("--gp", type=float, default=10.0)
    p.add_argument("--gp_every", type=int, default=1,
                   help="MUST be 1 for WGAN-GP stability")
    p.add_argument("--gp_all", type=int, default=1,
                   help="penalise all three critics, not just D_vol")
    p.add_argument("--reset_critics", action="store_true",
                   help="resume G/E but reinitialise the critics, for use "
                        "after a critic divergence")
    p.add_argument("--n_critic", type=int, default=2)
    p.add_argument("--optim", default="rmsprop", choices=("rmsprop", "adam"),
                   help="rmsprop = base paper; adam = WGAN-GP standard "
                        "(betas below)")
    p.add_argument("--beta1", type=float, default=0.0)
    p.add_argument("--beta2", type=float, default=0.9)
    p.add_argument("--lr_g", type=float, default=2e-5)
    p.add_argument("--lr_d", type=float, default=2e-5)
    p.add_argument("--lr_e", type=float, default=2e-6)
    p.add_argument("--lr_decay_from", type=float, default=0.0,
                   help="fraction of --epochs after which all learning rates "
                        "decay linearly to lr_final x base (0 = constant)")
    p.add_argument("--lr_final", type=float, default=0.1)
    p.add_argument("--ema", type=float, default=0.999,
                   help="decay of the weight average of G and E used for "
                        "validation and inference (0 = off)")
    p.add_argument("--val_dir", default=None, help="default: ../data/<organ>/val")
    p.add_argument("--val_n", type=int, default=24,
                   help="held-out volumes used for in-training validation")
    p.add_argument("--val_every", type=int, default=500,
                   help="steps between validations (0 = off)")
    p.add_argument("--threads", type=int, default=8,
                   help="CPU threads; irrelevant on GPU")
    p.add_argument("--cpu", action="store_true", help="ignore the GPU")
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--ckpt_every", type=int, default=2)
    p.add_argument("--archive_every", type=int, default=50)
    p.add_argument("--max_hours", type=float, default=0.0)
    p.add_argument("--out_dir", default=os.path.join(HERE, "..", "runs", "liver"))
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
