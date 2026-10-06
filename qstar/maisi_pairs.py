"""
MAISI (NVIDIA's latent-diffusion CT generator; MONAI bundle
maisi_ct_generative 1.0.2, weights under NVIDIA's non-commercial licence and
not redistributed here) as a strong public generator for Q*-G, used two ways:

  A  autoencoder  the scan through MAISI's image autoencoder,
                  decode(encode(x)): the decoder every MAISI volume passes
                  through
  B  generation   a new CT generated from the patient's own anatomy labels
                  (ControlNet, rectified flow, 30 steps); a lesion that is not
                  in the labels is necessarily missing from the output

Both use the same liver patients of TotalSegmentator, resampled to 1.5 mm
and cut to 256^3 around the liver in RAS orientation (the size MAISI
recommends at 1.5 mm, and the largest a 12 GB GPU generates).

    python maisi_pairs.py prep --n 150     # scan and 132-class labels (+ body = 200)
    python maisi_pairs.py recon            # A
    python maisi_pairs.py generate         # B
    python maisi_pairs.py pairs            # 128^3 liver cubes for study_generator --pairs
    python maisi_pairs.py stats            # liver texture and error of each output

Every step resumes: a subject whose output exists is skipped.
"""
import argparse
import glob
import gzip
import io
import json
import os
import re
import sys
import time
import zipfile

import numpy as np
import nibabel as nib
import torch
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "data", "scripts"))
from preprocess_v2 import cube_bounds, crop_pad, index_archive, resample_cube, window_to_unit  # noqa: E402

PKG = os.path.join(os.path.expanduser("~"), "Desktop", "QStar_DGGAN_Training", "QStar_DGGAN_Training")
DEV = "cuda"
SPACING = 1.5
SIZE = 256
BODY = 200                       # MAISI's label for body tissue outside the named structures
HU_MIN, HU_MAX = -1000.0, 1000.0  # MAISI's intensity range


# ---------------------------------------------------------------- preparation
def ts_to_maisi(name):
    """TotalSegmentator v2 file name -> MAISI label_dict name."""
    if name == "urinary_bladder":
        return "bladder"
    m = re.match(r"rib_(left|right)_(\d+)$", name)
    if m:
        return f"{m.group(1)} rib {m.group(2)}"
    m = re.match(r"lung_(upper|middle|lower)_lobe_(left|right)$", name)
    if m:
        return f"{m.group(2)} lung {m.group(1)} lobe"
    m = re.match(r"vertebrae_(\w+)$", name)
    if m:
        return f"vertebrae {m.group(1)}"
    m = re.match(r"(.+)_(left|right)$", name)
    if m:
        return f"{m.group(2)} {m.group(1).replace('_', ' ')}"
    return name.replace("_", " ")


def load_nii(zf, path):
    fh = nib.FileHolder(fileobj=io.BytesIO(gzip.decompress(zf.read(path))))
    return nib.Nifti1Image.from_file_map({"header": fh, "image": fh})


def body_mask(ct):
    """Body silhouette: tissue above -500 HU, its largest component, holes
    filled in each axial slice (RAS: axis 2 runs inferior to superior)."""
    b = ndimage.binary_opening(ct > -500, iterations=2)
    lab, n = ndimage.label(b)
    if n:
        b = lab == (int(np.argmax(np.bincount(lab.ravel())[1:])) + 1)
    for k in range(b.shape[2]):
        b[:, :, k] = ndimage.binary_fill_holes(b[:, :, k])
    return b


def prep(a):
    label_dict = json.load(open(os.path.join(a.maisi, "configs", "label_dict.json")))
    meta = json.load(open(os.path.join(ROOT, "data", "metadata", "dataset_v2.json")))
    livers = sorted(s for s, r in meta.items() if "liver" in r.get("organs", {}))
    pick = livers[::max(1, len(livers) // a.n)][:a.n]
    out_dir = os.path.join(a.work, "data")
    os.makedirs(out_dir, exist_ok=True)
    unmatched = set()
    with zipfile.ZipFile(a.zip) as zf:
        subs = index_archive(zf)
        for i, sid in enumerate(pick):
            out = os.path.join(out_dir, f"{sid}.npz")
            if os.path.exists(out):
                continue
            t0 = time.time()
            info = subs[sid]
            img = load_nii(zf, info["ct"])
            to_ras = ornt_transform(io_orientation(img.affine), axcodes2ornt("RAS"))
            ct = apply_orientation(np.asarray(img.dataobj, dtype=np.float32), to_ras)
            sp = _ras_spacing(img)
            label = np.zeros(ct.shape, np.uint8)
            for path in sorted(info["segs"]):
                name = os.path.basename(path)[:-len(".nii.gz")]
                m = apply_orientation(np.asarray(load_nii(zf, path).dataobj) > 0, to_ras)
                if not m.any():
                    continue
                idx = label_dict.get(ts_to_maisi(name))
                if idx is None:
                    unmatched.add(name)      # body tissue: labelled BODY below
                    continue
                label[m] = idx
            label[(label == 0) & body_mask(ct)] = BODY
            zoom = sp / SPACING
            ct = ndimage.zoom(ct, zoom, order=1)
            label = ndimage.zoom(label, zoom, order=0)
            liver = np.argwhere(label == 1)
            if len(liver) == 0:
                print(f"[prep] {sid}: no liver after resampling, skipped", flush=True)
                continue
            start = np.round(liver.mean(0)).astype(int) - SIZE // 2
            ct = crop_pad(ct, start, start + SIZE, HU_MIN)
            label = crop_pad(label, start, start + SIZE, 0)
            np.savez_compressed(out, ct=np.clip(ct, -1024, 3071).astype(np.int16), label=label,
                                spacing=np.float32(SPACING), source_spacing=np.float32(sp))
            print(f"[prep] {i + 1}/{len(pick)} {sid} spacing {np.round(sp, 2).tolist()} "
                  f"liver {int((label == 1).sum() * SPACING ** 3 / 1000)} mL  [{time.time() - t0:.0f}s]",
                  flush=True)
    if unmatched:
        print("[prep] TotalSegmentator classes without a MAISI label (set to body):", sorted(unmatched))


def _ras_spacing(img):
    """Voxel spacing along the RAS-reoriented axes."""
    ornt = io_orientation(img.affine)
    zooms = np.asarray(img.header.get_zooms()[:3], float)
    out = np.empty(3)
    for src, (dst, _) in enumerate(ornt):
        out[int(dst)] = zooms[src]
    return out


# --------------------------------------------------------------------- models
def config(a):
    return json.load(open(os.path.join(a.maisi, "configs", "inference.json")))


def net_args(cfg, key, **fixed):
    d = {k: v for k, v in cfg[key].items() if k != "_target_" and not (isinstance(v, str) and v.startswith("@"))}
    d.update(fixed)
    return d


def load_autoencoder(a):
    from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi
    d = net_args(config(a), "autoencoder_def", spatial_dims=3, in_channels=1, out_channels=1,
                 latent_channels=4, num_splits=a.splits)
    ae = AutoencoderKlMaisi(**d).to(DEV).eval()
    ae.load_state_dict(torch.load(os.path.join(a.maisi, "models", "autoencoder.pt"), weights_only=True))
    return ae


def to_unit(ct):
    return (np.clip(ct.astype(np.float32), HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)


def from_unit(u):
    return u * (HU_MAX - HU_MIN) + HU_MIN


def subjects(a):
    return sorted(glob.glob(os.path.join(a.work, "data", "*.npz")))


# ------------------------------------------------------------ A: autoencoder
@torch.no_grad()
def recon(a):
    """The central RECON^3 of each 256^3 volume through the autoencoder in one
    pass. Sliding windows were tried first and leave seams (each window gets
    its own group-norm statistics); the whole liver region in one pass does
    not. Outside that region the scan is copied, so it carries no error."""
    ae = load_autoencoder(a)
    out_dir = os.path.join(a.work, "recon")
    os.makedirs(out_dir, exist_ok=True)
    lo = (SIZE - a.recon_size) // 2
    box = (slice(lo, lo + a.recon_size),) * 3
    for f in subjects(a):
        sid = os.path.basename(f)[:-4]
        out = os.path.join(out_dir, f"{sid}.npz")
        if os.path.exists(out):
            continue
        t0 = time.time()
        d = np.load(f)
        x = torch.from_numpy(to_unit(d["ct"][box]))[None, None].to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            r = ae.decode_stage_2_outputs(ae.encode_stage_2_inputs(x))
        full = d["ct"].astype(np.float32)
        full[box] = from_unit(r.float().clamp(0, 1)[0, 0].cpu().numpy())
        full[d["label"] == 0] = HU_MIN          # as MAISI does for its own output
        np.savez_compressed(out, ct=np.round(full).astype(np.int16), box=np.int16([lo, lo + a.recon_size]))
        print(f"[recon] {sid}  [{time.time() - t0:.0f}s, peak "
              f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB]", flush=True)
        torch.cuda.reset_peak_memory_stats()


# ------------------------------------------------------------- B: generation
def load_generator(a):
    from monai.apps.generation.maisi.networks.controlnet_maisi import ControlNetMaisi
    from monai.apps.generation.maisi.networks.diffusion_model_unet_maisi import DiffusionModelUNetMaisi
    from monai.networks.utils import copy_model_state
    sys.path.insert(0, a.maisi)
    from scripts.rectified_flow import RFlowScheduler  # noqa: E402
    cfg = config(a)
    unet = DiffusionModelUNetMaisi(**net_args(cfg, "diffusion_unet_def", spatial_dims=3, in_channels=4,
                                              out_channels=4)).to(DEV)
    ck = torch.load(os.path.join(a.maisi, "models", "diffusion_unet.pt"), weights_only=False)
    unet.load_state_dict(ck["unet_state_dict"])
    scale = ck["scale_factor"].to(DEV)
    cn = ControlNetMaisi(**net_args(cfg, "controlnet_def", spatial_dims=3, in_channels=4)).to(DEV)
    copy_model_state(cn, unet.state_dict())
    cn.load_state_dict(torch.load(os.path.join(a.maisi, "models", "controlnet.pt"),
                                  weights_only=False)["controlnet_state_dict"], strict=True)
    sched = RFlowScheduler(num_train_timesteps=1000, use_discrete_timesteps=False,
                           use_timestep_transform=True, sample_method="uniform")
    return unet.eval(), cn.eval(), scale, sched


def generate(a):
    from monai.data import MetaTensor
    sys.path.insert(0, a.maisi)
    from scripts.sample import ldm_conditional_sample_one_image  # noqa: E402
    ae = load_autoencoder(a)
    unet, cn, scale, sched = load_generator(a)
    out_dir = os.path.join(a.work, "gen")
    os.makedirs(out_dir, exist_ok=True)
    for f in subjects(a)[:a.limit or None]:
        sid = os.path.basename(f)[:-4]
        out = os.path.join(out_dir, f"{sid}.npz")
        if os.path.exists(out):
            continue
        t0 = time.time()
        d = np.load(f)
        lab = MetaTensor(torch.from_numpy(d["label"].astype(np.float32))[None, None]).to(DEV)
        torch.manual_seed((int.from_bytes(sid.encode()[:8].ljust(8, b"0"), "little") + a.seed) % (2 ** 31))
        img, _ = ldm_conditional_sample_one_image(
            autoencoder=ae, diffusion_unet=unet, controlnet=cn, noise_scheduler=sched, scale_factor=scale,
            device=torch.device(DEV), combine_label_or=lab,
            modality_tensor=torch.ones(1, dtype=torch.long, device=DEV),
            spacing_tensor=(torch.tensor([[SPACING] * 3], device=DEV) * 1e2).half(),
            latent_shape=[4, SIZE // 4, SIZE // 4, SIZE // 4], output_size=[SIZE] * 3, noise_factor=1.0,
            num_inference_steps=a.steps, autoencoder_sliding_window_infer_size=[a.roi // 4] * 3,
            autoencoder_sliding_window_infer_overlap=0.4)
        g = img.float()[0, 0].cpu().numpy()
        np.savez_compressed(out, ct=np.round(g).astype(np.int16))
        print(f"[generate] {sid}  [{time.time() - t0:.0f}s, peak "
              f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB]", flush=True)
        torch.cuda.reset_peak_memory_stats()


# ---------------------------------------------------------------------- stats
def stats(a):
    """Per patient: the liver's texture (SD) and the error (MAE) of each
    output against the scan, in HU, inside the liver label; and, for
    reference, MAISI generating from its own example label map
    (--example: an npz made like prep's, with the generated image under gen/)."""
    rows = []
    for f in subjects(a):
        sid = os.path.basename(f)[:-4]
        d = np.load(f)
        liver = d["label"] == 1
        x = d["ct"].astype(np.float32)[liver]
        row = {"sid": sid, "scan_sd": float(x.std())}
        for kind in ("recon", "gen"):
            p = os.path.join(a.work, kind, f"{sid}.npz")
            if os.path.exists(p):
                g = np.load(p)["ct"].astype(np.float32)[liver]
                row[f"{kind}_sd"] = float(g.std())
                row[f"{kind}_mae"] = float(np.abs(g - x).mean())
        rows.append(row)
    out = {"patients": rows}
    if a.example and os.path.exists(a.example):
        lab = np.load(a.example)["label"]
        g = np.load(os.path.join(os.path.dirname(os.path.dirname(a.example)), "gen",
                                 os.path.basename(a.example)))["ct"].astype(np.float32)
        out["example_mask_gen_liver_sd"] = float(g[lab == 1].std())
    path = os.path.join(HERE, "results", "generator", "maisi_stats.json")
    json.dump(out, open(path, "w"), indent=1)
    med = lambda k: float(np.median([r[k] for r in rows if k in r])) if any(k in r for r in rows) else float("nan")
    print(f"[stats] {len(rows)} patients: liver SD scan {med('scan_sd'):.0f}, autoencoder {med('recon_sd'):.0f}, "
          f"generated {med('gen_sd'):.0f} HU; MAE autoencoder {med('recon_mae'):.0f}, generated "
          f"{med('gen_mae'):.0f} HU -> {path}")


# ---------------------------------------------------------------------- pairs
def pairs(a):
    """The liver cube of each scan and of MAISI's output, made exactly as the
    generator training cubes are (preprocess_v2: bounding box + 12 mm, cube in
    mm, liver window, 128^3)."""
    for kind in ("recon", "gen"):
        src = os.path.join(a.work, kind)
        if not os.path.isdir(src):
            continue
        out_dir = os.path.join(a.work, f"pairs_{kind}")
        os.makedirs(out_dir, exist_ok=True)
        n = 0
        for f in subjects(a):
            sid = os.path.basename(f)[:-4]
            g_path = os.path.join(src, f"{sid}.npz")
            out = os.path.join(out_dir, f"{sid}.npz")
            if not os.path.exists(g_path) or os.path.exists(out):
                continue
            d = np.load(f)
            liver = d["label"] == 1
            start, stop, side_mm, _ = cube_bounds(liver, (SPACING,) * 3, "liver")
            cube = lambda v: resample_cube(window_to_unit(crop_pad(v.astype(np.float32), start, stop, -1024.0),
                                                          "liver"), 128)
            np.savez_compressed(out, x=cube(d["ct"]), r=cube(np.load(g_path)["ct"]),
                                mm=np.float32(side_mm / 128))
            n += 1
        print(f"[pairs] {kind}: {n} new pairs in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("prep", "recon", "generate", "pairs", "stats"))
    p.add_argument("--example", default=None, help="stats: MAISI's example label map, prepared like prep's")
    p.add_argument("--maisi", default=os.path.join(PKG, "maisi"), help="the MAISI bundle (configs, models, scripts)")
    p.add_argument("--work", default=os.path.join(PKG, "maisi", "work"))
    p.add_argument("--zip", default=os.path.join(PKG, "02_datasets", "raw", "Totalsegmentator_dataset_v201.zip"))
    p.add_argument("--n", type=int, default=150, help="prep: liver subjects, spread over the archive")
    p.add_argument("--splits", type=int, default=8, help="autoencoder num_splits (memory)")
    p.add_argument("--recon_size", type=int, default=192,
                   help="recon: the central cube reconstructed in one pass (288 mm at 1.5 mm)")
    p.add_argument("--roi", type=int, default=128, help="sliding-window size in image voxels")
    p.add_argument("--steps", type=int, default=30, help="generate: rectified-flow steps")
    p.add_argument("--limit", type=int, default=0, help="generate: first N subjects only (tests)")
    p.add_argument("--seed", type=int, default=0, help="generate: offset added to every subject's seed")
    p.add_argument("--monai_path", default=os.path.join(PKG, "maisi", "monai14"),
                   help="a MONAI 1.4.0 install (pip --target) used instead of the environment's MONAI: "
                        "the bundle's diffusion weights need the 1.4 networks")
    a = p.parse_args()
    if a.monai_path and os.path.isdir(a.monai_path):
        sys.path.insert(0, a.monai_path)
    {"prep": prep, "recon": recon, "generate": generate, "pairs": pairs, "stats": stats}[a.step](a)
