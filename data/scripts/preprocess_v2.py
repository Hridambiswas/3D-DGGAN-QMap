"""
Training-set construction, v2.

Three defects in v1 were measured on the real data and are corrected here.
Each one would have degraded a multi-day training run, and none is visible
by eye in a single volume.

1. ANISOTROPIC WARPING. v1 resized the organ bounding box straight to a
   128^3 cube. Measured bbox aspect ratios (long axis / short axis) are
   1.04-2.38 for liver and 1.59-5.64 for spine, so every subject was
   squashed by a *different* factor. A generative model then has to learn
   anatomy convolved with an arbitrary per-subject distortion.
   Fix: pad the bounding box to a cube in millimetres before resampling,
   so the organ still fills the frame but keeps true proportions.

2. CLIPPED BONE DETAIL. v1 applied one soft-tissue window
   (WL 40 / WW 400, i.e. -160..240 HU) to every organ. Measured 99th
   percentile HU is up to 598 for liver and 1154 for spine, so 3.5% of
   spine voxels and 6.5% of brain voxels were saturated at 1.0 and their
   structure erased. Fix: a fixed window per organ, chosen from the
   measured ranges.

3. PER-VOLUME INTENSITY RESCALING. v1 finished with a min-max stretch per
   volume, so identical tissue landed on different values depending on
   what else was in that subject's crop, destroying comparability across
   the training set. Fix: one fixed HU -> [0,1] map shared by every
   subject, and no per-volume rescaling.

Also added: per-volume quality control with explicit rejection reasons, a
deterministic train/validation split, and a metadata record per subject.

Spacing and orientation were checked and need no correction: all 1228
subjects are 1.5 mm isotropic and already in RAS.

Usage (from data/scripts, or just run REBUILD_DATASET.bat):
    python preprocess_v2.py --zip ../raw/Totalsegmentator_dataset_v201.zip --out_root ..
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import zipfile

import numpy as np
import nibabel as nib
from scipy import ndimage

# HU window per organ, set from the pooled in-mask percentiles measured on
# this data rather than from textbook windows. Liver parenchyma runs
# -37..156 HU (p1..p99) so a 320 HU window keeps it across most of [0,1];
# vertebrae run 8..1176 HU, which genuinely needs a wide window.
# An earlier guess of (-200, 1300) for spine crushed whole-volume contrast
# from 0.276 to 0.091 and is why these are now measured, not assumed.
#
# Brain (added 2026-10-01): in-mask HU pooled over 25 subjects runs
# -52..189 (p1..p99, median 48); the upper tail is partial volume with the
# skull at the mask edge. (-50, 150) keeps parenchyma mid-range and clips
# only that tail.
HU_WINDOW = {
    "liver": (-100.0, 220.0),
    "spine": (-160.0, 1240.0),
    "brain": (-50.0, 150.0),
}

# Organs whose CT is masked to the organ itself before windowing. For brain
# this removes the skull, which otherwise saturates ~10% of voxels at 1.0
# (the v1 brain defect), and matches the skull-stripped HCP T1w MRI the
# base paper trained on.
SKULL_STRIP = {"brain"}

# Minimum organ volume. TotalSegmentator's whole-body scans often clip the
# head: brain masks are bimodal, median ~50-150 mL for partial caps versus
# 1100-1400 mL for a whole adult brain. 800 mL keeps the 116 near-complete
# brains and drops slivers that would teach the GAN mixed anatomy.
MIN_ORGAN_ML = {"brain": 800.0}

# Margin added around the organ bounding box before it is padded to a cube.
MARGIN_MM = 12.0
MIN_ORGAN_VOXELS = 800
MIN_EXTENT_MM = 40.0
VAL_FRACTION = 0.10


def window_to_unit(vol_hu, organ):
    lo, hi = HU_WINDOW[organ]
    return np.clip((vol_hu - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def clean_mask(mask, organ):
    """Spine is many separate vertebrae; liver and brain are single bodies."""
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = np.asarray(ndimage.sum(mask, lab, range(1, n + 1)))
    if organ == "spine":
        keep = np.nonzero(sizes >= sizes.max() * 0.02)[0] + 1
        return np.isin(lab, keep)
    return lab == (int(np.argmax(sizes)) + 1)


def cube_bounds(mask, spacing, organ, margin_mm=MARGIN_MM):
    """The organ's bounding box, padded to a cube in millimetres.

    The defect being corrected is the anisotropic warp, not the framing:
    the organ should still fill the volume as in the base method, but it
    must not be squashed. Taking the longest side and extending the other
    two to match -- in physical units, not voxels -- keeps proportions
    true while the organ still occupies the frame.

    A fixed field of view was tried instead and rejected: at 280 mm the
    liver filled only a small part of the cube, throwing away the
    resolution that matters. `mm_per_voxel` is recorded per subject so
    real anatomical scale remains recoverable for analysis.

    Bounds may fall outside the array; the caller pads with air.
    """
    c = np.argwhere(mask)
    lo, hi = c.min(0), c.max(0) + 1
    centre = (lo + hi) / 2.0
    extent_mm = (hi - lo) * np.asarray(spacing)
    side_mm = float(extent_mm.max()) + 2 * margin_mm
    half_vox = (side_mm / 2.0) / np.asarray(spacing)
    start = np.floor(centre - half_vox).astype(int)
    stop = np.ceil(centre + half_vox).astype(int)
    return start, stop, side_mm, extent_mm


def crop_pad(vol, start, stop, pad_value):
    """Crop with zero-padding where the cube leaves the scan."""
    out = np.full(stop - start, pad_value, dtype=vol.dtype)
    src = [slice(max(s, 0), min(e, n)) for s, e, n in zip(start, stop, vol.shape)]
    dst = [slice(sl.start - s, sl.start - s + (sl.stop - sl.start))
           for sl, s in zip(src, start)]
    out[tuple(dst)] = vol[tuple(src)]
    return out


def resample_cube(cube, size):
    factors = [size / s for s in cube.shape]
    return ndimage.zoom(cube, factors, order=1).astype(np.float32)


def qc(vol, organ, extent_mm, n_vox):
    """Return a rejection reason, or None if the volume is usable."""
    if n_vox < MIN_ORGAN_VOXELS:
        return f"organ too small ({n_vox} voxels)"
    if float(extent_mm.min()) < MIN_EXTENT_MM:
        return f"organ too thin ({extent_mm.min():.0f} mm)"
    if not np.isfinite(vol).all():
        return "non-finite values"
    if float(vol.std()) < 0.01:
        return f"degenerate contrast (std {vol.std():.4f})"
    if float((vol <= 0.001).mean()) > 0.95:
        return "almost entirely background"
    return None


def save_json(obj, path):
    """Write via a temporary file so a kill mid-write cannot truncate the
    metadata. Learned the hard way: interrupting a plain json.dump left an
    unparseable file and lost the record of everything already processed."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def split_of(subject_id):
    """Deterministic 90/10 split, stable across reruns and machines."""
    h = int(hashlib.md5(subject_id.encode()).hexdigest()[:8], 16)
    return "val" if (h % 100) < VAL_FRACTION * 100 else "train"


def mask_members(members, organ):
    if organ == "spine":
        return [m for m in members
                if re.search(r"/segmentations/vertebrae_[^/]+\.nii\.gz$", m)]
    return [m for m in members if m.endswith(f"/segmentations/{organ}.nii.gz")]


def index_archive(zf):
    subs = {}
    for n in zf.namelist():
        if n.endswith("/ct.nii.gz"):
            sid = n.rsplit("/", 2)[-2]
            subs.setdefault(sid, {"ct": n, "segs": [], "root": n.split("/")[0]})
    for n in zf.namelist():
        m = re.search(r"([^/]+)/segmentations/[^/]+\.nii\.gz$", n)
        if m and m.group(1) in subs:
            subs[m.group(1)]["segs"].append(n)
    return {k: v for k, v in subs.items() if v["segs"]}


def main(a):
    organs = a.organs.split(",")
    tmp = os.path.join(os.path.dirname(a.zip), "_v2_tmp")
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(os.path.join(a.out_root, "metadata"), exist_ok=True)
    meta_path = os.path.join(a.out_root, "metadata", "dataset_v2.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    for organ in organs:
        for sp in ("train", "val"):
            os.makedirs(os.path.join(a.out_root, organ, sp), exist_ok=True)

    t0 = time.time()
    with zipfile.ZipFile(a.zip) as zf:
        subs = index_archive(zf)
        ids = sorted(subs)
        print(f"{len(ids)} subjects with segmentations; organs={organs}")
        print(f"windows: " + ", ".join(f"{o} {HU_WINDOW[o]}" for o in organs))

        kept = {o: {"train": 0, "val": 0} for o in organs}
        rejected = {}
        for i, sid in enumerate(ids, 1):
            # Skip a subject only once every requested organ has been
            # decided for it, so a later run adding an organ (brain) still
            # visits subjects already done for liver/spine.
            done = set(meta.get(sid, {}).get("organs", {})) | \
                set(meta.get(sid, {}).get("checked", []))
            if sid in meta and not a.force and \
                    ("error" in meta[sid] or set(organs) <= done):
                for o, rec in meta[sid].get("organs", {}).items():
                    if o in kept and rec.get("split"):
                        kept[o][rec["split"]] += 1
                continue

            info = subs[sid]
            try:
                # Masks first: they are small, and the CT (~30 MB) is only
                # extracted if some requested organ is actually present.
                masks = {}
                for organ in organs:
                    paths = mask_members(info["segs"], organ)
                    m = None
                    for p in paths:
                        zf.extract(p, tmp)
                        arr = np.asarray(nib.load(os.path.join(tmp, p)).dataobj) > 0
                        m = arr if m is None else (m | arr)
                    if m is not None and m.any():
                        masks[organ] = m

                rec = {}
                ct_hu = spacing = None
                for organ, m in masks.items():
                    m = clean_mask(m, organ)
                    n_vox = int(m.sum())
                    if n_vox < MIN_ORGAN_VOXELS:
                        rejected.setdefault(f"{organ}: organ too small", 0)
                        rejected[f"{organ}: organ too small"] += 1
                        continue
                    if ct_hu is None:
                        zf.extract(info["ct"], tmp)
                        img = nib.load(os.path.join(tmp, info["ct"]))
                        ct_hu = np.asarray(img.get_fdata(), dtype=np.float32)
                        spacing = [float(z) for z in img.header.get_zooms()[:3]]
                    ml = n_vox * float(np.prod(spacing)) / 1000.0
                    if ml < MIN_ORGAN_ML.get(organ, 0.0):
                        rejected.setdefault(f"{organ}: incomplete organ", 0)
                        rejected[f"{organ}: incomplete organ"] += 1
                        continue

                    start, stop, side_mm, extent_mm = cube_bounds(m, spacing, organ)
                    src = np.where(m, ct_hu, -1024.0) if organ in SKULL_STRIP else ct_hu
                    cube = crop_pad(src, start, stop, pad_value=-1024.0)
                    vol = resample_cube(window_to_unit(cube, organ), a.size)

                    reason = qc(vol, organ, extent_mm, n_vox)
                    if reason:
                        rejected.setdefault(f"{organ}: {reason.split('(')[0].strip()}", 0)
                        rejected[f"{organ}: {reason.split('(')[0].strip()}"] += 1
                        continue

                    sp = split_of(sid)
                    np.save(os.path.join(a.out_root, organ, sp, f"{sid}.npy"), vol)
                    kept[organ][sp] += 1
                    rec[organ] = {"split": sp, "organ_voxels": n_vox,
                                  "extent_mm": [round(float(x), 1) for x in extent_mm],
                                  "cube_mm": round(side_mm, 1),
                                  "mm_per_voxel": round(side_mm / a.size, 3),
                                  "mean": round(float(vol.mean()), 4),
                                  "std": round(float(vol.std()), 4),
                                  "saturated": round(float((vol >= 0.999).mean()), 5)}
                # Merge, never replace: a brain-only run must not erase the
                # liver/spine records written by an earlier run.
                entry = meta.setdefault(sid, {})
                entry.setdefault("organs", {}).update(rec)
                entry["checked"] = sorted(set(entry.get("checked", [])) | set(organs))
                if spacing is not None:
                    entry["spacing_mm"] = spacing
            except Exception as e:
                meta.setdefault(sid, {})["error"] = f"{type(e).__name__}: {e}"
                print(f"  {sid}: FAILED {type(e).__name__}: {e}", flush=True)
            finally:
                shutil.rmtree(os.path.join(tmp, info["root"]), ignore_errors=True)

            if i % 25 == 0 or i == len(ids):
                el = time.time() - t0
                tot = {o: kept[o]["train"] + kept[o]["val"] for o in organs}
                print(f"  [{i}/{len(ids)}] " +
                      " ".join(f"{o}={tot[o]}" for o in organs) +
                      f"  {el/60:.1f} min, {el/i:.1f} s/subject, "
                      f"eta {(len(ids)-i)*el/i/60:.0f} min", flush=True)
                save_json(meta, meta_path)

    save_json(meta, meta_path)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\ndone in {(time.time()-t0)/60:.1f} min")
    for o in organs:
        print(f"  {o:6s}: train {kept[o]['train']:4d}   val {kept[o]['val']:3d}")
    if rejected:
        print("\nrejected:")
        for k, v in sorted(rejected.items(), key=lambda x: -x[1]):
            print(f"  {v:4d}  {k}")
    print(f"metadata -> {meta_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", default="../raw/Totalsegmentator_dataset_v201.zip")
    p.add_argument("--out_root", default="..")
    p.add_argument("--organs", default="liver,spine,brain")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())

