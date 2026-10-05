"""
Native-resolution organ crops with expert masks, for the Q* studies.

The generator trains on 128^3 cubes (preprocess_v2.py). Q* is defined in
millimetres and needs the organ mask, so its studies run on crops at the
scan's own 1.5 mm spacing instead. For each organ this takes the first K
subjects, in a fixed pseudo-random order (MD5 of the subject id), whose organ
passes the rule below, after first trying the subjects the draft manuscript
used (s0011 for liver and spine, s1206 for brain):

  liver  largest connected component; skipped if it touches any face of the
         scan, because a truncated liver changes the border geometry that
         the masked window (M1) is about
  spine  union of the vertebrae masks, components >= 2 % of the largest (as
         in training); at least 10 vertebrae present (the spine itself
         usually leaves the field of view, so truncation is allowed)
  brain  largest component >= 800 mL (whole brains only, as in training);
         skipped if it touches a face of the scan. The skull is kept in the
         crop so that switching the mask off (the M1 ablation) means what it
         means in the manuscript.

Each crop is the organ's bounding box plus a 12 mm margin, mapped to [0,1]
with the organ's fixed HU window (the same windows as training), and saved
with its mask and spacing to <out_root>/<organ>/<sid>.npz. A manifest lists
every subject used, with its geometry, and every subject skipped, with the
reason.

    python extract_native_crops.py --zip ../raw/Totalsegmentator_dataset_v201.zip \
        --out_root ../native --manifest ../native_manifest.json --per_organ 30
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile

import numpy as np
import nibabel as nib
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_v2 import HU_WINDOW, index_archive, mask_members, clean_mask  # noqa: E402

MARGIN_MM = 12.0
PAPER_SUBJECTS = {"liver": ["s0011"], "spine": ["s0011"], "brain": ["s1206"]}
MIN_VERTEBRAE = 10
MIN_BRAIN_ML = 800.0


def order_key(sid):
    return hashlib.md5(sid.encode()).hexdigest()


def touches_face(mask):
    return any(mask.take(i, axis=ax).any() for ax in range(3) for i in (0, -1))


def border_fraction(mask):
    """Fraction of organ voxels with a 6-neighbour outside the organ."""
    inner = ndimage.binary_erosion(mask, ndimage.generate_binary_structure(3, 1))
    return float(1.0 - inner.sum() / max(mask.sum(), 1))


def load_mask(zf, paths, tmp):
    m = None
    for p in paths:
        zf.extract(p, tmp)
        arr = np.asarray(nib.load(os.path.join(tmp, p)).dataobj) > 0
        m = arr if m is None else (m | arr)
    return m


def crop(vol, mask, spacing, margin_mm=MARGIN_MM, pad=-1024.0):
    c = np.argwhere(mask)
    lo, hi = c.min(0), c.max(0) + 1
    m = np.ceil(margin_mm / np.asarray(spacing)).astype(int)
    lo, hi = lo - m, hi + m
    out = np.full(hi - lo, pad, dtype=np.float32)
    msk = np.zeros(hi - lo, dtype=bool)
    src = tuple(slice(max(a, 0), min(b, n)) for a, b, n in zip(lo, hi, vol.shape))
    dst = tuple(slice(s.start - a, s.start - a + (s.stop - s.start)) for s, a in zip(src, lo))
    out[dst] = vol[src]
    msk[dst] = mask[src]
    return out, msk


def decide(organ, zf, info, tmp):
    """Return (mask, n_vertebrae) for a usable organ, or (None, reason)."""
    paths = mask_members(info["segs"], organ)
    if not paths:
        return None, "no mask"
    if organ == "spine":
        present = 0
        m = None
        for p in paths:
            zf.extract(p, tmp)
            arr = np.asarray(nib.load(os.path.join(tmp, p)).dataobj) > 0
            if arr.sum() > 0:
                present += 1
                m = arr if m is None else (m | arr)
        if present < MIN_VERTEBRAE:
            return None, f"only {present} vertebrae"
        return clean_mask(m, organ), present
    m = load_mask(zf, paths, tmp)
    if m is None or not m.any():
        return None, "empty mask"
    m = clean_mask(m, organ)
    if touches_face(m):
        return None, "organ truncated by the field of view"
    return m, 0


def main(a):
    os.makedirs(a.out_root, exist_ok=True)
    tmp = os.path.join(a.out_root, "_tmp")
    os.makedirs(tmp, exist_ok=True)
    manifest = {"source": os.path.basename(a.zip), "margin_mm": MARGIN_MM,
                "hu_window": {o: HU_WINDOW[o] for o in a.organs.split(",")},
                "organs": {}}
    t0 = time.time()
    with zipfile.ZipFile(a.zip) as zf:
        subs = index_archive(zf)
        print(f"{len(subs)} subjects with segmentations  [{time.time()-t0:.0f}s]", flush=True)
        for organ in a.organs.split(","):
            os.makedirs(os.path.join(a.out_root, organ), exist_ok=True)
            first = [s for s in PAPER_SUBJECTS.get(organ, []) if s in subs]
            rest = sorted((s for s in subs if s not in first), key=order_key)
            used, skipped = [], {}
            for sid in first + rest:
                if len(used) >= a.per_organ:
                    break
                info = subs[sid]
                try:
                    mask, extra = decide(organ, zf, info, tmp)
                    if mask is None:
                        skipped[sid] = extra
                        continue
                    zf.extract(info["ct"], tmp)
                    img = nib.load(os.path.join(tmp, info["ct"]))
                    spacing = [float(z) for z in img.header.get_zooms()[:3]]
                    ml = float(mask.sum()) * float(np.prod(spacing)) / 1000.0
                    if organ == "brain" and ml < MIN_BRAIN_ML:
                        skipped[sid] = f"partial brain ({ml:.0f} mL)"
                        continue
                    hu = np.asarray(img.get_fdata(), dtype=np.float32)
                    vol, msk = crop(hu, mask, spacing)
                    lo, hi = HU_WINDOW[organ]
                    vol = np.clip((vol - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
                    np.savez_compressed(os.path.join(a.out_root, organ, f"{sid}.npz"),
                                        vol=vol, mask=msk, spacing=np.asarray(spacing, np.float32))
                    rec = {"sid": sid, "shape": list(vol.shape), "spacing_mm": spacing,
                           "organ_voxels": int(msk.sum()), "organ_ml": round(ml, 1),
                           "border_fraction": round(border_fraction(msk), 4),
                           "paper_subject": sid in first}
                    if organ == "spine":
                        rec["vertebrae"] = int(extra)
                    used.append(rec)
                    print(f"  {organ} {len(used):2d}/{a.per_organ} {sid} shape {vol.shape} "
                          f"{ml:7.1f} mL border {rec['border_fraction']:.3f}  [{time.time()-t0:.0f}s]",
                          flush=True)
                except Exception as e:
                    skipped[sid] = f"{type(e).__name__}: {e}"
                finally:
                    shutil.rmtree(os.path.join(tmp, info["root"]), ignore_errors=True)
            manifest["organs"][organ] = {"used": used, "skipped": skipped}
            print(f"{organ}: {len(used)} used, {len(skipped)} skipped", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp_path = a.manifest + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(tmp_path, a.manifest)
    print(f"manifest -> {a.manifest}  ({(time.time()-t0)/60:.1f} min)")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", default="../raw/Totalsegmentator_dataset_v201.zip")
    p.add_argument("--out_root", default="../native")
    p.add_argument("--manifest", default="../native_manifest.json")
    p.add_argument("--organs", default="liver,spine,brain")
    p.add_argument("--per_organ", type=int, default=30)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
