"""
The noise ceiling of local SSIM on CT.

A generator can at best reproduce a scan's anatomy, never its noise
realization. This measures what local SSIM (Eq. 5, sigma = 4 mm) then
reports for a *perfect* generator, on the native crops of each organ:

  1. the scan's noise level, from the residual of a 1.5 mm Gaussian smooth
     inside the eroded organ (an upper estimate: it also contains texture);
  2. two independent realizations a = s + n_a and b = s + n_b of the same
     anatomy s (the scan smoothed at 1.5 mm) with white noise of that level;
  3. Q(a, b) in the organ interior, raw and after smoothing both at 2 mm.

The raw value is the ceiling an anatomically perfect generator reaches
against a real scan; the smoothed value is why Q*-G pre-smooths.

    python study_noise.py          # -> results/native/noise.json
"""
import json
import os
import sys

import numpy as np
import torch
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qstar import Window, blur  # noqa: E402
from study_native import subjects, load, seed_for, SIX  # noqa: E402

DEV = "cuda"
HU = {"liver": 320.0, "spine": 1400.0, "brain": 200.0}


def smooth(v, mm, sp):
    return blur(v, mm, sp) / blur(torch.ones_like(v), mm, sp)


def main():
    out = {}
    for organ in ("liver", "spine", "brain"):
        rows = []
        for sid in subjects(organ, 30):
            x, mask_np, sp = load(organ, sid)
            mask = torch.from_numpy(mask_np).to(DEV)
            inner = torch.from_numpy(ndimage.binary_erosion(mask_np, SIX, iterations=3)).to(DEV)
            s = smooth(x, 1.5, sp)
            sd = float((x - s)[inner].std())
            g = torch.Generator(device=DEV).manual_seed(seed_for(sid, "noise"))
            a = s + sd * torch.randn(x.shape, device=DEV, generator=g)
            b = s + sd * torch.randn(x.shape, device=DEV, generator=g)
            q_raw = Window(a, mask, sp, 4.0).q(b)[inner]
            q_sm = Window(smooth(a, 2.0, sp), mask, sp, 4.0).q(smooth(b, 2.0, sp))[inner]
            rows.append({"sid": sid, "noise_sd": sd, "noise_hu": sd * HU[organ],
                         "q_raw": float(q_raw.median()), "q_smoothed_2mm": float(q_sm.median())})
        med = lambda k: float(np.median([r[k] for r in rows]))
        out[organ] = {"subjects": len(rows), "noise_hu_median": med("noise_hu"),
                      "q_raw_median": med("q_raw"), "q_smoothed_median": med("q_smoothed_2mm"),
                      "rows": rows}
        print(f"{organ}: noise ~{out[organ]['noise_hu_median']:.1f} HU; a perfect generator scores "
              f"Q = {out[organ]['q_raw_median']:.3f} raw, {out[organ]['q_smoothed_median']:.3f} "
              f"after 2 mm smoothing (median over {len(rows)} subjects)")
    path = os.path.join(HERE, "results", "native", "noise.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
