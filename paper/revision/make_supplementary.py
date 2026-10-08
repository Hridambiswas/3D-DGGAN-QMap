"""
Tables of the supplementary material, from the same result files as the
manuscript (make_tables.py); nothing is typed by hand.

    python make_supplementary.py      # then compile supplementary.tex

reads   qstar/study_native.py, qstar/study_generator.py   (constants, by parsing)
        qstar/results/native/summary.json
        qstar/results/generator/*.json
        training/configs/*.json
writes  tables/supp_*.tex
"""
import ast
import glob
import json
import os

import numpy as np

import make_tables as mt

ROOT, ORGANS, TITLE, pct, write = mt.ROOT, mt.ORGANS, mt.TITLE, mt.pct, mt.write
CFGS = [f"r{r}_d{d}" for r in ("4", "6", "10") for d in ("0.05", "0.1", "0.2")]


def constants(path):
    """Module-level NAME = literal assignments of a script, without importing it."""
    out = {}
    for node in ast.parse(open(path, encoding="utf-8").read()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def fmt(v):
    if isinstance(v, (tuple, list)):
        return ", ".join(fmt(x) for x in v)
    return f"{v:g}" if isinstance(v, float) else str(v)


def supp_constants():
    n = constants(os.path.join(ROOT, "qstar", "study_native.py"))
    g = constants(os.path.join(ROOT, "qstar", "study_generator.py"))
    rows = [
        (r"null realizations $N$", fmt(n["N_NULL"])),
        (r"cluster-level error $\alpha$", fmt(n["ALPHA"])),
        (r"cluster-forming level $p_\mathrm{cf}$", fmt(n["P_CF"])),
        (r"BH level $q$ (parametric rule, BH baselines)", fmt(n["QFDR"])),
        (r"null maps behind the parametric threshold", fmt(n["N_PUBLISHED"])),
        (r"window widths $\sigma$ (mm)", fmt(n["SIGMAS"])),
        (r"variance smoothing of $s_0$ (voxels)", "2"),
        (r"corruption: blur (mm)", fmt(n["BLUR_MM"])),
        (r"corruption: noise SD (window units)", fmt(n["NOISE_SD"])),
        (r"corruption: noise smoothing (mm)", fmt(n["NOISE_MM"])),
        (r"lesion radii (mm)", fmt(n["RADII"])),
        (r"lesion contrasts $\Delta$ (window units)", fmt(n["DELTAS"])),
        (r"lesion taper (mm)", "1"),
        (r"false cluster: distance from the lesion (mm)", fmt(n["NEAR_MM"])),
        (r"border shell (voxels)", fmt(n["BORDER_VOX"])),
        (r"$n_\mathrm{eff}$ strata (fraction of maximum)", fmt(n["NEFF_BINS"])),
        (r"lost texture: smoothing (mm)", fmt(n["FLAT_MM"])),
        (r"\QG: window $\sigma$ (mm)", fmt(g["SIGMA"])),
        (r"\QG: smoothing before scoring (mm)", fmt(g["DENOISE_MM"])),
        (r"\QG: context bins ($n_\mathrm{eff}$, SD, mean)", fmt(g["NBINS"])),
        (r"\QG: failure radii (mm)", fmt(g["RADII"])),
        (r"\QG: omission contrasts", fmt(g["OMISSION_DELTAS"])),
        (r"\QG: commission contrasts", fmt(g["COMMISSION_DELTAS"])),
        (r"\QG: flattening radii (mm)", fmt(g["FLAT_RADII"])),
    ]
    half = (len(rows) + 1) // 2
    pairs = [(rows[i], rows[half + i] if half + i < len(rows) else ("", "")) for i in range(half)]
    write("supp_constants", "\n".join([
        r"\begin{tabular}{@{}ll@{\hspace{2em}}ll@{}}", r"\toprule", r"quantity & value & quantity & value \\",
        r"\midrule", *[f"{a} & {b} & {c} & {d} \\\\" for (a, b), (c, d) in pairs], r"\bottomrule", r"\end{tabular}"]))


CONFIG_COLS = [("volumes", "vol."), ("slice_axis", "axis"), ("optim", "optim."), ("lr_g", r"$\eta_G$"),
               ("lr_d", r"$\eta_D$"), ("lr_e", r"$\eta_E$"), ("batch", "batch"), ("n_critic", r"$n_\mathrm{crit}$"),
               ("alpha", r"$w_\mathrm{rec}$"), ("adv_norm", "adv.\\ norm."), ("ema", "EMA"),
               ("epochs", "epochs")]


def supp_training():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "training", "configs", "*.json"))):
        c = json.load(open(p))
        name = os.path.basename(p)[:-5].replace("_", r"\_")
        cells = []
        for key, _ in CONFIG_COLS:
            v = c.get(key, "--")
            if key == "slice_axis":
                v = {0: "sag.", 2: "axial"}.get(v, v)
            if key == "ema" and not v:
                v = "--"
            cells.append(fmt(v) if not isinstance(v, str) else v)
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    write("supp_training", "\n".join([
        r"\begin{tabular}{@{}l" + "c" * len(CONFIG_COLS) + "@{}}", r"\toprule",
        "run & " + " & ".join(h for _, h in CONFIG_COLS) + r" \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"]))


def supp_detection(S):
    """Per organ: share detected / mean Dice for every detector and lesion."""
    head = " & ".join(rf"\makecell{{{c.split('_d')[0][1:]}\,mm\\{c.split('_d')[1]}}}" for c in CFGS)
    for o in ORGANS:
        rows = []
        for key, name in mt.DETECTORS:
            pc = mt.detector(S, o, key, "per_config")
            if not pc:
                continue
            cells = [f"{pct(pc[c]['detection']['rate'])}/{pc[c]['dice']['mean']:.2f}".replace("/0.", "/.")
                     for c in CFGS]
            rows.append(f"{name} & " + " & ".join(cells) + r" \\")
        write(f"supp_detection_{o}", "\n".join([
            r"\begin{tabular}{@{}l" + "c" * len(CFGS) + "@{}}", r"\toprule",
            f"detector & {head} \\\\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))


def supp_structure(S):
    rows = []
    for cfg, name in mt.STRUCT_ROWS:
        cells = []
        for o in ORGANS:
            pc = S.get(o, {}).get("structure", {}).get("per_config", {})
            for key, _ in mt.STRUCT_DET:
                d = pc.get(key, {}).get(cfg)
                cells.append("--" if not d else f"{d['dice']['mean']:.2f}/{d['auc']['mean']:.2f}")
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    head = " & ".join(n for o in ORGANS for _, n in mt.STRUCT_DET)
    write("supp_structure", "\n".join([
        r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{TITLE[o]}}}" for o in ORGANS) + r" \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
        f"failure & {head} \\\\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))


def supp_misalignment(S):
    rows = []
    for cfg, label in (("r10_d0.1", r"$\Delta=0.10$"), ("r10_d0.2", r"$\Delta=0.20$")):
        rows.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{10\,mm lesion, {label}}}}} \\")
        for key, name in mt.MIS:
            cells = []
            for o in ORGANS:
                m = S.get(o, {}).get("misalignment", {}).get(cfg, {}).get(key)
                cells += ["--"] * 3 if not m else [f"{m['ratio']['median']:.1f}", f"{m['dice']['mean']:.2f}",
                                                   pct(m["detection"]["rate"])]
            rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    disp = []
    for o in ORGANS:
        m = S.get(o, {}).get("misalignment", {}).get("r10_d0.2", {}).get("matched_tau3", {}).get("displacement")
        disp.append("--" if not m else
                    f"{m['median_angle_deg']['median']:.0f}$^\\circ$, {pct(m['within_45deg']['median'])}\\%, "
                    f"{pct(m['binds']['median'], 1)}\\%")
    write("supp_misalignment", "\n".join([
        r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{TITLE[o]}}}" for o in ORGANS) + r" \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
        r"null and matching & $|\mathcal A|/|\mathcal T|$ & Dice & det.\,\% & $|\mathcal A|/|\mathcal T|$ & Dice & det.\,\% & $|\mathcal A|/|\mathcal T|$ & Dice & det.\,\% \\",
        r"\midrule", *rows, r"\midrule",
        r"$d^*$: angle, within $45^\circ$, bound & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{v}}}" for v in disp)
        + r" \\", r"\bottomrule", r"\end{tabular}"]))


def supp_qstarg():
    G = mt.generator_studies()
    if not G:
        return
    kinds = list(next(iter(G.values()))[1]["patients"][0]["failures"])
    # omissions and commissions that no test localized in at least 10% of some
    # generator's patients carry little information; flattening stays, since
    # that no test localizes it is itself the result
    def localized(kind):
        if kind.startswith("flattening"):
            return True
        for _, res in G.values():
            f = [p["failures"][kind] for p in res["patients"] if kind in p["failures"]]
            if f and max(np.mean([x[m]["det"] for x in f])
                         for m in (mt.QG_METHOD, mt.QG_COMMISSION, mt.QG_SSIM)) >= 0.10:
                return True
        return False
    kinds = [k for k in kinds if localized(k)]
    rows = []
    for kind in kinds:
        k, r, *d = kind.split("_")
        label = f"{k}, {r[1:]}\\,mm" + (f", {d[0][1:]}" if d else "")
        cells = []
        for tag, (_, res) in G.items():
            f = [p["failures"][kind] for p in res["patients"] if kind in p["failures"]]
            m = mt.QG_COMMISSION if k == "commission" else mt.QG_METHOD
            # the test the paper reports / local SSIM of the smoothed volumes
            rate = lambda key: pct(np.mean([x[key]["det"] for x in f]))
            cells.append(f"{rate(m)}/{rate(mt.QG_SSIM)}" if f else "--")
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    names = [lab.replace(", ", r"\\") for lab, _ in G.values()]
    write("supp_qstarg", "\n".join([
        r"\begin{tabular}{@{}l" + "c" * len(G) + "@{}}", r"\toprule",
        "failure & " + " & ".join(rf"\makecell{{{n}}}" for n in names) + r" \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))


def supp_maisi():
    """Liver texture and error of MAISI's two outputs against the scan."""
    s = mt.load(os.path.join(ROOT, "qstar", "results", "generator", "maisi_stats.json"))
    if not s:
        return
    rows = s["patients"]
    iq = lambda k: (lambda v: f"{np.median(v):.0f} [{np.percentile(v, 25):.0f}, {np.percentile(v, 75):.0f}]")(
        [r[k] for r in rows if k in r]) if any(k in r for r in rows) else "--"
    body = [f"scan & {iq('scan_sd')} & -- \\\\",
            f"MAISI autoencoder (A) & {iq('recon_sd')} & {iq('recon_mae')} \\\\",
            f"MAISI from TotalSegmentator labels (B) & {iq('gen_sd')} & {iq('gen_mae')} \\\\"]
    if "example_mask_gen_liver_sd" in s:
        body.append(f"MAISI from its own example labels & {s['example_mask_gen_liver_sd']:.0f} & -- \\\\")
    write("supp_maisi", "\n".join([
        r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
        r"volume & liver SD (HU) & liver MAE to scan (HU) \\", r"\midrule", *body,
        r"\bottomrule", r"\end{tabular}"]))


def main():
    S = mt.load(os.path.join(ROOT, "qstar", "results", "native", "summary.json")) or {}
    supp_constants()
    supp_training()
    supp_detection(S)
    supp_structure(S)
    supp_misalignment(S)
    supp_qstarg()
    supp_maisi()
    print("wrote", len(glob.glob(os.path.join(mt.TAB, "supp_*.tex"))), "supplementary tables")


if __name__ == "__main__":
    main()
