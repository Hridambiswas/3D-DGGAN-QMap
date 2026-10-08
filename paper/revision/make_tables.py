"""
Build every results table of the manuscript, and numbers.tex (each number
quoted in the text), from the result files. Nothing in the paper's results
is typed by hand.

    python make_tables.py

reads   qstar/results/native/summary.json      (summarize_native.py)
        qstar/results/native/noise.json        (study_noise.py)
        qstar/results/generator/*.json         (study_generator.py)
        results/{r2,v1}/*/eval/eval.json       (evaluation/evaluate.py)
writes  tables/*.tex and numbers.tex
"""
import glob
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TAB = os.path.join(HERE, "tables")
ORGANS = ("liver", "spine", "brain")
TITLE = {"liver": "Liver", "spine": "Spine", "brain": "Brain"}
HU = {"liver": 320, "spine": 1400, "brain": 200}


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def pct(x, d=0):
    return f"{100 * x:.{d}f}"


def ci(c, d=0, scale=100):
    return f"[{scale * c[0]:.{d}f}, {scale * c[1]:.{d}f}]"


def cp(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def write(name, body):
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, f"{name}.tex"), "w", encoding="utf-8") as f:
        f.write(body)


# --------------------------------------------------------------------- tables
def table_geometry(S, noise):
    rows = []
    for o in ORGANS:
        g = S.get(o, {}).get("geometry", {})
        if not g:
            continue
        n = g["neff"]
        nz = noise.get(o, {}) if noise else {}
        rows.append(
            f"{TITLE[o]} & {g['subjects']} & {g['volume_ml']['median']:.0f} "
            f"[{g['volume_ml']['q1']:.0f}, {g['volume_ml']['q3']:.0f}] & "
            f"{pct(g['surface_frac']['median'], 1)} & {n['2.5']['median']['median']:.0f} & "
            f"{n['2.5']['p5']['median']:.0f} & {pct(n['2.5']['truncated_frac']['median'], 1)} & "
            f"{pct(n['6']['truncated_frac']['median'], 1)} & "
            + (f"{nz['noise_hu_median']:.0f} & {nz['q_raw_median']:.2f} & {nz['q_smoothed_median']:.2f}"
               if nz else "-- & -- & --") + r" \\")
    write("geometry", "\n".join([
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\toprule",
        r" & & volume & surface & \multicolumn{2}{c}{$n_\mathrm{eff}$, 2.5\,mm} & \multicolumn{2}{c}{truncated (\%)} & noise & \multicolumn{2}{c}{ideal $Q$} \\",
        r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){10-11}",
        r"organ & $n$ & (mL) & (\%) & median & 5th pct & 2.5\,mm & 6\,mm & (HU) & raw & 2\,mm \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))


RULES = [("published", r"parametric rule"),
         ("corrected", r"BH clusters, corrected"),
         ("bh_only", r"BH only"),
         ("maxstat", r"voxel max-statistic"),
         ("uncorrected_p001", r"uncorrected $p<10^{-3}$"),
         ("cluster", r"\textbf{\Qs{} (cluster rule)}")]


REP_RULES = ("published", "maxstat", "cluster")   # the rules the replication repeats


def replication(S, o):
    """The organ's replication summary, once it covers every calibration subject."""
    r = S.get(o, {}).get("replication", {})
    full = r and r.get("subjects") == S.get(o, {}).get("calibration", {}).get("subjects")
    return r if full else {}


def fwer(S, o, block, key):
    if block == "rep":
        return replication(S, o).get(key)
    return S.get(o, {}).get("calibration", {}).get(block, {}).get("fwer", {}).get(key)


def table_calibration(S):
    """Intervals resample subjects: the test volumes of one null set share
    its threshold, so they are not independent trials."""
    out = []
    for block, label in (("tau0", r"no misalignment, $\tau=0$, one null set"),
                         ("rep", r"no misalignment, five null sets"),
                         ("tau3_warp2", r"2\,mm warp, $\tau=3$\,mm, one null set")):
        if not any(fwer(S, o, block, "cluster") for o in ORGANS):
            continue
        out.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{label}}}}} \\")
        for key, name in RULES:
            if block == "rep" and key not in REP_RULES:
                continue
            cells = []
            for o in ORGANS:
                f = fwer(S, o, block, key)
                cells.append("--" if not f else f"{pct(f['rate'], 1)} {ci(f['subject_boot'])}")
            out.append(f"{name} & " + " & ".join(cells) + r" \\")
        out.append(r"\addlinespace")
    nvol = {o: S.get(o, {}).get("calibration", {}).get("tau0", {}).get("fwer", {}).get("cluster", {}).get("n", 0)
            for o in ORGANS}
    write("calibration", "\n".join([
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
        "rule & " + " & ".join(f"{TITLE[o]}" for o in ORGANS) + r" \\", r"\midrule",
        *out[:-1], r"\bottomrule", r"\end{tabular}"]))
    return nvol


EXCEED = [("phi_full", r"parametric, masked"), ("phi_unmasked", r"parametric, unmasked"),
          ("loo", r"empirical, masked"), ("loo_unmasked", r"empirical, unmasked")]


def table_exceedance(S):
    rows = []
    for key, name in EXCEED:
        cells = []
        for o in ORGANS:
            e = S.get(o, {}).get("calibration", {}).get("tau0", {}).get("exceed", {}).get(key)
            if not e:
                cells += ["--"] * 3
                continue
            cells += [f"{e[g]['p001']['value']:.2f}" for g in ("overall", "interior", "border")]
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    m4 = []
    for o in ORGANS:
        m = S.get(o, {}).get("calibration", {}).get("tau0", {}).get("m4")
        m4.append("--" if not m else f"{m['corr']['median']:.5f}")
    write("exceedance", "\n".join([
        r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{TITLE[o]}}}" for o in ORGANS) + r" \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
        r"$p$-values, window & all & int. & bord. & all & int. & bord. & all & int. & bord. \\",
        r"\midrule", *rows, r"\midrule",
        r"corr$(z, z^{+})$, bound on/off & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{v}}}" for v in m4) + r" \\",
        r"\bottomrule", r"\end{tabular}"]))


DETECTORS = [("q*_2.5mm", r"\Qs, $\sigma=2.5$\,mm"), ("q*_4mm", r"\Qs, $\sigma=4$\,mm"),
             ("q*_6mm", r"\Qs, $\sigma=6$\,mm"), ("scale_space_max", "scale-space maximum"),
             ("two_stage", "coarse-to-fine (6/2.5\\,mm)"), ("published_4mm", "parametric rule, 4\\,mm"),
             ("bh_extent_4mm", "BH-formed clusters, 4\\,mm"), ("bh_only_4mm", "BH only, 4\\,mm"),
             ("maxstat_4mm", "voxel max-statistic, 4\\,mm"), ("difference_4mm", r"local difference $S_\Delta$, 4\,mm"),
             ("combined_4mm", r"\textbf{\Qs{} with $S_\Delta$, 4\,mm}")]


def detector(S, o, key, part="overall"):
    """A detector's summary from the detection study, or from the combined
    study, which repeats its draws."""
    for study in ("detection", "combined"):
        d = S.get(o, {}).get(study, {}).get(part, {}).get(key)
        if d:
            return d
    return None


def table_detection(S):
    rows = []
    for key, name in DETECTORS:
        cells = []
        for o in ORGANS:
            d = detector(S, o, key)
            cells += ["--"] * 3 if not d else [pct(d["detection"]["mean"]), f"{d['dice']['mean']:.2f}",
                                               pct(d["false_cluster"]["mean"])]
        if key == "combined_4mm":
            rows.append(r"\midrule")
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    write("detection", "\n".join([
        r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{TITLE[o]}}}" for o in ORGANS) + r" \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
        r"detector & det.\,\% & Dice & f.c.\,\% & det.\,\% & Dice & f.c.\,\% & det.\,\% & Dice & f.c.\,\% \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))


STRUCT_ROWS = [("flatten_r6", r"lost texture, 6\,mm"), ("flatten_r10", r"lost texture, 10\,mm"),
               ("checker_r6_a0.02", r"checkerboard 0.02, 6\,mm"), ("checker_r10_a0.02", r"checkerboard 0.02, 10\,mm"),
               ("checker_r6_a0.05", r"checkerboard 0.05, 6\,mm"), ("checker_r10_a0.05", r"checkerboard 0.05, 10\,mm")]
STRUCT_DET = [("q*_4mm", r"\Qs"), ("difference_4mm", r"$S_\Delta$"), ("combined_4mm", "both")]


def table_structure(S):
    rows = []
    for cfg, name in STRUCT_ROWS:
        cells = []
        for o in ORGANS:
            pc = S.get(o, {}).get("structure", {}).get("per_config", {})
            for key, _ in STRUCT_DET:
                d = pc.get(key, {}).get(cfg)
                cells.append("--" if not d else pct(d["detection"]["rate"]))
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    head = " & ".join(n for o in ORGANS for _, n in STRUCT_DET)
    write("structure", "\n".join([
        r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{TITLE[o]}}}" for o in ORGANS) + r" \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
        f"failure & {head} \\\\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))


MIS = [("published_warpfree_tau0", r"parametric, warp-free null, $\tau=0$"),
       ("warpfree_tau0", r"\Qs{} rule, warp-free null, $\tau=0$"),
       ("matched_tau0", r"\Qs{} rule, matched null, $\tau=0$"),
       ("matched_tau3", r"\textbf{\Qs, matched null, $\tau=3$\,mm}")]


def table_misalignment(S):
    rows = []
    for key, name in MIS:
        cells = []
        for o in ORGANS:
            m = S.get(o, {}).get("misalignment", {}).get("r10_d0.2", {}).get(key)
            cells += ["--"] * 3 if not m else [f"{m['ratio']['median']:.1f}", f"{m['dice']['mean']:.2f}",
                                               pct(m["detection"]["rate"])]
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    write("misalignment", "\n".join([
        r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{TITLE[o]}}}" for o in ORGANS) + r" \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
        r"null and matching & $|\mathcal A|/|\mathcal T|$ & Dice & det.\,\% & $|\mathcal A|/|\mathcal T|$ & Dice & det.\,\% & $|\mathcal A|/|\mathcal T|$ & Dice & det.\,\% \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))


GEN_RUNS = [("liver", "v1/liver", "first run (140, sag.)"), ("liver", "r2/liver_rmsprop", "RMSprop (783)"),
            ("liver", "r2/liver_adam", "Adam (783)"), ("spine", "v1/spine", "first run (128, sag.)"),
            ("spine", "r2/spine_adam", "Adam (600)"), ("brain", "v1/brain", "first run (105, sag.)"),
            ("brain", "r2/brain_adam", "Adam (105)"), ("brain", "r2/brain_rmsprop", "RMSprop (105)"),
            ("brain", "r2/brain_rmsprop_half", "RMSprop (52)")]


def table_generators():
    rows, last = [], None
    for organ, folder, label in GEN_RUNS:
        e = load(os.path.join(ROOT, "results", *folder.split("/"), "eval", "eval.json"))
        if not e:
            continue
        if organ != last:
            if last is not None:
                rows.append(r"\addlinespace")
            b = e["baseline_mean"]
            rows.append(f"{TITLE[organ]} & mean training volume & {b['ssim_fg']:.3f} & "
                        f"{b['mae_fg'] * HU[organ]:.0f} & {b['psnr']:.2f} & -- & -- \\\\")
            last = organ
        c = e["ckpt"][e["selected"]]
        v = c["val"]
        rows.append(f" & {label} & {v['ssim_fg']:.3f} & {v['mae_fg'] * HU[organ]:.0f} & {v['psnr']:.2f} & "
                    f"{pct(e['frac_beats_nn']['ssim_fg'])} & {c['train']['psnr'] - v['psnr']:+.1f} \\\\")
    write("generators", "\n".join([
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
        r" & model (training & held-out & MAE & PSNR & beats & gap \\",
        r"organ & volumes) & SSIM & (HU) & (dB) & NN (\%) & (dB) \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))


GEN_STUDIES = [("r2_liver_adam", "Liver, Adam (783 vol.)"), ("v1_liver", "Liver, first run (140 vol.)"),
               ("r2_spine_adam", "Spine, Adam (600 vol.)"), ("r2_brain_rmsprop_half", "Brain, RMSprop (52 vol.)"),
               ("maisi_ae", "Liver, MAISI autoencoder"), ("maisi_gen", "Liver, MAISI from labels")]
QG_METHOD = "D-gen"        # omission test (generator context)
QG_COMMISSION = "D-ref"    # commission test (reference context)
QG_SSIM = "Q-dn"           # local SSIM of the smoothed volumes, generator context


def generator_studies():
    """Q*-G result files that already contain the method the paper reports."""
    out = {}
    for tag, label in GEN_STUDIES:
        r = load(os.path.join(ROOT, "qstar", "results", "generator", f"{tag}.json"))
        if r and r["patients"] and QG_METHOD in r["patients"][0]["null"]:
            out[tag] = (label, r)
    return out


def detection_rate(pts, kind, method):
    rows = [p["failures"][kind][method]["det"] for p in pts if kind in p["failures"]]
    return (np.mean(rows), len(rows)) if rows else (float("nan"), 0)


def table_qstarg(G):
    rows = []
    for tag, (label, r) in G.items():
        pts = r["patients"]
        n = len(pts)
        cells = [str(n)]
        for m in (QG_METHOD, QG_COMMISSION):
            k = sum(p["null"][m]["any"] for p in pts)
            cells.append(f"{pct(k / n, 1)} {ci(cp(k, n))}")
        pub = [p["null"]["published"] for p in pts if "published" in p["null"]]
        cells.append(f"{pct(np.mean([x['frac'] for x in pub]))}" if pub else "--")
        for kind, m in (("omission_r10_d0.5", QG_METHOD), ("omission_r15_d0.3", QG_METHOD),
                        ("omission_r15_d0.5", QG_METHOD), ("commission_r15_d0.5", QG_COMMISSION),
                        ("commission_r15_d0.8", QG_COMMISSION)):
            d, k_ = detection_rate(pts, kind, m)
            cells.append("--" if not k_ else pct(d))
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    write("qstarg", "\n".join([
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lcccccccccc@{}}", r"\toprule",
        r" & & \multicolumn{2}{c}{false cluster (\%)} & corruption & \multicolumn{3}{c}{omission found (\%)} & \multicolumn{2}{c}{commission (\%)} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){6-8}\cmidrule(l){9-10}",
        r"generator & $n$ & omission & commission & null (\% R) & 10/0.5 & 15/0.3 & 15/0.5 & 15/0.5 & 15/0.8 \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))


# -------------------------------------------------------------------- numbers
def numbers(S, noise, G):
    N = {}
    pub = [S[o]["calibration"]["tau0"]["fwer"]["published"]["rate"] for o in ORGANS
           if S.get(o, {}).get("calibration", {}).get("tau0")]
    clu = [S[o]["calibration"]["tau0"]["fwer"]["cluster"]["rate"] for o in ORGANS
           if S.get(o, {}).get("calibration", {}).get("tau0")]
    rng = lambda v: (f"{pct(min(v))}--{pct(max(v))}\\%" if len(v) > 1 else f"{pct(v[0])}\\%") if v else r"\textbf{??}"
    # the headline rates come from all null sets once every organ has them
    rep = {o: replication(S, o) for o in ORGANS if replication(S, o)}
    if len(rep) == len(ORGANS):
        pub = [r["published"]["rate"] for r in rep.values()]
        clu = [r["cluster"]["rate"] for r in rep.values()]
    N["PubFwerRange"] = rng(pub)
    N["CluFwerRange"] = rng(clu)
    for o, r in rep.items():
        for key, name in (("cluster", "CluRep"), ("published", "PubRep"), ("maxstat", "MaxRep")):
            N[f"{name}{TITLE[o]}"] = f"{pct(r[key]['rate'], 1)}\\%"
    if rep:
        N["RepVols"] = f"{max(r['cluster']['n'] for r in rep.values()):,}"
        N["RepSets"] = str(max(r["cluster"]["null_sets"] for r in rep.values()))
        N["RepGofMin"] = f"{min(r[k]['gof_p'] for r in rep.values() for k in ('cluster', 'maxstat')):.2f}"
        N["RepSubjPMin"] = f"{min(r[k]['subject_perm_p'] for r in rep.values() for k in ('cluster', 'maxstat')):.2f}"
        N["RepSubjMax"] = f"{pct(max(r['cluster']['subject_rate_max'] for r in rep.values()))}\\%"
    ts = [S[o]["detection"]["overall"]["two_stage"] for o in ORGANS if S.get(o, {}).get("detection")]
    N["TsDetAll"] = f"{pct(np.mean([t['detection']['mean'] for t in ts]))}\\%" if ts else r"\textbf{??}"
    N["TsDiceAll"] = f"{np.mean([t['dice']['mean'] for t in ts]):.2f}" if ts else r"\textbf{??}"
    ang = [S[o]["misalignment"]["r10_d0.2"]["matched_tau3"]["displacement"]["median_angle_deg"]["median"]
           for o in ORGANS if S.get(o, {}).get("misalignment")]
    N["DispAngle"] = f"{np.median(ang):.0f}" if ang else r"\textbf{??}"
    if "r2_liver_adam" in G:
        pts = G["r2_liver_adam"][1]["patients"]
        k = sum(p["null"][QG_METHOD]["any"] for p in pts)
        N["QgFwer"] = f"{pct(k / len(pts), 1)}\\%"
        pubs = [p["null"]["published"]["frac"] for p in pts if "published" in p["null"]]
        N["PubFlagged"] = f"{pct(np.mean(pubs))}\\%" if pubs else r"\textbf{??}"
    else:
        N["QgFwer"] = N["PubFlagged"] = r"\textbf{??}"
    # share of tissue the corruption-model null flags, over every generator of Table V
    flagged = [np.mean([p["null"]["published"]["frac"] for p in r["patients"] if "published" in p["null"]])
               for _, r in G.values() if any("published" in p["null"] for p in r["patients"])]
    N["PubFlaggedRange"] = rng(flagged) if flagged else r"\textbf{??}"
    if noise:
        for o in ORGANS:
            N[f"NoiseQraw{TITLE[o]}"] = f"{noise[o]['q_raw_median']:.2f}"
            N[f"NoiseQsm{TITLE[o]}"] = f"{noise[o]['q_smoothed_median']:.2f}"
            N[f"NoiseHU{TITLE[o]}"] = f"{noise[o]['noise_hu_median']:.0f}"
    for o in ORGANS:
        c = S.get(o, {}).get("calibration", {}).get("tau0")
        if c:
            N[f"Pub{TITLE[o]}"] = f"{pct(c['fwer']['published']['rate'], 1)}\\%"
            N[f"Clu{TITLE[o]}"] = f"{pct(c['fwer']['cluster']['rate'], 1)}\\%"
            N[f"CluC{TITLE[o]}"] = f"{c['thresholds']['c_cluster']['median']:.0f}"
            N[f"PubC{TITLE[o]}"] = f"{c['thresholds']['c_published']['median']:.0f}"
            N[f"CorC{TITLE[o]}"] = f"{c['thresholds']['c_corrected']['median']:.0f}"
            N[f"Vol{TITLE[o]}"] = str(c["fwer"]["cluster"]["n"])
        g = S.get(o, {}).get("geometry")
        if g:
            N[f"Surf{TITLE[o]}"] = f"{pct(g['surface_frac']['median'], 1)}\\%"
            N[f"Neff{TITLE[o]}"] = f"{g['neff']['2.5']['median']['median']:.0f}"
    more_numbers(N, S, G)
    with open(os.path.join(HERE, "numbers.tex"), "w", encoding="utf-8") as f:
        f.write("% generated by make_tables.py from the result files; do not edit\n")
        for k, v in N.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return N


def more_numbers(N, S, G):
    """The remaining numbers quoted in the results; '??' until their data exist."""
    q = r"\textbf{??}"
    x = r"\texttimes"
    rng = lambda v, f: (f(min(v)) + "--" + f(max(v)) if len(v) > 1 else f(v[0])) if v else q
    cal = {o: S[o]["calibration"] for o in ORGANS if S.get(o, {}).get("calibration", {}).get("tau0")}
    # per-subject spread of the published rule, over all null sets once the
    # replication covers every organ (as Fig. subjects shows it)
    rep = [replication(S, o) for o in ORGANS if replication(S, o)]
    if len(rep) == len(ORGANS):
        subj = [r["published"]["subject_rate_max"] for r in rep]
    else:
        subj = []
        for o in cal:
            p = os.path.join(ROOT, "qstar", "results", "native", f"calibration_{o}.jsonl")
            for line in open(p):
                r = json.loads(line)
                subj.append(np.mean(r["conditions"]["tau0"]["fwer"]["published"]))
    N["PubSubjMax"] = f"{pct(max(subj))}\\%" if subj else q
    warp = [c["tau3_warp2"]["fwer"]["cluster"]["rate"] for c in cal.values() if "tau3_warp2" in c]
    N["CluWarpRange"] = rng(warp, lambda v: f"{pct(v, 1)}\\%")
    ex = lambda key, g: [c["tau0"]["exceed"][key][g]["p001"]["value"] for c in cal.values()
                         if key in c["tau0"]["exceed"]]
    N["ExcPhiRange"] = rng(ex("phi_full", "overall"), lambda v: f"{v:.2f}{x}")
    N["ExcLooRange"] = rng(ex("loo", "overall"), lambda v: f"{v:.2f}{x}")
    sp = cal.get("spine", {}).get("tau0", {}).get("exceed", {})
    for key, name in (("loo", "Loo"), ("loo_strat", "Strat")):
        for g, gn in (("interior", "Int"), ("border", "Bord")):
            N[f"Exc{name}{gn}Spine"] = f"{sp[key][g]['p001']['value']:.2f}{x}" if key in sp else q
    br = cal.get("brain", {}).get("tau0", {}).get("exceed", {})
    N["ExcLooBordBrain"] = f"{br['loo']['border']['p001']['value']:.2f}{x}" if "loo" in br else q
    # interior and border of every organ once the pooled null is stratified by n_eff
    N["ExcStratRange"] = rng(ex("loo_strat", "interior") + ex("loo_strat", "border"), lambda v: f"{v:.2f}{x}")
    corr =[c["tau0"]["m4"]["corr"]["median"] for c in cal.values()]
    N["MFourCorr"] = f"{min(corr):.5f}" if corr else q
    det = {o: S[o]["detection"]["overall"] for o in ORGANS if S.get(o, {}).get("detection")}
    mean_over = lambda key, k: [d[key][k]["mean"] for d in det.values() if key in d]
    for key, name in (("published_4mm", "FcPubAll"), ("bh_extent_4mm", "FcBhAll"), ("q*_4mm", "FcCluAll")):
        v = mean_over(key, "false_cluster")
        N[name] = f"{pct(np.mean(v))}\\%" if v else q
    v = mean_over("difference_4mm", "dice")
    N["DiffDiceAll"] = f"{np.mean(v):.2f}" if v else q
    v = mean_over("difference_4mm", "detection")
    N["DiffDetAll"] = f"{pct(np.mean(v))}\\%" if v else q
    v = mean_over("q*_4mm", "detection")
    N["QDetAll"] = f"{pct(np.mean(v))}\\%" if v else q
    v = mean_over("q*_4mm", "dice")
    N["QDiceAll"] = f"{np.mean(v):.2f}" if v else q
    N["TsFcRange"] = rng(mean_over("two_stage", "false_cluster"), lambda v: f"{pct(v)}\\%")
    comb = {o: S[o]["combined"] for o in ORGANS if S.get(o, {}).get("combined")}
    full = len(comb) == len(ORGANS)
    cv = lambda k: [c["overall"]["combined_4mm"][k]["mean"] for c in comb.values()]
    N["CombDetAll"] = f"{pct(np.mean(cv('detection')))}\\%" if full else q
    N["CombDiceAll"] = f"{np.mean(cv('dice')):.2f}" if full else q
    N["FcCombAll"] = f"{pct(np.mean(cv('false_cluster')))}\\%" if full else q
    for key, name in (("difference_4mm", "DiffFwerRange"), ("combined_4mm", "CombFwerRange"),
                      ("q*_4mm", "QFourFwerRange")):
        N[name] = rng([c["fwer"][key]["rate"] for c in comb.values()], lambda v: f"{pct(v, 1)}\\%") if full else q
    if full:
        # largest Wilcoxon p of the combination against SSIM alone, as a power of ten
        pmax = max(c["wilcoxon_combined"]["q*_4mm"][m]["p"] for c in comb.values() for m in ("dice", "det"))
        N["CombVsQP"] = f"$p<10^{{{int(np.floor(np.log10(pmax))) + 1}}}$"
        sp_ = comb["spine"]["wilcoxon_combined"]["difference_4mm"]["dice"]
        N["CombDiceCostSpine"] = f"${sp_['median_diff']:+.2f}$"
    else:
        N["CombVsQP"] = N["CombDiceCostSpine"] = q
    st = {o: S[o]["structure"] for o in ORGANS if S.get(o, {}).get("structure")}
    if len(st) == len(ORGANS):
        rate = lambda key, cfg: np.mean([s["per_config"][key][cfg]["detection"]["rate"] for s in st.values()])
        N["StructQFlat"] = f"{pct(rate('q*_4mm', 'flatten_r10'))}\\%"
        N["StructQChk"] = f"{pct(rate('q*_4mm', 'checker_r10_a0.05'))}\\%"
        N["StructCombFlat"] = f"{pct(rate('combined_4mm', 'flatten_r10'))}\\%"
        N["StructCombChk"] = f"{pct(rate('combined_4mm', 'checker_r10_a0.05'))}\\%"
        N["StructDiffMax"] = f"{pct(max(s['per_config']['difference_4mm'][c]['detection']['rate'] for s in st.values() for c in s['configs']))}\\%"
        N["StructShift"] = f"{max(s['mean_shift'][c]['median'] * HU[o] for o, s in st.items() for c in s['configs']):.1f}\\,HU"
        # sensitivity the combination gives up against SSIM alone, in percentage points
        loss = lambda r: max(s["per_config"]["q*_4mm"][c]["detection"]["rate"]
                             - s["per_config"]["combined_4mm"][c]["detection"]["rate"]
                             for s in st.values() for c in s["configs"] if f"_r{r}" in c)
        N["StructCombLossTen"] = pct(loss(10))
        N["StructCombLossSix"] = pct(loss(6))
    else:
        for k in ("StructQFlat", "StructQChk", "StructCombFlat", "StructCombChk", "StructDiffMax", "StructShift",
                  "StructCombLossTen", "StructCombLossSix"):
            N[k] = q
    mis = {o: S[o]["misalignment"]["r10_d0.2"] for o in ORGANS if S.get(o, {}).get("misalignment")}
    if mis:
        N["MisWarpfreeRatio"] = f"{np.median([m['warpfree_tau0']['ratio']['median'] for m in mis.values()]):.0f}"
        N["MisTauDice"] = f"{np.mean([m['matched_tau3']['dice']['mean'] for m in mis.values()]):.2f}"
        disp = [m["matched_tau3"]["displacement"] for m in mis.values()]
        N["DispWithin"] = f"{pct(np.median([d['within_45deg']['median'] for d in disp]))}\\%"
        N["DispBinds"] = f"{pct(np.median([d['binds']['median'] for d in disp]), 1)}\\%"
        det = lambda key: [m[key]["detection"]["rate"] for m in mis.values()]
        N["MisTauZeroDetRange"] = rng(det("matched_tau0"), lambda v: f"{pct(v)}\\%")
        N["MisTauDetRange"] = rng(det("matched_tau3"), lambda v: f"{pct(v)}\\%")
        N["MisWarpfreeFc"] = rng([m["warpfree_tau0"]["false_cluster"]["rate"] for m in mis.values()],
                                 lambda v: f"{pct(v)}\\%")
        sp_ = mis.get("spine", {}).get("matched_tau3", {}).get("displacement")
        N["DispAngleSpine"] = f"{sp_['median_angle_deg']['median']:.0f}" if sp_ else q
        N["DispWithinSpine"] = f"{pct(sp_['within_45deg']['median'])}\\%" if sp_ else q
    else:
        for k in ("MisWarpfreeRatio", "MisTauDice", "DispWithin", "DispBinds", "MisTauZeroDetRange",
                  "MisTauDetRange", "MisWarpfreeFc", "DispAngleSpine", "DispWithinSpine"):
            N[k] = q
    for name, folder in (("GenLiverVone", "v1/liver"), ("GenLiverAdam", "r2/liver_adam"),
                         ("GenSpineVone", "v1/spine"), ("GenSpineAdam", "r2/spine_adam")):
        e = load(os.path.join(ROOT, "results", *folder.split("/"), "eval", "eval.json"))
        N[name] = f"{e['ckpt'][e['selected']]['val']['ssim_fg']:.3f}" if e else q
        if e and name == "GenSpineVone":
            N["GenSpineVoneBase"] = f"{e['baseline_mean']['ssim_fg']:.3f}"
        if e and name in ("GenLiverAdam", "GenSpineAdam"):
            organ = "Liver" if "Liver" in name else "Spine"
            N[f"Gen{organ}Base"] = f"{e['baseline_mean']['ssim_fg']:.3f}"
            N[f"Gen{organ}Mae"] = f"{e['ckpt'][e['selected']]['val']['mae_fg'] * HU[organ.lower()]:.0f}"
    if "r2_liver_adam" in G:
        pts = G["r2_liver_adam"][1]["patients"]
        k = sum(p["null"][QG_COMMISSION]["any"] for p in pts)
        N["QgFwerRef"] = f"{pct(k / len(pts), 1)}\\%"
        f = lambda kind: [p["failures"][kind] for p in pts]
        N["QgOmit"] = f"{pct(np.mean([r[QG_METHOD]['det'] for r in f('omission_r15_d0.5')]))}\\%"
        N["QgOmitThree"] = f"{pct(np.mean([r[QG_METHOD]['det'] for r in f('omission_r15_d0.3')]))}\\%"
        N["QgCommit"] = f"{pct(np.mean([r[QG_COMMISSION]['det'] for r in f('commission_r15_d0.8')]))}\\%"
        N["QgDpsnr"] = f"${np.mean([r['dpsnr'] for r in f('omission_r15_d0.5')]):+.3f}$"
        N["QgKept"] = f"{pct(np.mean([r['kept'] for r in f('omission_r15_d0.5')]), 1)}\\%"
    else:
        for k in ("QgFwerRef", "QgOmit", "QgOmitThree", "QgCommit", "QgDpsnr", "QgKept"):
            N[k] = q
    # every generator: same tests, for the comparison across generators
    for tag, name in (("r2_liver_adam", "Adam"), ("v1_liver", "Vone"), ("r2_brain_rmsprop_half", "Brain"),
                      ("r2_spine_adam", "Spine"), ("maisi_ae", "MaisiA"), ("maisi_gen", "MaisiB")):
        keys = ("QgN", "QgFwer", "QgFwerRef", "QgOmit", "QgOmitTen", "QgOmitSix", "QgOmitSixThree",
                "QgCommit", "QgCommitTen", "QgPsnr", "QgSsimOmit", "QgSsimOmitTen", "QgSsimCommitTen", "QgSsimMax")
        if tag not in G:
            for k in keys:
                N[f"{k}{name}"] = q
            continue
        pts = G[tag][1]["patients"]
        f = lambda kind: [p["failures"][kind] for p in pts if kind in p["failures"]]
        det = lambda kind, m: f"{pct(np.mean([r[m]['det'] for r in f(kind)]))}\\%"
        N[f"QgN{name}"] = str(len(pts))
        N[f"QgFwer{name}"] = f"{pct(np.mean([p['null'][QG_METHOD]['any'] for p in pts]), 1)}\\%"
        N[f"QgFwerRef{name}"] = f"{pct(np.mean([p['null'][QG_COMMISSION]['any'] for p in pts]), 1)}\\%"
        N[f"QgOmit{name}"] = det("omission_r15_d0.5", QG_METHOD)
        N[f"QgOmitTen{name}"] = det("omission_r10_d0.5", QG_METHOD)
        N[f"QgOmitSix{name}"] = det("omission_r6_d0.5", QG_METHOD)
        N[f"QgOmitSixThree{name}"] = det("omission_r6_d0.3", QG_METHOD)
        N[f"QgCommit{name}"] = det("commission_r15_d0.8", QG_COMMISSION)
        N[f"QgCommitTen{name}"] = det("commission_r10_d0.5", QG_COMMISSION)
        N[f"QgPsnr{name}"] = f"{np.median([p['psnr'] for p in pts]):.1f}"
        # the same failures seen by local SSIM of the smoothed volumes
        N[f"QgSsimOmit{name}"] = det("omission_r15_d0.5", QG_SSIM)
        N[f"QgSsimOmitTen{name}"] = det("omission_r10_d0.5", QG_SSIM)
        N[f"QgSsimCommitTen{name}"] = det("commission_r10_d0.5", QG_SSIM)
        N[f"QgSsimMax{name}"] = f"{pct(max(np.mean([r[QG_SSIM]['det'] for r in f(k)]) for k in pts[0]['failures']))}\\%"
    N["MaisiN"] = N.get("QgNMaisiA", q)
    # flattening (the output replaced by its 6 mm local mean in a sphere): the
    # largest share of patients any test localized it in, over every generator
    flat = [np.mean([p["failures"][k][m]["det"] for p in r["patients"] if k in p["failures"]])
            for _, r in G.values() for k in r["patients"][0]["failures"] if k.startswith("flattening")
            for m in (QG_METHOD, QG_COMMISSION, QG_SSIM)]
    N["QgFlatMax"] = f"{pct(max(flat))}\\%" if flat else q
    if "r2_liver_adam" in G and "maisi_ae" in G:
        med = lambda tag: np.median([p["psnr"] for p in G[tag][1]["patients"]])
        N["QgPsnrGapMaisiA"] = f"{med('maisi_ae') - med('r2_liver_adam'):.1f}"
    else:
        N["QgPsnrGapMaisiA"] = q
    ms = load(os.path.join(ROOT, "qstar", "results", "generator", "maisi_stats.json"))
    for key, name in (("recon_mae", "MaisiAeMae"), ("gen_mae", "MaisiGenMae")):
        v = [r[key] for r in ms["patients"] if key in r] if ms else []
        N[name] = f"{np.median(v):.0f}" if v else q
    # false-cluster rates averaged over many random role assignments
    means, ssim_means = [], []
    for tag, name in (("r2_liver_adam", "Adam"), ("r2_brain_rmsprop_half", "Brain"), ("r2_spine_adam", "Spine"),
                      ("maisi_ae", "MaisiA"), ("maisi_gen", "MaisiB")):
        r = load(os.path.join(ROOT, "qstar", "results", "generator", f"{tag}_null.json"))
        if not r:
            N[f"QgRepFwer{name}"] = N[f"QgRepFwerRef{name}"] = N[f"QgRepN{name}"] = q
            continue
        n = sum(x["n"] for x in r["repeats"])
        for m, key in ((QG_METHOD, "QgRepFwer"), (QG_COMMISSION, "QgRepFwerRef")):
            rate = sum(x[m] for x in r["repeats"]) / n
            N[f"{key}{name}"] = f"{pct(rate, 1)}\\%"
            means.append(rate)
        if QG_SSIM in r["repeats"][0]:
            ssim_means.append(sum(x[QG_SSIM] for x in r["repeats"]) / n)
        N[f"QgRepN{name}"] = str(len(r["repeats"]))
    N["QgRepRange"] = (f"{pct(min(means), 1)}--{pct(max(means), 1)}\\%" if means else q)
    N["QgSsimRepRange"] = (f"{pct(min(ssim_means), 1)}--{pct(max(ssim_means), 1)}\\%" if ssim_means else q)
    for o in ORGANS:
        for k in (f"Pub{TITLE[o]}", f"Clu{TITLE[o]}", f"Surf{TITLE[o]}", f"Neff{TITLE[o]}",
                  f"CluRep{TITLE[o]}", f"PubRep{TITLE[o]}", f"MaxRep{TITLE[o]}"):
            N.setdefault(k, q)
    for k in ("RepVols", "RepSets", "RepGofMin", "RepSubjPMin", "RepSubjMax"):
        N.setdefault(k, q)


def main():
    S = load(os.path.join(ROOT, "qstar", "results", "native", "summary.json")) or {}
    noise = load(os.path.join(ROOT, "qstar", "results", "native", "noise.json"))
    G = generator_studies()
    table_geometry(S, noise)
    table_calibration(S)
    table_exceedance(S)
    table_detection(S)
    table_structure(S)
    table_misalignment(S)
    table_generators()
    table_qstarg(G)
    N = numbers(S, noise, G)
    print(f"wrote {len(os.listdir(TAB))} tables and {len(N)} numbers")


if __name__ == "__main__":
    main()
