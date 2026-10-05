"""
Aggregate the per-subject records of study_native.py into the numbers the
revised manuscript reports, with confidence intervals:

  proportions (false-cluster rate, detection rate)  Clopper-Pearson (exact)
                                                    and Wilson intervals
  means and ratios over subjects (Dice, exceedance) bootstrap over subjects,
                                                    2000 resamples; volumes
                                                    of one subject share a
                                                    null, so subjects are the
                                                    unit of resampling
  paired detector comparisons                       Wilcoxon signed-rank on
                                                    per-subject mean Dice
  replication (several null sets per subject)       beta-binomial goodness of
                                                    fit of false clusters per
                                                    null set; permutation test
                                                    of the subjects' spread

    python summarize_native.py          # -> results/native/summary.json
"""
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "native")
ORGANS = ("liver", "spine", "brain")
B = 2000
RNG = np.random.default_rng(0)


def read(study, organ):
    p = os.path.join(RES, f"{study}_{organ}.jsonl")
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def cp(k, n, level=0.95):
    if n == 0:
        return [float("nan")] * 2
    a = 1 - level
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def boot_mean(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if x.size == 0:
        return {"mean": float("nan"), "ci": [float("nan")] * 2, "n": 0}
    idx = RNG.integers(0, x.size, (B, x.size))
    m = x[idx].mean(1)
    return {"mean": float(x.mean()), "ci": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
            "n": int(x.size)}


def boot_ratio(num, den, scale=1.0):
    """sum(num)/sum(den)/scale with a subject bootstrap."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = RNG.integers(0, num.size, (B, num.size))
    r = num[idx].sum(1) / den[idx].sum(1) / scale
    return {"value": float(num.sum() / den.sum() / scale),
            "ci": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]}


def proportion(flags):
    flags = [bool(f) for f in flags]
    k, n = sum(flags), len(flags)
    return {"k": k, "n": n, "rate": k / n if n else float("nan"), "cp": cp(k, n), "wilson": wilson(k, n)}


def subject_cluster_rate(per_subject):
    """Rate pooled over subjects' volumes, CI by resampling subjects."""
    k = np.array([sum(v) for v in per_subject], float)
    n = np.array([len(v) for v in per_subject], float)
    out = proportion([f for v in per_subject for f in v])
    if len(k) > 1:
        idx = RNG.integers(0, len(k), (B, len(k)))
        r = k[idx].sum(1) / n[idx].sum(1)
        out["subject_boot"] = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
    return out


def iqr(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if x.size == 0:
        return {"median": float("nan"), "q1": float("nan"), "q3": float("nan")}
    return {"median": float(np.median(x)), "q1": float(np.percentile(x, 25)),
            "q3": float(np.percentile(x, 75))}


# ----------------------------------------------------------------------------
def summarize_calibration(recs):
    out = {"subjects": len(recs)}
    conds = sorted({c for r in recs for c in r["conditions"]})
    for cond in conds:
        rows = [r["conditions"][cond] for r in recs if cond in r["conditions"]]
        s = {"subjects": len(rows), "exceed": {}, "fwer": {}, "thresholds": {}, "m4": {}}
        for key in rows[0]["exceed"]:
            s["exceed"][key] = {}
            for g in ("overall", "interior", "border"):
                n01 = [r["exceed"][key][g][0] for r in rows]
                n001 = [r["exceed"][key][g][1] for r in rows]
                n = [r["exceed"][key][g][2] for r in rows]
                s["exceed"][key][g] = {"p01": boot_ratio(n01, n, 0.01), "p001": boot_ratio(n001, n, 0.001)}
        for rule in rows[0]["fwer"]:
            s["fwer"][rule] = subject_cluster_rate([r["fwer"][rule] for r in rows if rule in r["fwer"]])
        for t in ("c_cluster", "c_published", "c_corrected", "c_stratified", "t_maxstat"):
            s["thresholds"][t] = iqr([r.get(t) for r in rows])
        m4 = [x for r in rows for x in r["m4"]]
        s["m4"] = {k: iqr([x[k] for x in m4]) for k in ("corr", "mean_abs_dz", "p99_abs_dz")}
        out[cond] = s
    return out


def merged_chisquare(obs, exp, min_exp=5.0):
    """Chi-square goodness of fit after merging the upper tail until every
    expected count is at least min_exp."""
    obs, exp = list(map(float, obs)), list(map(float, exp))
    while len(exp) > 2 and exp[-1] < min_exp:
        o, e = obs.pop(), exp.pop()
        obs[-1] += o
        exp[-1] += e
    return float(stats.chisquare(obs, np.asarray(exp) * sum(obs) / sum(exp)).pvalue), len(obs)


def subject_heterogeneity(set_hits, owner, n_perm=10000):
    """p-value for the spread of subjects' totals against shuffling null sets
    among subjects: small if some anatomies are systematically miscalibrated
    rather than unlucky in their null draws."""
    h, owner = np.asarray(set_hits, float), np.asarray(owner)
    stat = lambda x: np.bincount(owner, weights=x).var()
    obs = stat(h)
    perm = np.array([stat(RNG.permutation(h)) for _ in range(n_perm)])
    return float((1 + (perm >= obs - 1e-9).sum()) / (1 + n_perm))


def summarize_replication(cal, rep, n_null=39, alpha=0.05):
    """The calibration's own null set and the replication's null sets per
    subject, pooled (tau 0). Exchangeability implies that the false clusters
    of one null set's test volumes are beta-binomial, Beta(N+1-k, k) with k
    the order statistic's rank; the fit and the subjects' spread test that."""
    if not rep:
        return {}
    first = {r["sid"]: r["conditions"]["tau0"]["fwer"] for r in cal if "tau0" in r["conditions"]}
    k = int(np.ceil((n_null + 1) * (1 - alpha)))
    a_, b_ = n_null + 1 - k, k
    out = {"subjects": len(rep), "beta": [a_, b_]}
    for rule in ("cluster", "maxstat", "published"):
        per_subject, set_hits, owner = [], [], []
        for i, r in enumerate(rep):
            sets = ([first[r["sid"]][rule]] if r["sid"] in first else []) + [s["fwer"][rule] for s in r["sets"]]
            per_subject.append([f for s in sets for f in s])
            set_hits += [sum(s) for s in sets]
            owner += [i] * len(sets)
        s = subject_cluster_rate(per_subject)
        tests = len(rep[0]["sets"][0]["fwer"][rule])
        s["null_sets"] = len(set_hits)
        s["hits_per_set"] = np.bincount(set_hits, minlength=tests + 1).tolist()
        s["subject_rate_max"] = float(max(np.mean(v) for v in per_subject))
        s["subject_perm_p"] = subject_heterogeneity(set_hits, owner)
        if rule != "published":
            exp = stats.betabinom.pmf(np.arange(tests + 1), tests, a_, b_) * len(set_hits)
            s["hits_expected"] = exp.tolist()
            s["gof_p"], s["gof_bins"] = merged_chisquare(s["hits_per_set"], exp)
        out[rule] = s
    return out


def summarize_detection(recs):
    if not recs:
        return {}
    cfgs = list(recs[0]["results"])
    dets = [k for k, v in recs[0]["results"][cfgs[0]].items() if isinstance(v, dict)]
    out = {"subjects": len(recs), "configs": cfgs, "detectors": dets, "per_config": {}, "overall": {}}
    if "mean_shift" in recs[0]["results"][cfgs[0]]:
        out["mean_shift"] = {cfg: iqr([r["results"][cfg]["mean_shift"] for r in recs]) for cfg in cfgs}
    for d in dets:
        out["per_config"][d] = {}
        per_subj_dice, per_subj_det, per_subj_fc = [], [], []
        for cfg in cfgs:
            rows = [r["results"][cfg][d] for r in recs]
            ratio = [x["ratio"] for x in rows if x["size"]]
            out["per_config"][d][cfg] = {
                "detection": proportion([x["det"] for x in rows]),
                "dice": boot_mean([x["dice"] for x in rows]),
                "ratio_median": float(np.median(ratio)) if ratio else float("nan"),
                "false_cluster": proportion([x["false_clusters"] > 0 for x in rows]),
                "auc": boot_mean([x.get("auc", float("nan")) for x in rows]),
                "T_median": float(np.median([r["results"][cfg]["T"] for r in recs]))}
        for r in recs:
            per_subj_dice.append(np.mean([r["results"][c][d]["dice"] for c in cfgs]))
            per_subj_det.append(np.mean([r["results"][c][d]["det"] for c in cfgs]))
            per_subj_fc.append(np.mean([r["results"][c][d]["false_clusters"] > 0 for c in cfgs]))
        out["overall"][d] = {"dice": boot_mean(per_subj_dice), "detection": boot_mean(per_subj_det),
                             "false_cluster": boot_mean(per_subj_fc),
                             "configs_detected_majority": int(sum(
                                 out["per_config"][d][c]["detection"]["rate"] > 0.5 for c in cfgs)),
                             "_per_subject_dice": per_subj_dice}
    # paired comparisons of the two-stage detector against each alternative
    if "two_stage" in dets:
        out["wilcoxon_vs_two_stage"] = {}
        a = np.asarray(out["overall"]["two_stage"]["_per_subject_dice"])
        for d in dets:
            if d == "two_stage":
                continue
            b = np.asarray(out["overall"][d]["_per_subject_dice"])
            if np.allclose(a, b):
                continue
            w = stats.wilcoxon(a, b)
            out["wilcoxon_vs_two_stage"][d] = {"median_diff": float(np.median(a - b)),
                                               "p": float(w.pvalue)}
    for d in dets:
        out["overall"][d].pop("_per_subject_dice")
    return out


def summarize_combined(recs):
    """Detection on the intensity lesions plus the false-cluster rate of each
    rule on the anomaly-free volumes that follow them."""
    if not recs:
        return {}
    out = summarize_detection(recs)
    out["fwer"] = {k: subject_cluster_rate([r["fwer"][k] for r in recs]) for k in recs[0]["fwer"]}
    out["wilcoxon_combined"] = paired(recs, "combined_4mm", ("q*_4mm", "difference_4mm"))
    return out


def paired(recs, a, others):
    """Wilcoxon signed-rank tests of detector a against others on per-subject
    mean Dice and mean detection over configurations."""
    cfgs = list(recs[0]["results"])
    subj = lambda d, m: np.array([np.mean([float(r["results"][c][d][m]) for c in cfgs]) for r in recs])
    out = {}
    for b in others:
        out[b] = {}
        for m in ("dice", "det"):
            x, y = subj(a, m), subj(b, m)
            out[b][m] = {"median_diff": float(np.median(x - y)),
                         "p": float(stats.wilcoxon(x, y).pvalue) if not np.allclose(x, y) else 1.0}
    return out


def summarize_structure(recs):
    if not recs:
        return {}
    out = summarize_detection(recs)
    out["wilcoxon_combined"] = paired(recs, "combined_4mm", ("q*_4mm", "difference_4mm"))
    return out


def runtime(rep):
    """Seconds for one complete analysis at tau 0 (N null draws, the leave-one-
    out null and thresholds, and the assessed volumes of one null set), from
    the replication, whose subjects ran nothing else; median over subjects."""
    if not rep:
        return {}
    per_set = [r["seconds"] / len(r["sets"]) for r in rep]
    return {"seconds_per_null_set": iqr(per_set), "tests_per_set": len(rep[0]["sets"][0]["fwer"]["cluster"])}


def summarize_misalignment(recs):
    if not recs:
        return {}
    out = {"subjects": len(recs)}
    for cfg in recs[0]["results"]:
        out[cfg] = {}
        for cond in [k for k in recs[0]["results"][cfg] if k != "T"]:
            rows = [r["results"][cfg][cond] for r in recs]
            s = {"detection": proportion([x["det"] for x in rows]),
                 "dice": boot_mean([x["dice"] for x in rows]),
                 "size": iqr([x["size"] for x in rows]),
                 "ratio": iqr([x["ratio"] for x in rows]),
                 "centroid_mm": iqr([x["centroid_mm"] for x in rows]),
                 "false_cluster": proportion([x["false_clusters"] > 0 for x in rows])}
            if "displacement" in rows[0]:
                s["displacement"] = {k: iqr([x["displacement"][k] for x in rows])
                                     for k in rows[0]["displacement"]}
            out[cfg][cond] = s
    return out


def summarize_geometry(recs):
    if not recs:
        return {}
    out = {"subjects": len(recs), "volume_ml": iqr([r["volume_ml"] for r in recs]),
           "surface_frac": iqr([r["surface_frac"] for r in recs]), "neff": {}}
    for s in recs[0]["neff"]:
        out["neff"][s] = {k: iqr([r["neff"][s][k] for r in recs]) for k in ("median", "p5", "truncated_frac")}
    return out


def main():
    summary = {}
    for organ in ORGANS:
        summary[organ] = {"geometry": summarize_geometry(read("geometry", organ)),
                          "calibration": summarize_calibration(read("calibration", organ))
                          if read("calibration", organ) else {},
                          "replication": summarize_replication(read("calibration", organ),
                                                               read("replication", organ)),
                          "detection": summarize_detection(read("detection", organ)),
                          "structure": summarize_structure(read("structure", organ)),
                          "runtime": runtime(read("replication", organ)),
                          "combined": summarize_combined(read("combined", organ)),
                          "misalignment": summarize_misalignment(read("misalignment", organ))}
    path = os.path.join(RES, "summary.json")
    with open(path + ".tmp", "w") as f:
        json.dump(summary, f, indent=1)
    os.replace(path + ".tmp", path)
    for organ, s in summary.items():
        c = s["calibration"].get("tau0", {})
        if c:
            f = c["fwer"]
            print(f"{organ}: false-cluster rate (tau 0, {f['cluster']['n']} null volumes) "
                  + ", ".join(f"{r} {f[r]['rate']:.3f}" for r in ("published", "cluster", "corrected", "maxstat")
                              if r in f))
        rp = s["replication"]
        if rp:
            print(f"  {rp['cluster']['null_sets']} null sets, {rp['cluster']['n']} volumes: " + ", ".join(
                f"{r} {rp[r]['rate']:.3f} {np.round(rp[r]['subject_boot'], 3).tolist()}"
                + (f" (beta-binomial fit p {rp[r]['gof_p']:.2f})" if "gof_p" in rp[r] else "")
                + f" subjects p {rp[r]['subject_perm_p']:.2f}" for r in ("published", "cluster", "maxstat")))
        d = s["detection"].get("overall", {})
        if d:
            print(f"  detection (mean over configs): " + ", ".join(
                f"{k} det {v['detection']['mean']:.2f} Dice {v['dice']['mean']:.3f}" for k, v in d.items()))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
