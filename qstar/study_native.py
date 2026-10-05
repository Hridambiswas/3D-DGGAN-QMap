"""
Q* studies on native-resolution organ crops (data/native), for the revised
manuscript. Every number in the revised calibration, detection,
misalignment and geometry tables comes from this file.

    python study_native.py calibration  --organ liver
    python study_native.py detection    --organ liver
    python study_native.py misalignment --organ liver
    python study_native.py replication  --organ liver
    python study_native.py structure    --organ liver
    python study_native.py geometry     --organ liver

Each study appends one JSON line per subject to
results/native/<study>_<organ>.jsonl and skips subjects already there, so an
interrupted run resumes where it stopped. summarize_native.py turns the
lines into tables with confidence intervals.

Rules compared throughout, on the same null draws:

  published  as the draft describes it (Sec. V-D, Fig. 6): p = 1 - Phi(z),
             Benjamini-Hochberg at q, and a cluster-extent threshold c equal
             to the 95th percentile of the largest BH cluster in 6
             leave-one-out null maps; clusters of size >= c are kept. The
             statistic is the bound Q+ (M4), as in the draft.
  cluster    the revised rule. p = rank of z among the pooled leave-one-out
             null z (Phipson & Smyth 2010); clusters are formed at the fixed
             level p < 0.001, and c is the ceil((N+1)(1-alpha))-th smallest
             largest-cluster size over all N leave-one-out maps; clusters
             larger than c are kept. With N = 39 that is the second largest,
             and if the N maps and a new null volume are exchangeable,
             P(any false cluster) <= 2/40 = alpha. Because the forming
             level does not depend on the test map, a lesion does not loosen
             it elsewhere (BH's threshold does). The statistic is Q itself
             (M4 cannot change z; see FINDINGS.md).
  corrected  the draft's design with the p-values and extent rule repaired:
             leave-one-out p, BH at q as the cluster-forming step, c by the
             order statistic. Under the null BH rarely selects anything, so
             c is usually 0 and the extent step is inert.

z is (mu0 - Q) / s0 per voxel, mu0 the mean of the N null draws and s0
their standard deviation with the variance smoothed over 2 voxels inside the
organ (Sec. V-D). A leave-one-out map recomputes mu0 and s0 without its own
draw, which makes it a fair stand-in for a new null volume.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from qstar import Window, blur, corrupt, lesion, shift, displacements, bh, SIX  # noqa: E402

DEV = "cuda"
ALPHA = 0.05          # cluster-level family-wise error target
QFDR = 0.05           # Benjamini-Hochberg level
N_NULL = 39           # (N + 1) * ALPHA = 2: c is the second-largest LOO cluster
N_PUBLISHED = 6       # leave-one-out maps behind the draft's c (its Fig. 6)
P_CF = 0.001          # cluster-forming level of the revised rule
NEAR_MM = 15.0        # clusters within this distance of a lesion are not false
BLUR_MM = 1.2         # corruption model C: 0.8 voxel at 1.5 mm (draft Fig. 6)
NOISE_SD = 0.02
NOISE_MM = 0.75
BORDER_VOX = 4        # the draft's four-voxel border shell (Table VI)
SIGMAS = (2.5, 4.0, 6.0)
RADII = (4.0, 6.0, 10.0)
DELTAS = (0.05, 0.10, 0.20)
NEFF_BINS = (0.5, 0.8, 0.95)   # strata of n_eff / max(n_eff)


# ------------------------------------------------------------------ helpers
def seed_for(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def subjects(organ, n):
    man = json.load(open(os.path.join(ROOT, "data", "native_manifest.json")))
    return [r["sid"] for r in man["organs"][organ]["used"]][:n]


def load(organ, sid):
    d = np.load(os.path.join(ROOT, "data", "native", organ, f"{sid}.npz"))
    vol = torch.from_numpy(d["vol"].astype(np.float32)).to(DEV)
    mask_np = d["mask"].astype(bool)
    sp = tuple(float(x) for x in d["spacing"])
    return vol, mask_np, sp


def done_sids(path):
    if not os.path.exists(path):
        return set()
    return {json.loads(l)["sid"] for l in open(path) if l.strip()}


def append(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


class Clusters:
    """6-connected clusters of selected organ voxels, labelled inside the
    organ's bounding box only (the crop has a 12 mm margin around it)."""

    def __init__(self, mask_np):
        idx = np.argwhere(mask_np)
        lo, hi = idx.min(0), idx.max(0) + 1
        self.bb = tuple(slice(a, b) for a, b in zip(lo, hi))
        self.mask = mask_np
        self.sub = mask_np[self.bb]

    def volume(self, sel):
        v = np.zeros(self.mask.shape, bool)
        v[self.mask] = sel.cpu().numpy() if torch.is_tensor(sel) else sel
        return v

    def label(self, sel):
        v = np.zeros(self.sub.shape, bool)
        v[self.sub] = sel.cpu().numpy() if torch.is_tensor(sel) else sel
        lab, n = ndimage.label(v, SIX)
        sizes = np.bincount(lab.ravel())[1:] if n else np.zeros(0, np.int64)
        return lab, sizes

    def max_size(self, sel):
        if not bool(sel.any()):
            return 0
        return int(self.label(sel)[1].max())

    def keep(self, sel, c, op):
        """Selected voxels in clusters passing the extent rule -> full-crop bool."""
        out = np.zeros(self.mask.shape, bool)
        if not bool(sel.any()):
            return out
        lab, sizes = self.label(sel)
        ok = np.nonzero(sizes >= c if op == "ge" else sizes > c)[0] + 1
        if ok.size:
            out[self.bb] = np.isin(lab, ok)
        return out


def order_threshold(values, alpha=ALPHA):
    """ceil((n+1)(1-alpha))-th smallest of n null values; inf if n too small."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    k = math.ceil((len(v) + 1) * (1 - alpha))
    return float("inf") if k > len(v) else float(v[k - 1])


class LooNull:
    """Per-voxel Monte-Carlo null of a score S (larger = worse), its
    leave-one-out maps, and the p-value rules built on them."""

    def __init__(self, maps, mask, strata=None, smooth_vox=2.0):
        """maps: full volumes, or their organ voxels (v[mask]), which keeps
        large crops within GPU memory."""
        self.mask = mask
        m = mask.float()
        self.sv = smooth_vox
        self.den = blur(m, smooth_vox, (1, 1, 1)).clamp_min(1e-12)
        Y = torch.stack([v[mask] if v.dim() == 3 else v for v in maps])
        self.N = N = len(Y)
        self.mu = Y.mean(0)
        self.sd = self._smooth(Y.var(0, unbiased=True)).sqrt().clamp_min(1e-8)
        S1, S2 = Y.sum(0), (Y * Y).sum(0)
        loo = []
        for k in range(N):
            mu_k = (S1 - Y[k]) / (N - 1)
            var_k = ((S2 - Y[k] ** 2) - (N - 1) * mu_k ** 2) / (N - 2)
            loo.append((Y[k] - mu_k) / self._smooth(var_k.clamp_min(0)).sqrt().clamp_min(1e-8))
        self.z_loo = torch.stack(loo)
        self.pooled = self.z_loo.flatten().sort().values
        self.strata = strata
        if strata is not None:
            self.by = [self.z_loo[:, strata == s].flatten().sort().values
                       for s in range(int(strata.max()) + 1)]

    def _smooth(self, v):
        vol = torch.zeros_like(self.mask, dtype=v.dtype)
        vol[self.mask] = v
        return (blur(vol, self.sv, (1, 1, 1)) / self.den)[self.mask]

    def z(self, smap):
        v = smap[self.mask] if smap.dim() == 3 else smap
        return (v - self.mu) / self.sd

    @staticmethod
    def _rank_p(z, sorted_null):
        ge = sorted_null.numel() - torch.searchsorted(sorted_null, z.contiguous(), right=False)
        return (1.0 + ge.double()) / (1.0 + sorted_null.numel())

    def p(self, z, rule):
        if rule == "phi":
            return torch.special.ndtr(-z.double())
        if rule == "loo":
            return self._rank_p(z, self.pooled)
        if rule == "loo_strat":
            out = torch.empty_like(z, dtype=torch.float64)
            for s, srt in enumerate(self.by):
                sel = self.strata == s
                out[sel] = self._rank_p(z[sel], srt)
            return out
        raise ValueError(rule)


def neff_strata(win, mask):
    r = win.neff[mask] / win.neff[mask].max()
    s = torch.zeros_like(r, dtype=torch.long)
    for i, b in enumerate(NEFF_BINS):
        s[r >= b] = i + 1
    return s


class Rules:
    """Extent and voxel thresholds for one null, computed once. `need`
    names the ones to compute: clu (revised cluster rule), pub (published
    rule), cor (BH-formed clusters, corrected extent), str (cor with
    n_eff-stratified p-values), max (voxel max-statistic)."""

    def __init__(self, null, cl, need=("clu",), q=QFDR):
        self.null, self.cl, self.q = null, cl, q
        zl = null.z_loo
        self.c_clu = self.c_pub = self.c_cor = self.c_str = self.t_max = None
        if "clu" in need:
            self.c_clu = order_threshold([cl.max_size(null.p(zl[k], "loo") < P_CF)
                                          for k in range(null.N)])
        if "pub" in need:
            self.c_pub = float(np.quantile(
                [cl.max_size(bh(null.p(zl[k], "phi"), q)) for k in range(N_PUBLISHED)], 1 - ALPHA))
        if "cor" in need:
            self.c_cor = order_threshold([cl.max_size(bh(null.p(zl[k], "loo"), q))
                                          for k in range(null.N)])
        if "str" in need and null.strata is not None:
            self.c_str = order_threshold([cl.max_size(bh(null.p(zl[k], "loo_strat"), q))
                                          for k in range(null.N)])
        if "max" in need:
            self.t_max = order_threshold([float(zl[k].max()) for k in range(null.N)])

    def cluster(self, z):
        return self.cl.keep(self.null.p(z, "loo") < P_CF, self.c_clu, "gt")

    def published(self, z):
        return self.cl.keep(bh(self.null.p(z, "phi"), self.q), self.c_pub, "ge")

    def corrected(self, z, strat=False):
        if strat:
            return self.cl.keep(bh(self.null.p(z, "loo_strat"), self.q), self.c_str, "gt")
        return self.cl.keep(bh(self.null.p(z, "loo"), self.q), self.c_cor, "gt")

    def bh_only(self, z):
        return self.cl.volume(bh(self.null.p(z, "loo"), self.q))

    def maxstat(self, z):
        return self.cl.volume(z > self.t_max)

    def uncorrected(self, z, level=0.001):
        return self.cl.volume(self.null.p(z, "loo") < level)


def draw(ref, sp, gen, warp_mm=0.0):
    return corrupt(ref, sp, gen, blur_mm=BLUR_MM, noise_sd=NOISE_SD,
                   noise_mm=NOISE_MM, warp_mm=warp_mm)


def border_shell(mask_np):
    edt = ndimage.distance_transform_edt(mask_np)
    return torch.from_numpy(edt[mask_np] <= BORDER_VOX).to(DEV)


def lesion_centre(mask_np, sp, r_mm, gen_np):
    edt = ndimage.distance_transform_edt(mask_np, sampling=sp)
    want = min(r_mm + 3.0, 0.8 * float(edt.max()))
    cand = np.argwhere(edt >= want)
    c = cand[gen_np.integers(len(cand))]
    return tuple(int(x) for x in c), float(edt[tuple(c)])


def near_lesion(T, sp):
    """Voxels within NEAR_MM of the lesion: the window smears a lesion's
    signal over ~2 sigma, so fragments this close are not false clusters."""
    return ndimage.distance_transform_edt(~T, sampling=sp) <= NEAR_MM


def detection_metrics(A, T, near, sp):
    inter, a, t = int((A & T).sum()), int(A.sum()), int(T.sum())
    out = {"det": inter > 0, "dice": 2 * inter / (a + t) if a + t else 0.0,
           "ratio": a / t if t else float("nan"), "size": a}
    if a:
        lab, n = ndimage.label(A, SIX)
        hit = set(np.unique(lab[near & A])) - {0}
        out["false_clusters"] = int(n - len(hit))
        ca, ct = np.argwhere(A).mean(0), np.argwhere(T).mean(0)
        out["centroid_mm"] = float(np.sqrt((((ca - ct) * np.asarray(sp)) ** 2).sum()))
    else:
        out["false_clusters"] = 0
        out["centroid_mm"] = float("nan")
    return out


def auc(z, T_vec, keep_vec):
    """Voxel AUC of z: lesion voxels against organ voxels away from it."""
    pos, neg = z[T_vec], z[keep_vec]
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    allv = torch.cat([pos, neg]).double()
    ranks = torch.empty_like(allv)
    ranks[allv.argsort()] = torch.arange(1, allv.numel() + 1, device=allv.device, dtype=allv.dtype)
    return float((ranks[:pos.numel()].sum() - pos.numel() * (pos.numel() + 1) / 2)
                 / (pos.numel() * neg.numel()))


# --------------------------------------------------------------- calibration
def study_calibration(a):
    out = os.path.join(HERE, "results", "native", f"calibration_{a.organ}.jsonl")
    seen = done_sids(out)
    for si, sid in enumerate(subjects(a.organ, a.subjects)):
        if sid in seen:
            continue
        t0 = time.time()
        ref, mask_np, sp = load(a.organ, sid)
        mask = torch.from_numpy(mask_np).to(DEV)
        border = border_shell(mask_np)
        cl = Clusters(mask_np)
        rec = {"sid": sid, "organ": a.organ, "voxels": int(mask_np.sum()),
               "border_frac": float(border.float().mean()), "conditions": {}}
        conds = [("tau0", 0.0, 0.0)] + ([("tau3_warp2", 3.0, 2.0)] if si < a.tau_subjects else [])
        for name, tau, wmm in conds:
            gen = torch.Generator(device=DEV).manual_seed(seed_for(sid, name))
            win = Window(ref, mask, sp, a.sigma)
            strata = neff_strata(win, mask)
            win_un = Window(ref, torch.ones_like(mask), sp, a.sigma) if name == "tau0" else None
            S, S4, Su = [], [], []
            for _ in range(N_NULL + a.tests):
                v = draw(ref, sp, gen, wmm)
                q = win.q_tau(v, tau)[0]
                S.append(-q)
                S4.append(-win.upper(q))
                if win_un is not None:
                    Su.append(-win_un.q(v))
            null = LooNull(S[:N_NULL], mask, strata)
            null4 = LooNull(S4[:N_NULL], mask)
            ru = Rules(null, cl, need=("clu", "cor", "str", "max"))
            ru4 = Rules(null4, cl, need=("pub",))
            nullu = LooNull(Su[:N_NULL], mask) if Su else None
            ruu = Rules(nullu, cl, need=("clu",)) if nullu is not None else None
            c = {"c_cluster": ru.c_clu, "c_published": ru4.c_pub, "c_corrected": ru.c_cor,
                 "c_stratified": ru.c_str, "t_maxstat": ru.t_max, "exceed": {}, "fwer": {}, "m4": []}
            regions = {"overall": torch.ones_like(border), "interior": ~border, "border": border}

            def tally(key, p):
                e = c["exceed"].setdefault(key, {g: [0, 0, 0] for g in regions})
                for g, reg in regions.items():
                    pr = p[reg]
                    e[g][0] += int((pr < 0.01).sum())
                    e[g][1] += int((pr < 0.001).sum())
                    e[g][2] += int(reg.sum())

            for k in range(N_NULL, N_NULL + a.tests):
                z, z4 = null.z(S[k]), null4.z(S4[k])
                tally("phi_full", null4.p(z4, "phi"))          # draft's Table VI "Full"
                tally("phi_noM4", null.p(z, "phi"))            # draft's "M4 off"
                tally("loo", null.p(z, "loo"))
                tally("loo_strat", null.p(z, "loo_strat"))
                if nullu is not None:
                    zu = nullu.z(Su[k])
                    tally("phi_unmasked", nullu.p(zu, "phi"))  # draft's "M1 off"
                    tally("loo_unmasked", nullu.p(zu, "loo"))
                hits = {"cluster": ru.cluster(z).any(),
                        "published": ru4.published(z4).any(),
                        "corrected": ru.corrected(z).any(),
                        "stratified": ru.corrected(z, strat=True).any(),
                        "bh_only": ru.bh_only(z).any(),
                        "maxstat": ru.maxstat(z).any(),
                        "uncorrected_p001": ru.uncorrected(z).any()}
                if ruu is not None:
                    hits["cluster_unmasked"] = ruu.cluster(nullu.z(Su[k])).any()
                for r_, h in hits.items():
                    c["fwer"].setdefault(r_, []).append(bool(h))
                d = z - z4
                c["m4"].append({"corr": float(torch.corrcoef(torch.stack([z, z4]))[0, 1]),
                                "mean_abs_dz": float(d.abs().mean()),
                                "p99_abs_dz": float(d.abs().quantile(0.99))})
            rec["conditions"][name] = c
            del S, S4, Su, null, null4, nullu
            torch.cuda.empty_cache()
        rec["seconds"] = round(time.time() - t0, 1)
        append(out, rec)
        print(f"[calibration {a.organ}] {sid} " + "  ".join(
            f"{n}: false-cluster rate published {np.mean(c['fwer']['published']):.2f} "
            f"cluster {np.mean(c['fwer']['cluster']):.2f} (c {c['c_cluster']:g})"
            for n, c in rec["conditions"].items()) + f"  [{rec['seconds']:.0f}s]", flush=True)


# ----------------------------------------------------------------- detection
def two_stage(z, rules, nulls, cl, mask_np):
    """Locate at 6 mm with the cluster rule, resolve the extent at 2.5 mm by
    BH inside a 2-voxel dilation of those clusters (Eq. 12)."""
    A6 = rules[6.0].cluster(z[6.0])
    reg = ndimage.binary_dilation(A6, SIX, iterations=2) & mask_np
    if not reg.any():
        return np.zeros_like(mask_np)
    rv = torch.from_numpy(reg[mask_np]).to(DEV)
    p_f = nulls[2.5].p(z[2.5], "loo")
    sel = torch.zeros_like(rv)
    sel[rv] = bh(p_f[rv], QFDR)
    return cl.volume(sel)


def study_detection(a):
    out = os.path.join(HERE, "results", "native", f"detection_{a.organ}.jsonl")
    seen = done_sids(out)
    for sid in subjects(a.organ, a.subjects):
        if sid in seen:
            continue
        t0 = time.time()
        ref, mask_np, sp = load(a.organ, sid)
        mask = torch.from_numpy(mask_np).to(DEV)
        cl = Clusters(mask_np)
        gen = torch.Generator(device=DEV).manual_seed(seed_for(sid, "detection"))
        rng = np.random.default_rng(seed_for(sid, "centre"))
        wins = {s: Window(ref, mask, sp, s) for s in SIGMAS}
        # one set of null draws, scored at every width (needed for the
        # scale-space maximum and the two-stage detector)
        S = {s: [] for s in SIGMAS}
        Sd = []
        for _ in range(N_NULL):
            v = draw(ref, sp, gen)
            for s in SIGMAS:
                S[s].append(-wins[s].q(v))
            Sd.append((wins[4.0].avg(v) - wins[4.0].mr).abs())
        nulls = {s: LooNull(S[s], mask) for s in SIGMAS}
        rules = {s: Rules(nulls[s], cl, need=("clu", "cor", "max") if s == 4.0 else ("clu",))
                 for s in SIGMAS}
        nulld = LooNull(Sd, mask)
        rd = Rules(nulld, cl, need=("clu",))
        # scale-space maximum: per-draw max over widths of the LOO maps
        zms_loo = torch.stack([nulls[s].z_loo for s in SIGMAS]).amax(0)
        ms_sorted = zms_loo.flatten().sort().values
        c_ms = order_threshold([cl.max_size(LooNull._rank_p(zms_loo[k], ms_sorted) < P_CF)
                                for k in range(N_NULL)])
        # the draft's published rule at 4 mm, on Q+ (M4) as the draft computes it
        null4 = LooNull([-wins[4.0].upper(-s_) for s_ in S[4.0]], mask)
        r4 = Rules(null4, cl, need=("pub",))
        del S, Sd
        centre, depth = lesion_centre(mask_np, sp, max(RADII), rng)
        rec = {"sid": sid, "organ": a.organ, "centre": centre, "depth_mm": depth,
               "c": {str(s): rules[s].c_clu for s in SIGMAS}, "c_scale_space": c_ms,
               "results": {}}
        for r_mm in RADII:
            for delta in DELTAS:
                off, T = lesion(ref.shape, centre, r_mm, delta, sp, DEV)
                T_np = T.cpu().numpy() & mask_np
                T_vec = torch.from_numpy(T_np[mask_np]).to(DEV)
                away = ~torch.from_numpy(ndimage.binary_dilation(T_np, SIX, iterations=2)[mask_np]).to(DEV)
                near = near_lesion(T_np, sp)
                v = draw(ref + off, sp, gen)
                z = {s: nulls[s].z(-wins[s].q(v)) for s in SIGMAS}
                res = {}
                for s in SIGMAS:
                    A = rules[s].cluster(z[s])
                    res[f"q*_{s:g}mm"] = {**detection_metrics(A, T_np, near, sp),
                                          "auc": auc(z[s], T_vec, away)}
                zms = torch.stack([z[s] for s in SIGMAS]).amax(0)
                Ams = cl.keep(LooNull._rank_p(zms, ms_sorted) < P_CF, c_ms, "gt")
                res["scale_space_max"] = {**detection_metrics(Ams, T_np, near, sp),
                                          "auc": auc(zms, T_vec, away)}
                res["two_stage"] = {**detection_metrics(two_stage(z, rules, nulls, cl, mask_np),
                                                        T_np, near, sp),
                                    "auc": res["q*_2.5mm"]["auc"]}
                # baselines, all at 4 mm on the same test volume
                res["bh_extent_4mm"] = detection_metrics(rules[4.0].corrected(z[4.0]), T_np, near, sp)
                res["bh_only_4mm"] = detection_metrics(rules[4.0].bh_only(z[4.0]), T_np, near, sp)
                res["maxstat_4mm"] = detection_metrics(rules[4.0].maxstat(z[4.0]), T_np, near, sp)
                zd = nulld.z((wins[4.0].avg(v) - wins[4.0].mr).abs())
                res["difference_4mm"] = {**detection_metrics(rd.cluster(zd), T_np, near, sp),
                                         "auc": auc(zd, T_vec, away)}
                z4 = null4.z(-wins[4.0].upper(wins[4.0].q(v)))
                res["published_4mm"] = detection_metrics(r4.published(z4), T_np, near, sp)
                rec["results"][f"r{r_mm:g}_d{delta:g}"] = {"T": int(T_np.sum()), **res}
        rec["seconds"] = round(time.time() - t0, 1)
        append(out, rec)
        det = np.mean([v_["two_stage"]["det"] for v_ in rec["results"].values()])
        print(f"[detection {a.organ}] {sid} two-stage detects {det:.2f} of configs  "
              f"[{rec['seconds']:.0f}s]", flush=True)
        del nulls, rules, nulld, null4
        torch.cuda.empty_cache()


# -------------------------------------------------------------- misalignment
def warp_field(v, sp, gen, max_mm, smooth_mm=10.0):
    """qstar.warp, also returning the displacement field d (mm): out(x) = v(x + d(x))."""
    D, H, W = v.shape
    d = torch.randn((3, D, H, W), device=v.device, generator=gen)
    d = torch.stack([blur(c_, smooth_mm, sp) for c_ in d])
    d = d * (max_mm / (d ** 2).sum(0).sqrt().max())
    zz, yy, xx = torch.meshgrid(*(torch.arange(n, device=v.device, dtype=v.dtype)
                                  for n in (D, H, W)), indexing="ij")
    grid = torch.stack([2 * (xx + d[2] / sp[2]) / (W - 1) - 1,
                        2 * (yy + d[1] / sp[1]) / (H - 1) - 1,
                        2 * (zz + d[0] / sp[0]) / (D - 1) - 1], -1)[None]
    return F.grid_sample(v[None, None], grid, mode="bilinear", padding_mode="border",
                         align_corners=True)[0, 0], d


def q_tau_refined(win, test, tau_mm, sp):
    """Eq. (6) plus its argmax displacement, refined to sub-voxel precision by
    a parabola through the neighbouring displacements on each axis (the draft
    does the same before comparing the field with a known warp). Returns
    Q_tau, d* in mm (D, H, W, 3), and where the optimum sits on the outer
    shell of the search set (the tolerance binds)."""
    dl = displacements(tau_mm, sp)
    index = {d: i for i, d in enumerate(dl)}
    Qs = torch.stack([win.q(shift(test, d)) for d in dl])
    best, arg = Qs.max(0)
    dint = torch.tensor(dl, device=test.device, dtype=torch.float32)[arg]
    refined = dint.clone()
    for ax in range(3):
        plus = torch.full_like(best, float("nan"))
        minus = torch.full_like(best, float("nan"))
        for i, d in enumerate(dl):
            sel = arg == i
            dp = tuple(d[k] + (k == ax) for k in range(3))
            dm = tuple(d[k] - (k == ax) for k in range(3))
            if dp in index:
                plus[sel] = Qs[index[dp]][sel]
            if dm in index:
                minus[sel] = Qs[index[dm]][sel]
        den = plus - 2 * best + minus
        off = 0.5 * (minus - plus) / den
        ok = torch.isfinite(off) & (den < 0)
        refined[..., ax] = torch.where(ok, dint[..., ax] + off.clamp(-0.5, 0.5), dint[..., ax])
    spt = torch.tensor(sp, device=test.device)
    binds = (dint * spt).norm(dim=-1) >= tau_mm - 0.5 * min(sp)
    return best, refined * spt, binds


def study_misalignment(a):
    out = os.path.join(HERE, "results", "native", f"misalignment_{a.organ}.jsonl")
    seen = done_sids(out)
    for sid in subjects(a.organ, a.subjects):
        if sid in seen:
            continue
        t0 = time.time()
        ref, mask_np, sp = load(a.organ, sid)
        mask = torch.from_numpy(mask_np).to(DEV)
        cl = Clusters(mask_np)
        gen = torch.Generator(device=DEV).manual_seed(seed_for(sid, "misalignment"))
        rng = np.random.default_rng(seed_for(sid, "centre"))
        win = Window(ref, mask, sp, a.sigma)
        nulls = {}
        for name, wmm, tau in (("warpfree_tau0", 0.0, 0.0), ("matched_tau0", a.warp, 0.0),
                               ("matched_tau3", a.warp, a.tau)):
            S = [-win.q_tau(draw(ref, sp, gen, wmm), tau)[0] for _ in range(N_NULL)]
            nulls[name] = (LooNull(S, mask), tau)
            del S
        rules = {k: Rules(n_, cl, need=("clu", "pub") if k == "warpfree_tau0" else ("clu",))
                 for k, (n_, _) in nulls.items()}
        centre, depth = lesion_centre(mask_np, sp, 10.0, rng)
        rec = {"sid": sid, "organ": a.organ, "centre": centre, "results": {}}
        for delta in (0.10, 0.20):
            off, T = lesion(ref.shape, centre, 10.0, delta, sp, DEV)
            T_np = T.cpu().numpy() & mask_np
            near = near_lesion(T_np, sp)
            v = draw(ref + off, sp, gen)
            v, d_true = warp_field(v, sp, gen, a.warp)
            res = {}
            for name, (n_, tau) in nulls.items():
                if tau > 0:
                    q, dstar, binds = q_tau_refined(win, v, tau, sp)
                else:
                    q, dstar, binds = win.q(v), None, None
                z = n_.z(-q)
                res[name] = detection_metrics(rules[name].cluster(z), T_np, near, sp)
                if name == "warpfree_tau0":
                    res["published_warpfree_tau0"] = detection_metrics(
                        rules[name].published(z), T_np, near, sp)
                if dstar is not None:
                    # recovered displacement d* against the applied field: the
                    # best match of ref(x) is test(x + d*), i.e. d* ~ -d_true(x)
                    rec_d = dstar[mask]
                    true_d = -d_true.permute(1, 2, 3, 0)[mask]
                    big = true_d.norm(dim=1) > 0.5
                    cos = F.cosine_similarity(rec_d[big], true_d[big], dim=1).clamp(-1, 1)
                    ang = torch.rad2deg(torch.acos(cos))
                    res[name]["displacement"] = {
                        "median_true_mm": float(true_d.norm(dim=1).median()),
                        "median_recovered_mm": float(rec_d.norm(dim=1).median()),
                        "median_angle_deg": float(ang.median()) if ang.numel() else float("nan"),
                        "within_45deg": float((ang <= 45).float().mean()) if ang.numel() else float("nan"),
                        "binds": float(binds[mask].float().mean())}
            rec["results"][f"r10_d{delta:g}"] = {"T": int(T_np.sum()), **res}
        rec["seconds"] = round(time.time() - t0, 1)
        append(out, rec)
        r = rec["results"]["r10_d0.2"]
        print(f"[misalignment {a.organ}] {sid} |A| warp-free {r['warpfree_tau0']['size']} "
              f"matched {r['matched_tau0']['size']} tau {r['matched_tau3']['size']} "
              f"(Dice {r['matched_tau3']['dice']:.2f})  [{rec['seconds']:.0f}s]", flush=True)
        del nulls, rules
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ combined
class MaxRule:
    """Several statistics' z maps combined by their per-voxel maximum and
    calibrated as one statistic: p is the rank among the pooled maxima of the
    leave-one-out maps, and the extent threshold their order statistic. Each
    leave-one-out maximum is the same function of its draw as the assessed
    maximum, so Proposition 1 applies unchanged."""

    def __init__(self, nulls, cl):
        zl = torch.stack([n.z_loo for n in nulls]).amax(0)
        self.cl, self.sorted = cl, zl.flatten().sort().values
        self.c = order_threshold([cl.max_size(LooNull._rank_p(zl[k], self.sorted) < P_CF)
                                  for k in range(zl.shape[0])])

    def cluster(self, zs):
        zm = torch.stack(zs).amax(0)
        return self.cl.keep(LooNull._rank_p(zm, self.sorted) < P_CF, self.c, "gt"), zm


def study_combined(a):
    """Local SSIM and local intensity difference at 4 mm, alone and combined
    (MaxRule), on the draws of study_detection: same seeds and order, so the
    lesion volumes are identical and q*_4mm reproduces its detection record.
    Ten anomaly-free volumes per subject follow, for the false-cluster rate
    of each rule."""
    out = os.path.join(HERE, "results", "native", f"combined_{a.organ}.jsonl")
    seen = done_sids(out)
    for sid in subjects(a.organ, a.subjects):
        if sid in seen:
            continue
        t0 = time.time()
        ref, mask_np, sp = load(a.organ, sid)
        mask = torch.from_numpy(mask_np).to(DEV)
        cl = Clusters(mask_np)
        gen = torch.Generator(device=DEV).manual_seed(seed_for(sid, "detection"))
        rng = np.random.default_rng(seed_for(sid, "centre"))
        win = Window(ref, mask, sp, 4.0)
        S, Sd = [], []
        for _ in range(N_NULL):
            v = draw(ref, sp, gen)
            S.append(-win.q(v)[mask])
            Sd.append((win.avg(v) - win.mr).abs()[mask])
        null, nulld = LooNull(S, mask), LooNull(Sd, mask)
        rq, rd = Rules(null, cl, need=("clu",)), Rules(nulld, cl, need=("clu",))
        mx = MaxRule((null, nulld), cl)
        del S, Sd
        centre, depth = lesion_centre(mask_np, sp, max(RADII), rng)

        def detect(v):
            z, zd = null.z(-win.q(v)), nulld.z((win.avg(v) - win.mr).abs())
            Am, zm = mx.cluster([z, zd])
            return {"q*_4mm": (rq.cluster(z), z), "difference_4mm": (rd.cluster(zd), zd),
                    "combined_4mm": (Am, zm)}

        rec = {"sid": sid, "organ": a.organ, "c": {"q*_4mm": rq.c_clu, "difference_4mm": rd.c_clu,
                                                   "combined_4mm": mx.c},
               "results": {}, "fwer": {}}
        for r_mm in RADII:
            for delta in DELTAS:
                off, T = lesion(ref.shape, centre, r_mm, delta, sp, DEV)
                T_np = T.cpu().numpy() & mask_np
                T_vec = torch.from_numpy(T_np[mask_np]).to(DEV)
                away = ~torch.from_numpy(ndimage.binary_dilation(T_np, SIX, iterations=2)[mask_np]).to(DEV)
                near = near_lesion(T_np, sp)
                res = {k: {**detection_metrics(A, T_np, near, sp), "auc": auc(z, T_vec, away)}
                       for k, (A, z) in detect(draw(ref + off, sp, gen)).items()}
                rec["results"][f"r{r_mm:g}_d{delta:g}"] = {"T": int(T_np.sum()), **res}
        for _ in range(a.tests):
            for k, (A, _) in detect(draw(ref, sp, gen)).items():
                rec["fwer"].setdefault(k, []).append(bool(A.any()))
        rec["seconds"] = round(time.time() - t0, 1)
        append(out, rec)
        print(f"[combined {a.organ}] {sid} detected of 9 (q*/diff/comb): " + "/".join(
            str(sum(r[k]["det"] for r in rec["results"].values()))
            for k in ("q*_4mm", "difference_4mm", "combined_4mm"))
              + "  false clusters of 10: " + "/".join(str(sum(rec["fwer"][k])) for k in
                                                       ("q*_4mm", "difference_4mm", "combined_4mm"))
              + f"  [{rec['seconds']:.0f}s]", flush=True)
        del null, nulld, mx
        torch.cuda.empty_cache()


# ----------------------------------------------------------------- structure
STRUCT = (("flatten", 6.0, None), ("flatten", 10.0, None),
          ("checker", 6.0, 0.02), ("checker", 10.0, 0.02),
          ("checker", 6.0, 0.05), ("checker", 10.0, 0.05))
FLAT_MM = 2.0         # smoothing that removes texture and keeps the local mean


def smooth(v, sp, mm):
    return blur(v, mm, sp) / blur(torch.ones_like(v), mm, sp)


def checkerboard(shape):
    zz, yy, xx = torch.meshgrid(*(torch.arange(n, device=DEV) for n in shape), indexing="ij")
    return 1.0 - 2.0 * ((zz + yy + xx) % 2).float()


def study_structure(a):
    """Failures that leave the local mean intact, applied to the corrupted
    volume as a generator would produce them: texture removed inside a sphere
    (the volume replaced by its own 2 mm smoothing, as an over-smoothing
    generator does) and a voxel-period checkerboard of amplitude 0.02 or 0.05,
    the artefact of strided transposed convolutions. A local intensity
    difference cannot see either; Q* is compared with it under the same
    calibration and the same null draws."""
    out = os.path.join(HERE, "results", "native", f"structure_{a.organ}.jsonl")
    seen = done_sids(out)
    for sid in subjects(a.organ, a.subjects):
        if sid in seen:
            continue
        t0 = time.time()
        ref, mask_np, sp = load(a.organ, sid)
        mask = torch.from_numpy(mask_np).to(DEV)
        cl = Clusters(mask_np)
        gen = torch.Generator(device=DEV).manual_seed(seed_for(sid, "structure"))
        rng = np.random.default_rng(seed_for(sid, "structure", "centre"))
        wins = {s: Window(ref, mask, sp, s) for s in SIGMAS}
        S = {s: [] for s in SIGMAS}
        Sd = []
        for _ in range(N_NULL):
            v = draw(ref, sp, gen)
            for s in SIGMAS:
                S[s].append(-wins[s].q(v)[mask])
            Sd.append((wins[4.0].avg(v) - wins[4.0].mr).abs()[mask])
        nulls = {s: LooNull(S[s], mask) for s in SIGMAS}
        rules = {s: Rules(nulls[s], cl, need=("clu",)) for s in SIGMAS}
        nulld = LooNull(Sd, mask)
        rd = Rules(nulld, cl, need=("clu",))
        mx = MaxRule((nulls[4.0], nulld), cl)
        del S, Sd
        centre, depth = lesion_centre(mask_np, sp, 10.0, rng)
        cb = checkerboard(ref.shape)
        rec = {"sid": sid, "organ": a.organ, "centre": centre, "depth_mm": depth, "results": {}}
        for kind, r_mm, amp in STRUCT:
            w, T = lesion(ref.shape, centre, r_mm, 1.0, sp, DEV)
            T_np = T.cpu().numpy() & mask_np
            T_vec = torch.from_numpy(T_np[mask_np]).to(DEV)
            away = ~torch.from_numpy(ndimage.binary_dilation(T_np, SIX, iterations=2)[mask_np]).to(DEV)
            near = near_lesion(T_np, sp)
            v = draw(ref, sp, gen)
            v = v + w * (smooth(v, sp, FLAT_MM) - v) if kind == "flatten" else v + w * amp * cb
            z = {s: nulls[s].z(-wins[s].q(v)) for s in SIGMAS}
            res = {f"q*_{s:g}mm": {**detection_metrics(rules[s].cluster(z[s]), T_np, near, sp),
                                   "auc": auc(z[s], T_vec, away)} for s in (2.5, 4.0)}
            res["two_stage"] = {**detection_metrics(two_stage(z, rules, nulls, cl, mask_np), T_np, near, sp),
                                "auc": res["q*_2.5mm"]["auc"]}
            md = wins[4.0].avg(v) - wins[4.0].mr
            zd = nulld.z(md.abs())
            res["difference_4mm"] = {**detection_metrics(rd.cluster(zd), T_np, near, sp),
                                     "auc": auc(zd, T_vec, away)}
            Am, zm = mx.cluster([z[4.0], zd])
            res["combined_4mm"] = {**detection_metrics(Am, T_np, near, sp), "auc": auc(zm, T_vec, away)}
            key = f"{kind}_r{r_mm:g}" + (f"_a{amp:g}" if amp else "")
            rec["results"][key] = {"T": int(T_np.sum()),
                                   "mean_shift": float(md[mask][T_vec].abs().mean()), **res}
        rec["seconds"] = round(time.time() - t0, 1)
        append(out, rec)
        print(f"[structure {a.organ}] {sid} detected (Q* 4 mm / difference / combined): " + "  ".join(
            f"{k} {int(r['q*_4mm']['det'])}/{int(r['difference_4mm']['det'])}/{int(r['combined_4mm']['det'])}"
            for k, r in rec["results"].items()) + f"  [{rec['seconds']:.0f}s]", flush=True)
        del nulls, rules, nulld, mx
        torch.cuda.empty_cache()


# --------------------------------------------------------------- replication
def study_replication(a):
    """Further independent null sets per subject at tau 0. Proposition 1
    bounds the false-cluster rate averaged over null sets; one set per
    subject leaves its conditional rate, Beta(2, 38) for N = 39, as the
    dominant source of variance in the calibration estimate."""
    out = os.path.join(HERE, "results", "native", f"replication_{a.organ}.jsonl")
    seen = done_sids(out)
    for sid in subjects(a.organ, a.subjects):
        if sid in seen:
            continue
        t0 = time.time()
        ref, mask_np, sp = load(a.organ, sid)
        mask = torch.from_numpy(mask_np).to(DEV)
        cl = Clusters(mask_np)
        win = Window(ref, mask, sp, a.sigma)
        rec = {"sid": sid, "organ": a.organ, "sets": []}
        for j in range(a.null_sets):
            gen = torch.Generator(device=DEV).manual_seed(seed_for(sid, "replication", j))
            S, S4 = [], []
            for _ in range(N_NULL + a.tests):
                q = win.q_tau(draw(ref, sp, gen), 0.0)[0]
                S.append(-q[mask])
                S4.append(-win.upper(q)[mask])
            null, null4 = LooNull(S[:N_NULL], mask), LooNull(S4[:N_NULL], mask)
            ru, ru4 = Rules(null, cl, need=("clu", "max")), Rules(null4, cl, need=("pub",))
            hits = {"cluster": [], "maxstat": [], "published": []}
            for k in range(N_NULL, N_NULL + a.tests):
                z = null.z(S[k])
                hits["cluster"].append(bool(ru.cluster(z).any()))
                hits["maxstat"].append(bool(ru.maxstat(z).any()))
                hits["published"].append(bool(ru4.published(null4.z(S4[k])).any()))
            rec["sets"].append({"c_cluster": ru.c_clu, "c_published": ru4.c_pub,
                                "t_maxstat": ru.t_max, "fwer": hits})
            del S, S4, null, null4
            torch.cuda.empty_cache()
        rec["seconds"] = round(time.time() - t0, 1)
        append(out, rec)
        print(f"[replication {a.organ}] {sid} cluster hits per set "
              f"{[sum(s['fwer']['cluster']) for s in rec['sets']]}  published "
              f"{[sum(s['fwer']['published']) for s in rec['sets']]}  [{rec['seconds']:.0f}s]",
              flush=True)


# ------------------------------------------------------------------ geometry
def study_geometry(a):
    out = os.path.join(HERE, "results", "native", f"geometry_{a.organ}.jsonl")
    seen = done_sids(out)
    for sid in subjects(a.organ, a.subjects):
        if sid in seen:
            continue
        ref, mask_np, sp = load(a.organ, sid)
        mask = torch.from_numpy(mask_np).to(DEV)
        inner = ndimage.binary_erosion(mask_np, SIX)
        rec = {"sid": sid, "organ": a.organ, "voxels": int(mask_np.sum()),
               "volume_ml": float(mask_np.sum() * np.prod(sp) / 1000),
               "surface_frac": float(1 - inner.sum() / mask_np.sum()), "neff": {}}
        for s in SIGMAS:
            ne = Window(ref, mask, sp, s).neff[mask]
            med = float(ne.median())
            rec["neff"][f"{s:g}"] = {"median": med, "p5": float(ne.quantile(0.05)),
                                     "truncated_frac": float((ne < 0.5 * med).float().mean())}
        append(out, rec)
        print(f"[geometry {a.organ}] {sid} {rec['volume_ml']:.0f} mL surface "
              f"{rec['surface_frac']:.3f}", flush=True)


STUDIES = {"calibration": study_calibration, "detection": study_detection,
           "misalignment": study_misalignment, "replication": study_replication,
           "structure": study_structure, "combined": study_combined, "geometry": study_geometry}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=list(STUDIES))
    p.add_argument("--organ", required=True, choices=("liver", "spine", "brain"))
    p.add_argument("--subjects", type=int, default=30)
    p.add_argument("--tau_subjects", type=int, default=15,
                   help="calibration: subjects that also get the tau = 3 mm, 2 mm-warp condition")
    p.add_argument("--tests", type=int, default=10, help="calibration: fresh null volumes per subject")
    p.add_argument("--null_sets", type=int, default=4, help="replication: independent null sets per subject")
    p.add_argument("--sigma", type=float, default=4.0)
    p.add_argument("--tau", type=float, default=3.0)
    p.add_argument("--warp", type=float, default=2.0)
    a = p.parse_args()
    torch.backends.cudnn.benchmark = True
    STUDIES[a.study](a)
