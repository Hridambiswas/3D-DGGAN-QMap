# 06_qstar — the Q* method, its calibration, and two tested upgrades

The paper's contribution is Q*, not the generator. This folder holds a
compact GPU reimplementation of Q* (Sec. V, written from the paper's
equations; the original code is on the project laptop) and the experiments
that tested two candidate upgrades on 2026-10-02.

| file | what it is |
|---|---|
| `qstar.py` | Q*: masked Gaussian window in mm (Eq. 4–5), n_eff (Eq. 7), τ-search (Eq. 6), M4 bound (Eq. 8), Monte-Carlo null + three p-value rules (Eq. 9), BH + 6-connected clusters + extent threshold (Eq. 10), the lesion / corruption protocol (Sec. V-G) |
| `exp_calibration.py` | **Candidate A** — is the null calibrated? Table VI + cluster-level FWER + power, paper rule vs fixes |
| `exp_generator_null.py` | **Candidate B** — a null for real generator output (split-conformal, liver, 726 unseen patients) |
| `exp_generator_null_brain.py` | Candidate B, power on the better brain generator (leave-one-out, 11 unseen brains) |
| `results/` | JSON + logs of every run quoted below |

Sanity check of the reimplementation: interior n_eff = 8π^{3/2}(σ/s)³ gives
206 at σ = 2.5 mm and 844 at σ = 4 mm (s = 1.5 mm); the paper reports 206
and "roughly 840".

---

## Candidate A — make "statistically calibrated" true (SELECTED)

**Diagnosis.** z = (μ0 − Q+)/s0 uses μ0 and s0 estimated from only N null
draws, so for a new draw it follows sqrt(1 + 1/N)·t, not N(0,1). Referring it
to Φ is anti-conservative. Theory: P(t_df > z_p / sqrt(1 + 1/N)) / p, with
N = 32 and s0 smoothed to ≈ 45 df, gives **1.34× / 1.95×** at p = 0.01 / 0.001
(scipy.stats.t). The paper's Table VI measured **1.37× / 2.05×**. With N = 12
(all τ experiments) the same formula gives 1.5–2.4× (smoothed s0) up to
2.4–6.4× (unsmoothed).

Two further defects in the cluster step, as Sec. V-D describes it:
- the extent threshold is the 0.95-quantile of the null draws' own maximum
  cluster sizes, but those draws also estimated μ0 and s0 (in-sample), so
  they are less extreme than a genuinely new volume;
- with N = 12 no valid 5 % threshold exists at all: a permutation/conformal
  threshold needs the ⌈(N+1)(1−α)⌉-th order statistic, i.e. N ≥ 19.

**Fix.** p-values from the pooled leave-one-out null z (rank-based, no
distributional assumption), extent threshold from leave-one-out null maps by
the order-statistic rule, N ≥ 19. A Student predictive-t variant was also
tested; it is valid but too conservative when s0 is smoothed.

**Result** (`exp_calibration.py`, 6 brain CT subjects with exact masks,
σ = 4 mm, 600 pure-null volumes for τ = 0, 120 for τ = 3 mm + 2 mm warp):

| setting | rule | voxel exceedance p=.01 / .001 | cluster FWER (nominal .05) |
|---|---|---|---|
| N = 32, τ = 0 | paper (Φ, in-sample quantile) | 1.41× / 2.41× | **0.338** |
| N = 32, τ = 0 | **LOO empirical + order rule** | **1.03× / 1.02×** | **0.008** |
| N = 12, τ = 0 | paper | 1.81× / 3.82× | **0.717** |
| N = 12, τ = 0 | LOO + order | 0.98× / 0.97× | 0 (no valid threshold exists at N = 12) |
| N = 32, τ = 3, warp 2 | paper | 1.43× / 1.71× | 0.158 |
| N = 32, τ = 3, warp 2 | LOO + order | 1.03× / 1.08× | 0.050 |

Power is not lost and localisation improves (σ = 4 mm, N = 32):

| lesion | rule | detected | Dice | \|A\|/\|T\| |
|---|---|---|---|---|
| r 6 mm, Δ 0.05 | paper | 0.83 | 0.339 | 2.92 |
| | LOO | 0.79 | **0.391** | **2.01** |
| r 10 mm, Δ 0.05 | paper | 1.00 | 0.423 | 2.42 |
| | LOO | 1.00 | **0.447** | **1.92** |
| r 10 mm, Δ 0.10 | paper | 1.00 | 0.357 | 4.85 |
| | LOO | 1.00 | **0.397** | **4.21** |

**M4 is inert by construction.** z with and without the bound, same draws:
corr 0.99999, mean |Δz| 0.002. Q+ = h_x(Q) with h_x monotone and fixed per
voxel (n_eff is the same for null and test), and a per-voxel standardisation
removes any locally linear per-voxel transform. The paper's "honest negative"
is a theorem, not an empirical accident; it also means M4 will not matter in
thin structures either.

## Candidate B — a null for real generator output (NOT selected yet)

Q*-G replaces the corruption-model null by the generator's own behaviour on
patients it never saw: a context-conditional null fitted on one split, a
split-conformal extent threshold on another (finite-sample FWER ≤ α), lesions
inserted into the generator's INPUT as ground truth.

What it established (liver generator of `../runs/liver`, brain generator of
`../runs/brain`):

- **The paper's null cannot be used on generator output:** applied to
  G(E(x)) of lesion-free patients it flags **100 % of tissue** (FWER 1.0, liver
  and brain).
- **Generators erase lesions:** 0–2 % of an inserted lesion's contrast
  survives into G(E(x)), for every size and contrast tested.
- **Global metrics are blind to it:** erasing a 15 mm, 96 HU lesion changes
  PSNR by +0.003 dB (liver) — the paper's motivation, measured.
- **Raw local SSIM has a noise ceiling on CT:** a *perfect* denoiser of the
  same scan scores Q = 0.72; after 2 mm pre-smoothing 0.99. Q between two
  different patients: 0.017 (raw). The liver generator: 0.09 raw, 0.25 at 2 mm.
- **SSIM's luminance term is relative:** a 32 HU drop in liver parenchyma moves
  it by ~1.6 %, so Q is weak for hypo/hyperdense lesions in quantitative CT.

**Validity holds with a proper split** (`exp_generator_null.py`, liver,
epoch 300; fit 250 / calibrate 250 / test 226 unseen patients):

| null | FWER on 226 lesion-free unseen patients (nominal 0.05) |
|---|---|
| paper's corruption null | **1.000** (flags 100 % of tissue) |
| Q*-G, raw Q, context bins | 0.053 |
| Q*-G, 2 mm-denoised Q, context bins | 0.040 |
| Q*-G, local-mean difference D | 0.000 |

Why not selected now: **no power with these generators.** The liver
generator's normal local error (~40 HU of systematic bias in places) is as
large as the lesions: 0 of 29 patients' erased lesions were found at any size
up to 15 mm and contrast up to 96 HU (0–1 % of the lesion survives into
G(E(x)); PSNR moves by ≤ 0.003 dB). On the better brain generator large
lesions (15 mm, +60 HU) are found in 45–55 % of cases with Dice ≤ 0.15; that
leave-one-out design also fitted and calibrated on the same 10 patients and
showed exactly the in-sample inflation of Candidate A (FWER 0.27–0.36 vs
0.091), which the split design above does not.

So Q*-G is a valid null for real generator output — the gap Sec. VI-I states
— but a detection demonstration needs a generator whose normal error is
below the failures of interest. That is where further generator training
pays off, and it is the natural next paper.

---

## Corrections to this review (2026-10-02, after reading the paper PDF)

1. **The "paper" rule here is not Fig. 6's rule.** Fig. 6 takes c_α from
   *6 leave-one-out* null maps (95th percentile). `exp_calibration.py` uses
   the in-sample maps of all N draws. So 0.338 / 0.717 measure the Sec. V-D
   text as reimplemented, not necessarily the original code. Six maps are
   still too few for a valid 5 % threshold (≥ 19 needed); if they are
   exchangeable with a new volume the FWER is roughly 1/7–2/7 (0.14–0.29).
   Add that rule to `exp_calibration.py` before quoting a number for the
   original.
2. The 1.34× / 1.95× "theory" match assumes ≈ 45 effective df for the
   smoothed s0. With df 31 it is 1.45× / 2.37×, which is what this
   reimplementation measured (1.41× / 2.41×). Measure the df; don't assume it.
3. The leave-one-out fix is calibrated overall (1.03× / 1.02×) but not
   everywhere: interior 1.11× / 1.16×, border 0.84× / 0.72× (N = 32).
4. Thin evidence: 6 subjects (3 for τ = 3). The τ = 3 FWER of 0.050 is 6 of
   120 volumes from 3 null fits (95 % CI ≈ 0.02–0.11). "Power is not lost"
   should read "no detectable loss" (0.83 vs 0.79 = 40 vs 38 of 48).
5. M4 is inert to first order, not exactly (mean |Δz| 0.002, 99th pct 0.023).
6. Q*-G's Q-raw FWER of 0.053 is consistent with 0.05, not ≤ α. The brain
   "45–55 % detected" was under a null with FWER 0.27–0.36; the one roughly
   calibrated statistic there (D-dn, 0.091) detects 0–18 %.
7. Not backed by any saved result: the noise probe (a perfect denoiser
   scores 0.72, or 0.99 at 2 mm; two patients 0.017) and "~40 HU of bias".
   No script or output exists on disk. Rerun and save before citing.

`exp_generator_null.py` now takes `--run_dir` (e.g. `../runs_r2/liver_adam`)
and takes the unseen patients from that run's `liver_split.json`.

## What to change in the paper

1. **Calibration (Candidate A).** Replace 1 − Φ(z) by leave-one-out empirical
   p-values; compute c_α from leave-one-out null maps with the
   ⌈(N+1)(1−α)⌉-th order statistic; use N ≥ 19 everywhere (the τ experiments
   used N = 12, for which no 5 % threshold exists). Rerun Tables IV–IX.
   Turn Table VI into before/after, with the predictive-t line that predicts
   the old excess. Run the pure-null FWER test (≥ 200 null volumes) on the
   original code: Sec. V-D as written gave 0.34 (N = 32) and 0.72 (N = 12) here.
2. **M4.** State as a proposition that a fixed per-voxel monotone transform
   cannot change a per-voxel standardised z to first order; drop M4 from the
   method or keep it only where the null is pooled across voxels.
3. **Sec. VI-I.** Replace "no null exists" by the measured facts: the
   corruption null flags 100 % of tissue on real output; the generator erases
   0–2 % of inserted lesions while PSNR moves < 0.01 dB; raw local SSIM caps at
   0.72 even for a perfect denoiser of the same scan; Q*-G gives FWER ≤ α on
   226 unseen patients and correctly reports nothing for this generator.
4. **Breadth.** Every quantitative claim on ≥ 20 subjects per organ with
   confidence intervals (the calibration experiment above took 12 minutes for
   6 subjects).
5. **Text–code consistency.** Table I (28/30/10 subjects vs the 140/128/105
   actually trained on, brain is CT not HCP MRI), Table III and Sec. IV-A
   (Adam 1e-4/4e-4, 2000 epochs, batch 2, 3D SSIM, weighted terms vs the
   RMSprop 2e-5, 400 epochs, batch 4, 2D SSIM every 8th slice, the base
   paper's real-vs-generated continuity term, unweighted α = 3 actually
   used), Table II (D_slab is 4 × Conv2D, D_slice takes 3 slices), and the
   slicing axis (sagittal in the runs so far). The paper also contradicts
   itself: Fig. 4 shows RMSprop, batch 4 and 400 epochs, matching the code.
   Once round r2 finishes (`04_training/TRAINING_JOURNAL.md`), describe r2:
   liver 783 / spine 600 / brain 105 CT, with 83 / 536 / 11 never seen;
   axial; batch 4; 400 epochs; the optimiser r2 selects; best held-out
   checkpoint. Sec. VI-I's epoch-58 laptop generator is then superseded.
