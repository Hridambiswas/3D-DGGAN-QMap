# Training journal

Append-only record of what was run, what was observed, and what was changed.
It exists so the reasoning survives an assistant session reset: anyone (or
any future session) can read this file and know the state without re-deriving
it. **Add an entry every time a setting changes or something is diagnosed.**

---

## 2026-09-16 — 8-epoch trial on 28 liver volumes (FAILED, diagnostic)

Config: `gp_every=4`, `alpha=1` (equivalently `W[adv]=1` with unweighted
recon), RMSprop, lr_g=lr_d=2e-5, lr_e=2e-6, n_critic=2, batch 1, 128^3.

Observed over 55 steps:

| step | critic d | adv | L_dist | 1-SSIM | std G(z) |
|------|---------|--------|--------|--------|----------|
| 0    | +5.28   | +0.33  | 0.578  | 0.9932 | 0.473 |
| 15   | -7.26   | +3.41  | 0.605  | 0.9973 | 0.468 |
| 55   | -12.70  | +8.26  | 0.601  | 0.9986 | 0.459 |

**Two faults.**

1. *Critic diverging.* The Wasserstein estimate fell without bound. Cause:
   the gradient penalty was applied only every 4th critic step (a memory
   optimisation I had added). WGAN-GP's stability depends entirely on that
   penalty enforcing the Lipschitz constraint. **Fix: `gp_every=1`.**
2. *Reconstruction not learning.* `L_dist` flat and `1-SSIM` **rising**
   toward 1.0 (SSIM ~ 0.002). Cause: the paper defines
   `L_G = -E[D(fake)] + alpha * L_recon` but never publishes `alpha`; at
   `alpha=1` the adversarial term (+8.3) dwarfs the reconstruction term
   (~1.95), so the data-guided path — the paper's core mechanism — is
   ignored. **Fix: `alpha=10`**, recorded as a hyperparameter of this
   reproduction, not of the original paper.

---

## 2026-09-16 — 5-epoch verification with both fixes (PARTIAL SUCCESS)

Config: `gp_every=1`, `alpha=10`, everything else unchanged.

| step | critic d | adv | L_dist | 1-SSIM | std G(z) |
|------|---------|--------|--------|--------|----------|
| 0    | +1.84   | +0.26  | 0.569  | 0.9978 | 0.441 |
| 15   | -6.36   | +2.96  | 0.564  | 0.9740 | 0.410 |
| 60   | -20.68  | +10.70 | 0.504  | 0.9677 | 0.362 |
| 80   | -22.59  | +10.87 | 0.553  | 0.9872 | 0.359 |

**Fixed:** `1-SSIM` now *falls* (0.9978 -> 0.974 by step 15) where before it
rose; `L_dist` drifts down from 0.569 to ~0.52; `adv` plateaus near +10
instead of climbing monotonically.

**Still unhealthy, watch these:**

- `|critic d|` still grows (~22 by step 80). Not yet bounded.
- `std of G(z)` still shrinking (0.441 -> 0.359): early mode-collapse
  signature.

Only 80 steps on 28 volumes, so this is very early and may settle. If either
persists past ~epoch 20 of the real run, try in this order, each as a resume
(weights preserved): lower `lr_d` to 1e-5; then `n_critic=1`; then raise
`alpha` to 20.

---

## 2026-09-17 — training set rebuilt (v2), three measured defects fixed

The first preprocessing pass was audited before committing to a multi-day
run. Three defects were found by measurement, not inspection; none is
visible when flicking through slices.

| defect | measured evidence | fix |
|---|---|---|
| anisotropic warping | organ bbox aspect ratios 1.04–2.38 (liver), **1.59–5.64** (spine) were each squashed into a cube, so every subject was distorted by a different factor | pad the bbox to a cube **in millimetres**, then resample |
| clipped bone detail | one soft-tissue window (−160..240 HU) for every organ, while vertebrae reach 1176 HU → **3.39%** of spine voxels saturated at 1.0 | per-organ window set from pooled in-mask percentiles: liver (−100, 220), spine (−160, 1240) |
| per-volume rescaling | a min-max stretch per volume meant identical tissue mapped to different values depending on what else was in the crop | one fixed HU→[0,1] map shared by all subjects |

Result on a 25-subject sample:

| | v1 | v2 |
|---|---|---|
| spine saturation | 3.39% | **0.01%** |
| liver contrast | 0.2527 | **0.2679** |
| intensity mapping | per-volume | shared |
| aspect warp | up to 5.6× | none |

Two things were tried and rejected, both by measurement:

- A **fixed 280 mm field of view** (constant mm/voxel for every subject).
  Rejected: the liver then filled only a small part of the cube, wasting
  the resolution that matters. Aspect-preserving bbox keeps the organ
  filling the frame, as the base method intends, and `mm_per_voxel` is
  recorded per subject so true scale is still recoverable (1.22–2.19 mm).
- A **(−200, 1300) HU spine window**, guessed rather than measured.
  Rejected: it crushed whole-volume contrast from 0.276 to 0.091.

**Brain was dropped from v2.** TotalSegmentator's brain is CT with a
saturated skull and poor framing; the paper's brain cohort is HCP MRI,
which is what `data/brain/real` already holds. Mixing them would pollute
the training set. Brain CT is still used for the Q* demonstration, where a
mask at native spacing is what matters.

Also fixed: metadata is now written atomically. Interrupting a plain
`json.dump` had left an unparseable file and lost the record of everything
already processed.

New outputs: `data_v2/<organ>/{train,val}` with a deterministic 90/10 split
(hashed on subject id, so it is stable across reruns and machines). The
val volumes are never trained on and are the correct reference set for
FID/MMD later. `data/qc_report.py` runs 12 pass/fail checks and must be
clean before training starts.

---

## 2026-09-17 to 09-18 — laptop liver run, epochs 22 → 58 (stopped)

Two further changes were made as resumes, weights kept:

- **Gradient penalty on all three critics** (`gp_all=1`). Penalising D_vol
  alone left D_slab and D_slice unconstrained: critic loss −252 with adv
  +135 by epoch 22.
- **α = 3 with the adversarial term scale-normalised** (`adv_norm=1`),
  from epoch 52. At epoch 50, adv had grown to ~90 against α·L_recon ≈ 13
  and held-out MAE had gone 0.4484 → 0.4635 (backwards).

Stopped at epoch 58 (step 5218) on 2026-09-18.

---

## 2026-10-01 — moved to the training package for the GPU desktop

Code reorganised into `QStar_DGGAN_Training/` (networks → `03_models`,
loop → `04_training/train.py`). Behaviour unchanged; the epoch-58
checkpoint was verified to load and resume (2 steps, losses continue from
the log: d −291, L_dist 0.38). One fix: the log's ETA divided by the
cumulative step count instead of steps done since the launch, so after
every resume it showed hours instead of days. Paths now point to
`../02_datasets` and `../runs/<organ>`.

Measured on the epoch-58 checkpoint, 3 held-out volumes: MAE 0.464
(epoch 50) → 0.430 (epoch 58), diversity 0.36. Critic still unbounded
(|d| ≈ 265 averaged over the last 10% of the log), and 1−SSIM trend
slightly up (+0.018). Recommendation: fresh start on the GPU with the final
configuration, keep the laptop checkpoint as a fallback.

---

## 2026-10-01 — brain added back as skull-stripped CT (v2)

A full-disk search of the laptop found no brain data beyond
`p1/code/data/brain/real`: 10 real HCP T1w MRI volumes and 30 v1 brain CTs
(saturated skull, ~10% of voxels clipped). The raw TotalSegmentator zip
holds a brain in 237 of 1228 scans, so brain was rebuilt with the v2
pipeline plus two rules, both chosen by measurement:

- **skull stripping** with the TotalSegmentator brain mask → saturation
  0.02% (v1: ~10%), and closer to the paper's skull-stripped HCP MRI;
- **≥ 800 mL only**: mask volumes are bimodal (partial caps ≈50–150 mL vs
  whole brains 1100–1400 mL); 116 kept, 121 partial and 12 tiny rejected.

Window −50 … 150 HU from pooled in-mask p1/p99 (−52 / 189) over 25
subjects. Split 105 train / 11 val. QC: 12/12 pass. A one-step brain smoke
run (slab 18) trains. Known heterogeneity left in: contrast vs non-contrast
scans, some low-dose noise, a few brains at the field-of-view edge.

The 10 HCP MRI volumes are kept separately in `02_datasets/brain_mri_hcp`
— a different modality and too few to train on.

`preprocess_v2.py` also fixed: a run for a new organ used to skip every
subject already processed for another organ, and would have overwritten
their metadata. It now skips per organ and merges records (verified:
liver 866 and spine 1136 records intact after the brain run).

---

## 2026-10-02 — 400-epoch GPU runs evaluated; training code fixed; Q* calibration tested

Runs: 2026-10-01 19:00 → 10-02 08:22 on the RTX A2000, liver/spine/brain in
parallel, fresh start, 400 epochs, launcher settings. All completed; no
crashes, restarts or NaNs.

Held-out evaluation (every val volume; baselines that need no training:
mean training volume, nearest training volume):

| | brain | spine | liver |
|---|---|---|---|
| val SSIM (2D, axial slices) | 0.83 | 0.52 | 0.31 |
| best val epoch | 350 | 400 | 300 |
| train − val PSNR gap | 4.0 dB | 3.7 dB | 5.4 dB |

Val metrics plateau around epoch 200–300 while train keeps improving
(overfitting). Liver in-body MAE on unseen patients is close to the
mean-volume baseline (0.209 vs 0.213). Liver is far better than the laptop
epoch-58 checkpoint (val SSIM 0.11 → 0.31).

Defects found, by measurement:

1. **Slicing axis.** The arrays are RAS with no transpose (axis 0 L–R, axis 2
   I–S: spine extent 92 / 117 / 304 mm along axes 0 / 1 / 2), so D_slab,
   D_slice, L_sim and L_cont sliced along axis 0 — sagittally, not axially.
2. **G(randn) is out of distribution.** Encoder codes have per-dimension mean
   ≈ ±1 and norm 22–24 (liver/spine) against 14.1 for N(0, I); samples must be
   data-guided, z = 0.5 n + 0.5 E(x). MMD² of G(randn) vs held-out data is
   3–50× that of data-guided samples.
3. cudnn.benchmark was off (31 % speed); a changed `--lr_*` on resume was
   silently ignored (the optimiser state restores the old learning rate).
4. SSIM-type validation computed with TF32 convolutions is not reproducible
   across processes (0.136–0.141 for the same quantity); FP32 fixes it.

Code changes (backward compatible; the finished runs are untouched and load):
`train.py` gains `--slice_axis` (default 2; resuming a legacy run needs
`--slice_axis 0`, mismatches are refused), `--arch {dggan, adaptive}`,
`--optim {rmsprop, adam}`, EMA weights, held-out validation with
`<organ>_best.pt`, `--lr_decay_from`, cudnn.benchmark; `03_models` gains the
smaller AdaptiveGenerator3D / AdaptiveEncoder3D (G 3.4 M, E 2.2 M parameters
vs 6.1 M / 6.1 M), axis-aware slab/slice sampling, `data_guided_sample`, and
`losses.ssim3d`; `check_progress.py`, `plot_progress.py` updated;
`evaluate.py` added (full held-out report).

No long run was started with the new code. A 4-way liver pilot (arch ×
optimiser) ran for 8 minutes and was stopped; `runs/_pilot` holds nothing
meaningful. Retraining was deferred on purpose: what limits the paper is on
the Q* side, measured in `06_qstar/README.md` (the null's calibration fails
by 3–14× at cluster level as written; repaired with leave-one-out p-values
and the order-statistic extent rule).

---

## 2026-10-02 (evening) — retraining round r2 set up and verified

Set up after reading the paper PDF against the code and the 06_qstar review.

Why these settings:

- **The paper contradicts itself about its own generator.** Table III and
  Sec. IV-A (i) say Adam (0.0, 0.9) at 1e-4 / 4e-4; Fig. 4, drawn from the
  code, says RMSprop 2e-5. Neither has run with the fixed code, so r2 trains
  both, on liver and brain (the organs Sec. VI-I and Q*-G use). Spine waits
  for the winner.
- **Overfitting at 140 liver volumes** (val plateau at epoch 200–300,
  5.4 dB train–val gap, in-body MAE 0.209 against 0.213 for the mean volume):
  liver now trains on all 783.
- **Q*-G needs patients the generator never saw** (fit / calibrate / test).
  600 would have left 183 + 83 = 266 unseen. All 783 was chosen at launch
  for the stronger generator, so only the 83 val patients are unseen. A
  Q*-G rerun on this generator has ~28 per split instead of 250 / 250 / 226.
  Brain keeps all 105 (11 unseen; too few to hold any back). Spine's
  launcher keeps 600 of 1019.
- Axial slicing, EMA and held-out validation with `<organ>_best.pt`: the
  fixes of the previous entry, now actually passed by the launchers.

Changes:

- `train.py` writes `<organ>_split.json` (the exact training list) and
  refuses a resume whose list differs; refusals exit with code 2;
  checkpoints record `n_train`.
- Launchers take the optimiser as an argument and write to
  `runs_r2/<organ>_<optim>`, passing `--arch dggan --slice_axis 2`, that
  optimiser's learning rates and `--val_every 500`. They stop on exit code 2
  and restart on any other non-zero code (the old `if errorlevel 1` missed
  native crashes, whose codes are negative). **Before this every launcher
  would have looped:** they resumed the finished sagittal runs in
  `runs/<organ>`, which `train.py` refuses under the axial default.
  `START_TRAINING_ALL.bat` starts the four r2 runs, `CHECK_HEALTH.bat
  <organ> <optim>` checks one, and `SMOKE_TEST.bat` tests the r2 settings
  plus a resume.
- `06_qstar/exp_generator_null.py` takes `--run_dir` and reads the unseen
  patients from the run's `liver_split.json`. Before, `--trained_on 0` (a
  run that used every volume) counted all training volumes as unseen.

Verified: the smoke test passes (fresh start, split record, validation, best
checkpoint, resume). A changed LIMIT and a changed optimiser on resume are
both refused with exit code 2. Every launcher's command line was checked
with `DGGAN_DRYRUN=1`.

Expected: about 700 steps/h per run with four sharing the GPU (920 each was
measured with three). The brain runs (10.4k steps) finish in ~15 h; the
liver runs reach 400 epochs (78k steps, 195 per epoch) in ~2.5–3 days. The bar each `[val]` line
must clear is the mean-training-volume baseline printed at the top of the log
(liver ssim_fg ≈ 0.14). First look after ~4 h: ssim_fg above the baseline,
`sd` not collapsing, no NaN. In the smoke test the Adam critic's d went from
+4 to −25 in 6 steps; that is normal against an untrained generator, but
watch d in the first hours of the Adam runs.

---

## 2026-10-05 — round r2 evaluated; half-data brain trained; spine r2 running

Held-out in-body SSIM on all held-out patients (`evaluation/evaluate.py`),
best checkpoint by validation:

| run | best SSIM (epoch) | note |
|---|---|---|
| liver Adam, 783 vol. | **0.225** (172) | beats nearest-volume retrieval on every held-out liver |
| liver RMSprop, 783 vol. | 0.207 (262) | |
| brain RMSprop, 105 vol. | **0.407** (400) | |
| brain Adam, 105 vol. | 0.401 (327) | |
| brain RMSprop, 52 vol. | 0.379 (231) | for Q\*-G; 64 brains left unseen |

- Adam wins on liver by a clear margin; on brain the two optimisers are
  within 0.006, inside the spread of 11 held-out brains.
- The half-data brain run took 5.2 h. Its train–validation PSNR gap grows
  from 2.4 dB at the best checkpoint to 4.0 dB at epoch 400: it overfits
  after epoch ~230, and validation-based selection catches that.
- Spine r2 (Adam, 600 of 1019 volumes, 250 epochs) was launched at 15:28.
  Sharing the GPU with the Q\* studies it reached epoch 34 in 5 h; alone it
  runs about twice as fast, so it ends on 2026-10-06 or early 2026-10-07.
  Its 419 unused training volumes plus 117 held-out spines are Q\*-G's
  unseen patients.

---

## 2026-10-06 — spine r2 finished; MAISI as an external generator

- Spine r2 (Adam, 600 volumes, 250 epochs) finished overnight in 11.4 h
  once the GPU was free. Held-out SSIM 0.355 at epoch 81 against 0.277 for
  the mean training volume (the first run, 0.272, never beat it); in-body
  MAE 99 HU; beats nearest-volume retrieval on 97% of 117 held-out spines.
  The validation curve peaks early and the train-val gap grows from 2.8 dB
  at the best checkpoint to 4.2 dB at epoch 250: selection by validation
  matters more here than on liver.
- No further training is planned. NVIDIA's MAISI (released weights) serves
  as the strong external generator for Q\*-G (`qstar/maisi_pairs.py`); its
  diffusion and ControlNet weights need the MONAI 1.4 networks, kept in a
  separate `pip --target` folder so the training environment's numpy and
  torch stay untouched.

---

## How to change something mid-run without losing progress

`train_local.py` checkpoints model **and** optimiser state to
`checkpoints/liver_latest.pt` and resumes from it automatically.

1. Ctrl+C in the training window, answer `Y` — the current step is saved.
2. Edit the variables at the top of `START_TRAINING.bat`, or add a flag
   (e.g. `--lr_d 1e-5`) to the python line.
3. Double-click `START_TRAINING.bat` again. It prints `RESUMED from epoch N`.

Hyperparameters (`alpha`, `lr_*`, `n_critic`, `gp_every`, `epochs`) can all be
changed this way. **Architecture changes cannot** — altering channel widths or
layer counts invalidates the saved weights and forces a restart from zero.

---

## Health check

`python plot_progress.py --organ liver` writes `liver_progress.png` and
prints pass/fail on: critic bounded, `L_dist` falling, `1-SSIM` falling, no
mode collapse. Safe to run while training continues.
