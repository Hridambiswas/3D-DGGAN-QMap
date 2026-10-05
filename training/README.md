# 04_training — run and monitor training

## Start

1. `SMOKE_TEST.bat` — 2 epochs on 8 volumes plus a resume (≈ 1 min). Must
   end with `SMOKE TEST PASSED` and show `device=cuda`.
2. `START_TRAINING_ALL.bat` — retraining round r2: liver and brain, each
   with Adam (paper Table III) and with RMSprop (base paper, paper Fig. 4),
   in four windows. Leave them open. Why: `TRAINING_JOURNAL.md`, 2026-10-02
   evening.
3. A single run: `START_TRAINING_<ORGAN>.bat [adam|rmsprop]` (adam if
   omitted). Spine waits until r2 shows which optimiser is better.

Output goes to `..\runs_r2\<organ>_<optimiser>\`. The first 400-epoch runs
stay untouched in `..\runs\`. The model to use is always
`<organ>_best.pt`, the best held-out checkpoint so far.

## Stop / resume / change a setting

`train.py` saves the full state (all five networks **and** optimisers) to
`runs_r2/<organ>_<optimiser>/<organ>_latest.pt` every 2 epochs, and on Ctrl+C.

- **Stop:** Ctrl+C in the training window → answer `Y`. The step finishes and saves.
- **Resume:** start the launcher again with the same optimiser argument.
  The log shows `RESUMED from epoch N`.
- **Change a hyperparameter:** stop, edit the `set ...=` lines at the top of
  the launcher, relaunch. Learned weights are kept. Changing the
  architecture (`--base_ch`, or editing `03_models`), the optimiser, the
  slicing axis or the training set (`LIMIT`) is **not** resumable: `train.py`
  refuses, and the launcher stops instead of retrying.
- **Crash:** the launcher waits 60 s and relaunches automatically, resuming.
- **Start over:** delete (or rename) `runs_r2\<organ>_<optimiser>\`.

## Settings in the launchers

| variable | liver | spine | brain | meaning |
|---|---|---|---|---|
| optimiser (1st argument) | adam / rmsprop | adam / rmsprop | adam / rmsprop | adam: 1e-4 / 4e-4 / 1e-5 (G / D / E); rmsprop: 2e-5 / 2e-5 / 2e-6 |
| `LIMIT` | 0 (all 783) | 600 of 1019 | 0 (all 105) | training volumes, the first N sorted; the rest and the val folder are never trained on (recorded in `<organ>_split.json`) |
| `VAL_EVERY` | 500 | 500 | 500 | steps between held-out validations; the best is kept as `<organ>_best.pt` |
| `EPOCHS` | 400 | 400 | 400 | total epochs |
| `BATCH` | 4 | 4 | 4 | volumes per step; raise on a big GPU if memory allows |
| `ALPHA` | 3 | 3 | 3 | weight on reconstruction loss (see below) |
| `THREADS` | 8 | 8 | 8 | CPU threads (only matters without a GPU) |
| `EXTRA` | — | — | — | extra flags, e.g. `--reset_critics` or `--lr_d 1e-5` |

Slab depth is set per organ inside the code (liver 28, spine 28, brain 18 —
paper Table III). Brain hyperparameters are untested beyond a one-step smoke
run; watch its first health check closely.

Other `train.py` flags and their defaults (run `python train.py --help`):

| flag | default | note |
|---|---|---|
| `--lr_g / --lr_d / --lr_e` | 2e-5 / 2e-5 / 2e-6 | RMSprop learning rates |
| `--n_critic` | 2 | critic updates per generator update |
| `--gp` | 10 | gradient-penalty weight |
| `--gp_every` | 1 | **must stay 1** (every 4th step → critic diverged in 55 steps) |
| `--gp_all` | 1 | penalise all three critics, not only D_vol |
| `--adv_norm` | 1 | divide adversarial term by its running mean magnitude |
| `--reset_critics` | off | resume G/E but re-initialise the critics |
| `--ckpt_every` | 2 | epochs between `_latest.pt` saves |
| `--archive_every` | 50 | epochs between permanent `_epochN.pt` snapshots |
| `--max_hours` | 0 | stop and save after this many hours (0 = no limit) |
| `--cpu` | off | force CPU even when a GPU exists |

### Why ALPHA = 3 with `adv_norm`

The paper's generator loss is `−E[D(fake)] + α·L_recon` and α is never
published. A WGAN critic's output has no fixed scale and grows as the critic
sharpens (≈1 at epoch 0, ≈90 by epoch 50 on the laptop run), so any fixed α
eventually lets the adversarial term drown reconstruction — held-out MAE
went *backwards* between epochs 22 and 50. Dividing the adversarial term by
its running mean keeps it at unit scale; α = 3 then gives ≈ 4:1 in favour of
reconstruction.

## Reading the log

```
[00:54:13] ep 58/400 step 5225 | d -295.127 adv +156.716 dist 0.3930 sim 0.8222 cont 0.0225 sd 0.483 | 1.50h elapsed, ~3.4h left
```

(a real line from the laptop run; on a GPU a `gpu x.xGB` field also appears)

| field | meaning | healthy |
|---|---|---|
| `d` | critic loss (negative Wasserstein estimate + penalty) | stays bounded; should not grow without limit |
| `adv` | generator's adversarial term (raw, before normalisation) | — |
| `dist` | L1 reconstruction, held in [−1,1] units | **falls** over epochs |
| `sim` | 1 − SSIM of reconstruction | **falls** (1.0 = no similarity) |
| `cont` | inter-slice continuity mismatch | small |
| `sd` | std of generated volumes | stays well above 0.05 (near 0 = mode collapse) |
| `gpu` | peak GPU memory so far | below the card's memory |

## Health checks — `CHECK_HEALTH.bat liver adam`

Safe while training runs (second argument `adam`, `rmsprop` or a run
folder; paths below are relative to that run). Every `[val]` line in the
log also reports held-out ssim_fg, to be compared with the
mean-training-volume baseline printed at the start. Runs two scripts:

- **`plot_progress.py`** → `runs/liver/liver_progress.png` (six loss curves)
  and PASS/BAD on: critic bounded (|d| < 50), L_dist falling, L_sim falling,
  no mode collapse.
- **`check_progress.py`** → reconstructs 6 **held-out** validation volumes
  with the latest checkpoint and with the newest `_epochN.pt` archive, and
  reports MAE and sample diversity for both, plus
  `runs/liver/progress_check.png` (real vs reconstruction vs samples).

The second is the more trustworthy signal: falling held-out MAE with healthy
diversity means the model is learning, whatever the critic's scale.

**If things go wrong** (try in order, each as a resume): lower `--lr_d 1e-5`;
then `--n_critic 1`; if the critic has run away, `--reset_critics`. Write
each change and its reason into `TRAINING_JOURNAL.md`.

## Files

| file | purpose |
|---|---|
| `train.py` | training loop; networks/losses come from `../model` |
| `START_TRAINING_LIVER.bat`, `_SPINE.bat`, `_BRAIN.bat` | launchers with auto-resume and auto-restart; optimiser as argument |
| `START_TRAINING_ALL.bat` | the four r2 runs (liver, brain × Adam, RMSprop) |
| `SMOKE_TEST.bat` | quick pre-flight run (and resume) into `../runs/_smoke_test` |
| `CHECK_HEALTH.bat` | runs both monitoring scripts |
| `plot_progress.py`, `check_progress.py` | monitoring |
| `TRAINING_JOURNAL.md` | append-only log of every run, diagnosis and change |
