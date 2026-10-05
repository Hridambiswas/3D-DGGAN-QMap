# Hardware and measured compute

## Machine

| | |
|---|---|
| GPU | NVIDIA RTX A2000, 12 GB, 70 W |
| RAM | 31.7 GB |
| OS | Windows 11 Education |
| Python / PyTorch | 3.13.5 / 2.14.1 + CUDA 12.6 |
| NumPy / SciPy / Matplotlib | 2.5.3 / 1.18.1 / 3.11.2 |

## Training (from the run logs)

| run | volumes | steps | wall time | notes |
|---|---:|---:|---:|---|
| laptop liver (v0) | 140 (after 28-volume trials) | 5,218 | 2026-09-16 to 09-18 | CPU (i7-1255U), stopped at epoch 58 |
| v1 liver / spine / brain | 140 / 128 / 105 | 14.0k / 12.8k / 10.4k | 13.4 / 13.0 / 11.3 h | three runs sharing the GPU, ~920 steps/h each |
| r2 liver Adam / RMSprop | 783 | 78.0k each | 45.4 h each | four runs sharing the GPU until brain finished, ~1,720 steps/h |
| r2 brain Adam / RMSprop | 105 | 10.4k each | 10.6 h each | ~980 steps/h with four runs |
| r2 spine Adam | 600 | 37.5k planned | in progress | 250 epochs |
| r2 brain RMSprop, half | 52 | 5.2k planned | in progress | for Q\*-G |

A single run alone reaches ~3,650 steps/h; three in parallel ~2,760 steps/h
in total, so running concurrently costs about a quarter of the throughput
and is worth it only to keep several organs moving at once. Peak GPU memory
per run is 1.1–1.3 GB at batch 4.

## Evaluation and Q\* studies

| stage | measured time |
|---|---|
| held-out evaluation, one liver run (10 checkpoints, 83 + 48 volumes) | 4–5 min |
| native crop extraction, 90 organs from the zip | 4.2 min |
| Q\* calibration, one liver subject (49 volumes at τ = 0 and τ = 3 mm) | 1.5–3.5 min (with other jobs on the GPU) |
| Q\* calibration, 30 liver subjects | 53 min |
| noise-ceiling study, 90 organs | a few minutes |
| Q\*-G, liver, 83 unseen patients in three folds | ~20 min |

Labelling connected clusters runs on the CPU (SciPy) and is a large share of
the Q\* study time; everything else runs on the GPU.
