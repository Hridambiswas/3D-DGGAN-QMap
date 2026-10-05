# 008 — The training set is recorded and enforced

**Context.** `--limit N` trains on the first N sorted volumes. Q\*-G needs
patients the generator never saw, and any "held-out" claim depends on knowing
exactly what was trained on.

**Evidence.** The first Q\*-G script defined unseen patients as
`train[trained_on:]`; for a run trained with `--limit 0` (all volumes) that
expression counted every training volume as unseen.

**Decision.** `train.py` writes `<organ>_split.json` with the exact list of
training subject ids at a run's first launch and refuses to resume if the
list would change. `study_generator.py` reads that file. Settings refusals
exit with code 2, which the launchers treat as final instead of retrying.

**Consequence.** Every published run has its training list in
`data/splits/`; the unseen patients of each Q\*-G study are exactly the
complement.
