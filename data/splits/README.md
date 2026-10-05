# splits — exactly what each published run trained on

Each file is the `<organ>_split.json` written by `training/train.py` at the
run's first launch: the data folder, the `--limit` used, and the sorted list
of training subject ids. `train.py` refuses to resume a run whose training
list would change, so these lists are exact.

| file | run | trained on | never trained on |
|---|---|---|---|
| `r2_liver_adam.json` | r2 liver, Adam | all 783 | the 83 held-out livers |
| `r2_liver_rmsprop.json` | r2 liver, RMSprop | all 783 | the 83 held-out livers |
| `r2_brain_adam.json` | r2 brain, Adam | all 105 | the 11 held-out brains |
| `r2_brain_rmsprop.json` | r2 brain, RMSprop | all 105 | the 11 held-out brains |

The first runs (v1) predate the split record: they trained on the first 140
(liver), 128 (spine) and 105 (brain) volumes in sorted order of
`data/<organ>/train`. Later runs (spine, half-data brain) add their files
here when they finish.
