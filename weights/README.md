# weights — best held-out checkpoint of each round-r2 run

Each file holds the generator `G` and encoder `E` (the raw or EMA weights,
whichever scored better on held-out data) plus `arch`, `slice_axis`,
`epoch`, `step`, the validation scores and the ids of the validation volumes.

| file | organ | optimiser | epoch | held-out SSIM | in-body MAE |
|---|---|---|---:|---:|---:|
| `r2_liver_adam_best.pt` | liver | Adam | 172 | 0.225 | 57 HU |
| `r2_liver_rmsprop_best.pt` | liver | RMSprop | 262 | 0.207 | 58 HU |
| `r2_brain_adam_best.pt` | brain (CT) | Adam | 327 | 0.401 | 18 HU |
| `r2_brain_rmsprop_best.pt` | brain (CT) | RMSprop | 400 | 0.407 | 17 HU |

```python
import sys; sys.path.insert(0, "model")
import torch
from dggan3d import load_generator, data_guided_sample
G, E, meta = load_generator("weights/r2_liver_adam_best.pt", "cuda")
x = torch.from_numpy(volume)[None, None].cuda() * 2 - 1    # 128³ in [0,1] -> [-1,1]
recon = G(E(x))                    # reconstruction, as scored above
sample = data_guided_sample(G, E, x)   # how this model generates
```

Full training states (critics and optimisers, 171–233 MB) and the 50-epoch
archives are not published: GitHub limits files to 100 MB, and the best
checkpoint is the one to use. They are kept with the training package.
