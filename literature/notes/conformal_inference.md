# Conformal inference

| work | contribution used here |
|---|---|
| Vovk, Gammerman, Shafer, *Algorithmic Learning in a Random World*, Springer 2005 | conformal prediction: finite-sample validity from exchangeability alone |
| Lei, G'Sell, Rinaldo, Tibshirani, Wasserman, JASA 113(523), 2018 | split conformal inference: fit on one part of the data, calibrate on another |
| Bates, Candès, Lei, Romano, Sesia, Ann. Stat. 51(1), 2023 | conformal p-values for outlier testing with error control |
| Angelopoulos & Bates, Found. Trends ML 16(4), 2023 | accessible introduction |

**How Q\*-G uses it.** The units are whole patients the generator never saw.
A context model of the generator's normal error is *fitted* on one set; the
largest cluster each test forms on a second, *calibration* set gives the
extent threshold as an order statistic; a new patient then reports a false
cluster with probability at most α, provided it is exchangeable with the
calibration patients. Nothing about the generator's error distribution or the
quality of the context model is assumed; a poor model costs power, not
validity. With few unseen patients, the three roles (fit, calibrate, test)
rotate over three folds so every patient is tested once.

**Requirement.** At least ⌈1/α⌉ − 1 = 19 calibration patients for α = 0.05.
This is why a brain generator was retrained on half the brains: with all 105
used for training, only 11 brains remain unseen.
