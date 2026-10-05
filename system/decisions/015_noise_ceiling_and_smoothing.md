# 015 — Pre-smooth at 2 mm when the reference is a real scan

**Context.** A generator can reproduce a scan's anatomy, never its noise
realization. Raw local SSIM against a real scan partly measures noise
agreement.

**Evidence** (`qstar/study_noise.py`, 30 organs each): two independent noise
realizations of the same anatomy, with each scan's own noise level, score a
median local SSIM of

| organ | noise (HU) | raw Q | after 2 mm smoothing |
|---|---:|---:|---:|
| liver | 18 | 0.21 | 0.96 |
| spine | 58 | 0.56 | 0.99 |
| brain | 12 | 0.34 | 0.98 |

An anatomically perfect generator would therefore score 0.21 against a real
liver scan.

**Decision.** Q\*-G smooths both volumes at 2 mm before computing its
statistics. The controlled studies (Q\* proper) compare a reference with
corrupted copies of itself, which share the reference's noise, so they do
not need it.

**Consequence.** The noise ceiling is reported as a measured result, which
replaces an unsaved probe ("0.72") quoted in an earlier review.
