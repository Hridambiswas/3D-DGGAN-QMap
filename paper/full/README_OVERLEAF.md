# Overleaf project: full paper (extended version, no page limit)

Calibrated, Alignment-Tolerant Voxel-Wise Quality Maps for Localizing
Failures in 3D Medical Image Synthesis: Extended Version
(Bandyopadhyay, Biswas, Singh).

The same study as the JBHI submission, with every figure and table and no
page limit: 34 figures (3D renderings of the organs, the anomaly sets, the
generators' reconstructions and MAISI's labels and outputs; CT planes; the
corruption model, lesions and structural failures; null maps; the
displacement field; and every graph of the calibration, detection, generator
and Q*-G studies) and 16 tables, including everything that the journal
version moves to its supplementary material. Same IEEE journal template
(IEEEtran class, two columns).

## Open it on Overleaf

1. Overleaf -> New Project -> Upload Project -> select this zip.
2. Menu -> Compiler: pdfLaTeX (the default). TeX Live 2023 or later.
3. Main document: `main.tex`.

## Files

| file | contents |
|---|---|
| `main.tex` | title, authors, float settings, one `\input` per section |
| `sections/` | the paper's sections; `08_appendix.tex` holds the constants and per-lesion detection tables |
| `figures/` | every figure as PDF, plus the TikZ pipeline diagram |
| `numbers.tex`, `tables/` | every number and table, generated from the result files |
| `references.bib` | references, each checked against Crossref, Semantic Scholar, OpenAlex or arXiv |

The figures are produced by `paper/full/make_figures.py` and the numbers and
tables by `paper/revision/make_tables.py` and `make_supplementary.py`, in the
GitHub repository (Hridambiswas/3D-DGGAN-QMap). Edit the text in `sections/`
freely, but change a number or a figure by regenerating it, not by hand.

This version is for the authors' use and for a later extended or preprint
version. Do not submit it to JBHI: the journal's limit is 14 pages including
supplementary material, which is what the other Overleaf project holds.
