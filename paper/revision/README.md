# The revised manuscript (IEEE JBHI)

| file | content |
|---|---|
| `main.tex` | IEEEtran journal document |
| `sections/00_abstract.tex` … `07_conclusion.tex` | one file per section |
| `figures/pipeline.tex` | the method figure (TikZ) |
| `figures/*.pdf` | result figures, written by `graphs/scripts/*.py` |
| `tables/*.tex` | result tables, written by `make_tables.py` |
| `numbers.tex` | every number quoted in the text, written by `make_tables.py` |
| `references.bib` | bibliography |
| `make_tables.py` | builds tables and numbers from the result files |
| `CHANGES.md` | every change from the draft, with its evidence |

Nothing in the results is typed by hand. To rebuild after new results:

```bat
..\..\.venv\Scripts\python ..\..\qstar\summarize_native.py
..\..\.venv\Scripts\python make_tables.py
tectonic -X compile main.tex
```

Tectonic (XeTeX) builds use the Times clone TeX Gyre Termes; pdfLaTeX
(Overleaf, IEEE) uses Times.
