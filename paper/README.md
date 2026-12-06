# paper: tables, numbers and figures from the result files

Nothing in the manuscript's results is typed by hand. Every table and every
number quoted in the text is generated from the result files by the scripts
here, so the numbers can be checked against the code and the results.

| folder | contents |
|---|---|
| [`revision/`](revision) | `make_tables.py` (main tables and `numbers.tex`), `make_supplementary.py` (supplementary tables), the generated `tables/*.tex`, and the summary figures |
| [`full/`](full) | `make_figures.py`, which draws every figure (including the 3D renderings) into `full/figures/` |
| [`notes/`](notes) | what the original draft claimed, section by section, and where it disagreed with the code |

## Rebuilding

```bat
cd paper\revision
..\..\.venv\Scripts\python make_tables.py          :: tables/*.tex and numbers.tex
..\..\.venv\Scripts\python make_supplementary.py   :: tables/supp_*.tex
cd ..\..
.venv\Scripts\python paper\full\make_figures.py      :: every figure
```

The review that drove the changes from the draft is
[`qstar/FINDINGS.md`](../qstar/FINDINGS.md); the measurements behind each
decision are in [`system/decisions/`](../system/decisions).
