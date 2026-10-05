# paper — the manuscript, its review, and the revision

| folder | contents |
|---|---|
| [`manuscript/`](manuscript) | the draft the revision starts from (PDF, 21 pages) |
| [`notes/`](notes) | what the draft claims, section by section, and where it contradicts itself |
| [`revision/`](revision) | the revised manuscript for IEEE JBHI: LaTeX (IEEEtran), generated tables and numbers, figures |
| [`revision/CHANGES.md`](revision/CHANGES.md) | every change from the draft to the revision, with the evidence for it |

The review that drove the revision is [`qstar/FINDINGS.md`](../qstar/FINDINGS.md);
the measurements behind each change are in [`system/decisions/`](../system/decisions).

## Target

IEEE Journal of Biomedical and Health Informatics, which published the base
method (3D-DGGAN, 2024). The revision addresses what would sink the draft
there: a calibration claim the method did not meet, single-subject
evaluation, no demonstration on real synthesis output, and text that
contradicted the code.

## Building the revision

```bat
cd paper\revision
..\..\.venv\Scripts\python make_tables.py      :: tables/*.tex and numbers.tex from the result files
tectonic -X compile main.tex                   :: or: pdflatex, bibtex, pdflatex, pdflatex
```

`make_tables.py` is the only way a number enters the results: every table and
every number quoted in the text is generated from the result files.
