# J-BHI submission checklist

Requirements from the journal's *Prepare and Submit Your Manuscript* page
(<https://www.embs.org/jbhi/prepare-and-submit-your-manuscript/>), checked
against `main.pdf` and `supplementary.pdf`.

| requirement | status |
|---|---|
| Regular paper ≤ 14 pages **including** supplementary material | main 11 + supplement 4 = 15: cut one page (see below) |
| Over-length charges | pages 9–10 at $250 each, 11 and above at $350 each (mandatory); pages 1–8 voluntary at $110 |
| Abstract ≤ 250 words; no abbreviations, footnotes, references or equations; objective, methods, results, conclusion, one-sentence significance | done (245 words, structured) |
| IEEE reference style, numbered in brackets | done (IEEEtran) |
| Public data cited with source | done (TotalSegmentator, CC BY 4.0, cited; ethics sentence in Sec. IV-A) |
| Cover letter: innovation, significance, originality | draft in `cover_letter.md`; fill names, funding, reviewers |
| Figures embedded in the text, legible | done; all vector PDF except the CT example (raster by nature) |
| Authors, affiliations, ORCID, corresponding author | **open**: `main.tex` still has placeholders |
| Funding and conflict-of-interest statements | **open** |
| Code and data availability | **open**: the repository is private; make it public or give reviewers access, and add the link |

## Content still running

- Spine generator, round r2 (Adam, 600 volumes, 250 epochs): its row in the
  generator table and its Q\*-G column fill in automatically
  (`make_tables.py`) once `results/r2/spine_adam` and
  `qstar/results/generator/r2_spine_adam.json` exist.

## Cutting one page

In order of least loss:

1. Fig. 6 (Q\*-G curves): its numbers are in Table VIII; the figure stays in
   the repository.
2. Fig. 5 (held-out SSIM by epoch): the table carries the selected scores.
3. Table III (voxel-level exceedance) to the supplement, keeping its two
   numbers in the text.

## Before submitting

- Read the compiled PDF end to end; every number is generated, so check
  that the text's claims still match them (`numbers.tex`).
- Consider a generator-agnostic title: the method does not depend on
  3D-DGGAN.
- Run a language edit.
