# 006 — Slabs and slices along the axial axis

**Context.** The slab critic, the slice critic, the SSIM term and the
continuity term all take slices along one array axis. The first runs used
axis 0, on the assumption that axis 0 was superior–inferior.

**Evidence.** The arrays are TotalSegmentator RAS with no transpose: spine
extent is 92 / 117 / 304 mm along axes 0 / 1 / 2, so axis 2 is
inferior–superior and axis 0 is left–right. The first runs therefore judged
**sagittal** slabs and slices (training journal, 2026-10-02). The dataset
README had said "axis 0 = axial"; it was wrong.

**Decision.** `--slice_axis 2` (`AXIAL_AXIS`) for every new run. The axis is
stored in each checkpoint, and `train.py` refuses to resume a run with a
different axis; legacy runs resume only with `--slice_axis 0`.

**Consequence.** All round-r2 runs are axial. Together with more data and
held-out model selection, the liver generator's held-out SSIM rose from
0.143 (first run) to 0.225.
