# 2026-10-01: DRG part B gate failures, one correction attempt and a stop rule

Written after the first part B gate values of the DRG runs and before any part C number, any
half-dose amplitude in use, or any re-reconstruction. Gates, thresholds and part C are unchanged.

## What happened

With the reconstruction path of `2026-10-01_drg_partb_reconstruction_path.md`, both runs
reconstruct at the frozen geometry, and both fail the frozen gates (`code/partb/verify_drg.py`):

| Run | drift (<= 0.02 px/slice) | FSC top shells (< 0.1) | (A + B) vs full (>= 0.95) | bridge (>= 0.5) |
|---|---|---|---|---|
| 36185 | 0.455 fail | 0.144 fail | 0.996 (trivial on this path) | 0.193 fail |
| 36176 | 0.040 fail | 0.297 fail | 0.996 (trivial on this path) | 0.507 pass |

The drift and bridge values have the signature of the first submission's held-out reconstruction
(Supplement S11 of the manuscript): the fresh alignment starts from the raw tilt angles, while the
deposited tomogram was reconstructed with refined angles, so the two volumes are rotated about the
tilt axis. The FSC failure has two candidate causes. One is geometric (the work window is placed
through the registration to the deposited grid). The other is fixed-pattern detector noise: the
path sums fractions without drift correction, so any pattern fixed on the detector is identical in
both halves.

## Rule, fixed before acting

1. **Diagnostic first.** For 3 to 4 tilts of each run, the 2-D Fourier ring correlation between the
   EVN and ODD summed tilt images is computed in a region of empty ice, before reconstruction. If it
   stays clearly above zero at high frequency, the halves share fixed-pattern noise, the FSC gate
   cannot be met on this path, and DRG part C is **not run** for that run. No further change to the
   reconstruction method is made in this revision.
2. **Otherwise, exactly one geometry correction per run.** The rotation about the tilt axis between
   our full reconstruction and the deposited tomogram is measured by slice tracking, as for the
   first submission's held-out volume. The run is reconstructed once more on the same path with
   that tilt offset, and the frozen gates are rerun unchanged.
3. **Stop rule.** A run that fails any gate after this one correction does not enter part C. The
   pooled held-out test then uses the remaining volumes and says so (addendum §4.2). There is no
   second attempt.

All gate values of both attempts are reported, whichever way they come out.
