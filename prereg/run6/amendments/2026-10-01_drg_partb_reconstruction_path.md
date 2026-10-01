# 2026-10-01: part B reconstruction path for CZ-DRG-1 and CZ-DRG-2

Written before any part B number of the real reconstructions exists (no gate value, no half-dose
amplitude, no part C score). It changes how the DRG half-volumes are produced. It does not change
the required outputs, the validity gates, the half-dose rule, part C or any statistic.

## Why

The frozen call (`code/partb/reconstruct_drg.sh`: AreTomo3 2.2.2, movie input, `-SplitSum 1`)
aborts on both DRG runs. All movies are motion-corrected; the crash comes at the hand-off from
the movie path to tilt-series alignment (cuFFT `CUFFT_INVALID_SIZE` on the first inverse plan;
with `-SplitSum 0` a segmentation fault). On a 12-tilt subset of one run, diagnostics on the
workstation ruled out the CUDA library version, the tilt-axis value, binning, volume thickness,
CTF correction and tilt count, and the current AreTomo3 release is the installed build. No
motion-corrected sums are left on disk by the failed run. Starting AreTomo3 from a summed tilt
series (`-Cmd 1`) works. The even/odd split (`-SplitSum`) exists only in the failing movie path.

## The path used instead

1. For each tilt, the 5 gain-corrected fractions are summed without drift correction into three
   tilt series: full (all 5), EVN (fractions 1, 3, 5, counting from 1) and ODD (fractions 2, 4).
   This is the same 3/2 split `-SplitSum` gives for 5 fractions; EVN is the 3-fraction half,
   which `verify_drg.py` identifies as half A from its lower noise level, as before.
2. AreTomo3 `-Cmd 1` on the full series: one alignment (`.aln`), one CTF estimate, and the full
   volume, with the frozen settings otherwise (pixel 5.145 A, 200 kV, Cs 2.7, tilt axis -89.29,
   `-TiltCor 0`, `-AtBin 4`, `-VolZ 1000`, `-Wbp 1`, `-CorrCTF 1`).
3. EVN and ODD are reconstructed with `-Cmd 2` from the full series' alignment and CTF estimate,
   without re-estimating either.
4. `-FlipVol 1` crashes in this path; the volumes are transposed afterwards to the deposited z, y, x
   order. `verify_drg.py` registers the grids over axis orders and flips in any case.

Validated on the 12-tilt subset (diagnostic only, not used for any result): all three volumes are
1024 x 1024 x 250 at 20.58 A; the alignment file is byte-identical for the three; the EVN and ODD
logs show no CTF estimation and no re-alignment.

## Differences from the frozen recipe

- **No drift correction within a tilt.** Each tilt is 5 fractions with about 1 e/A^2 in total.
  Residual drift of a few raw pixels (5.145 A each) is far below the 20.58 A output voxel, and the
  interleaved split gives both halves the same exposure to it.
- **No dose weighting.** The frozen call dose-weighted the motion-corrected frames (`-FmDose`).
  Within a tilt of about 1 e/A^2, weighting has no effect at the output resolution (the critical
  exposure at 20 A is tens of e/A^2). All three volumes are treated identically.
- **The even/odd split is done by our script**, on fractions, instead of by AreTomo3.
- **One gate loses its power.** With plain sums and linear weighted back-projection, half A plus
  half B equals the full reconstruction by construction, so gate 2 ((A + B) vs full, r >= 0.95)
  passes trivially and is reported as not informative. The drift gate, the FSC gate (independent
  noise between halves) and the bridge gate (agreement with the deposited tomogram) keep their
  meaning and still stop part C if they fail.

The workstation scripts for this path and their logs are shipped with the deliverables and
published with the results.
