# 2026-10-01: intensity-scale error in the supervised deployment test (A8) and the 3-D test (A12)

No rule in the plan changes: arms, seeds, training budget, scoring and expectation X11 stay as
frozen. This note corrects code that could not carry out the planned experiment, and fixes the one
new choice before the corrected run.

## What happened

The frozen `ws6_a8_a12.py` trained supervised networks on the half-dose synthetic pairs of
CZ-HEK293T and applied them to the real half A. The synthetic pairs are at the intensity scale of
the deposited tomogram (standard deviation about 0.7). The real half-volumes are stored at the
scale of our own reconstruction (about 1.6e-5). The script applied the networks without mapping
one scale onto the other, so the networks received an almost constant input.

The first run therefore produced, for every training arm (pair, white, empirical, all four swap
donors, three seeds each), a PSNR between -58 and -69 dB against half B and an output uncorrelated
with it (Fourier-shell measure about 0; no denoising gives 21.39 dB). These numbers are reported
as shipped. They contain no information about which training pair transfers better, so the
comparison of X11 has not been made yet.

The real side of the 3-D Noise2Noise test (A12) shows the same symptom (-28.8 dB, uncorrelated
output). Its synthetic side is valid.

## The fix, stated before the corrected run

- **A8.** The real half A is mapped by an affine transform onto the mean and standard deviation of
  the network's own training input (the noisy synthetic volume of that arm and seed). The network
  output is mapped back with the inverse of the same transform and scored against half B as
  before. Half B is not used for the map. Output file `a8_10456_v2.json`; the first output is kept.
  Verified with a linear stand-in denoiser: the mapped route reproduces the direct result.
- **A12, real side.** The cause is not yet established. A statistics-only diagnostic (no training,
  no score) compares the training volumes with the window halves. The repair is limited to
  bringing training and application data to the same intensity units, and is reported together
  with the diagnostic.

Files: `2026-10-01_a8_scale_fix/ws6_a8_a12.py` (fixed), `ws6_a8_a12.py.diff` (against the frozen
`code/ws6_a8_a12.py`).

SHA-256: eeb15d603821c341fd252306a2828ced426e09737d04f744e1cadf41e1984ff3  ws6_a8_a12.py
