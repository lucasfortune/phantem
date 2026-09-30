# PhantEM run 6: pre-registration

This folder freezes the analysis plan, the expectations and the code of run 6, the canonical result
set of the PhantEM manuscript revision. It was committed and pushed **before any run-6 behavioral
number was computed**. The commit's timestamp on GitHub is the pre-registration timestamp. One
exception is stated in the plan itself: run 6a (the kernel-fix-only re-score, plan §2a and X1) was
scored before the freeze and is reported as observed, not as a confirmed expectation.

## Contents

| Path | What |
|---|---|
| `plan/RUN6_PLAN.md` | The frozen plan: arms, reference ranges, scoring, statistics, expectations X1–X11, decisions |
| `plan/ADDENDUM_heldout_run6.md` | The locked addendum for the new held-out volumes (COSEM-hela-2, CZ-DRG-1, CZ-DRG-2): inputs, arm assignments, tests, expectations H1–H8 and D1–D8 |
| `code/` | Every run-6 script: arms, reference ranges, T1 scoring, statistics, held-out part C, the workstation ML drivers, part B for the DRG runs, the workstation brief |
| `selftest_logs/` | Self-test outputs of the code above, run before the freeze. They include reproductions of earlier results (run 5 part C, the run-2 ranking statistics) |
| `frozen_inputs/configs/` | Frozen structure configs and deployed noise amplitudes, per volume |
| `frozen_inputs/noise_models/` | Fitted noise-model sidecars, per volume (development sidecars after the axial-kernel fix) |
| `frozen_inputs/provenance/` | Evaluation windows, noise-crop locations and label provenance of the held-out volumes |
| `frozen_inputs/MANIFEST.sha256` | SHA-256 of every frozen data file (tomograms, labels, noise crops, run-5 half windows). The source data are public (CryoET Data Portal, OpenOrganelle); the manifest identifies the exact derived crops |

## Notes

- The renderer and noise fitter used by run 6 are `renderer_code/` of this repository at this commit
  (it includes the axial-kernel fix, `spectral_noise.axial_kernel_acf`).
- Paths inside `code/` refer to the layout of the development repository (`workstation_package/`,
  `held_out_*/`, `run6/`). `volumes.py` is the single place that maps volume names to files.
- `code/dependencies/` holds the unchanged earlier-run modules the run-6 code imports:
  `ws_common.py` (residual statistics and the frozen pass/fail criterion), `ws_t1.py` (classical
  denoisers), `ws_render_stacks.py` (run-2 stack renderer, used by run 6a), `run5_partC_rank.py`
  (PSNR and FSC-AUC), `ws_run5_verify.py` (run-5 registration helpers, used by A12).
- Volume names: code identifiers differ from the paper names; the mapping is
  `volumes.PAPER_NAME` (e.g. `Brno` = CZ-C.rein, `10456` = CZ-HEK293T, `36185` = CZ-DRG-1).
- The labels in the plan (A and B: review points this run responds to; N: findings of our own check
  of code and data) are defined in its section "Labels used in this plan". The folder is
  self-contained.
- After this commit the plan and addendum do not change. Any deviation is recorded as a dated
  amendment in this folder, written before the affected numbers exist.
