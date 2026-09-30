# Run 6 plan: corrected canonical scoring + controls requested in review

**Status: FROZEN (Lucas, 2026-09-30).** Publicly timestamped in the `prereg/run6/` folder of the
phantem GitHub repository (§9) **before any run-6 behavioral number was computed** (run 6a excepted,
see X1). From here on the plan does not change. Deviations are recorded as dated amendments at the end, made before the affected numbers
exist, as in run 5.

Background: the first manuscript version received a supervisor review and an independent review,
and we checked the code and data against the manuscript ourselves. This run responds to both. The
labels used below are defined in the next section; this document is self-contained. This run replaces run 2 as the
canonical result set. Runs 2–5 remain on record as the history.

---

## Labels used in this plan

**A / B: review points this run responds to.**

| Label | Review point |
|---|---|
| A1.3 | Structural negative controls: pairs with deliberately wrong structure but the same noise |
| A1.4 | Direct structural measurement on the held-out volume (half A × half B cross-spectrum) |
| A1.5 | Per-class texture statistics in homogeneous regions, real vs render |
| A2.1 | Cross-volume noise swap control (another volume's fitted model on this volume's phantom) |
| A2.2 / A2.3 | Report in-plane-only rejections; flag statistics on which white noise already passes ("no power") |
| A3 | Empirical, non-parametric noise baseline |
| A4 | Per-component ablation of the noise model |
| A5 | Reference-range ("envelope") definition from comparable real regions, with uncertainty |
| A6 | Signed gaps (direction of each mismatch) |
| A7.2 | A FIB-SEM held-out volume |
| A8 | Deployment direction: supervised training on the pair, tested on real data |
| A9 | Origin of the axial noise correlation in FIB-SEM |
| A10 | Untested noise-model assumptions: marginals, signal dependence, stationarity |
| A12 | A 3-D denoiser in the panel |
| A13 | ML-tier coverage (all volumes) and seeds |
| A14 | Harm metric of the corruption suite (C2): boundary-concentrated errors |
| A15 | Design and reporting of the background-purity test (C1) |
| B1 | Statistics of the development-volume ranking comparison (the 180 pairwise comparisons are not independent) |
| B2 | Exact p-value for the held-out Kendall τ |
| B3 | Chance level for ranking concordance |
| B4 | Seeds and noise realisations |
| B5 | Uncertainty of the reference ranges |

**N: findings of our own check of code and data against the manuscript.**

| Label | Finding |
|---|---|
| N1 | Axial kernel mismatch: the fitter modelled the short-range axial term with a continuous Gaussian autocorrelation, the generators use a sampled, truncated kernel; for small kernel widths the rendered lag-1 term was too weak. Fixed before this run |
| N3 | The manuscript's description of the fit differs from the code (a mean, not a median, periodogram is the spectral target; there is no bound-rejection step), and several fitted parameters sit at their bounds (anisotropy strength B = 1000 in 4 of the 7 existing fits) |
| N4 | Three background crops were relabelled from clean to contaminated after the purity test's own call |
| N7 | Corruption-suite detections with a score of exactly 2.0 are produced by the class-inclusion cutoff, not by the corruption |
| N9 | The workbench's texture-match and mean-offset values for the frozen configs were never recorded |
| N12 | structN2V mask axis: CAREamics "horizontal" blanks neighbours along x. The fitted anisotropy angle is a Fourier-space direction, so an angle near 0 means correlation along y. Four volumes had been set to "horizontal" (crossing the correlation) |

**X, H, D:** expectations (§8 here; H and D in the held-out addendum). **T1–T3, C1–C3:** the validation
tests of the manuscript (T1 residual statistics, T2 training transfer, T3 ranking transfer).

## 1. Purpose

One scoring run that:

1. **Re-scores the corrected model.** The axial kernel fix (N1) changes the deployed noise of
   macrophage2, jurkat1 and (negligibly) C.eleg. Everything is re-rendered and re-scored so that
   one consistent set of numbers exists.
2. **Adds the controls a reviewer will ask for** (A1.3, A2.1, A3, A4). Each tests whether a
   specific part of the generator does the work the paper says it does.
3. **Fixes the reference range** (A5). The real-vs-real envelope becomes two regions of the real
   stack with comparable content, with an uncertainty. The original envelope is reported
   alongside, labelled as the original criterion.
4. **Reports what the review asked for:** signed gaps (A6), in-plane-only rejection and
   no-power flags (A2.2/2.3), seeds for every tier (A13, B4), and statistics that do not
   assume independence (B1–B3, B5).
5. **Extends the ML tier to all six development volumes** (A13), adds one 3-D denoiser (A12),
   and runs the supervised deployment test on the held-out volume (A8).

## 2. What is fixed (not touched in this run)

- **Noise model form:** v4, with the kernel fix. Sidecars are as of 2026-09-29: macrophage2,
  jurkat1 and C.eleg refit (axial only); the other four are unchanged. No further refits.
- **Structure:** `configs_final` (the frozen set) for the six development volumes and
  `25jul29a_config_frozen.json` for the held-out volume. No retune.
- **Deployment amplitude:** the frozen floor-matched sd per volume, unchanged. Every noise arm
  below is deployed at that same sd by the same floor rule.
- **Evaluation windows:** unchanged (`ws_common.VOLUMES`; held-out = whole working volume).
- **Criterion constants:** amplitude ≤ 0.2 log₂ fixed; band ≤ max(2 × envelope, 0.2);
  axial ≤ max(0.05, envelope). The constants do not move. Only the envelope's *definition* changes
  (§4), and both envelope versions are reported.
- **Classical panel:** median 3×3, Gaussian σ = 1, NLM (per-slice σ estimate), BM3D.
- **ML budget:** 30 epochs, 64² patches, batch 64 (as in runs 2–5); struct mask axis as in
  `ws_common`.

## 2a. Run 6a: kernel fix only (attribution re-score)

Before anything else in this plan runs, the run-2 protocol is repeated **verbatim** with exactly
one change: the kernel-fixed noise sidecars (macrophage2, jurkat1, C.eleg). The following are all
unchanged:
- windows, and the original envelope (crop vs full window);
- the frozen criterion;
- denoiser panel, noise seed, ML subset (macrophage2, Brno, jurkat1), training seed 42 and budget;
- the T3 ranking analysis (`analysis_ranking.py`).

The other volumes' sidecars are bit-identical, so their run-2 renders and scores carry over
unchanged. Scope:
- T1 classical + BM3D re-scored on the three changed volumes;
- the ML home-domain (synth-trained) models retrained for macrophage2 and jurkat1 (4 trainings);
  the real-trained models are re-scored on the new pairs, not retrained;
- T3 recomputed.

The result is reported as "effect of the kernel fix": run 2 vs run 6a, per cell and statistic.
Every other change in this plan (arms, envelope definitions, seeds, ML coverage) is layered on top
of run 6a, so that the bug's effect can be attributed on its own.

## 3. Arms (what is rendered per volume)

Every arm uses the volume's frozen clean render unless stated otherwise. "Pair" = the corrected
v4 noise.

| Arm | Noise | Structure | Tests | Review item |
|---|---|---|---|---|
| **PAIR** | fitted v4 (fixed) | frozen | the claim | – |
| **WHITE** | white, same sd | frozen | default practice | existing control |
| **V1** | v4 with both axial terms zeroed | frozen | axial model | existing control |
| **SWAP-in** | another development volume's fitted model, *same modality*, floor-matched to this volume | frozen | does per-acquisition fitting matter | A2.1 |
| **SWAP-x** | another volume's model, *other modality*, floor-matched | frozen | generic correlated noise | A2.1 |
| **EMP** | empirical: phase-randomised 3-D spectrum of the difference stack (§3.1) | frozen | does the parametric form add anything | A3 |
| **ABL-aniso** | v4 with B = 0 (isotropic) | frozen | per-component ablation | A4 |
| **ABL-band** | v4 with band_amp = 0 | frozen | " | A4 |
| **ABL-slow** | v4 with zc_amp = 0 (short term kept) | frozen | " | A4 |
| **ABL-short** | v4 with zc2_amp = 0 (= v3) | frozen | " | A4 |
| **ABL-wk** | v4 with zc_kc = 0 (uniform slow weight, same amp) | frozen | " | A4 |
| **FLAT** | pair noise | class means only: no smooth texture, objects, membranes; PSF kept | is T1 sensitive to structure at all | A1.3 |
| **NOFEAT** | pair noise | texture kept; objects and membranes off | what discrete features contribute | A1.3 |
| **DONOR** | pair noise | another same-modality volume's label geometry, rescaled to this volume's nm/px, class means assigned by area rank from this volume's measured means | wrong structure, right intensities | A1.3 |

**Swap assignments (fixed now).**
- SWAP-in: macrophage2 ↔ jurkat1; Brno → S.pombe, S.pombe → Brno, C.eleg → Enco, Enco → C.eleg.
  (Cryo-ET pairs chosen by similar voxel scale and depth.)
- SWAP-x: macrophage2 ← Brno, jurkat1 ← S.pombe; Brno ← macrophage2, S.pombe ← jurkat1,
  C.eleg ← macrophage2, Enco ← jurkat1.
- Held-out: SWAP-in = each of the four development cryo-ET models (reported individually and as
  the median); SWAP-x = macrophage2.
- Models are applied in pixel units, as fitted (the generic-model reading). The swapped model's
  `sd` is replaced by the target's floor-matched sd.

**DONOR assignments:** macrophage2 ← jurkat1, jurkat1 ← macrophage2, Brno ← S.pombe,
S.pombe ← Brno, C.eleg ← Enco, Enco ← C.eleg. The donor labels are cropped or tiled to the
target window after rescaling.

### 3.1 Empirical baseline, specification

- **Source:** the same background crop the fit used, per-slice mean removed.
- **3-D PSD estimate:** a single periodogram over the full crop depth, with a Tukey(0.1) taper in z
  and Hann in-plane.
- **Synthesis:** the PSD is interpolated (log-linear, periodic, in cycles/voxel) onto the target
  volume's frequency grid. Gaussian white noise is filtered by √PSD in 3-D Fourier space, and the
  result is scaled by the same floor rule as the pair.
- **Keeps:** the measured in-plane spectrum including Brno's notch, anisotropy, banding lines and
  axial correlation, all in one non-parametric object.
- **Cannot do by construction:** resolve frequencies below 1/(crop size) or 1/(crop depth); the
  field is periodic; and, unlike the parametric fit, it is **not robust to static contamination**
  of the crop.
- **Pre-freeze correction (2026-09-29).** The first specification used the fit's difference stack
  with 64-slice Hann blocks. Its self-test failed: the low-band axial r came back 0.04–0.05 low,
  because the difference stack multiplies the axial spectrum by (1 − cos 2π k_z D) and suppresses
  it near k_z = 0.
- **Self-test (`run6/emp_noise.py`, passing).** Averaged over four independent crops of a known v4
  model, EMP reproduces the band powers and band axial r(1..3) within 0.011 (tolerance 0.02). The
  floor rule recovers a known sd within 0.5 %.

## 4. Envelope (reference range), new definition

- **Primary envelope E_split.** The evaluation window of the real stack is split into two
  halves. The split axis (z, y or x) is chosen **from the labels only, before scoring**: it is the
  axis whose halves have the smallest L1 distance between class-fraction vectors. Ties go to z,
  then y. Each denoiser is applied to each half, and E_split is the gap between the two halves'
  residual statistics (same `gaps()` function).
- **Secondary envelope E_bg (noise-only).** The same gap between two *clean* background crops of
  the same volume (the clean C1 purity crops; every volume has at least two). This is the pure
  regional noise variation.
- **Original envelope E_orig** (crop vs full window) is recomputed and reported as "original
  criterion".
- **Uncertainty.** The 95 % CI of E_split is a bootstrap over in-plane tiles (4 × 4 tiles per half,
  1000 resamples). The CI is reported; the verdict uses the point estimate.
- **Verdicts reported:** (i) primary = frozen constants with E_split; (ii) E_orig ("original
  criterion", comparable to the first submission); (iii) E_bg as a sensitivity row.

**Caveat stated in advance.** Halves are smaller than the full window, so statistics on them are
noisier, which biases E_split upward. The tile bootstrap quantifies this; it is not corrected for.

## 5. Scoring

### 5.1 T1, classical + BM3D (6 volumes, 4 denoisers)
- Realisations: PAIR 6 noise seeds (as in run 4); every other arm 3 seeds.
- Per cell and arm: all five statistics, **signed** log₂ ratio (pair/real) and signed Δzr1 stored
  alongside the absolute gaps; the pass/fail rule uses absolute values.
- Reported per arm: full-pass count; per-criterion pass counts; **in-plane-only** rejection
  count (amp/low/mid/high); **no-power flags** (every (cell, statistic) where WHITE lands inside
  the threshold), with pass rates recomputed excluding no-power statistics.

### 5.2 T1/T2, ML tier (all 6 development volumes, N2V + structN2V, 3 training seeds)
- Arms trained and scored: PAIR, WHITE, V1, SWAP-in, EMP (ablations and structural arms are
  classical-tier only).
- T2 reported as the transfer gap **and** gap / (PSNR_home − PSNR_input). The Brno floor rule
  (§5.4 of the manuscript) is applied as written to every volume whose input PSNR is within 1 dB
  of the best model's PSNR.
- T1 on the real-trained models as before, with signed gaps.
- 3-D N2V (CAREamics, 3-D patches 32×64×64, same epoch budget) added as one extra panel member
  for T1 and T2 on all six volumes, one seed (A12).

### 5.3 T3, ranking transfer on the development volumes
- Panel: 4 classical denoisers (+ N2V/structN2V/3-D N2V where scored), 5 residual statistics,
  6 volumes.
- Per arm: per-ranking Kendall τ (tau-b); concordant/discordant/tied pair counts.
- **Tests:**
  - Wilcoxon signed-rank on per-ranking concordance, PAIR vs each control (paired over the
    30 rankings);
  - volume-level exact sign test (n = 6);
  - bootstrap over volumes (10 000 resamples) for the concordance-rate difference.
- The binomial test over pooled comparisons is dropped.

### 5.4 Held-out volume(s) (T1, T2, T3 direct form)
- Existing volume 10456: re-run part C with arms PAIR, WHITE, V1, SWAP-in (×4 + median),
  SWAP-x, EMP, all rendered at half dose by the frozen half-dose amplitude (0.6661).
- PSNR per denoiser per side with a **tile bootstrap CI** (in-plane 4 × 4 tiles, 1000 resamples),
  and pairwise differences with CIs. Kendall τ with **exact permutation p** under the declared
  tie rule (0.1 dB). The FSC measure is reported as before.
- Additional held-out volumes (Lucas is selecting) go through the identical pipeline via a
  dated addendum written before their scoring. With ≥ 2 volumes, a pooled stratified
  permutation test of τ is the primary held-out statistic.

## 6. Additional analyses (no verdicts attached)

| Item | Analysis |
|---|---|
| A10 marginals | histogram, skew, kurtosis of difference stack vs PAIR vs EMP noise, per volume; uint8 quantisation noted for FIB-SEM |
| A10 signal dependence | local residual variance vs local mean in the real stack (FIB-SEM and cryo-ET), binned |
| A10 stationarity | fitted spectrum and floor across the ≥ 2 clean crops per volume |
| A1.4 signal PSD | half-A × half-B cross-spectrum on the held-out volume vs the blurred clean render's PSD, globally and per class mask |
| A1.5 texture | per-class block variance and in-mask spectra, real vs noisy render, eroded interiors, per volume |
| N9 workbench checks | texture-match and mean-offset values recomputed and recorded for `configs_final` |
| A14 harm metric | boundary-band damage (3 px) alongside mean voxel error; detection-vs-threshold curves for both; no new threshold is declared |
| N7 C2 artefact | detections driven by the class-inclusion cutoff (score exactly 2.0) flagged and counted separately |
| A15 / N4 purity | results under original labels and after re-inspection; correlation within contaminated crops only; per-volume counts |
| A9 | resin-block axial analysis (done, `a9_fibsem_axial/`) moves to a supplement |
| Window sensitivity (supplementary, accepted 2026-09-29) | development volumes re-scored on cell-only windows (≤ 5 % label-1 extracellular), **classical tier only, laptop**; one number in the limitations. Primary development windows are unchanged. |

## 7. Workstation-only experiments

1. **A8 supervised deployment (held-out).**
   - Train a supervised U-Net (CAREamics CARE, same budget) on the held-out PAIR (noisy_hd →
     clean). Apply it to real half A and score PSNR against half B.
   - Comparisons: supervised trained on the WHITE pair, on the EMP pair, and on SWAP-in; N2V
     trained on real half A; no-op.
   - 3 seeds.
2. **A12 3-D on held-out.** cryo-CARE (or N2V-3D if cryo-CARE is unavailable in the environment)
   trained on the real even/odd halves; its synthetic-side counterpart trained on two independent
   noise realisations of the pair. Both are added to the held-out T3 ranking.
3. **A7.2 FIB-SEM held-out:** jrc_hela-2 crop 3 (see Decisions). T1, T2 and T3
   (necessary-condition form), all arms of §3, same addendum rule.

## 8. Expectations, stated before scoring

For each, what either outcome would mean for the manuscript's framing.

| # | Expectation | If it holds | If it fails |
|---|---|---|---|
| X1 | ~~Kernel fix improves or does not worsen macrophage2 and jurkat1 axial gaps~~ **Not pre-registered:** run 6a (classical + BM3D) was scored on 2026-09-29, before this plan was frozen, because it is the run-2 protocol verbatim. The outcome is reported as observed and is not counted as a confirmed expectation. | – | – |
| X2 | SWAP-in is rejected more often than PAIR (full-pass count lower by ≥ 3 cells over 24 classical) and has lower T3 concordance (Wilcoxon p < 0.05) | per-acquisition fitting does work | the realism claim reduces to "correlated noise of the right family"; the framing must change |
| X3 | SWAP-x is rejected more often than SWAP-in | modality-level structure matters | – |
| X4 | EMP passes at least as often as PAIR, and fixes Brno's mid-band misses (CTF notch) | parametric value = compactness, editability, extrapolation, not fidelity; stated plainly | the parametric form captures something the raw spectrum misses; report it |
| X5 | FLAT and NOFEAT change the low band and some mid band gaps, but amplitude, high band and axial gaps move < 0.05 | T1 is noise-dominated; the realism claim becomes explicitly a noise claim, with structure covered by A1.4/A1.5 | T1 does see structure; the structural half gains behavioral evidence |
| X6 | DONOR changes T1 no more than FLAT | as X5 | – |
| X7 | Each ablation raises the gap on the statistic it models (aniso → band stats, band → low band, slow → axial, short → axial/high-band lag-1, wk → high-band axial) | architecture justified by ablation (supervisor's framing) | a component without behavioral effect is removed or reported as unnecessary |
| X8 | Under E_split the gauss1 low-band thresholds shrink substantially and PAIR's pass count changes; direction unknown | – | – (reported either way) |
| X9 | ML-tier T2 on the three new volumes: PAIR gaps positive; WHITE gaps larger by > 2 dB | extends the ML result to all six | report |
| X10 | Held-out T3: PAIR τ exceeds SWAP-in median τ and EMP τ is not lower than PAIR τ | per-acquisition fitting matters for rankings | the ranking result is a property of correlated noise in general, not of the fit |
| X11 | A8: supervised-on-PAIR beats supervised-on-WHITE on real half A by > 1 dB PSNR | the pairs are useful as training data | the pairs' structural idealisation limits supervised transfer; report it |

## 9. Timestamping and records

- The frozen plan, the run scripts and the self-test outputs are committed, and the commit is
  **pushed to a public location before scoring**. Options:
  - (a) a `prereg/` folder in the public phantem GitHub repo;
  - (b) an OSF registration;
  - (c) a Zenodo upload.
  Lucas to choose. The commit hash and timestamp go into the manuscript.
- Deliverables: `workstation_run6_deliverables/` with score JSONs (signed and absolute), the
  envelope table with CIs, and `installed_versions.txt`.
- In the manuscript, run numbers are removed; run 6 is simply "the results". The history (runs
  1–5, the kernel-fix note, the relabelling) goes to a supplement.

## 10. Execution order

0. Run 6a (§2a): laptop classical + BM3D, then workstation for the 4 ML retrainings.
1. Code (laptop):
   - EMP generator + self-test;
   - arm renderer (config overrides for ablations, FLAT/NOFEAT, DONOR label rescale);
   - E_split/E_bg + bootstrap;
   - signed-gap storage;
   - statistics module;
   - held-out part-C extension.
   Dry-run every script on one volume with the scores **not inspected**: only shapes, runtimes
   and self-tests are checked.
2. Freeze and timestamp this plan (§9).
3. Laptop: T1 classical (no BM3D) for all arms and volumes; analyses in §6.
4. Workstation: BM3D T1; ML tier; 3-D N2V; held-out ML; A8; A12. Estimated 250 trainings at
   3–12 min each, so about 1–2 days of GPU time.
5. Assemble, compare to expectations §8, and only then decide the manuscript framing.

## Run 6a outcome (classical + BM3D, scored 2026-09-29, before freeze; see X1)

Laptop reproduction of run 2 (macrophage2, old sidecar): median and Gaussian bit-identical; NLM
and BM3D within 0.002 (library versions); no verdict change. Old vs fixed sidecar, same machine:
- **No verdict changes** in any volume, denoiser or arm.
- **macrophage2 axial gaps (pair):** gauss1 0.050 → 0.001, median 0.027 → 0.020, nlm −0.028,
  bm3d +0.010.
- **jurkat1 axial gaps (pair):** +0.006 to +0.011; median now 0.042 against 0.05.
- **C.eleg:** unchanged.
- **Controls:** unchanged apart from BM3D nondeterminism (≤ 3e-4).

Files: `run6/results/run6a_*`. The ML part of 6a (4 retrainings) is pending on the workstation.

## Decisions (Lucas, 2026-09-30)

- Code choices a-e (STATUS item 2) confirmed; hela-2 swap donors confirmed.
- **structN2V mask axis (N12).** Rule: mask along the direction of the stronger lag-1
  correlation in the background crop's 2-D ACF. CAREamics 'horizontal' blanks along x, 'vertical'
  along y; the fitted angle is a wavevector direction, so theta ~ 0 means correlation along y.
  - Run 6 ML tier: C.eleg, Enco, S.pombe use **vertical** (ws_common said horizontal, but that entry
    never produced a scored result; override in `run6/volumes.py`, ws_common untouched).
    macrophage2, Brno, jurkat1 unchanged (vertical, already aligned).
  - Held-out: vertical for hela-2, 36185, 36176, and 10456. Run 5 part D's structN2V
    (horizontal) is reported as trained with a mask crossing the correlation.
  - Manuscript: methods state the rule; supplement shows the ACF figure for all ten volumes.
  - The workstation's sidecar theta values did not match the laptop sidecars (e.g. jurkat1
    0.0008 vs 0.5965 deg): the run-6 workstation package must be rebuilt from the laptop copies.
- **Paper naming** (code identifiers unchanged; mapping in `run6/volumes.PAPER_NAME`). COSEM =
  OpenOrganelle names; CZ = organism, or cell line / cell type for cultured mammalian cells:

  | Code ID | Paper name |
  |---|---|
  | macrophage2 | COSEM-macrophage-2 |
  | jurkat1 | COSEM-jurkat-1 |
  | hela-2 | COSEM-hela-2 |
  | Brno | CZ-C.rein (*Chlamydomonas reinhardtii*) |
  | C.eleg | CZ-C.eleg |
  | Enco | CZ-E.hellem (*Encephalitozoon hellem*) |
  | S.pombe | CZ-S.pombe |
  | 10456 | CZ-HEK293T |
  | 36185 | CZ-DRG-1 |
  | 36176 | CZ-DRG-2 |

## Decisions (Lucas, 2026-09-29)

- §9: timestamp = (a), a `prereg/` folder in the public phantem GitHub repo.
- §5.2: 3 training seeds for **every** ML arm.
- §7.3: FIB-SEM held-out = **yes**: OpenOrganelle `jrc_hela-2`, ground-truth crop 3
  (manual annotation, COSEM class scheme, 250×400×400 at 5.24×4×4 nm; EM s0 origin
  z,y,x = 3999, 200, 7800). Crop 113 was considered first and rejected: its label-1 slab is
  the glass substrate (non-specimen material, see the window rule). Disjoint from the development
  volumes in cell type, sample and staining; shares the lab and pipeline with jurkat1/macrophage2.
  No quality reference (no frame split), so T1, T2 and T3 in necessary-condition form only. Its
  own addendum (noise crop, frozen config, expectations) is written before any of its scoring.
- **Window rule (all volumes):** evaluation windows contain no non-specimen material (substrate or
  glass, support film or carbon, anything outside the sample). Embedding medium (extracellular
  resin, ice around a cell) is specimen and is allowed. The development windows already comply.
- Per-volume effort: hela-2 about 10 min noise fitting + about 10 min tuning; 36185 and 36176 about 10 min tuning each (Lucas).
- **Cryo-ET held-out volumes** (quality-ranking test): CryoET Data Portal dataset 10513 (mouse DRG
  axons, UTHealth Houston, Glacios 200 kV, deposited 2026-08-14), runs **36185** and **36176**.
  Both have raw frames (35 tilts × 5 fractions, so the even/odd split is 3 vs 2 fractions).
  - Labels: the deposited membrane-shell annotations with filled classes derived by a fixed rule
    (`held_out_cz/derive_labels_cz.py`, rule revised once for 36176 before any scoring), then
    manually corrected by Lucas inside the evaluation window, blind to behavioral results. For
    36185, 3.1 % of window voxels changed, mainly ice → cytoplasm.
  - Windows: `held_out_cz/windows_cz.json`, chosen from labels + grid-hole geometry only.
  - **Noise-crop rule (all held-out volumes):** a structure-free region that passes the fitter's own
    precondition (plateau ≤ 0.10) and the purity check. It need not share the window's z-range.
    The 36176 crop at the window depth failed everywhere (0.10–0.54, the ice beside the axon);
    Lucas selected z 150–250, y 760–1024, x 0–264 by eye, and it passes (0.066). The rejected
    crop is kept as `rejected_topband_*`.
  - Run 36189 was considered first and replaced: its mitochondrial membrane annotations are too
    fragmentary to derive lumens, and manual repair would take hours.
  - Addendum rule as above.


---

## STATUS / NEXT (handoff, 2026-09-29 evening)

**Done**
- Kernel fix (N1), sidecars refit, Fig. 2 regenerated. Run 6a classical + BM3D done
  (`run6/results/`).
- Held-out inputs frozen, all tuned by Lucas blind to scores:
  - FIB-SEM `held_out_fibsem/` (hela-2 crop 3, `hela2_config_frozen.json`, sd 5.2962; tuning
    about 10 + 10 min);
  - cryo-ET `held_out_cz/36185/` and `held_out_cz/36176/` (`config_frozen.json`, sd 52.9439 /
    31.9944; tomogram = window, labels = Lucas-corrected, noise crop + sidecar, provenance.json).
    Tuning time: about 10 min each (Lucas).
  - Configs rescaled from the workbench default of 4 nm/px to 2.0579 nm/px (render bit-identical).
- run6 code, self-tested and dry-run without inspecting scores: `emp_noise.py`, `envelopes.py`,
  `arms.py`, `t1_run6.py`.

**Next, in order**
1. ~~Commit~~ done (c53378e, 5be3cae).
2. ~~Code~~ done 2026-09-30, self-tested, no run-6 score inspected (logs in `run6/selftest_logs/`):
   - `run6/volumes.py`: registry of the 6 development + 4 held-out volumes (10456, hela-2, 36185,
     36176). `arms.py` / `t1_run6.py` read it; development renders and T1 output verified
     bit-identical to the pre-refactor code (Enco, 8 arms). Held-out swap arms fan out as
     `swap_in-<donor>`. `arms.py --half-dose` reproduces run 5 `noisy_hd`, `white_hd`, `clean`
     bit-identically. hela-2 dry-run (6 arms, shapes only) OK.
   - `run6/stats.py`: T3 (tau-b, Wilcoxon, sign test, volume sign test, volume bootstrap), T1
     summary (majority-of-seeds, in-plane-only, no-power flags), held-out tau (tie rule, exact
     permutation p, pooled stratified test by exact convolution). Self-test reproduces every
     number of the earlier re-analysis for B1/B2 (158/114, mean tau 0.756/0.267, Wilcoxon 2.3e-5, sign 2.9e-6,
     6/6 p = 0.0156, bootstrap 0.84-0.92, pair vs v1 0.097, held-out tau 0.667 p = 0.083,
     white p = 0.042).
   - `run6/partc.py`: held-out part C with 4x4 tile-bootstrap PSNR CIs and paired pairwise
     differences; `score_denoised()` importable for the workstation ML part. Self-test reproduces
     run 5 part C (4 denoisers x 3 sides x PSNR/FSC).
   - **Choices made in code, CONFIRMED by Lucas 2026-09-30:**
     a. T3 compares arms on the seed-mean statistic over seeds 0-2 (PAIR seeds 3-5 are T1-only).
     b. T1: a cell passes for an arm if it passes in at least half its seeds; no-power flag =
        the seed-median WHITE gap is inside that criterion's threshold; "excluding no-power"
        treats flagged criteria as passed.
     c. All tests one-sided in the pre-declared direction (arm better than control).
     d. Pooled held-out statistic S = sum(agree - disagree) over the cryo-ET volumes with a
        quality reference (10456, 36185, 36176); pooled tau reported descriptively.
     e. Part C arm score = seed-mean; the synthetic side's CI is the bootstrap of the seed-mean.
3. Held-out addenda (hela-2; 36185 + 36176) with expectations, written before any of their scoring.
   DONE: `ADDENDUM_heldout_run6.md`, LOCKED by Lucas 2026-09-30.
   hela-2 swap donors CONFIRMED (Lucas 2026-09-30): SWAP-in macrophage2 + jurkat1, SWAP-x Brno.
   structN2V mask axis DECIDED (Lucas 2026-09-30, N12): vertical for hela-2, 36185,
   36176 and 10456, from the background-crop 2-D ACF (`run6/struct_axis/struct_axis_acf.png`);
   registry `volumes.RUN6_STRUCT_AXIS`.
   36185/36176 part C also needs the half-dose amplitude and halves from part B.
4. Workstation package + brief: BUILT 2026-09-30 (`run6/build_ws6_package.py` -> 1.09 GB;
   brief `run6/WORKSTATION_BRIEF_RUN6.md`; drivers `ml6.py`, `ws6_ml.py`, `ws6a.py`,
   `ws6_partc_ml.py`, `ws6_a8_a12.py`, `partb/{fetch,reconstruct,verify}_drg`). All self-tests pass
   inside the built package; ML drivers plumbing-tested with a stand-in denoiser.
   **Implementation choices where plan/addendum were silent, CONFIRMED by Lucas 2026-09-30:**
     f. 3-D networks: patches 32x64x64, 30 epochs, batch 8 (64 does not fit GPU memory).
     g. Training seeds 42/43/44; ML T1/T2 train on the seed-0 renders; part C and A8 pair training
        seed k with render seed k.
     h. Part C ML arms = the ML arm set (PAIR, WHITE, V1, SWAP-in, EMP); the SWAP-x part C ranking
        is classical only (4 denoisers).
     i. Held-out T2: 2-D N2V/structN2V only (3-D N2V is declared for the development volumes).
     j. A12 = 3-D Noise2Noise in CAREamics (the cryo-CARE principle, same library and budget as the
        rest) rather than the cryoCARE package. Its real side trains on the full even/odd
        reconstructions with the frozen window +-8 slices excluded, because inside the window the
        training target (half B) is the scoring reference. Its synthetic side trains on two PAIR
        realisations. It enters a secondary 10456 ranking only; the primary pooled panel stays 6.
     k. Part B adds one STOP gate to the addendum's three: a drift gate (in-plane shift of ours vs
        deposited must not change by more than 0.02 px per slice), the run-5 tilt-offset failure.
        Registration searches 6 axis orders x 8 flips (the deposit is IMOD, ours AreTomo3).
        AreTomo3 tilt-offset correction OFF (raw angles -51..+51, portal tilt offset 0).
     l. 6a: run-2 real-trained models are loaded from their checkpoints; a missing checkpoint
        STOPS that cell (no silent retrain).
5. FREEZE: commit plan + scripts + self-test logs to a `prereg/` folder in the PUBLIC phantem GitHub
   repo and push (timestamp) BEFORE any run-6 scoring beyond 6a.
6. Execute: laptop classical T1 (all arms, 6 seeds pair / 3 others) + §6 analyses (incl. the
   supplementary cell-only window check); then workstation.
7. Compare to expectations, decide framing, then the manuscript rewrite section by section
   (the reviews' writing and figure points; working rules: fixed scope, no frozen dev-protocol changes).
