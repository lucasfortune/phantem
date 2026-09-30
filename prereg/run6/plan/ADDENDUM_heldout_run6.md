# Run 6 addendum: new held-out volumes (COSEM-hela-2, CZ-DRG-1, CZ-DRG-2)

**Status: LOCKED (Lucas, 2026-09-30).** Written before any behavioral number of these three
volumes exists. It is pushed together with RUN6_PLAN.md to the public `prereg/` folder (§9 of the
plan). It does not change; deviations are dated amendments written before the affected numbers
exist.

Everything not stated here follows RUN6_PLAN.md unchanged: arms (§3), envelopes (§4), scoring (§5),
statistics (`run6/stats.py`), the frozen criterion and its constants.

Names: paper names are used below, with code IDs in brackets (`run6/volumes.PAPER_NAME`).

---

## 1. Why these volumes

The noise model's functional form and the validation protocol were developed on six volumes
(RUN6_PLAN §2). Held-out volumes test whether both carry over to data that played no role in that
development. Run 5 used one held-out volume (CZ-HEK293T [10456]). One volume gives a quality-ranking
τ whose exact p cannot fall below about 0.08 with six denoisers, and it covers one modality only.
This addendum adds:

- **COSEM-hela-2 [hela-2]:** a second FIB-SEM held-out volume (reviewer item A7.2). Same lab and
  pipeline as the two development FIB-SEM volumes, but a different cell type, sample and staining.
- **CZ-DRG-1 [36185] and CZ-DRG-2 [36176]:** two cryo-ET held-out volumes with raw frames, so the
  quality-ranking test (part C) can be pooled over three volumes (with CZ-HEK293T).

## 2. Inputs (all frozen, no behavioral number seen)

Every config was tuned by Lucas in the workbench, blind to behavioral scores. Deployment amplitude
is the frozen floor rule (0.2–0.5 cyc/px, `noise_fit.floor_matched_sd`) against the evaluation
volume. The evaluation window is the entire stored volume.

| | COSEM-hela-2 | CZ-DRG-1 | CZ-DRG-2 |
|---|---|---|---|
| Source | OpenOrganelle jrc_hela-2, ground-truth crop 3 (CC-BY-4.0) | CryoET Data Portal dataset 10513, run 36185 (CC0) | dataset 10513, run 36176 (CC0) |
| Specimen / instrument | HeLa cell, FIB-SEM (Janelia) | cultured mouse dorsal root ganglion neurons (axons), Glacios 200 kV, Falcon 4i | as DRG-1 |
| Voxel | 5.24 × 4 × 4 nm (z, y, x) | 2.0579 nm | 2.0579 nm |
| Evaluation volume | 250 × 400 × 400, EM s0 origin (3999, 200, 7800) | 100 × 400 × 400: z 91–191, y 156–556, x 328–728 | 100 × 400 × 400: z 82–182, y 292–692, x 456–856 |
| Window chosen by | ground-truth crop extent | labels + grid-hole geometry only (`select_windows_cz.py`) | as DRG-1 |
| Labels | manual COSEM annotation, 18 classes | deposited membrane annotations → filled classes by a fixed rule (`derive_labels_cz.py`), then corrected by Lucas inside the window (3.1 % of voxels changed) | as DRG-1 (0.7 % changed) |
| Noise crop | 100 × 200 × 200 of embedding resin, origin (4075, 924, 860) | extracellular ice, z 91–191, y 610–890, x 330–690 | ice, z 150–250, y 760–1024, x 0–264 (picked by Lucas) |
| Noise fit (robust path) | loss 0.012, plateau 0.046 | loss 0.033, plateau 0.008 | loss 0.047, plateau 0.066 |
| Frozen config | `held_out_fibsem/hela2_config_frozen.json` | `held_out_cz/36185/config_frozen.json` | `held_out_cz/36176/config_frozen.json` |
| Deployed sd | 5.2962 | 52.9439 | 31.9944 |
| Tuning effort | about 10 min noise fit + 10 min tuning | about 10 min | about 10 min |

**Rules applied during selection (RUN6_PLAN "Decisions").**
- Window rule: no non-specimen material in the evaluation volume. COSEM-hela-2 crop 113 was
  rejected on this rule (glass substrate), before any scoring.
- Noise-crop rule: a structure-free region passing the fitter's plateau check (≤ 0.10) and the
  purity check; it need not share the window's z-range. For CZ-DRG-2 the crop at window depth
  failed (plateau 0.10–0.54); the replacement was chosen by eye and passes.
- CZ portal run 36189 was considered first and replaced by 36176: its mitochondrial membrane
  annotations were too fragmentary to derive lumens.

**Disclosures.**
- Both DRG fits have the short axial component at its variance cap (zc2 share 0.6, amplitude
  0.7746), as the existing CZ-C.eleg fit does. CZ-DRG-1 has the anisotropy strength at its bound
  (B = 1000), as 4 of the 7 existing fits do (plan label N3). Nothing is refit.
- The CZ-DRG-1 noise crop has heavy-tailed intensities (excess kurtosis 6.4, static ratio 10.7).
  The robust fit works on slice differences, so static content cancels, and the plateau check
  passes (0.008). Recorded, not acted on.
- The DRG labels are rule-derived from third-party membrane annotations and manually corrected;
  they are not full manual ground truth. COSEM-hela-2 labels are manual ground truth.

## 3. Arm assignments

| | COSEM-hela-2 | CZ-DRG-1, CZ-DRG-2 |
|---|---|---|
| SWAP-in | COSEM-macrophage-2, COSEM-jurkat-1 (each its own arm; median reported) | CZ-C.rein, CZ-C.eleg, CZ-E.hellem, CZ-S.pombe (each its own arm; median reported) |
| SWAP-x | CZ-C.rein | COSEM-macrophage-2 |
| Arms scored | PAIR, WHITE, V1, SWAP-in, SWAP-x, EMP | as hela-2; part C at half dose |
| structN2V mask axis | vertical | vertical |

Mask axis rule (plan label N12): mask along the direction of the stronger lag-1 correlation in the
background crop's 2-D ACF (`run6/struct_axis/struct_axis_acf.png`). Ablation and structural arms
(ABL-*, FLAT, NOFEAT, DONOR) are development-tier only.

## 4. What is run on each volume

| Test | COSEM-hela-2 | CZ-DRG-1, CZ-DRG-2 |
|---|---|---|
| T1 residual statistics, classical + BM3D, all arms (PAIR 6 seeds, others 3) | yes | yes (full dose, on the deposited tomogram) |
| Envelopes | E_split, E_orig. E_bg is not defined (one clean crop) | same |
| T2 training transfer (N2V, structN2V, 3 seeds; PAIR, WHITE, V1, SWAP-in, EMP) | yes | yes |
| T3 residual-statistic rankings (necessary-condition form) | yes: 5 rankings | yes: 5 rankings each |
| Part B even/odd reconstructions | no (FIB-SEM has no frame split) | yes |
| Part C quality ranking (PSNR, FSC-AUC vs the independent half) | no | yes, pooled with CZ-HEK293T |
| A8 supervised deployment, A12 cryo-CARE | no | no (CZ-HEK293T only, as RUN6_PLAN §7) |

### 4.1 Part B for the DRG runs (workstation)

- Frames: 35 tilts × 5 gain-corrected fractions per tilt. **Half A = fractions 1, 3, 5
  (3 of 5), half B = fractions 2, 4 (2 of 5).** Half A is the denoiser input, half B the
  reference. The split is uneven because the fraction count is odd.
- Full, half A and half B are reconstructed through one pipeline with the deposited alignment,
  settings matched to the deposited tomogram. Only the electrons differ between halves.
- Validity gates, each of which **stops part C** for that run if it fails:
  1. half A vs half B FSC decays to about 0 at high k (independent noise);
  2. (A + B) correlates with the full reconstruction at r ≥ 0.95;
  3. the own reconstruction matches the deposited tomogram on low-passed structure (correlation ≥
     0.5, the run 5 bridge rule).
- Half-dose amplitude: the run 5 within-domain rule (`run5_partC_render.py`, as amended
  2026-09-01). The floor ratio of half A to full is measured inside the own reconstruction and
  multiplies the frozen full-dose sd. Prediction reported against: √(5/3) ≈ 1.29. CZ-HEK293T came
  in below its prediction (1.18 vs 1.41), so this number is reported, not gated.
- The values go into the registry (`half_dose_sd`, `halves`) before part C runs.

### 4.2 Part C panel and pooled test

- Panel: median3, gauss1, nlm, bm3d, N2V, structN2V, identical to CZ-HEK293T in run 5
  (6 denoisers, 15 pairs, 720 orderings). N2V and structN2V on the real side are trained on
  half A and applied to half A.
- Tie rules: 0.1 dB PSNR, 0.005 FSC-AUC.
- **Primary held-out statistic:** the pooled stratified permutation test for PAIR, PSNR, over
  CZ-HEK293T, CZ-DRG-1 and CZ-DRG-2 (one-sided, `stats.pooled_perm_p`). CZ-HEK293T enters with
  its run 6 part C scores (structN2V retrained with the vertical axis).
- If a DRG run fails a part B gate, the pooled test uses the remaining volumes and says so.

## 5. Expectations, stated before scoring

Each row states what either outcome would mean. Numbers in brackets are the development-volume
reference, already known.

### COSEM-hela-2

| # | Expectation | If it holds | If it fails |
|---|---|---|---|
| H1 | WHITE is rejected in all 4 classical cells under E_orig [dev: 30/30] | T1 has power on this volume | cells where WHITE passes are flagged no-power |
| H2 | V1 is rejected on the axial statistic in every cell where the axial envelope has power [dev FIB-SEM: 8/8] | the axial model matters for FIB-SEM, as on the dev volumes | the axial term's value is not confirmed on held-out FIB-SEM |
| H3 | PAIR passes 2 of 4 cells under E_orig, with the misses in NLM and/or BM3D [dev FIB-SEM: 2/4 each, misses NLM + BM3D] | the dev FIB-SEM behavior generalises | fewer passes, or misses in a new residual family, are evidence against generalisation and are reported as such |
| H4 | SWAP-in passes about as often as PAIR (within 1 cell of 4) | FIB-SEM noise from one pipeline is largely shared, so per-acquisition fitting adds little *within* COSEM; stated plainly | per-acquisition fitting matters even within one pipeline |
| H5 | SWAP-x (a cryo-ET model) is rejected in more cells than PAIR | modality-level noise structure matters | – |
| H6 | EMP passes at least as often as PAIR | as X4 of the plan | as X4 |
| H7 | T2: PAIR transfer gap small and positive, within the dev range (+0.3 to +1.9 dB); WHITE gap larger by > 2 dB | the ML result extends to a held-out FIB-SEM volume | report |
| H8 | T3 (5 residual-statistic rankings): PAIR has at least as many concordant pairs as WHITE. Descriptive only; 5 rankings support no test | consistent with the dev T3 result | report |

### CZ-DRG-1 and CZ-DRG-2

| # | Expectation | If it holds | If it fails |
|---|---|---|---|
| D1 | Envelope check first: if the axial envelope is degenerate (wider than any excludable behavior; the CZ-C.eleg precedent), the axial statistic is declared no-power for that volume | – | – |
| D2 | WHITE is rejected in all 4 classical cells per volume under E_orig | T1 has power | flagged no-power |
| D3 | PAIR misses, where they occur, fall in the two diagnosed residual families (band composition, axial), not in amplitude | the cryo-ET behavior generalises | an amplitude cluster or a new gap family is evidence against generalisation |
| D4 | Part C, pooled over the three cryo-ET volumes: PAIR τ(PSNR) > 0 with pooled one-sided p < 0.05 | the quality-ranking transfer holds beyond one volume | the ranking claim is not established; the manuscript says so |
| D5 | Part C, pooled: WHITE τ(PSNR) is below PAIR τ(PSNR) | white-noise pairs mislead rankings where fitted pairs do not | the ranking result does not depend on the noise model |
| D6 | Part C, per volume and pooled: PAIR τ exceeds the SWAP-in median τ, and EMP τ is not lower than PAIR τ (plan X10) | per-acquisition fitting matters for rankings | the ranking result is a property of correlated cryo-ET noise in general |
| D7 | Part C: V1 τ is close to PAIR τ (within 0.2), because every panel member denoises slice by slice and cannot see axial correlation | – (V1 is not a test of the axial model in part C; stated in advance so a similar V1 τ is not read as a failure) | a clearly different V1 τ would mean axial correlation reaches 2-D denoisers through the reconstruction; reported |
| D8 | T2: PAIR transfer gap within the dev range; WHITE gap larger by > 2 dB (Brno floor rule applies if the input PSNR is compressed) | as H7 | report |

**Caution stated in advance.** A single volume's part C τ has 15 pairs. Per-volume results are
reported with their exact counts and p-values, and only the pooled test is read as the held-out
result.

## 6. Order of execution

1. Lucas reviews and locks this addendum; it is pushed with the plan (freeze).
2. Laptop: T1 for COSEM-hela-2, CZ-DRG-1, CZ-DRG-2 (all arms, classical).
3. Workstation: BM3D T1, T2, part B for the DRG runs; then the half-dose amplitudes are recorded
   in the registry.
4. Part C for all three cryo-ET volumes, then the pooled test.
5. Compared against H1–H7 and D1–D8, reported either way.
