# 2026-09-30: implementation fix in the T1 summary (`stats.py`), and the intake script

No rule in the plan or the addendum changes. This note corrects code that did not implement the
frozen rule, and adds the script that routes the deliverables into the frozen statistics.

## What was wrong

The frozen T1 summary rule (plan §5.1, step 1 choice b) flags a (cell, criterion) as "no power"
when the seed-median WHITE gap lies inside that criterion's threshold, and reports pass rates with
flagged criteria excluded. The frozen `stats.t1_summary` looked up the WHITE runs only inside the
same input file as the cell being summarised. The drivers write PAIR (6 seeds) and the other arms
(3 seeds) to separate files, so PAIR never found WHITE: it received no no-power flags, and its
"excluding no-power" pass rate was silently the plain pass rate.

A second gap in the same function: the ML outputs of `ws6_ml.py` (one T1 row per training seed)
were not read, so the ML-tier T1 summary of plan §5.2 could not be computed.

## How it was found

A structural dry run of the analysis on the classical T1 files of the six development volumes
that had finished on 2026-09-30. Only structural output was inspected (number of cells, rankings,
denoisers, pairs, and the number of no-power flags per arm, which were 0 for PAIR and non-zero for
every other arm). No pass rate, tau or p-value was looked at.

## The fix

- Realisations are collected per (volume, denoiser) across all input files before the rule is
  applied; the rule itself is unchanged. Verified: every non-PAIR arm's summary is identical to the
  frozen code's; feeding the PAIR and arm files separately or merged into one file gives identical
  results; PAIR now receives the same flags as the other arms.
- `ws6_ml.py` outputs are read with one realisation per training seed (training seeds 42/43/44, each
  on the seed-0 renders, step 1 choice g), so "passes in at least half its seeds" counts training
  seeds. Each training seed's real-trained model has its own envelopes; the no-power flag compares
  the seed-median WHITE gap with the seed-median envelope. This is the one point where the frozen
  text did not say what to do with per-seed envelopes.
- `stats.py` self-test passes unchanged.

## Intake script (`ingest_ws6.py`, new)

Unpacks the workstation deliverables, checks completeness (every expected volume, denoiser,
arm and seed; ML cells; part B gates and files; part C), and runs the frozen statistics on what is
complete: T1 summary (development, classical + BM3D; development, ML tier; per held-out volume),
T3 PAIR vs WHITE / V1 / SWAP-in / EMP on the full panel where scored (plan §5.3), and the held-out
tau per volume and pooled over the cryo-ET volumes with a quality reference (plan §5.4, step 1
choice d). Missing inputs are listed and skipped, never imputed. Tested end to end on a fabricated
deliverables archive.

Files: `2026-09-30_t1_summary_fix/stats.py` (fixed), `stats.py.diff` (against the frozen
`code/stats.py`), `ingest_ws6.py`.

SHA-256:
d651b87ff960835b4f4112c1b1ac1b80dcc27e42bc854e2383b8cd75bed146e8  stats.py
40c73d306f9a9c74156925ef9f32993bc72debfa0f3c8b0c1b22a0bffcce0a1a  ingest_ws6.py
