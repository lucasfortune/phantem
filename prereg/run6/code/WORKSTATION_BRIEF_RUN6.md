# Workstation brief: run 6

Run 6 is the pre-registered canonical run of the PhantEM revision. The plan
(`write_up/feedback/RUN6_PLAN.md`) and the held-out addendum (`write_up/feedback/ADDENDUM_heldout_run6.md`)
are frozen and publicly timestamped **before** any run-6 number is computed. This brief says what runs
on this machine and in which order.

## Rules

1. **Nothing frozen moves:** training budget (30 epochs, 64 × 64 patches, batch 64, structN2V span 5,
   n2v2 off; 3-D: 32 × 64 × 64, batch 8), seeds (42, 43, 44), arms, windows, criterion constants, tie
   rules, the struct-mask axes in `run6/volumes.py`.
2. **API fixes are allowed, design changes are not.** If CAREamics, AreTomo3 or another library needs
   a different call, fix the call and write one line in `workstation_run6_deliverables/NOTES.md`.
3. **STOP conditions are STOP.** A failed part B gate stops part C for that volume. A missing run-2
   checkpoint stops that 6a cell. Report; do not work around.
4. **Report every number either way.** No reruns because a number looks wrong. Genuine crashes may be
   rerun; say so in NOTES.md.
5. Use the sidecars and renderer **in this package**. The older workstation copies have different
   fitted angles and must not be used.

## 0. Setup

- Unpack next to (not over) the run-2..5 packages. Paths below are relative to the package root.
- Python env: the one used for runs 2–5 (CAREamics + torch + CUDA), plus `bm3d`, `mrcfile`,
  `scikit-image`. `pip freeze > workstation_run6_deliverables/installed_versions.txt`.
- **CAREamics API port.** Copy your patched `ws_t2_careamics.py` (from the run-2..5 package) over
  `workstation_package/ws_t2_careamics.py` here; `ws6a.py` uses it verbatim. Then port the same fix
  into `run6/ml6.py::_n2v_config` (and check `train_care`, `train_n2n_3d`). Budget values stay.
- Self-tests (write the output to `workstation_run6_deliverables/selftest/`):
  ```
  cd run6
  python volumes.py; python stats.py; python envelopes.py; python emp_noise.py
  python partb/verify_drg.py --selftest
  python arms.py 10456 pair white --half-dose --out stacks        # frozen seed, for the next line
  python partc.py --selftest --stacks stacks                       # reproduces run 5 part C
  PHANTEM_FAKE_ML=1 python ws6_ml.py Enco --variants n2v --seeds 42 --n-boot 20 --out /tmp/fake
  ```
  The last line is a plumbing test with a stand-in denoiser (results meaningless, not shipped).

## 1. Run 6a, ML part (kernel fix only; RUN6_PLAN §2a)

```
cd workstation_package && python ws_render_stacks.py macrophage2 jurkat1 && cd ../run6
python ws6a.py --run2-runs <run-2 package>/careamics_runs
```
4 trainings (synth models); the run-2 real-trained models are loaded, not retrained.

## 2. Renders (all later steps read them)

Development volumes (T1 BM3D and ML): every arm, PAIR seeds 0–5, every other arm seeds 0–2.
```
for v in macrophage2 Brno jurkat1 C.eleg Enco S.pombe; do
  for s in 0 1 2 3 4 5; do python arms.py $v pair --seed $s; done
  for s in 0 1 2; do python arms.py $v white v1 swap_in swap_x emp abl_aniso abl_band abl_slow abl_short abl_wk flat nofeat donor --seed $s; done
done
```
Held-out, full dose (T1, T2): hela-2, 36185, 36176, arms `pair white v1 swap_in swap_x emp`, same seeds.
Held-out, half dose (part C, A8, A12): 10456 now; 36185 and 36176 only after their part B gates pass:
```
for s in 0 1 2; do python arms.py <vol> pair white v1 swap_in swap_x emp --half-dose --seed $s; done
```

## 3. T1, BM3D tier (the laptop scores median/Gaussian/NLM)

Per volume: `python t1_run6.py <vol> --arms <arms as rendered> --seeds 0 1 2 3 4 5 --denoisers bm3d --out ../workstation_run6_deliverables/t1/<vol>_bm3d_pair.json`
for PAIR, and the same with `--seeds 0 1 2` for all other arms (`<vol>_bm3d_arms.json`).

## 4. ML tier, T1 + T2 (plan §5.2; addendum §4)

```
python ws6_ml.py macrophage2 Brno jurkat1 C.eleg Enco S.pombe          # n2v, struct_n2v x 3 seeds + n2v3d
python ws6_ml.py hela-2 36185 36176 --variants n2v struct_n2v           # held-out: no 3-D
```
Restartable. 36185/36176 T2 does not depend on part B.

## 5. Part B, CZ-DRG-1 [36185] and CZ-DRG-2 [36176] (addendum §4.1)

```
cd run6/partb
python fetch_drg.py 36185 36176                  # ~12 GB
bash reconstruct_drg.sh 36185; bash reconstruct_drg.sh 36176
python verify_drg.py 36185; python verify_drg.py 36176
```
`verify_drg.py` writes `workstation_run6_deliverables/partb/<run>/` (half A/B and full work windows,
`partb_<run>.json`). If `gates_passed` is false: STOP for that run, ship the report. Lessons from run
5 are built in (drift gate for a tilt-offset rotation; see `workstation_package/run5/RUN5_PARTB_FIX.md`
on the run-5 package if the drift gate fails).

## 6. Part C (10456 now; 36185 / 36176 after their gates pass)

```
python ws6_partc_ml.py <vol>                                                   # N2V + structN2V, 3 seeds
python partc.py <vol> --seeds 0 1 2 --ml ../workstation_run6_deliverables/partc_ml/<vol>.json \
       --out ../workstation_run6_deliverables/partc/<vol>.json
```
For 10456 also merge A12 (`--ml .../partc_ml/<vol>.json .../partc_ml/a12_10456.json`).

## 7. A8 and A12 (10456 only)

```
python ws6_a8_a12.py a8
python ws6_a8_a12.py a12 --evn-full <run-5 v2 recon>/..._EVN.mrc --odd-full <run-5 v2 recon>/..._ODD.mrc
```
A12 needs the full run-5 v2 even/odd reconstructions (the TiltCor-fixed ones); the frozen window
±8 slices is excluded from its real-side training.

## 8. Load and time

| Step | Trainings | Past durations |
|---|---|---|
| 6a | 4 | |
| ML dev, 2-D | 216 | 45 s (macrophage2) to 4 min (jurkat1) per training in runs 2–4 |
| ML dev, 3-D N2V | 36 | not measured before; expect several × 2-D |
| ML held-out T2 | 150 | |
| Part C ML | 162 | |
| A8 CARE | 21 | |
| A12 3-D N2N | 2 | |

About 550 2-D trainings (roughly 1 day) plus 38 3-D. Order of priority if time is short: 1, 2, 3, 5, 6
(10456), 4 (dev), 6 (DRG), 4 (held-out), 7.

## 9. Deliverables

`workstation_run6_deliverables/` as a tar: `t1/`, `ml/`, `partb/` (JSON + the three work-window TIFFs
per run), `partc_ml/`, `partc/`, `run6a_ml.json`, `selftest/`, `installed_versions.txt`, `NOTES.md`,
and the logs of every command. No stacks, no model checkpoints.
