# 2026-09-30: operational handover to the workstation (no analysis change)

Added after the freeze commit c9a048f, before any run-6 number beyond run 6a was computed. This
note changes no analysis: it spells out, for the agent running the workstation part, the exact
command order, output folders, disk use and reporting checkpoints of `code/WORKSTATION_BRIEF_RUN6.md`.
It fixes two operational gaps of the brief (output folders not created; the plumbing test needed
renders from a later step). `CODE_SHA256.txt` lets the workstation verify that it runs the frozen
code; the only permitted edit is the CAREamics API port in `ml6.py`, recorded as a diff.

---

# Start here: running PhantEM run 6 on this workstation

You are running a **pre-registered** experiment. The plan, the expectations and every script in
`run6/` were published before any result existed (github.com/lucasfortune/phantem, folder
`prereg/run6/`, commit c9a048f). Your job is to execute, not to design: run the steps below in
order, record what happened, and ship the outputs back. `run6/WORKSTATION_BRIEF_RUN6.md` is the
frozen brief; this file makes it operational (exact commands, order, disk, reporting). Where they
differ in detail, follow this file; where this file is silent, follow the brief.

## Ground rules

1. **Do not edit anything in `run6/`**, with one exception: the CAREamics API port in `ml6.py`
   (step 0.3). No change to budgets, seeds, arms, windows, thresholds or axes, ever.
2. **API/tool fixes are allowed, design changes are not.** If a call fails because of a library
   version, fix the call, and write the change (before/after) into `NOTES.md`.
3. **STOP conditions are STOP.** A failed part B gate stops part C for that volume. A missing run-2
   checkpoint stops that 6a cell. A missing run-5 reconstruction stops A12. Report and continue with
   the other steps.
4. **Never rerun because a number looks odd.** Only crashes are rerun (say so in `NOTES.md`). Do not
   interpret results; the laptop side does that against the pre-registered expectations.
5. Log every command: `cmd 2>&1 | tee -a ../workstation_run6_deliverables/logs/<step>.log`.

All commands run from `run6/` unless stated. Set once per shell: `D=../workstation_run6_deliverables`.

## 0. Setup and checks (report back after this step)

0.1 Folders and integrity:
```
mkdir -p ../workstation_run6_deliverables/{logs,selftest,t1,ml,partc,partc_ml,partb}
shasum -a 256 -c ../CODE_SHA256.txt          # every line must say OK
```
0.2 Environment: the CAREamics + torch + CUDA env from runs 2–5, plus `bm3d mrcfile scikit-image
tifffile scipy`. AreTomo3 for step 5. `pip freeze > $D/installed_versions.txt`.

0.3 CAREamics API port:
```
cp ml6.py ml6.py.orig
cp <run-2..5 package>/ws_t2_careamics.py ../workstation_package/ws_t2_careamics.py
```
Port that file's local API fix into `ml6.py::_n2v_config` (also check `train_care`,
`train_n2n_3d` and the 3-D `predict` tiling arguments against the installed version). Then
`diff ml6.py.orig ml6.py > $D/ml6_api_port.diff`.

0.4 Self-tests (all must print `SELF-TEST PASSED`; save the output to `$D/selftest/`):
```
python volumes.py; python stats.py; python envelopes.py; python emp_noise.py
python partb/verify_drg.py --selftest
python arms.py 10456 pair white --half-dose --out stacks && python partc.py --selftest --stacks stacks
python arms.py Enco pair white v1 swap_in emp --seed 0
PHANTEM_FAKE_ML=1 python ws6_ml.py Enco --variants n2v n2v3d --seeds 42 --n-boot 20 --out /tmp/fake_ml
python -c "import ml6; print(ml6.versions())"                      # real CAREamics, cuda True
```
The fake-ML line only tests the plumbing (results meaningless, delete `/tmp/fake_ml`). Then one real
training as a smoke test of the API port:
`python ws6_ml.py Enco --variants n2v --seeds 42 --out /tmp/smoke` (delete afterwards; it is not a
result). **Report back:** checksum result, self-test outputs, `ml6_api_port.diff`, smoke-test
duration.

## 1. Run 6a, ML part

```
cd ../workstation_package && python ws_render_stacks.py macrophage2 jurkat1 && cd ../run6
python ws6a.py --run2-runs <run-2 package>/careamics_runs
```

## 2–4. Renders, BM3D T1, ML tier, per volume

Disk: all renders together need about 85 GB. Process volume by volume and delete its stacks when its
T1 and ML are done (part C uses separate `*_hd` stacks, step 6).

**Development volumes** (`macrophage2 Brno jurkat1 C.eleg Enco S.pombe`):
```
v=<volume>
for s in 0 1 2 3 4 5; do python arms.py $v pair --seed $s; done
for s in 0 1 2; do python arms.py $v white v1 swap_in swap_x emp abl_aniso abl_band abl_slow abl_short abl_wk flat nofeat donor --seed $s; done
python t1_run6.py $v --arms pair --seeds 0 1 2 3 4 5 --denoisers bm3d --out $D/t1/${v}_bm3d_pair.json
python t1_run6.py $v --arms white v1 swap_in swap_x emp abl_aniso abl_band abl_slow abl_short abl_wk flat nofeat donor --seeds 0 1 2 --denoisers bm3d --out $D/t1/${v}_bm3d_arms.json
python ws6_ml.py $v                                   # n2v, struct_n2v x 3 seeds + n2v3d
rm -r stacks/$v
```
**Held-out, full dose** (`hela-2 36185 36176`):
```
v=<volume>
for s in 0 1 2 3 4 5; do python arms.py $v pair --seed $s; done
for s in 0 1 2; do python arms.py $v white v1 swap_in swap_x emp --seed $s; done
python t1_run6.py $v --arms pair --seeds 0 1 2 3 4 5 --denoisers bm3d --out $D/t1/${v}_bm3d_pair.json
python t1_run6.py $v --arms white v1 swap_in swap_x emp --seeds 0 1 2 --denoisers bm3d --out $D/t1/${v}_bm3d_arms.json
python ws6_ml.py $v --variants n2v struct_n2v
rm -r stacks/$v
```
BM3D is CPU-bound (about 1–3 h per volume) and can run while the GPU trains another volume.
`ws6_ml.py` is restartable; rerunning it skips finished cells.

## 5. Part B for 36185 and 36176 (report back after verify)

```
cd partb
python fetch_drg.py 36185 36176                   # ~12 GB, resumable
bash reconstruct_drg.sh 36185 && bash reconstruct_drg.sh 36176
python verify_drg.py 36185 && python verify_drg.py 36176
cd ..
```
AreTomo3 flag spellings may need adapting (rule 2). `verify_drg.py` writes `$D/partb/<run>/`. If it
prints `GATES FAILED`, part C does not run for that volume. **Report back** both `partb_<run>.json`.
The raw frames and reconstructions (`partb/raw`, `partb/recon`) are not shipped.

## 6–7. Half-dose renders, A8, A12, part C

Half-dose stacks (10456 now; 36185 / 36176 only if their gates passed):
```
for s in 0 1 2; do python arms.py <vol> pair white v1 swap_in swap_x emp --half-dose --seed $s; done
```
10456 first (A8 and A12 exist only for it):
```
python ws6_a8_a12.py a8
python ws6_a8_a12.py a12 --evn-full <EVN.mrc> --odd-full <ODD.mrc>
```
`<EVN.mrc>` / `<ODD.mrc>`: the full-volume even/odd reconstructions of the run-5 part B **v2** re-run
(the one with tilt-offset correction, `RUN5_PARTB_FIX.md`), in that run's `recon/` folder. If they
are gone, STOP A12 and report; do not reconstruct anew without instruction.

Part C, per volume:
```
python ws6_partc_ml.py <vol>
python partc.py <vol> --seeds 0 1 2 --ml $D/partc_ml/<vol>.json --out $D/partc/<vol>.json
```
For 10456 add the A12 file: `--ml $D/partc_ml/10456.json $D/partc_ml/a12_10456.json`.

## 8. Ship back

`tar czf workstation_run6_deliverables.tar.gz -C .. workstation_run6_deliverables` (JSON, logs,
the part B work-window TIFFs, `NOTES.md`, `installed_versions.txt`, `ml6_api_port.diff`). No stacks,
no checkpoints, no raw frames.

## If time is short

Priority: 0, 1, 2–4 (development volumes), 5, 6–7 (10456), 6–7 (36185/36176), 2–4 (held-out).
Everything is restartable; partial deliverables are useful, so ship what exists and say what is missing.
