"""Run-6 intake: unpack the workstation deliverables, check them, run the pre-registered statistics.

    python ingest_ws6.py check   [TAR]      # unpack (if TAR given) + completeness / structure report
    python ingest_ws6.py analyse            # stats.py t1 / t3 / tau on whatever is complete

The tar unpacks to phantem/workstation_run6_deliverables/, where volumes.py expects part B.
Nothing is overwritten: an existing deliverables folder stops the unpack.

`analyse` writes to run6/results/final/:
  t1_dev.json            T1 summary, development volumes, classical (laptop) + BM3D   (§5.1)
  t1_dev_ml.json         T1 summary, development volumes, ML tier                     (§5.2)
  t3_dev.json            T3, PAIR vs WHITE / V1 / SWAP-in / EMP, full panel             (§5.3)
  t1_heldout_<vol>.json  T1 summary per held-out volume, classical + BM3D + ML          (addendum)
  tau_heldout.json       held-out part C tau, per volume and pooled                     (§5.4)
Volumes or files that are missing are listed and skipped; nothing is imputed.
"""
from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import volumes as VR                                                      # noqa: E402
import stats as ST                                                        # noqa: E402

D = HERE.parent / "workstation_run6_deliverables"
LAP = HERE / "results" / "t1"
OUT = HERE / "results" / "final"
DEV = ["macrophage2", "Brno", "jurkat1", "C.eleg", "Enco", "S.pombe"]
HELD_FULL = ["hela-2", "36185", "36176"]
CRYO_Q = ["10456", "36185", "36176"]          # held-out volumes with a quality reference (part C)
DEV_ARMS = "white v1 swap_in swap_x emp abl_aniso abl_band abl_slow abl_short abl_wk flat nofeat donor".split()
HELD_ARMS = "white v1 swap_in swap_x emp".split()
ML_DEV = [f"{v}_s{s}" for v in ("n2v", "struct_n2v") for s in (42, 43, 44)] + ["n2v3d_s42"]
ML_HELD = [f"{v}_s{s}" for v in ("n2v", "struct_n2v") for s in (42, 43, 44)]


def unpack(tar):
    if D.exists():
        raise SystemExit(f"{D} exists; move it away first (nothing is overwritten)")
    with tarfile.open(tar) as t:
        names = t.getnames()
        bad = [n for n in names if n.startswith("/") or ".." in Path(n).parts
               or not n.startswith("workstation_run6_deliverables")]
        if bad:
            raise SystemExit(f"unexpected paths in tar: {bad[:5]}")
        t.extractall(HERE.parent, filter="data")
    print(f"unpacked {len(names)} entries to {D}")


def _check_t1(p, vol, dens, arms, seeds, issues):
    if not p.exists():
        issues.append(f"missing {p.relative_to(HERE.parent)}"); return False
    r = json.load(open(p))
    ok = r.get("volume") == vol and sorted(r["denoisers"]) == sorted(dens)
    from arms import expand
    want = {f"{a}_s{s}" for a in expand(vol, arms) for s in seeds}
    for dn, row in r.get("denoisers", {}).items():
        got = set(row["arms"])
        if got != want:
            ok = False
            issues.append(f"{p.name} {dn}: arm-seeds missing {sorted(want - got)[:4]} extra {sorted(got - want)[:4]}")
    if not ok:
        issues.append(f"{p.name}: volume/denoiser mismatch or incomplete")
    return ok


def _check_ml(vol, want, issues):
    p = D / "ml" / f"{vol}.json"
    if not p.exists():
        issues.append(f"missing ml/{vol}.json"); return False
    r = json.load(open(p))
    miss = [k for k in want if k not in r["cells"]]
    if miss:
        issues.append(f"ml/{vol}.json: cells missing {miss}")
    if r.get("struct_axis") != VR.spec(vol)["struct_axis"]:
        issues.append(f"ml/{vol}.json: struct_axis {r.get('struct_axis')} != registry {VR.spec(vol)['struct_axis']}")
    return not miss


def check():
    issues, status = [], {}
    for v in DEV + HELD_FULL:
        arms = DEV_ARMS if v in DEV else HELD_ARMS
        st = status.setdefault(v, {})
        st["classical"] = (_check_t1(LAP / f"{v}_classical_pair.json", v, ["median3", "gauss1", "nlm"], ["pair"], range(6), issues)
                           & _check_t1(LAP / f"{v}_classical_arms.json", v, ["median3", "gauss1", "nlm"], arms, range(3), issues))
        st["bm3d"] = (_check_t1(D / "t1" / f"{v}_bm3d_pair.json", v, ["bm3d"], ["pair"], range(6), issues)
                      & _check_t1(D / "t1" / f"{v}_bm3d_arms.json", v, ["bm3d"], arms, range(3), issues))
        st["ml"] = _check_ml(v, ML_DEV if v in DEV else ML_HELD, issues)
    for run in ("36185", "36176"):
        p = D / "partb" / run / f"partb_{run}.json"
        if p.exists():
            r = json.load(open(p))
            tifs = [f for f in ("half_A_work.tif", "half_B_work.tif", "full_work.tif") if not (p.parent / f).exists()]
            status.setdefault(run, {})["partb"] = "PASSED" if r.get("gates_passed") else "FAILED"
            if tifs and r.get("gates_passed"):
                issues.append(f"partb/{run}: missing {tifs}")
        else:
            status.setdefault(run, {})["partb"] = "missing"
    for v in CRYO_Q:
        status.setdefault(v, {})["partc"] = (D / "partc" / f"{v}.json").exists()
        status[v]["partc_ml"] = (D / "partc_ml" / f"{v}.json").exists()
    extras = {f: (D / f).exists() for f in ("run6a_ml.json", "partc_ml/a8_10456.json", "partc_ml/a12_10456.json",
                                          "NOTES.md", "installed_versions.txt", "ml6_api_port.diff")}
    extras["selftest logs"] = len(list((D / "selftest").glob("*"))) if (D / "selftest").exists() else 0
    print(json.dumps(status, indent=1))
    print("other deliverables:", json.dumps(extras, indent=1))
    print("\nISSUES:" if issues else "\nno issues", *issues, sep="\n  ")
    if (D / "NOTES.md").exists():
        print("\n--- NOTES.md ---\n" + (D / "NOTES.md").read_text())
    return status


def analyse():
    status = check()
    OUT.mkdir(parents=True, exist_ok=True)
    done = lambda v, *k: all(status[v].get(x) for x in k)

    def dump(name, res):
        json.dump(res, open(OUT / name, "w"), indent=1, default=float)
        print("wrote", OUT / name)

    t1f = lambda v, tier: [LAP / f"{v}_classical_{s}.json" for s in ("pair", "arms")] if tier == "classical" \
        else [D / "t1" / f"{v}_bm3d_{s}.json" for s in ("pair", "arms")]
    dev = [v for v in DEV if done(v, "classical", "bm3d")]
    print(f"\nT1 / T3 development volumes complete (classical + BM3D): {dev}")
    if dev:
        files = [f for v in dev for t in ("classical", "bm3d") for f in t1f(v, t)]
        dump("t1_dev.json", ST.t1_summary(files))
        mlv = [v for v in dev if done(v, "ml")]
        if mlv:
            dump("t1_dev_ml.json", ST.t1_summary([D / "ml" / f"{v}.json" for v in mlv]))
        if len(mlv) != len(dev):
            print(f"  T3 uses the ML tier only where complete: {mlv}")
        tab = ST.table_from_t1(files + [D / "ml" / f"{v}.json" for v in mlv],
                               ["pair", "white", "v1", "swap_in", "emp"], [0, 1, 2])
        dump("t3_dev.json", {c: ST.t3(tab, "pair", c) for c in ("white", "v1", "swap_in", "emp")})
    for v in HELD_FULL:
        files = [f for t in ("classical", "bm3d") if status[v].get(t) for f in t1f(v, t)]
        if status[v].get("ml"):
            files.append(D / "ml" / f"{v}.json")
        if files:
            dump(f"t1_heldout_{v}.json", ST.t1_summary(files))
    pc = [D / "partc" / f"{v}.json" for v in CRYO_Q if status[v]["partc"]]
    print(f"held-out part C present for: {[p.stem for p in pc]}")
    if pc:
        dump("tau_heldout.json", ST.heldout_tau(pc))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        if len(sys.argv) > 2:
            unpack(sys.argv[2])
        check()
    elif mode == "analyse":
        analyse()
    else:
        raise SystemExit(__doc__)
