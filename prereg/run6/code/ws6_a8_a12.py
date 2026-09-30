"""Run-6 A8 and A12 on CZ-HEK293T [10456] (workstation). RUN6_PLAN §7.1, §7.2.

    python ws6_a8_a12.py a8  [--stacks DIR] [--out DIR]
    python ws6_a8_a12.py a12 --evn-full EVN.mrc --odd-full ODD.mrc --verify-report run5_verify_report.json

A8, supervised deployment. A CARE network (same budget) is trained on a half-dose synthetic pair,
noisy -> exact clean, and applied to the REAL half A; quality = PSNR (tile-bootstrap CI) against
half B. Training pairs: PAIR, WHITE, EMP and each SWAP-in donor, at half dose, render seed k with
training seed SEEDS[k] (3 seeds). References in the same output: no-op (half A itself vs half B).
N2V trained on half A is in the part C ML output (ws6_partc_ml.py) and is not retrained here.

A12, 3-D Noise2Noise (the cryo-CARE principle; CAREamics N2N, 3-D patches), one seed (42).
  real   trained on the full own even/odd reconstructions (input EVN, target ODD) with the frozen
         work window and 8 slices on either side EXCLUDED, then applied to the work window's half
         A and scored against half B. Excluding the window is required: inside it the training
         target (half B) is the scoring reference.
  synth  trained on two independent half-dose PAIR realisations (render seeds 0 -> 1), applied to
         realisation 0, scored against its clean render.
Output in the part C ML format under the denoiser name "n2n3d" (PAIR arm only). It enters the
secondary 10456 ranking (plan §7.2); the primary pooled panel stays the six run-5 denoisers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import volumes as VR                                                      # noqa: E402
import ml6                                                                # noqa: E402
import partc as PC                                                        # noqa: E402
from arms import expand                                                   # noqa: E402

VOL = "10456"
OUT = HERE.parent / "workstation_run6_deliverables"
WORK_Z = (125, 225)      # frozen work window on the deposited grid (run 5)
EXCL = 8


def a8(stacks, out, n_boot):
    s = VR.spec(VOL)
    half_a, half_b = PC.load_halves(s)
    idx = PC.boot_index(n_boot)
    f = out / "a8_10456.json"
    res = json.load(open(f)) if f.exists() else dict(volume=VOL, n_boot=n_boot, versions=ml6.versions(),
                                                      noop=PC.score_to_json(PC.score_denoised(half_b, half_a, idx)),
                                                      care={})
    d = Path(stacks) / f"{VOL}_hd"
    for arm in expand(VOL, ["pair", "white", "emp", "swap_in"]):
        runs = res["care"].setdefault(arm, [])
        for k, seed in enumerate(ml6.SEEDS):
            if k < len(runs):
                continue
            noisy = tifffile.imread(d / f"{arm}_s{k}_noisy.tif").astype(np.float32)
            clean = tifffile.imread(d / f"{arm}_s{k}_clean.tif").astype(np.float32)
            m = ml6.train_care(noisy, clean, f"{VOL}_a8_{arm}_{seed}", seed)
            runs.append(PC.score_to_json(PC.score_denoised(half_b, m.predict(half_a), idx)))
            json.dump(res, open(f, "w"), indent=1, default=float)
            print(f"A8 {arm} s{seed}", flush=True)
    print("wrote", f)


def a12(evn_full, odd_full, report, stacks, out, n_boot):
    sys.path.insert(0, str(HERE.parent / "workstation_package" / "run5"))
    from ws_run5_verify import apply_transform, load
    reg = json.load(open(report))["gate1_registration"]
    dep_shape = tuple(json.load(open(VR.R5 / "windows_meta.json"))["dep_shape"])
    ev = apply_transform(load(evn_full), reg, dep_shape)
    od = apply_transform(load(odd_full), reg, dep_shape)
    keep = np.r_[0:WORK_Z[0] - EXCL, WORK_Z[1] + EXCL:dep_shape[0]]
    m_real = ml6.train_n2n_3d(ev[keep], od[keep], f"{VOL}_a12_real", ml6.SEEDS[0])
    s = VR.spec(VOL)
    half_a, half_b = PC.load_halves(s)
    idx = PC.boot_index(n_boot)
    d = Path(stacks) / f"{VOL}_hd"
    p0 = tifffile.imread(d / "pair_s0_noisy.tif").astype(np.float32)
    p1 = tifffile.imread(d / "pair_s1_noisy.tif").astype(np.float32)
    c0 = tifffile.imread(d / "pair_s0_clean.tif").astype(np.float32)
    m_syn = ml6.train_n2n_3d(p0, p1, f"{VOL}_a12_synth", ml6.SEEDS[0])
    res = dict(volume=VOL, n_boot=n_boot, versions=ml6.versions(), training_z_excluded=[WORK_Z[0] - EXCL, WORK_Z[1] + EXCL],
               real={"n2n3d": [PC.score_to_json(PC.score_denoised(half_b, m_real.predict(half_a), idx))]},
               synth={"pair": {"n2n3d": [PC.score_to_json(PC.score_denoised(c0, m_syn.predict(p0), idx))]}})
    json.dump(res, open(out / "a12_10456.json", "w"), indent=1, default=float)
    print("wrote", out / "a12_10456.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["a8", "a12"])
    ap.add_argument("--stacks", default=str(HERE / "stacks"))
    ap.add_argument("--out", default=str(OUT / "partc_ml"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--evn-full", help="full own-grid EVN reconstruction (run 5 part B v2, TiltCor)")
    ap.add_argument("--odd-full", help="full own-grid ODD reconstruction (same run)")
    ap.add_argument("--verify-report", default=str(VR.R5.parent / "run5_verify_report.json"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "a8":
        a8(a.stacks, out, a.n_boot)
    else:
        a12(a.evn_full, a.odd_full, a.verify_report, a.stacks, out, a.n_boot)
