"""Run-6 A8 and A12 on CZ-HEK293T [10456] (workstation). RUN6_PLAN §7.1, §7.2.

    python ws6_a8_a12.py a8  [--stacks DIR] [--out DIR]
    python ws6_a8_a12.py a12 --evn-full EVN.mrc --odd-full ODD.mrc --verify-report run5_verify_report.json
    python ws6_a8_a12.py a12diag --evn-full EVN.mrc --odd-full ODD.mrc      (no training; statistics only)

Intensity scale (fix of 2026-10-01). The real halves are stored at the intensity scale of our own
reconstruction (sd about 1.6e-5), the synthetic pairs at the scale of the deposited tomogram (sd
about 0.7). The first version applied the networks trained on synthetic pairs to the real half
without mapping one scale onto the other, so the network saw an almost constant input (every arm
about -60 dB, output uncorrelated with the reference). A8 now maps the real half A onto the mean and
standard deviation of the network's own training input (`match_scale`), predicts, and maps the
output back with the inverse of the same map. The map uses half A and the training input only,
never half B. Output goes to a8_10456_v2.json; the first output is kept as shipped.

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
A8_ARMS = ["pair", "white", "emp", "swap_in"]
OUT = HERE.parent / "workstation_run6_deliverables"
WORK_Z = (125, 225)      # frozen work window on the deposited grid (run 5)
EXCL = 8


def match_scale(x, ref):
    """Affine map of x onto ref's mean and standard deviation; returns (mapped x, inverse map, stats)."""
    m, s = float(np.mean(x, dtype=np.float64)), float(np.std(x, dtype=np.float64))
    mr, sr = float(np.mean(ref, dtype=np.float64)), float(np.std(ref, dtype=np.float64))
    fwd = ((np.asarray(x, np.float64) - m) / s * sr + mr).astype(np.float32)
    inv = lambda y: ((np.asarray(y, np.float64) - mr) / sr * s + m).astype(np.float32)
    return fwd, inv, dict(real_mean=m, real_sd=s, train_mean=mr, train_sd=sr)


def a8(stacks, out, n_boot, arms=A8_ARMS):
    s = VR.spec(VOL)
    half_a, half_b = PC.load_halves(s)
    idx = PC.boot_index(n_boot)
    f = out / "a8_10456_v2.json"
    res = json.load(open(f)) if f.exists() else dict(volume=VOL, n_boot=n_boot, versions=ml6.versions(),
                                                      scale_map="half A -> mean/sd of the training input; inverse on the output",
                                                      noop=PC.score_to_json(PC.score_denoised(half_b, half_a, idx)),
                                                      care={}, scale={})
    d = Path(stacks) / f"{VOL}_hd"
    for arm in expand(VOL, arms):
        runs = res["care"].setdefault(arm, [])
        for k, seed in enumerate(ml6.SEEDS):
            if k < len(runs):
                continue
            noisy = tifffile.imread(d / f"{arm}_s{k}_noisy.tif").astype(np.float32)
            clean = tifffile.imread(d / f"{arm}_s{k}_clean.tif").astype(np.float32)
            m = ml6.train_care(noisy, clean, f"{VOL}_a8_{arm}_{seed}", seed)
            a_train, back, st = match_scale(half_a, noisy)
            runs.append(PC.score_to_json(PC.score_denoised(half_b, back(m.predict(a_train)), idx)))
            res["scale"].setdefault(arm, []).append(st)
            json.dump(res, open(f, "w"), indent=1, default=float)
            print(f"A8 {arm} s{seed}: PSNR {runs[-1]['psnr']['point']:.2f} dB "
                  f"(no-op {res['noop']['psnr']['point']:.2f})", flush=True)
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


def _stats(v):
    v = np.asarray(v, np.float64)
    q = np.percentile(v, [0.1, 1, 50, 99, 99.9])
    return dict(mean=float(v.mean()), sd=float(v.std()), min=float(v.min()), max=float(v.max()),
                p0_1=float(q[0]), p1=float(q[1]), p50=float(q[2]), p99=float(q[3]), p99_9=float(q[4]),
                frac_zero=float((v == 0).mean()), shape=list(v.shape))


def a12diag(evn_full, odd_full, report, out):
    """No training. Why did the real-side 3-D network of the first A12 run return an output at the
    wrong scale? Compares the training volumes (full even/odd reconstructions outside the window)
    with the window halves the network was applied to."""
    sys.path.insert(0, str(HERE.parent / "workstation_package" / "run5"))
    from ws_run5_verify import apply_transform, load
    reg = json.load(open(report))["gate1_registration"]
    dep_shape = tuple(json.load(open(VR.R5 / "windows_meta.json"))["dep_shape"])
    ev = apply_transform(load(evn_full), reg, dep_shape)
    od = apply_transform(load(odd_full), reg, dep_shape)
    keep = np.r_[0:WORK_Z[0] - EXCL, WORK_Z[1] + EXCL:dep_shape[0]]
    s = VR.spec(VOL)
    half_a, half_b = PC.load_halves(s)
    oz, oy, ox = s["halves"]["frozen_origin"]
    w = (slice(oz, oz + half_a.shape[0]), slice(oy, oy + half_a.shape[1]), slice(ox, ox + half_a.shape[2]))
    res = dict(train_evn=_stats(ev[keep]), train_odd=_stats(od[keep]), half_a=_stats(half_a), half_b=_stats(half_b),
               evn_at_window=_stats(ev[w]), window=[[x.start, x.stop] for x in w])
    for nm, full, half in (("evn_vs_half_a", ev[w], half_a), ("odd_vs_half_b", od[w], half_b)):
        x, y = full.ravel().astype(np.float64), half.ravel().astype(np.float64)
        g, b = np.polyfit(x, y, 1)
        res[nm] = dict(corr=float(np.corrcoef(x, y)[0, 1]), gain=float(g), offset=float(b),
                       max_abs_diff=float(np.abs(x - y).max()))
    json.dump(res, open(out / "a12_diag_10456.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["a8", "a12", "a12diag"])
    ap.add_argument("--arms", nargs="+", default=A8_ARMS, help="A8 training arms (default: the frozen four)")
    ap.add_argument("--stacks", default=str(HERE / "stacks"))
    ap.add_argument("--out", default=str(OUT / "partc_ml"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--evn-full", help="full own-grid EVN reconstruction (run 5 part B v2, TiltCor)")
    ap.add_argument("--odd-full", help="full own-grid ODD reconstruction (same run)")
    ap.add_argument("--verify-report", default=str(VR.R5.parent / "run5_verify_report.json"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "a8":
        a8(a.stacks, out, a.n_boot, a.arms)
    elif a.mode == "a12diag":
        a12diag(a.evn_full, a.odd_full, a.verify_report, out)
    else:
        a12(a.evn_full, a.odd_full, a.verify_report, a.stacks, out, a.n_boot)
