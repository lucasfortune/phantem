"""Run-6 T1 scoring (RUN6_PLAN §5.1): residual statistics per volume x denoiser x arm x seed.

    python t1_run6.py <volume> --arms pair white ... [--seeds 0 1 2] [--stacks DIR] [--out FILE]
                      [--denoisers median3 gauss1 nlm bm3d]

Stores for every (denoiser, arm, seed): absolute gaps (the frozen pass/fail inputs), SIGNED gaps
(log2 arm/real for sd and bands, arm - real for zr1), and verdicts under the three reference
ranges E_split (primary), E_orig (original criterion), E_bg (noise-only; development volumes only,
held-out volumes have one clean crop). In-plane-only verdicts are stored; no-power flags are
derived later from these fields (stats.py), not here. Volumes and arm tags as in `volumes.py` /
`arms.py` (held-out swap arms are `swap_in-<donor>`; `arms.expand` resolves `swap_in`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "workstation_package"
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / "renderer_code")); sys.path.insert(0, str(HERE))
from ws_common import window, describe_residual, gaps, verdict            # noqa: E402
import volumes as VR                                                      # noqa: E402
from arms import expand                                                   # noqa: E402
import ws_t1                                                              # noqa: E402
import render_layers as RL                                                # noqa: E402
import envelopes as ENV                                                   # noqa: E402

DEN = dict(ws_t1.DEN)
if ws_t1.HAVE_BM3D:
    DEN["bm3d"] = ws_t1.den_bm3d


def signed(a, b):
    g = {k: float(np.log2(max(a[k], 1e-9) / max(b[k], 1e-9))) for k in ("sd", "low", "mid", "high")}
    g["axial"] = float(a["zr1"] - b["zr1"])
    return g


def inplane_ok(g, env):
    return bool(g["sd"] <= 0.2 and all(g[k] <= max(2 * env[k], 0.2) for k in ("low", "mid", "high")))


def run(vol, arms, seeds, stacks, denoisers, n_boot=1000, den_fns=None):
    """den_fns: optional {name: callable} for denoisers not in the classical panel (the
    workstation ML tier passes a trained model's predict here); same scoring path."""
    fns = dict(DEN, **(den_fns or {}))
    full = VR.spec(vol)
    spec = VR.window_spec(full)
    real = window(RL._read_volume(str(full["tomogram"])).astype(np.float32), spec)
    labs = window(RL._read_volume(str(full["labels"])), spec)
    crop = RL._read_volume(str(full["crop"])).astype(np.float32)
    bg = [np.load(p).astype(np.float32) for p in full["bg_crops"] or []]
    arms = expand(vol, arms)
    out = dict(volume=vol, kind=full["kind"], window=spec, nmpp=full["nmpp"],
               inputs={k: str(full[k]) for k in ("tomogram", "labels", "crop", "config")},
               split=None, denoisers={})
    for dn in denoisers:
        fn = fns[dn]
        t0 = time.time()
        d_real = describe_residual(real, fn(real))
        sp = ENV.e_split(real, labs, fn)
        out["split"] = dict(axis=sp["axis"], label_l1=sp["label_l1"])
        envs = dict(split=sp["env"], orig=gaps(describe_residual(crop, fn(crop)), d_real))
        if bg:
            envs["bg"] = gaps(describe_residual(bg[0], fn(bg[0])), describe_residual(bg[1], fn(bg[1])))
        row = dict(real=d_real, env=envs, env_split_ci=ENV.split_ci(*sp["halves"], fn, n_boot=n_boot),
                   arms={})
        for arm in arms:
            for sd in seeds:
                tag = arm if sd is None else f"{arm}_s{sd}"
                v = window(tifffile.imread(Path(stacks) / vol / f"{tag}_noisy.tif"), spec)
                d = describe_residual(v, fn(v))
                g = gaps(d, d_real)
                row["arms"][tag] = dict(stats=d, gaps=g, signed=signed(d, d_real),
                                        ok={k: verdict(g, e) for k, e in envs.items()},
                                        ok_inplane={k: inplane_ok(g, e) for k, e in envs.items()})
        out["denoisers"][dn] = row
        print(f"{vol} {dn}: {len(row['arms'])} arm-seeds scored ({time.time() - t0:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("volume")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[])
    ap.add_argument("--stacks", default=str(HERE / "stacks"))
    ap.add_argument("--denoisers", nargs="+", default=list(DEN))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    res = run(a.volume, a.arms, a.seeds or [None], a.stacks, a.denoisers, a.n_boot)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("wrote", a.out)
