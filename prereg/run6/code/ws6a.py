"""Run 6a, ML part (workstation): the kernel fix alone, run-2 protocol verbatim (RUN6_PLAN §2a).

Only macrophage2 and jurkat1 changed (C.eleg is not in the run-2 ML subset). Per volume and
variant (n2v, struct_n2v):
  - model_real: the RUN-2 real-trained model, loaded from its checkpoint (the real data did
    not change, so it is re-scored, not retrained). If no checkpoint is found the script STOPS
    for that cell; it does not silently retrain.
  - model_synth: retrained on the kernel-fixed pair with the run-2 code path and seed
    (ws_t2_careamics.train_and_predict of THIS workstation, i.e. with its local API fix).
  - T2 gap and T1 (E_orig verdicts) exactly as ws_t2_careamics.run.

Before running, in this package's workstation_package/ (which carries the kernel-fixed sidecars):
    python ws_render_stacks.py macrophage2 jurkat1        # -> workstation_package/stacks/

    python ws6a.py --run2-runs /path/to/run-2 package/careamics_runs
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "workstation_package"
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / "renderer_code"))
from ws_common import VOLUMES, window, describe_residual, gaps, verdict   # noqa: E402
import render_layers as RL                                                # noqa: E402

VOLS = ("macrophage2", "jurkat1")


def load_real_model(run2_runs, name, tag):
    ck = sorted(glob.glob(str(Path(run2_runs) / f"{name}_{tag}_real" / "**" / "*.ckpt"), recursive=True))
    if not ck:
        return None, None
    from careamics import CAREamist
    best = [c for c in ck if "last" not in Path(c).name] or ck
    return CAREamist(source=best[-1]), best[-1]


def run(name, use_struct, run2_runs):
    from ws_t2_careamics import train_and_predict, psnr, SEED
    spec = VOLUMES[name]
    tag = "struct_n2v" if use_struct else "n2v"
    sdir = PKG / "stacks" / name
    assert json.load(open(sdir / "meta.json")).get("config_dir") == "configs_final"
    real = RL._read_volume(str(PKG / "renderer_code" / "samples" / name / "tomogram.tif")).astype(np.float32)
    stacks = {t: tifffile.imread(sdir / f"{t}.tif") for t in ("clean", "noisy", "white", "v1ctrl")}
    crop = RL._read_volume(str(PKG / "noise_crops" / spec["crop"])).astype(np.float32)
    eng, ckpt = load_real_model(run2_runs, name, tag)
    if eng is None:
        return dict(variant=tag, error=f"no run-2 checkpoint under {run2_runs}/{name}_{tag}_real; STOP")
    apply_to = dict(real=real, noisy=stacks["noisy"], white=stacks["white"], v1ctrl=stacks["v1ctrl"], crop=crop)
    pred_real = {k: np.squeeze(np.asarray(eng.predict(source=np.asarray(v, np.float32)), np.float32))
                 for k, v in apply_to.items()}
    np.random.seed(SEED)
    pred_synth = train_and_predict(stacks["noisy"], {"noisy": stacks["noisy"]}, f"{name}_{tag}_6a_synth",
                                   spec["struct_axis"], use_struct)
    w = lambda v: window(v, spec)
    clean_w = w(stacks["clean"])
    out = dict(variant=tag, real_checkpoint=ckpt)
    out["t2"] = dict(psnr_model_real=psnr(clean_w, w(pred_real["noisy"])),
                     psnr_model_synth=psnr(clean_w, w(pred_synth["noisy"])))
    out["t2"]["transfer_gap_db"] = out["t2"]["psnr_model_synth"] - out["t2"]["psnr_model_real"]
    d_real = describe_residual(w(real), w(pred_real["real"]))
    env = gaps(describe_residual(crop, pred_real["crop"]), d_real)
    out["t1"] = dict(env=env)
    for t in ("noisy", "white", "v1ctrl"):
        g = gaps(describe_residual(w(stacks[t]), w(pred_real[t])), d_real)
        out["t1"][t] = dict(gaps=g, ok=verdict(g, env))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run2-runs", required=True, help="the run-2 package's careamics_runs/ directory")
    ap.add_argument("--out", default=str(HERE.parent / "workstation_run6_deliverables" / "run6a_ml.json"))
    a = ap.parse_args()
    import careamics, torch
    res = dict(_versions=dict(careamics=careamics.__version__, torch=torch.__version__))
    for n in VOLS:
        res[n] = {}
        for us in (False, True):
            r = run(n, us, a.run2_runs)
            res[n][r["variant"]] = r
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(res, open(a.out, "w"), indent=1, default=float)
            print(n, r["variant"], r.get("error", "done"), flush=True)
