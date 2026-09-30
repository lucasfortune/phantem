"""Run-6 ML tier, T1 + T2 (workstation). RUN6_PLAN §5.2, §7 (A12 dev 3-D), addendum §4.

    python ws6_ml.py <volume> [<volume> ...] [--variants n2v struct_n2v n2v3d] [--seeds 42 43 44]
                     [--stacks DIR] [--out DIR] [--n-boot 1000]

Per volume x variant x training seed:
  model_real  trained on the full real tomogram (self-supervised; no GT touched)
  T1          `t1_run6.run` with model_real.predict as the denoiser: the identical scoring path as
              the classical tier (E_split with tile CI, E_orig, E_bg where defined; signed and
              absolute gaps; verdicts). Arm stacks = the arms.py seed-0 renders.
  T2          per arm A: model_A trained on A's noisy stack (same budget, same seed);
              gap(A) = PSNR(model_A on A) - PSNR(model_real on A), both vs A's clean render in
              the evaluation window; also PSNR(input) and gap / (PSNR_home - PSNR_input).
Arms: PAIR, WHITE, V1, SWAP-in (held-out: one arm per declared donor), EMP (plan §5.2).
Variants: n2v, struct_n2v (seeds 42 43 44); n2v3d = 3-D N2V (seed 42 only, plan §5.2).
structN2V mask axis: `volumes.spec(vol)["struct_axis"]` (RUN6_PLAN label N12).

Restartable: results/<volume>.json is rewritten after every (variant, seed); finished cells are
skipped.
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
sys.path.insert(0, str(HERE))
import volumes as VR                                                      # noqa: E402
import ml6                                                                # noqa: E402
import t1_run6                                                            # noqa: E402
from arms import expand                                                   # noqa: E402
from ws_common import window                                              # noqa: E402
import render_layers as RL                                                # noqa: E402

ML_ARMS = ["pair", "white", "v1", "swap_in", "emp"]


def cell(vol, variant, seed, stacks, n_boot):
    s = VR.spec(vol)
    ws = VR.window_spec(s)
    dims = 3 if variant == "n2v3d" else 2
    use_struct = variant == "struct_n2v"
    arms = expand(vol, ML_ARMS)
    real = RL._read_volume(str(s["tomogram"])).astype(np.float32)
    t0 = time.time()
    m_real = ml6.train_n2v(real, f"{vol}_{variant}_{seed}_real", s["struct_axis"], use_struct, seed, dims)
    t1 = t1_run6.run(vol, arms, [0], stacks, [variant], n_boot=n_boot,
                     den_fns={variant: m_real.predict})["denoisers"][variant]
    t2 = {}
    for arm in arms:
        noisy = tifffile.imread(Path(stacks) / vol / f"{arm}_s0_noisy.tif").astype(np.float32)
        clean_w = window(tifffile.imread(Path(stacks) / vol / f"{arm}_s0_clean.tif").astype(np.float32), ws)
        m_home = ml6.train_n2v(noisy, f"{vol}_{variant}_{seed}_{arm}", s["struct_axis"], use_struct, seed, dims)
        p_home = ml6.psnr(clean_w, window(m_home.predict(noisy), ws))
        p_real = ml6.psnr(clean_w, window(m_real.predict(noisy), ws))
        p_in = ml6.psnr(clean_w, window(noisy, ws))
        gap = p_home - p_real
        t2[arm] = dict(psnr_home=p_home, psnr_real_trained=p_real, psnr_input=p_in, transfer_gap_db=gap,
                       gap_over_gain=gap / (p_home - p_in) if p_home != p_in else None)
        print(f"  {vol} {variant} s{seed} {arm}: T2 done", flush=True)
    return dict(t1=t1, t2=t2, seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("volumes", nargs="+")
    ap.add_argument("--variants", nargs="+", default=["n2v", "struct_n2v", "n2v3d"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(ml6.SEEDS))
    ap.add_argument("--stacks", default=str(HERE / "stacks"))
    ap.add_argument("--out", default=str(HERE.parent / "workstation_run6_deliverables" / "ml"))
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for vol in a.volumes:
        f = out / f"{vol}.json"
        res = json.load(open(f)) if f.exists() else dict(volume=vol, versions=ml6.versions(),
                                                          struct_axis=VR.spec(vol)["struct_axis"], cells={})
        for variant in a.variants:
            for seed in (a.seeds if variant != "n2v3d" else [ml6.SEEDS[0]]):
                key = f"{variant}_s{seed}"
                if key in res["cells"]:
                    print(f"{vol} {key}: done, skipping", flush=True)
                    continue
                print(f"{vol} {key}: start", flush=True)
                res["cells"][key] = cell(vol, variant, seed, a.stacks, a.n_boot)
                json.dump(res, open(f, "w"), indent=1, default=float)
                print(f"{vol} {key}: {res['cells'][key]['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
