"""Run-6 held-out part C, ML panel members (workstation). RUN6_PLAN §5.4, addendum §4.2.

    python ws6_partc_ml.py <volume> [--variants n2v struct_n2v] [--stacks DIR] [--out DIR]

Standard self-supervised usage, as run 5: a network is trained on the volume it denoises.
  real side   train on half A, predict half A; scored against half B
  synth side  per arm A and training seed index k: train on A's half-dose render with noise seed
              k (arms.py <vol> ... --half-dose --seed k), predict it; scored against its clean render
Seeds: training seeds 42/43/44 paired with render seeds 0/1/2. Arms: PAIR, WHITE, V1, SWAP-in
(one arm per declared donor), EMP (the ML arm set, plan §5.2).
Scores use partc.score_denoised with partc's tile indices, and are written in the format
`partc.py --ml` merges: {"volume", "n_boot", "real": {dn: [score...]}, "synth": {arm: {dn: [...]}}}.
Restartable per (side, arm, variant, seed).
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

ML_ARMS = ["pair", "white", "v1", "swap_in", "emp"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("volume")
    ap.add_argument("--variants", nargs="+", default=["n2v", "struct_n2v"])
    ap.add_argument("--stacks", default=str(HERE / "stacks"))
    ap.add_argument("--out", default=str(HERE.parent / "workstation_run6_deliverables" / "partc_ml"))
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    vol = a.volume
    s = VR.spec(vol)
    half_a, half_b = PC.load_halves(s)
    idx = PC.boot_index(a.n_boot)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f = out / f"{vol}.json"
    res = json.load(open(f)) if f.exists() else dict(volume=vol, n_boot=a.n_boot, versions=ml6.versions(),
                                                      struct_axis=s["struct_axis"], real={}, synth={})
    save = lambda: json.dump(res, open(f, "w"), indent=1, default=float)
    d = Path(a.stacks) / f"{vol}_hd"
    for variant in a.variants:
        us = variant == "struct_n2v"
        runs = res["real"].setdefault(variant, [])
        for k, seed in enumerate(ml6.SEEDS):
            if k < len(runs):
                continue
            m = ml6.train_n2v(half_a, f"{vol}_pc_{variant}_{seed}_real", s["struct_axis"], us, seed)
            runs.append(PC.score_to_json(PC.score_denoised(half_b, m.predict(half_a), idx)))
            save(); print(f"{vol} real {variant} s{seed}", flush=True)
        for arm in expand(vol, ML_ARMS):
            runs = res["synth"].setdefault(arm, {}).setdefault(variant, [])
            for k, seed in enumerate(ml6.SEEDS):
                if k < len(runs):
                    continue
                noisy = tifffile.imread(d / f"{arm}_s{k}_noisy.tif").astype(np.float32)
                clean = tifffile.imread(d / f"{arm}_s{k}_clean.tif").astype(np.float32)
                m = ml6.train_n2v(noisy, f"{vol}_pc_{variant}_{seed}_{arm}", s["struct_axis"], us, seed)
                runs.append(PC.score_to_json(PC.score_denoised(clean, m.predict(noisy), idx)))
                save(); print(f"{vol} {arm} {variant} s{seed}", flush=True)
    print("wrote", f)


if __name__ == "__main__":
    main()
