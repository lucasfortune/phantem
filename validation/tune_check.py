"""Run-3 tuning scorecard: T1 classical gaps + frozen verdicts for ONE volume + config,
rendering only the evaluation window (no full-depth stacks) so a retune iteration gets
its numbers in a minute or two instead of a workstation cycle.

The evaluation window and metrics are ws_common's — identical to the official tiers, so a
scorecard PASS means the same thing as a scoreboard PASS. The envelope is the same
denoiser on the source crop vs the real stack (the frozen construction).

Run:  python tune_check.py macrophage2 path/to/candidate_config.json
      python tune_check.py Brno cfg.json --den median3 gauss1        (skip slow NLM)
"""
import argparse
import json
import time

import numpy as np
from scipy import ndimage
from skimage.restoration import denoise_nl_means, estimate_sigma

from ws_common import PKG, VOLUMES, window, describe_residual, gaps, verdict
import render_layers as RL


def den_median(v): return np.stack([ndimage.median_filter(s, size=3) for s in v])
def den_gauss(v): return np.stack([ndimage.gaussian_filter(s, 1.0) for s in v])
def den_nlm(v):
    out = []
    for s in v:
        sig = float(estimate_sigma(s))
        out.append(denoise_nl_means(s, h=0.8 * sig, sigma=sig, fast_mode=True,
                                    patch_size=5, patch_distance=6,
                                    preserve_range=True).astype(np.float32))
    return np.stack(out)


DEN = {'median3': den_median, 'gauss1': den_gauss, 'nlm': den_nlm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('volume', choices=list(VOLUMES))
    ap.add_argument('config')
    ap.add_argument('--den', nargs='+', default=list(DEN), choices=list(DEN))
    args = ap.parse_args()
    spec = VOLUMES[args.volume]
    cfg = json.load(open(args.config))

    sdir = PKG / 'renderer_code' / 'samples' / args.volume
    src = RL.load_source_from_files(str(sdir / 'tomogram.tif'), str(sdir / 'labels.tif'),
                                    spec['nmpp'], str(PKG / 'noise_crops' / spec['crop']))
    r = RL.Renderer(src)
    z0, z1 = spec['z']
    if spec['ywin']:
        (yy0, yy1), (xx0, xx1) = spec['ywin'], spec['xwin']
        roi = (xx0, yy0, xx1 - xx0, yy1 - yy0)
    else:
        roi = None
    t0 = time.time()
    noisy = np.stack([r.render_arrays(z, cfg, roi=roi)['noisy'] for z in range(z0, z1)])
    print(f'rendered {noisy.shape} window in {time.time() - t0:.0f}s', flush=True)

    real_full = RL._read_volume(str(sdir / 'tomogram.tif')).astype(np.float32)
    real = window(real_full, spec)
    crop = RL._read_volume(str(PKG / 'noise_crops' / spec['crop'])).astype(np.float32)

    print(f"\n{'denoiser':>8} | {'sd':>6} {'low':>6} {'mid':>6} {'high':>6} {'axial':>6} "
          f"| verdict   (gap / threshold per column)")
    n_pass = 0
    for dn in args.den:
        fn = DEN[dn]
        t0 = time.time()
        d_real = describe_residual(real, fn(real))
        env = gaps(describe_residual(crop, fn(crop)), d_real)
        g = gaps(describe_residual(noisy, fn(noisy)), d_real)
        ok = verdict(g, env)
        n_pass += ok
        th = dict(sd=0.2, axial=max(0.05, env['axial']),
                  **{k: max(2 * env[k], 0.2) for k in ('low', 'mid', 'high')})
        cells = ' '.join(f"{g[k]:6.3f}" for k in ('sd', 'low', 'mid', 'high', 'axial'))
        marks = ' '.join('✓' if g[k] <= th[k] else '✗'
                         for k in ('sd', 'low', 'mid', 'high', 'axial'))
        print(f"{dn:>8} | {cells} | {'PASS' if ok else 'fail':>4}  [{marks}]  "
              f"({time.time() - t0:.0f}s)", flush=True)
    print(f"\n{n_pass}/{len(args.den)} pass under the frozen criterion "
          f"(sd≤0.2; bands≤max(2·env,0.2); axial≤max(0.05,env))")


if __name__ == '__main__':
    main()
