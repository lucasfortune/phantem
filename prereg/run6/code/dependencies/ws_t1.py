"""Step 2 — T1 residual-behavior equivalence, classical tier + BM3D, on the rendered stacks.

Reproduces the frozen classical tier (median/gauss/NLM) for continuity checking and adds BM3D.
For each volume x denoiser: gaps of pair/white/v1ctrl vs real, envelope from the source crop,
verdicts under the frozen §4 criterion.

Run:  python ws_t1.py                (all volumes, all denoisers)
      python ws_t1.py Brno S.pombe   (subset)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage
from skimage.restoration import denoise_nl_means, estimate_sigma

from ws_common import PKG, VOLUMES, window, describe_residual, gaps, verdict
import render_layers as RL

try:
    import bm3d
    HAVE_BM3D = True
except ImportError:
    HAVE_BM3D = False
    print('bm3d not installed -- classical trio only (pip install bm3d)', flush=True)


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
def den_bm3d(v):
    out = []
    for s in v:
        sig = float(estimate_sigma(s))
        out.append(bm3d.bm3d(s, sigma_psd=sig).astype(np.float32))
    return np.stack(out)


DEN = {'median3': den_median, 'gauss1': den_gauss, 'nlm': den_nlm}
if HAVE_BM3D:
    DEN['bm3d'] = den_bm3d


def run(name):
    spec = VOLUMES[name]
    sdir = PKG / 'stacks' / name
    real_full = RL._read_volume(
        str(PKG / 'renderer_code' / 'samples' / name / 'tomogram.tif')).astype(np.float32)
    vols = {'real': window(real_full, spec)}
    for tag in ('noisy', 'white', 'v1ctrl'):
        vols[tag] = window(tifffile.imread(sdir / f'{tag}.tif'), spec)
    crop = RL._read_volume(str(PKG / 'noise_crops' / spec['crop'])).astype(np.float32)
    out = {}
    for dn, fn in DEN.items():
        t0 = time.time()
        d_real = describe_residual(vols['real'], fn(vols['real']))
        env = gaps(describe_residual(crop, fn(crop)), d_real)
        row = dict(env=env)
        for tag in ('noisy', 'white', 'v1ctrl'):
            g = gaps(describe_residual(vols[tag], fn(vols[tag])), d_real)
            row[tag] = dict(gaps=g, ok=verdict(g, env))
        print(f"{name:>12} {dn:>8}: pair {'PASS' if row['noisy']['ok'] else 'fail'} | "
              f"white outside {not row['white']['ok']} | v1 outside {not row['v1ctrl']['ok']} "
              f"({time.time()-t0:.0f}s)", flush=True)
        out[dn] = row
    return out


if __name__ == '__main__':
    results = {}
    for n in (sys.argv[1:] or list(VOLUMES)):
        results[n] = run(n)
    json.dump(results, open(PKG / 'ws_t1_scores.json', 'w'), indent=1, default=float)
    print('wrote ws_t1_scores.json')
