"""Step 0b — production-budget noise refits (the designed attack on the axial residual).

Per crop: back up the fast sidecar to <crop>.noisefit.fast.json, refit with
fit_noise_from_crop(fast=False) (identical procedure, full multi-start, maxiter 1200 —
the code's own production budget), and print a before/after axial diagnostic: band-resolved
r(d) of synthesized noise vs the real crop (static component removed from both).

The refit REPLACES the live sidecar, so a subsequent ws_render_stacks.py run deploys it
automatically. Configs (sd values, windows) are untouched. To roll back a crop:
copy the .fast.json back over the .json.

After refitting:  python ws_render_stacks.py && python ws_t1.py && python ws_t2_careamics.py
(fresh stacks/ -- delete or move the old ones first if you want to keep them).

Run:  python ws_refit.py                (all six crops)
      python ws_refit.py macrophage2    (subset)
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from ws_common import PKG, VOLUMES

sys.path.insert(0, str(PKG / 'renderer_code'))
import noise_fit as NF
from spectral_noise import spectral_noise

BANDS = (('low', 0.02, 0.08), ('mid', 0.08, 0.2), ('high', 0.2, 0.5))


def zdetrend(v):
    v = v - v.mean(axis=0, keepdims=True)
    return v / v.std()


def band_filter(v, lo, hi):
    ky = np.fft.fftfreq(v.shape[1])[:, None]
    kx = np.fft.fftfreq(v.shape[2])[None, :]
    m = (np.hypot(kx, ky) >= lo) & (np.hypot(kx, ky) < hi)
    return np.real(np.fft.ifft2(np.fft.fft2(v, axes=(1, 2)) * m, axes=(1, 2)))


def rcurve(v, dmax=8):
    out = []
    for d in range(1, dmax + 1):
        a, b = v[:-d], v[d:]
        a = a - a.mean(axis=(1, 2), keepdims=True)
        b = b - b.mean(axis=(1, 2), keepdims=True)
        out.append(float(np.mean(np.sum(a * b, (1, 2)) /
                                 np.sqrt(np.sum(a * a, (1, 2)) * np.sum(b * b, (1, 2))))))
    return np.array(out)


def axial_err(crop, prm):
    """mean |r_synth(d) - r_real(d)| over d=1..8, per band + full."""
    syn = zdetrend(np.asarray(
        spectral_noise(shape=crop.shape, seed=7, **prm['params'], **prm['band'],
                       **prm['zc']), np.float64))
    real = zdetrend(crop)
    out = {}
    for name, lo, hi in (('full', 0.005, 0.5),) + BANDS:
        out[name] = float(np.abs(rcurve(band_filter(syn, lo, hi)) -
                                 rcurve(band_filter(real, lo, hi))).mean())
    return out


def refit(name):
    spec = VOLUMES[name]
    crop_p = PKG / 'noise_crops' / spec['crop']
    side = crop_p.with_name(crop_p.name + '.noisefit.json')
    back = crop_p.with_name(crop_p.name + '.noisefit.fast.json')
    if side.exists() and not back.exists():
        shutil.copy2(side, back)
    old = json.loads(back.read_text()) if back.exists() else None
    crop = np.load(crop_p).astype(np.float64)

    t0 = time.time()
    new = NF.fit_noise_from_crop(str(crop_p), fast=False, use_cache=False)
    rep = dict(volume=name, crop=spec['crop'], fit_seconds=round(time.time() - t0, 1),
               loss_fast=(old or {}).get('loss'), loss_prod=new['loss'],
               zc_fast=(old or {}).get('zc'), zc_prod=new['zc'],
               axial_err_prod=axial_err(crop, new))
    if old:
        rep['axial_err_fast'] = axial_err(crop, old)
    print(f"[{name}] {rep['fit_seconds']:.0f}s  loss {rep['loss_fast']} -> "
          f"{rep['loss_prod']:.5f}", flush=True)
    if old:
        for b in ('full',) + tuple(n for n, _, _ in BANDS):
            print(f"    axial |err| {b:>5}: fast {rep['axial_err_fast'][b]:.4f} -> "
                  f"prod {rep['axial_err_prod'][b]:.4f}", flush=True)
    return rep


if __name__ == '__main__':
    reports = []
    for n in (sys.argv[1:] or list(VOLUMES)):
        reports.append(refit(n))
        json.dump(reports, open(PKG / 'ws_refit_report.json', 'w'), indent=1,
                  default=float)
    print('wrote ws_refit_report.json — now rerun ws_render_stacks / ws_t1 / ws_t2')
