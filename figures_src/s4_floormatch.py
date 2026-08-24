"""S4 — floor-matched amplitude: the two stack regimes.

Per exemplar (macrophage2 = conserved-floor, Brno = whole-spectrum): radial noise PSD of
the real evaluation window's difference stack (its own noise, structure cancelled) vs the
source crop's noise at (i) native crop amplitude and (ii) the floor-matched deployed
amplitude. Conserved-floor: native already sits on the target floor (scaling to total sd
would overshoot). Whole-spectrum: native under-noises; floor matching scales it up.

Usage: python s4_floormatch.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tifffile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PKG = ROOT / 'workstation_package'
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / 'renderer_code'))
from ws_common import VOLUMES, window

CASES = [('macrophage2', 1.546, 'conserved-floor regime'),
         ('Brno', 32.25, 'whole-spectrum regime')]
D = 16


def diff_radial(vol, d=D):
    diff = (vol[:-d] - vol[d:]) / np.sqrt(2.0)
    H, W = diff.shape[-2:]
    P = np.zeros((H, W))
    for s in diff:
        P += np.abs(np.fft.fft2(s - s.mean())) ** 2
    P /= len(diff) * H * W
    ky = np.fft.fftfreq(H)[:, None]; kx = np.fft.fftfreq(W)[None, :]
    k = np.hypot(kx, ky)
    kb = np.logspace(np.log10(0.012), np.log10(0.5), 24)
    r = np.array([P[m].mean() if (m := (k >= a) & (k < b)).any() else np.nan
                  for a, b in zip(kb[:-1], kb[1:])])
    return np.sqrt(kb[:-1] * kb[1:]), r


fig, axes = plt.subplots(
    1, 2, figsize=(7.0, 2.9),
    gridspec_kw=dict(left=0.09, right=0.98, bottom=0.17, top=0.84, wspace=0.30))

for ax, (name, sd_dep, regime) in zip(axes, CASES):
    spec = VOLUMES[name]
    real = window(tifffile.imread(
        PKG / 'renderer_code' / 'samples' / name / 'tomogram.tif').astype(np.float64), spec)
    crop = np.load(PKG / 'noise_crops' / spec['crop']).astype(np.float64)
    crop = crop - crop.mean(axis=0, keepdims=True)      # static component out
    sd_native = crop.std()
    k1, p_real = diff_radial(real)
    _, p_crop = diff_radial(crop)
    ax.loglog(k1, p_real, color='#33383d', lw=2.2, label='real window (diff stack)')
    ax.loglog(k1, p_crop, color='#7c4d9f', lw=1.4, ls=':',
              label=f'crop noise, native sd {sd_native:.2f}')
    ax.loglog(k1, p_crop * (sd_dep / sd_native) ** 2, color='#c26d21', lw=1.6, ls='--',
              label=f'floor-matched, sd {sd_dep:g}')
    ax.axvspan(0.2, 0.5, color='#eeeeee', zorder=0)
    ax.text(0.31, ax.get_ylim()[0] * 1.4, 'matched\nband', fontsize=6.5, ha='center',
            color='#777777')
    ax.set_xlabel('k (cyc/px)', fontsize=8)
    ax.set_title(f'{name}: {regime}', fontsize=9, loc='left')
    ax.legend(fontsize=6.6, frameon=False, loc='lower left')
    ax.tick_params(labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('radial noise power', fontsize=8)

for ext in ('png', 'pdf'):
    fig.savefig(HERE.parent / 'figures' / f's4_floormatch.{ext}', dpi=300)
print('wrote s4_floormatch.png')
