"""S3 — the difference-spectrum fit survives contamination the direct estimator cannot.

Known-truth construction (the noise_fit self-test scenario): synthetic v4 noise (truth
spectrum known) + 60 static dark dots at ~0.6x the noise sd. Panels:
  A  radial PSD: truth vs direct estimate on the dirty crop (poisoned at low k)
     vs difference-stack estimate (recovers truth).
  B  the plateau self-check: band power of the difference stack vs lag, showing the
     plateau at large lag that certifies the axial correlation has decayed.

Usage: python s3_diffspec.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'workstation_package' / 'renderer_code'))
from spectral_noise import spectral_noise

C_TRUTH, C_DIRECT, C_DIFF = '#33383d', '#b1382f', '#1a6faf'

prm = dict(a=-0.8, kc=0.27, b=3.0, B=1.6, theta=0.0, p=2.0, white=2.0)
truth = spectral_noise((64, 192, 192), seed=42, zc_amp=0.8, zc_lz=4.0, zc_kc=0.15,
                       zc_m=2.0, zc2_amp=0.55, zc2_lz=0.75, **prm) * 1.6
rng = np.random.default_rng(7)
yy, xx = np.mgrid[0:192, 0:192]
dots = np.zeros((192, 192), np.float32)
for _ in range(60):
    cy, cx, rr = rng.uniform(4, 188), rng.uniform(4, 188), rng.uniform(1.5, 4)
    dots -= 3.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rr * rr))
dirty = truth + dots[None]


def radial_psd(vol):
    H, W = vol.shape[-2:]
    P = np.zeros((H, W))
    for s in vol:
        P += np.abs(np.fft.fft2(s - s.mean())) ** 2
    P /= len(vol)
    ky = np.fft.fftfreq(H)[:, None]; kx = np.fft.fftfreq(W)[None, :]
    k = np.hypot(kx, ky)
    kb = np.logspace(np.log10(0.012), np.log10(0.5), 24)
    r = np.array([P[m].mean() if (m := (k >= a) & (k < b)).any() else np.nan
                  for a, b in zip(kb[:-1], kb[1:])])
    return np.sqrt(kb[:-1] * kb[1:]), r


def band_power_at_lag(vol, d, bands):
    diff = (vol[:-d] - vol[d:]) / np.sqrt(2.0)
    H, W = diff.shape[-2:]
    P = np.zeros((H, W))
    for s in diff:
        P += np.abs(np.fft.fft2(s - s.mean())) ** 2
    P /= len(diff)
    ky = np.fft.fftfreq(H)[:, None]; kx = np.fft.fftfreq(W)[None, :]
    k = np.hypot(kx, ky)
    return [P[(k >= lo) & (k < hi)].mean() for lo, hi in bands]


fig, (axA, axB) = plt.subplots(
    1, 2, figsize=(7.0, 2.9),
    gridspec_kw=dict(left=0.09, right=0.98, bottom=0.17, top=0.87, wspace=0.33))

kc_, p_truth = radial_psd(truth)
_, p_direct = radial_psd(dirty)
D = 24
diffstack = (dirty[:-D] - dirty[D:]) / np.sqrt(2.0)
_, p_diff = radial_psd(diffstack)
axA.loglog(kc_, p_truth, color=C_TRUTH, lw=2.2, label='truth (clean noise)')
axA.loglog(kc_, p_direct, color=C_DIRECT, lw=1.5, label='direct, contaminated crop')
axA.loglog(kc_, p_diff, color=C_DIFF, lw=1.5, ls='--', label=f'difference stack (lag {D})')
axA.set_xlabel('k (cyc/px)', fontsize=8)
axA.set_ylabel('radial power', fontsize=8)
axA.set_title('A   static contamination cancels in differences', fontsize=9, loc='left')
axA.legend(fontsize=7, frameon=False)

bands = [(0.02, 0.08), (0.08, 0.2), (0.2, 0.5)]
lags = [1, 2, 3, 4, 6, 8, 12, 16, 24]
bp = np.array([band_power_at_lag(dirty, d, bands) for d in lags])
labels = ['low k', 'mid k', 'high k']
cols = ['#1a6faf', '#178f65', '#7c4d9f']
for j in range(3):
    axB.plot(lags, bp[:, j] / bp[-1, j], 'o-', ms=4, lw=1.4, color=cols[j],
             label=labels[j])
axB.axhline(1.0, color='#999999', lw=0.8, ls=(0, (4, 3)))
axB.axhspan(0.9, 1.1, color='#eeeeee', zorder=0)
axB.set_xlabel('lag d (slices)', fontsize=8)
axB.set_ylabel('P$_{diff}$(d) / P$_{diff}$(D)', fontsize=8)
axB.set_title('B   plateau check (band-resolved)', fontsize=9, loc='left')
axB.legend(fontsize=7, frameon=False, loc='lower right')
for ax in (axA, axB):
    ax.tick_params(labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

for ext in ('png', 'pdf'):
    fig.savefig(HERE.parent / 'figures' / f's3_diffspec.{ext}', dpi=300)
print('wrote s3_diffspec.png')
