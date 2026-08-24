"""F2 — noise-model anatomy: real background crop vs synthesized model noise.

Three panels, same estimator applied to both volumes (macrophage2 exemplar,
sample5_input1 + its fitted sidecar):
  A  radial power spectrum          (the power-law/cutoff/white base)
  B  angular power profile          (anisotropy lobe + banding)
  C  axial correlation r(d) by band (the k-dependent v3 term: low-k correlated,
                                     high-k nearly independent)
Both volumes get their per-pixel z-mean removed first (kills any static component;
same convention as the fit). Model volume synthesized at the sidecar parameters.

Usage: python f2_noise_anatomy.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PKG = ROOT / 'workstation_package'
sys.path.insert(0, str(PKG / 'renderer_code'))
from spectral_noise import spectral_noise

C_REAL = '#33383d'
C_MODEL = '#c26d21'
BANDS = {'low k (0.02–0.08)': (0.02, 0.08, '#1a6faf'),
         'high k (0.2–0.5)': (0.2, 0.5, '#7c4d9f')}


def zdetrend(v):
    v = v.astype(np.float64)
    v = v - v.mean(axis=0, keepdims=True)      # static component out
    return v / v.std()


def spectra(v):
    """mean per-slice periodogram -> (k bins, radial P), (theta bins, angular P)"""
    Z, H, W = v.shape
    P = np.zeros((H, W))
    for s in v:
        P += np.abs(np.fft.fft2(s - s.mean())) ** 2
    P /= Z * P.sum()
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.fftfreq(W)[None, :]
    k = np.hypot(kx, ky)
    th = np.rad2deg(np.arctan2(ky, kx)) % 180.0
    kb = np.logspace(np.log10(0.012), np.log10(0.5), 26)
    rad = np.array([P[m].mean() if (m := (k >= a) & (k < b)).any() else np.nan
                    for a, b in zip(kb[:-1], kb[1:])])
    ann = (k >= 0.05) & (k < 0.35)
    tb = np.linspace(0, 180, 25)
    angp = np.array([P[ann & (th >= a) & (th < b)].mean()
                     for a, b in zip(tb[:-1], tb[1:])])
    kc = np.sqrt(kb[:-1] * kb[1:])
    tc = 0.5 * (tb[:-1] + tb[1:])
    return kc, rad, tc, angp / angp.mean()


def band_filter(v, lo, hi):
    Z, H, W = v.shape
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.fftfreq(W)[None, :]
    m = (np.hypot(kx, ky) >= lo) & (np.hypot(kx, ky) < hi)
    return np.real(np.fft.ifft2(np.fft.fft2(v, axes=(1, 2)) * m, axes=(1, 2)))


def rd(v, dmax=12):
    out = []
    for d in range(1, dmax + 1):
        a, b = v[:-d], v[d:]
        a = a - a.mean(axis=(1, 2), keepdims=True)
        b = b - b.mean(axis=(1, 2), keepdims=True)
        r = np.sum(a * b, axis=(1, 2)) / np.sqrt(
            np.sum(a * a, axis=(1, 2)) * np.sum(b * b, axis=(1, 2)))
        out.append(float(r.mean()))
    return np.arange(1, dmax + 1), np.array(out)


def main():
    crop = np.load(PKG / 'noise_crops' / 'sample5_input1.npy').astype(np.float64)
    fit = json.load(open(PKG / 'noise_crops' / 'sample5_input1.npy.noisefit.json'))
    model = spectral_noise(shape=crop.shape, seed=7,
                           **fit['params'], **fit['band'], **fit['zc'])
    real, synth = zdetrend(crop), zdetrend(np.asarray(model, np.float64))

    fig, (axA, axB, axC) = plt.subplots(
        1, 3, figsize=(7.4, 2.7),
        gridspec_kw=dict(left=0.075, right=0.985, bottom=0.19, top=0.86, wspace=0.42))

    for v, c, lab in ((real, C_REAL, 'real crop'), (synth, C_MODEL, 'model')):
        kc, radp, tc, angp = spectra(v)
        axA.loglog(kc, radp, color=c, lw=1.6, label=lab)
        axB.plot(tc, angp, color=c, lw=1.6, label=lab)
    axA.set_xlabel('k (cyc/px)', fontsize=8)
    axA.set_ylabel('power (norm.)', fontsize=8)
    axA.set_title('A   radial spectrum', fontsize=9, loc='left')
    axA.legend(fontsize=7, frameon=False)
    axB.set_xlabel('θ (deg)', fontsize=8)
    axB.set_ylabel('power / mean', fontsize=8)
    axB.set_title('B   angular profile  (k 0.05–0.35)', fontsize=9, loc='left')
    axB.axvline(fit['params']['theta'] % 180, color='#999999', lw=0.8, ls=':')
    axB.text(fit['params']['theta'] % 180 + 3, axB.get_ylim()[0], 'θ₀',
             fontsize=7, color='#777777', va='bottom')

    for lab, (lo, hi, c) in BANDS.items():
        for v, ls, tag in ((real, '-', 'real'), (synth, '--', 'model')):
            d, r = rd(band_filter(v, lo, hi))
            axC.plot(d, r, color=c, ls=ls, lw=1.6, label=f'{lab}, {tag}')
    axC.axhline(0, color='#bbbbbb', lw=0.7)
    axC.set_xlabel('slice lag d', fontsize=8)
    axC.set_ylabel('axial correlation r(d)', fontsize=8)
    axC.set_title('C   axial correlation by band', fontsize=9, loc='left')
    axC.legend(fontsize=6.2, frameon=False, handlelength=1.6)
    for ax in (axA, axB, axC):
        ax.tick_params(labelsize=7)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

    for ext in ('png', 'pdf'):
        fig.savefig(HERE.parent / 'figures' / f'f2_noise_anatomy.{ext}', dpi=300)
    print('wrote f2_noise_anatomy.png')


if __name__ == '__main__':
    main()
