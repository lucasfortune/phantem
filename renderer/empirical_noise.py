"""Empirical, non-parametric noise from a background crop.

The 3-D power spectrum of the background crop is estimated (per-slice mean removed; full-depth
Tukey(0.1) taper in z, Hann in-plane), interpolated onto the target
volume's frequency grid, and imposed on Gaussian white noise. Anisotropy, banding lines, CTF
notches and axial correlation are carried by the spectrum itself, with no model form. The unit
field is scaled by the high-k floor rule (`floor_sd`, the estimator of
`noise_fit.floor_matched_sd`).

Limits: frequencies below 1/(crop size) in-plane and 1/(crop depth) axially are not resolved
(the interpolation holds the lowest resolved bin); the field is periodic; and, unlike the
parametric robust fit, the estimate is not robust to static contamination of the crop.

The spectrum is estimated on the raw crop, not on a slice-difference stack: the difference
stack's axial spectrum is the noise's multiplied by (1 - cos 2 pi kz D), which suppresses power
near kz = 0, where the slow axial component lives. A full-length gentle taper keeps the narrow
kz peak intact.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy.interpolate import RegularGridInterpolator

import paths as PATHS                                                     # noqa: E402
import noise_fit as NF                                                    # noqa: E402

def psd3(crop):
    """3-D PSD of the crop: per-slice mean removed, Tukey(0.1) in z over the full depth, Hann
    in-plane. Returned fftshifted, with its (kz, ky, kx) axes in cycles/voxel."""
    from scipy.signal.windows import tukey
    f = np.asarray(crop, np.float64)
    f = f - f.mean(axis=(1, 2), keepdims=True)
    Z, Y, X = f.shape
    w = (tukey(Z, 0.1)[:, None, None] * np.hanning(Y)[None, :, None]
         * np.hanning(X)[None, None, :])
    p = np.abs(sfft.fftn(f * w, workers=-1)) ** 2 / (w ** 2).sum()
    axes = [np.fft.fftshift(np.fft.fftfreq(n)) for n in (Z, Y, X)]
    return np.fft.fftshift(p), axes


def synthesize(psd, axes, shape, seed=0):
    """Unit-sd Gaussian field of `shape` whose 3-D spectrum is `psd` (log-linear interpolation)."""
    logp = np.log(np.maximum(psd, psd[psd > 0].min()))
    # periodic padding so the interpolator covers [-0.5, 0.5] on every axis
    pad_axes, pl = [], logp
    for ax, a in enumerate(axes):
        step = a[1] - a[0]
        pl = np.concatenate([np.take(pl, [-1], axis=ax), pl, np.take(pl, [0], axis=ax)], axis=ax)
        pad_axes.append(np.r_[a[0] - step, a, a[-1] + step])
    itp = RegularGridInterpolator(pad_axes, pl, bounds_error=False, fill_value=None)
    k = [np.fft.fftfreq(n) for n in shape]
    KZ, KY, KX = np.meshgrid(*k, indexing="ij")
    amp = np.exp(0.5 * itp(np.stack([KZ, KY, KX], -1).reshape(-1, 3))).reshape(shape)
    amp[0, 0, 0] = 0.0
    rng = np.random.default_rng(seed)
    W = sfft.fftn(rng.standard_normal(shape), workers=-1)
    out = np.real(sfft.ifftn(W * amp, workers=-1))
    return (out / out.std()).astype(np.float32)


def floor_sd(unit_field, target_volume):
    """Output sd by the high-k floor rule: target high-band (0.2-0.5 cyc/px) floor from
    large-lag slice differences, unit floor from the generated field (same median-of-patches
    estimator)."""
    band = [(0.2, 0.5)]
    v = np.asarray(target_volume, np.float64)
    D = min(NF.ROBUST_MAX_D, max(v.shape[0] // 2, 1))
    p_t = float(NF._band_power(v, D, band)[0])
    g = np.asarray(unit_field[:min(24, unit_field.shape[0])], np.float64)
    p_u = float(NF._band_power(g, 0, band)[0])
    return float(np.sqrt(max(p_t, 1e-12) / max(p_u, 1e-12)))


def emp_noise(crop, shape, seed=0):
    psd, axes = psd3(crop)
    return synthesize(psd, axes, shape, seed=seed)


# =============================================================================================
def _band_stats(v):
    """Band power fractions and band-resolved axial r(1..3) (static removed)."""
    v = np.asarray(v, np.float64)
    v = v - v.mean(axis=0, keepdims=True)
    v = v - v.mean(axis=(1, 2), keepdims=True)
    Z, Y, X = v.shape
    F = np.fft.fft2(v * np.outer(np.hanning(Y), np.hanning(X)))
    k = np.hypot(np.fft.fftfreq(Y)[:, None], np.fft.fftfreq(X)[None, :])
    tot = np.mean(np.abs(F[:, k > 0.005]) ** 2) * (k > 0.005).sum()
    out = {}
    for b, (lo, hi) in dict(low=(0.02, 0.08), mid=(0.08, 0.2), high=(0.2, 0.5)).items():
        m = (k >= lo) & (k < hi)
        f = F[:, m]
        p0 = np.mean(np.abs(f) ** 2)
        out[b + "_frac"] = float(p0 * m.sum() / tot)
        out[b + "_r"] = [float(np.real(np.mean(f[:-d] * np.conj(f[d:]))) / p0) for d in (1, 2, 3)]
    return out
