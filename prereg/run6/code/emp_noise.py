"""EMP arm (RUN6_PLAN §3.1): empirical, non-parametric noise from a background crop.

    python emp_noise.py            # self-test: a known v4 field survives the EMP pipeline

The 3-D power spectrum of the background crop is estimated (per-slice mean removed; full-depth
Tukey(0.1) taper in z, Hann in-plane), interpolated onto the target
volume's frequency grid, and imposed on Gaussian white noise. Anisotropy, banding lines, CTF
notches and axial correlation are carried by the spectrum itself, with no model form. The unit
field is deployed by the same floor rule as the pair (`noise_fit.floor_matched_sd`'s estimator).

Declared limits: frequencies below 1/(crop size) in-plane and 1/(crop depth) axially are not
resolved (the interpolation holds the lowest resolved bin); the field is periodic; and, unlike the
parametric fit, the estimate is NOT robust to static contamination of the crop.

⛔ **Why the raw crop and not the difference stack (self-test, 2026-09-29).** The plan's first
specification used the fit's difference stack (x_z - x_{z+D})/sqrt2. Its axial spectrum is the
noise's multiplied by (1 - cos 2 pi kz D), which suppresses power near kz = 0 -- exactly where the
slow axial component lives -- and a Hann window over 64-slice blocks smears the narrow kz peak
further. On a known v4 field the low-band axial r(1..3) came back 0.04-0.05 low (outside the
+-0.015 realisation spread). The raw crop with a full-length gentle taper is unbiased.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "workstation_package" / "renderer_code"))  # identical copy (build checks)
sys.path.insert(0, str(HERE.parent / "renderer_code"))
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
    """Deployment sd by the frozen floor rule: target high-band floor from large-lag slice
    differences, unit floor from the generated field (same median-of-patches estimator)."""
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


def _selftest():                                                          # pragma: no cover
    import json
    import spectral_noise as SN
    ok = True
    side = json.load(open(HERE.parent / "workstation_package" / "noise_crops"
                          / "sample5_input1.npy.noisefit.json"))
    kw = dict(**side["params"], **side["band"], **side["zc"])
    # BIAS test: EMP averaged over four independent crops of a known v4 model vs the model's own
    # mean over four target-shape realisations. A single crop's estimate scatters by ~+-0.03 on
    # the low-band axial r (finite depth); that is estimation variance, not bias.
    refs = [_band_stats(SN.spectral_noise((100, 256, 256), seed=s, **kw)) for s in (22, 31, 32, 33)]
    a = {k: np.mean([np.atleast_1d(r[k]) for r in refs], 0) for k in refs[0]}
    emps = [_band_stats(emp_noise(SN.spectral_noise((100, 200, 200), seed=s, **kw),
                                  (100, 256, 256), seed=s + 100)) for s in (21, 41, 51, 61)]
    b = {k: np.mean([np.atleast_1d(r[k]) for r in emps], 0) for k in emps[0]}
    ref = SN.spectral_noise((100, 256, 256), seed=22, **kw)
    emp = emp_noise(SN.spectral_noise((100, 200, 200), seed=21, **kw), (100, 256, 256), seed=23)
    print("[1] EMP (mean of 4 crops) reproduces a known v4 model's band powers and axial r(1..3)")
    for key in a:
        va, vb = np.atleast_1d(a[key]), np.atleast_1d(b[key])
        tol = 0.02
        good = bool(np.all(np.abs(va - vb) <= tol))
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {key:10s} v4 {np.round(va, 3)}  emp {np.round(vb, 3)}")
    print("[2] floor rule: EMP deployed on a v4 target recovers the target's sd")
    tgt = 2.5 * ref
    sd = floor_sd(emp, tgt)
    good = abs(sd - 2.5) / 2.5 < 0.05
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] deployed sd {sd:.3f} vs 2.5")
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":                                                # pragma: no cover
    raise SystemExit(_selftest())
