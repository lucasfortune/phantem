"""Spectral helpers on in-plane patches: frequency grid, radial profile, band fractions, patch positions inside a
mask, and the summed cross- and power spectrum over slices or patches. Bands: low 0.005-0.08, mid 0.08-0.2,
high 0.2-0.5 cyc/px; patches are P x P pixels.
"""
import numpy as np

P = 32
KB = np.linspace(0, 0.5, 26)
BANDS = dict(low=(0.005, 0.08), mid=(0.08, 0.2), high=(0.2, 0.5))


def _kgrid(n):
    return np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :])


def _radial(spec2d, k):
    idx = np.digitize(k.ravel(), KB) - 1
    s = np.bincount(idx, spec2d.ravel(), len(KB))[:len(KB) - 1]
    c = np.bincount(idx, minlength=len(KB))[:len(KB) - 1]
    return s / np.maximum(c, 1)


def _bands(spec2d, k):
    tot = spec2d[(k >= 0.005) & (k < 0.5)].sum()
    return {b: float(spec2d[(k >= lo) & (k < hi)].sum() / tot) for b, (lo, hi) in BANDS.items()}


def _patches(mask2d):
    """Top-left corners of non-overlapping P x P patches entirely inside mask2d."""
    ys, xs = [], []
    for y in range(0, mask2d.shape[0] - P + 1, P):
        for x in range(0, mask2d.shape[1] - P + 1, P):
            if mask2d[y:y + P, x:x + P].all():
                ys.append(y); xs.append(x)
    return list(zip(ys, xs))


def cross_and_power(a, b, c, mask=None, step=2):
    """Summed in-plane cross-spectrum of (a, b) and power spectrum of c over slices (every `step`),
    either whole-slice (mask None) or over P x P patches inside the mask."""
    w = np.outer(np.hanning(P), np.hanning(P)) if mask is not None else None
    sab = sc = None; n = 0
    for z in range(0, a.shape[0], step):
        if mask is None:
            wz = np.outer(np.hanning(a.shape[1]), np.hanning(a.shape[2]))
            blocks = [(a[z], b[z], c[z], wz)]
        else:
            blocks = [(a[z, y:y + P, x:x + P], b[z, y:y + P, x:x + P], c[z, y:y + P, x:x + P], w)
                      for y, x in _patches(mask[z])]
        for pa, pb, pc, ww in blocks:
            fa, fb, fc = (np.fft.fft2((q - q.mean()) * ww) for q in (pa, pb, pc))
            xab, pcc = np.real(fa * np.conj(fb)), np.abs(fc) ** 2
            sab = xab if sab is None else sab + xab
            sc = pcc if sc is None else sc + pcc
            n += 1
    return sab, sc, n
