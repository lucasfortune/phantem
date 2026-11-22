"""Window cutting and residual metrics.

`window` cuts a volume to its window; `describe_residual` summarises a residual (input minus
denoised): sd, power fractions in three bands (0.005-0.08, 0.08-0.2, 0.2-0.5 cyc/px) and the
adjacent-slice correlation zr1; `gaps` compares two such summaries (|log2 ratio| per statistic,
absolute difference for zr1); `verdict` applies the pass criterion against a reference range.
"""
import sys
from pathlib import Path

import numpy as np

def window(vol, spec):
    z0, z1 = spec['z']
    v = vol[z0:z1] if vol.shape[0] > (z1 - z0) else vol
    if spec['ywin']:
        y, x = spec['ywin'], spec['xwin']
        v = v[:, y[0]:y[1], x[0]:x[1]]
    return v


def band_fracs(vol):
    ny, nx = vol.shape[-2:]
    ky = np.fft.fftfreq(ny)[:, None]; kx = np.fft.fftfreq(nx)[None, :]
    kr = np.hypot(kx, ky)
    ms = [(kr >= lo) & (kr < hi) for lo, hi in ((0.005, 0.08), (0.08, 0.2), (0.2, 0.5))]
    acc = np.zeros(3); tot = 0.0
    for s in vol[::4]:
        p = np.abs(np.fft.fft2(s - s.mean())) ** 2
        tot += p.sum()
        for i, m in enumerate(ms):
            acc[i] += p[m].sum()
    return acc / tot


def zr1(vol):
    c = vol - vol.mean(axis=(1, 2), keepdims=True)
    return float(np.mean([np.corrcoef(c[i].ravel(), c[i + 1].ravel())[0, 1]
                          for i in range(0, len(c) - 1, 4)]))


def describe_residual(inp, out):
    res = np.asarray(inp, np.float32) - np.asarray(out, np.float32)
    bf = band_fracs(res)
    return dict(sd=float(res.std()), low=float(bf[0]), mid=float(bf[1]),
                high=float(bf[2]), zr1=zr1(res))


def gaps(a, b):
    g = {k: float(abs(np.log2(max(a[k], 1e-9) / max(b[k], 1e-9))))
         for k in ('sd', 'low', 'mid', 'high')}
    g['axial'] = float(abs(a['zr1'] - b['zr1']))
    return g


def verdict(g, env):
    """Pass criterion for residual gaps `g` against a reference range `env`: sd gap <= 0.2,
    each band gap <= max(2 * env, 0.2), axial gap <= max(0.05, env)."""
    ok_sd = g['sd'] <= 0.2
    ok_ch = all(g[k] <= max(2 * env[k], 0.2) for k in ('low', 'mid', 'high'))
    ok_ax = g['axial'] <= max(0.05, env['axial'])
    return bool(ok_sd and ok_ch and ok_ax)
