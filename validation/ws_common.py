"""Shared registry + metrics for the workstation runs. Import from the package root."""
import sys
from pathlib import Path

import numpy as np

# repo root (this file lives in validation/); data folders (renderer_code/samples,
# noise_crops, configs_final, configs_v2) sit at the root -- see README data setup
PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / 'renderer_code'))

# volume registry: evaluation z-block and spatial window match the classical tier exactly
# (CLAIM3_PROTOCOL.md §3b), so ML-tier numbers are directly comparable.
VOLUMES = {
    'macrophage2': dict(nmpp=4.0, crop='sample5_input1.npy',
                        z=(96, 160), ywin=None, xwin=None,
                        struct_axis='vertical'),   # in-plane anisotropy: streaks along y
    'Brno':        dict(nmpp=0.784, crop='sample1_input1.npy',
                        z=(28, 92), ywin=(72, 584), xwin=(70, 582),
                        struct_axis='vertical'),
    'jurkat1':     dict(nmpp=4.0, crop='sample4_input2.npy',
                        z=(200, 264), ywin=(5, 245), xwin=(130, 370),
                        struct_axis='vertical'),
    'C.eleg':      dict(nmpp=1.348, crop='sample2_input2.npy',
                        z=(0, 57), ywin=(22, 406), xwin=(64, 448),
                        struct_axis='horizontal'),
    'Enco':        dict(nmpp=2.638, crop='sample3_input3.npy',
                        z=(0, 40), ywin=(13, 189), xwin=(16, 304),
                        struct_axis='horizontal'),
    'S.pombe':     dict(nmpp=1.349, crop='sample6_input4.npy',
                        z=(0, 33), ywin=(8, 392), xwin=(200, 584),
                        struct_axis='horizontal'),
}
ML_SUBSET = ('macrophage2', 'Brno', 'jurkat1')   # deep tier; classical runs all six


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
    """The accepted product-mode criterion (CLAIM3_PROTOCOL.md §4). FROZEN — do not move."""
    ok_sd = g['sd'] <= 0.2
    ok_ch = all(g[k] <= max(2 * env[k], 0.2) for k in ('low', 'mid', 'high'))
    ok_ax = g['axial'] <= max(0.05, env['axial'])
    return bool(ok_sd and ok_ch and ok_ax)
