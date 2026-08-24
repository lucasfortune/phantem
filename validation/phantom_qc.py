"""Claim-2 corruption suite: damage vs detectability of corrupted (tomogram, labels) inputs.

For each sample and each synthetic corruption of its label stack, this computes:

  damage     mean |phantom(corrupted) - phantom(ideal)| voxelwise, in noise-sd units --
             ground truth for how much the corruption actually harms the benchmark pair
             (computable only because the corruption is synthetic).
  Test M     misalignment: residual variance vs trial x-shift of the labels, restricted to a
             boundary shell (that is where the signal lives; the class interior only dilutes
             it). Reports the argmin (the recovered shift) and the curve depth.
  Test S     leftover structure: per-class block-mean variance of the residual vs a
             mask-matched null rendered from the sample's own noise model, plus the tail
             fraction (|residual| > 4 noise-sd). Scores are compared per sample against the
             clean condition -- clean baselines are far above 1.0 because real classes carry
             genuine texture, exactly as claim 1 found for its purity metric.
  Test R     intensity fidelity: per-class |mean(real - phantom)| in noise-sd units.

The phantom here is the DEFAULT config (no hand-tuned objects): the suite is then fully
scripted, and hand tuning only ever reduces the residual the tests read.

Usage: python phantom_qc.py [sample ...]   (default: all six bundled samples)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent.parent   # repo root; renderer_code/ + samples at root
sys.path.insert(0, str(HERE / 'renderer_code'))
import render_layers as RL                                            # noqa: E402

SAMPLES = {  # name -> nm/px ; claim-1 setting in comments
    'Brno': 0.784,          # s1
    'C.eleg': 1.348,        # s2
    'Enco': 2.638,          # s3
    'S.pombe': 1.349,       # s6
    'jurkat1': 4.0,         # s4
    'macrophage2': 4.0,     # s5
}
ROOT = HERE / 'renderer_code' / 'samples'
BLK = 8
ERODE = 2
S_PLANES = 24        # planes sampled by Test S / R
M_PLANES = 32        # planes sampled by Test M
SHELL = 4            # boundary-shell half-width for Test M, in voxels
MIN_CLASS_PX = 5000  # smallest per-slice-sampled class Test S reports on


# ---- corruptions ----------------------------------------------------------------------------
def shift_axis(lab, d, axis):
    out = np.zeros_like(lab)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    src[axis] = slice(None, -d) if d > 0 else slice(-d, None)
    dst[axis] = slice(d, None) if d > 0 else slice(None, d)
    out[tuple(dst)] = lab[tuple(src)]
    return out


def delete_components(lab, frac, cc_cache, seed=0):
    rng = np.random.default_rng(seed)
    out = lab.copy()
    for v, (cc, n) in cc_cache.items():
        if n == 0:
            continue
        kill = rng.random(n + 1) < frac
        kill[0] = False
        out[kill[cc]] = 0
    return out


def morph(lab, r, mode):
    """Erode or dilate every non-background class by r voxels (2-D, per plane)."""
    out = lab.copy()
    st = ndimage.generate_binary_structure(2, 1)
    for z in range(lab.shape[0]):
        sl = lab[z]
        if mode == 'erode':
            m = ndimage.binary_erosion(sl > 0, st, iterations=r)
            out[z] = np.where(m, sl, 0)
        else:
            grown = ndimage.grey_dilation(sl, footprint=ndimage.iterate_structure(st, r))
            out[z] = np.where(sl > 0, sl, grown)
    return out


def conditions(lab0, cc_cache):
    yield 'clean', lab0
    for d in (1, 2, 4, 8, 16):
        yield f'sx{d}', shift_axis(lab0, d, 2)
    for d in (1, 2, 4):
        yield f'sz{d}', shift_axis(lab0, d, 0)
    yield 'zflip', lab0[::-1].copy()
    for f in (0.05, 0.10, 0.20, 0.50, 0.80):
        yield f'del{int(f*100):02d}', delete_components(lab0, f, cc_cache, seed=1)
    yield 'ero1', morph(lab0, 1, 'erode')
    yield 'ero2', morph(lab0, 2, 'erode')
    yield 'dil2', morph(lab0, 2, 'dilate')


# ---- shared machinery -----------------------------------------------------------------------
def class_lut(img, lab, nc):
    """Per-class mean intensity over the FULL volume (the intensities the phantom assigns)."""
    s1 = np.zeros(nc); s0 = np.zeros(nc)
    for z in range(lab.shape[0]):
        c = lab[z].ravel()
        s1 += np.bincount(c, weights=img[z].ravel().astype(np.float64), minlength=nc)
        s0 += np.bincount(c, minlength=nc)
    with np.errstate(invalid='ignore'):
        mu = s1 / np.maximum(s0, 1)
    return np.nan_to_num(mu).astype(np.float32), s0


def analyse(img, lab, sd, zs_s, zs_m, null_planes):
    nc = int(lab.max()) + 1
    lut, npx = class_lut(img, lab, nc)

    # Test S + R on sampled planes
    bm, bn, tails = {}, {}, {}
    offs1 = np.zeros(nc); offs0 = np.zeros(nc)
    for j, z in enumerate(zs_s):
        res = img[z] - lut[lab[z]]
        c = lab[z].ravel()
        offs1 += np.bincount(c, weights=res.ravel().astype(np.float64), minlength=nc)
        offs0 += np.bincount(c, minlength=nc)
        nres = null_planes[j % len(null_planes)]
        for ci in range(nc):
            if npx[ci] / lab.shape[0] < MIN_CLASS_PX:
                continue
            m = ndimage.binary_erosion(lab[z] == ci, iterations=ERODE)
            if not m.any():
                continue
            Y, X = res.shape
            Yb, Xb = Y // BLK * BLK, X // BLK * BLK
            m4 = m[:Yb, :Xb].reshape(Yb // BLK, BLK, Xb // BLK, BLK)
            inside = m4.all(axis=(1, 3))
            if inside.any():
                r4 = res[:Yb, :Xb].reshape(Yb // BLK, BLK, Xb // BLK, BLK)
                n4 = nres[:Yb, :Xb].reshape(Yb // BLK, BLK, Xb // BLK, BLK)
                bm.setdefault(ci, []).append(r4.mean(axis=(1, 3))[inside])
                bn.setdefault(ci, []).append(n4.mean(axis=(1, 3))[inside])
            tails.setdefault(ci, []).append(np.abs(res[m]) > 4.0 * sd)
    per_class = {}
    for ci in bm:
        a = np.concatenate(bm[ci]); b = np.concatenate(bn[ci])
        if len(a) < 30:
            continue
        per_class[int(ci)] = dict(
            vr=float(a.var() / max(b.var(), 1e-12)),
            tail=float(np.concatenate(tails[ci]).mean()),
            off=float(abs(offs1[ci] / max(offs0[ci], 1)) / sd),
            n_blocks=int(len(a)))

    # Test M: boundary-restricted shift-recovery over zs_m. The shell depends only on the
    # labels, so it is computed once per plane, not once per trial shift.
    shells = {}
    for z in zs_m:
        sl = lab[z] > 0
        shells[z] = ndimage.binary_dilation(sl, iterations=SHELL) \
            ^ ndimage.binary_erosion(sl, iterations=SHELL)
    curve = {}
    for s in range(-20, 21):
        tot = cnt = 0.0
        for z in zs_m:
            res = (img[z] - lut[np.roll(lab[z], s, axis=1)])[shells[z]]
            tot += float((res.astype(np.float64) ** 2).sum()); cnt += res.size
        curve[s] = tot / max(cnt, 1)
    smin = min(curve, key=curve.get)
    depth = (curve[0] - curve[smin]) / curve[0]
    # ... and the same along z (compare plane z against the labels of plane z - s)
    Z = lab.shape[0]
    zcurve = {}
    for s in range(-4, 5):
        tot = cnt = 0.0
        for z in zs_m:
            zz = z - s
            if not (0 <= zz < Z):
                continue
            res = (img[z] - lut[lab[zz]])[shells[z]]
            tot += float((res.astype(np.float64) ** 2).sum()); cnt += res.size
        zcurve[s] = tot / max(cnt, 1)
    zmin = min(zcurve, key=zcurve.get)
    zdepth = (zcurve[0] - zcurve[zmin]) / zcurve[0]
    return dict(per_class=per_class, m_argmin=int(smin), m_depth=float(depth),
                mz_argmin=int(zmin), mz_depth=float(zdepth), lut=lut.tolist())


def damage(img_shape, lut_c, lab_c, lut_0, lab_0, sd, zs):
    """mean |phantom(corrupted) - phantom(ideal)| / noise sd, over sampled planes."""
    tot = cnt = 0.0
    for z in zs:
        d = np.abs(lut_c[lab_c[z]] - lut_0[lab_0[z]])
        tot += float(d.sum()); cnt += d.size
    return tot / cnt / sd


def run_sample(name):
    t0 = time.time()
    d = ROOT / name
    img = RL._read_volume(d / 'tomogram.tif').astype(np.float32)
    lab_raw = RL._read_volume(d / 'labels.tif')
    uniq = np.unique(lab_raw)
    lab0 = np.searchsorted(uniq, lab_raw).astype(np.int32)
    del lab_raw
    noise = RL.load_noise(d / 'noise.json')
    sd = float(noise['sd'])
    Z = img.shape[0]
    zs_s = np.unique(np.linspace(0, Z - 1, min(S_PLANES, Z)).round().astype(int))
    zs_m = np.unique(np.linspace(0, Z - 1, min(M_PLANES, Z)).round().astype(int))

    src = RL.Source(name, 't', name, RL._ArrayReader(img), RL._ArrayReader(lab0),
                    {0: 'background'}, SAMPLES[name])
    src.noise = noise
    r = RL.Renderer(src)
    cfgn = dict(noise=dict(enabled=True, gain=1.0, sd=sd, seed=77))
    Y, X = img.shape[1], img.shape[2]
    nulls = [r._noise_plane(cfgn, int(z), (0, 0, X, Y))[0] * sd
             for z in np.linspace(0, Z - 1, 8).round().astype(int)]

    cc_cache = {}
    for v in np.unique(lab0):
        if v == 0:
            continue
        cc_cache[int(v)] = ndimage.label(lab0 == v)

    nc0 = int(lab0.max()) + 1
    lut0, _ = class_lut(img, lab0, nc0)
    out = {}
    for tag, lab in conditions(lab0, cc_cache):
        res = analyse(img, lab, sd, zs_s, zs_m, nulls)
        lutc = np.asarray(res['lut'], np.float32)
        res['damage'] = damage(img.shape, lutc, lab, lut0, lab0, sd, zs_s)
        del res['lut']
        out[tag] = res
        wv = max((v['vr'] for v in res['per_class'].values()), default=float('nan'))
        print(f"{name:>12} {tag:>6}: damage {res['damage']:7.4f} sd | worst vr {wv:8.1f} "
              f"| Mx {res['m_argmin']:+3d} {100*res['m_depth']:6.2f}% "
              f"| Mz {res['mz_argmin']:+2d} {100*res['mz_depth']:6.2f}%", flush=True)
    out['_meta'] = dict(sample=name, sd=sd, shape=list(img.shape),
                        nm_per_px=SAMPLES[name], secs=round(time.time() - t0, 1))
    return out


if __name__ == '__main__':
    names = sys.argv[1:] or list(SAMPLES)
    results = {}
    for n in names:
        results[n] = run_sample(n)
    outp = HERE / 'phantom_validation_scores.json'
    json.dump(results, open(outp, 'w'), indent=1)
    print(f'wrote {outp}')
