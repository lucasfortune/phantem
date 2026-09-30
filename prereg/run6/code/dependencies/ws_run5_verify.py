"""Run 5 part B, step 4: the pre-registered validity gates (PREREGISTRATION_run5.md).

Gates, in order:
  1. GRID REGISTRATION: our full reconstruction located against the deposited filtered
     tomogram (8 flip variants x integer shift, central slab, bin-2). Reported: variant,
     offset, peak correlation. The measured transform maps the frozen label/eval windows
     onto our grid; every later gate uses the mapped windows.
  2. CONSISTENCY: corr((EVN+ODD)/2, full) on the working window. Expect > 0.999.
  3. INDEPENDENCE: radial FSC(EVN, ODD) on the working window. Frame splits are
     independent, so FSC must decay toward 0 at high k. GATE (STOPS the experiment if
     failed): mean FSC in the top-decile shells < 0.1.
  4. AMPLITUDE PREDICTION: high-band (0.2-0.5 cyc/px) noise floor of a half vs the full
     stack, from large-lag slice differences. Predicted ratio sqrt(2) = 1.414; reported
     as a free generalization check of the amplitude rule, not a stop gate.

Run:  python ws_run5_verify.py [--recon recon] [--dep raw/deposited_filtered_tomogram.mrc]
Writes run5_verify_report.json. Ship that file back with the reconstructions.
"""
import argparse
import glob
import json
from pathlib import Path

import mrcfile
import numpy as np

HERE = Path(__file__).resolve().parent
# frozen windows on the DEPOSITED grid (crop_provenance.json, laptop side)
WORK_WIN = (slice(125, 225), slice(84, 483), slice(18, 417))
NOISE_WIN = (slice(1, 81), slice(36, 406), slice(97, 467))


def load(p):
    with mrcfile.open(str(p), permissive=True) as m:
        return np.asarray(m.data, np.float32)


def find_volumes(recon_dir):
    evn = glob.glob(str(recon_dir / '*_EVN.mrc'))
    odd = glob.glob(str(recon_dir / '*_ODD.mrc'))
    assert evn and odd, 'no _EVN/_ODD volumes in ' + str(recon_dir)
    full = [p for p in glob.glob(str(recon_dir / '*.mrc'))
            if '_EVN' not in p and '_ODD' not in p and 'CTF' not in p]
    assert full, 'no full reconstruction found'
    return Path(full[0]), Path(evn[0]), Path(odd[0])


def register(own, dep):
    """Best flip variant + integer offset of own vs deposited, bin-2 central region."""
    d = dep[::2, ::2, ::2].astype(np.float64)
    d -= d.mean()
    best = None
    for fz in (1, -1):
        for fy in (1, -1):
            for fx in (1, -1):
                o = own[::fz, ::fy, ::fx][::2, ::2, ::2].astype(np.float64)
                o = o[:d.shape[0], :d.shape[1], :d.shape[2]]
                o = o - o.mean()
                pad = [(0, max(0, a - b)) for a, b in zip(d.shape, o.shape)]
                o = np.pad(o, pad)
                c = np.fft.irfftn(np.fft.rfftn(d) * np.conj(np.fft.rfftn(o, d.shape)),
                                  s=d.shape)
                pk = np.unravel_index(np.argmax(c), c.shape)
                v = c[pk] / (d.std() * o.std() * d.size)
                if best is None or v > best['corr']:
                    off = [int(p) * 2 for p in pk]     # undo bin-2
                    best = dict(corr=float(v), flips=(fz, fy, fx), offset_zyx=off)
    return best


def apply_transform(vol, reg, dep_shape):
    fz, fy, fx = reg['flips']
    v = vol[::fz, ::fy, ::fx]
    oz, oy, ox = reg['offset_zyx']
    out = np.zeros(dep_shape, np.float32)
    src = v[max(0, -oz):, max(0, -oy):, max(0, -ox):]
    z0, y0, x0 = max(0, oz), max(0, oy), max(0, ox)
    z1 = min(dep_shape[0], z0 + src.shape[0])
    y1 = min(dep_shape[1], y0 + src.shape[1])
    x1 = min(dep_shape[2], x0 + src.shape[2])
    out[z0:z1, y0:y1, x0:x1] = src[:z1 - z0, :y1 - y0, :x1 - x0]
    return out


def radial_fsc(a, b, nshell=20):
    A, B = np.fft.fftn(a - a.mean()), np.fft.fftn(b - b.mean())
    kz = np.fft.fftfreq(a.shape[0])[:, None, None]
    ky = np.fft.fftfreq(a.shape[1])[None, :, None]
    kx = np.fft.fftfreq(a.shape[2])[None, None, :]
    k = np.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
    edges = np.linspace(0, 0.5, nshell + 1)
    fsc = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (k >= lo) & (k < hi)
        num = np.real((A[m] * np.conj(B[m])).sum())
        den = np.sqrt((np.abs(A[m]) ** 2).sum() * (np.abs(B[m]) ** 2).sum())
        fsc.append(float(num / max(den, 1e-30)))
    return fsc


def high_band_floor(vol, lag=25):
    """Noise amplitude in the 0.2-0.5 cyc/px band from lag-`lag` slice differences."""
    d = (vol[lag:] - vol[:-lag]) / np.sqrt(2.0)
    ny, nx = d.shape[-2:]
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    m = (np.hypot(kx, ky) >= 0.2) & (np.hypot(kx, ky) < 0.5)
    p = np.mean([(np.abs(np.fft.fft2(s - s.mean())) ** 2)[m].mean() for s in d[::4]])
    return float(np.sqrt(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recon', default='recon')
    ap.add_argument('--dep', default='raw/deposited_filtered_tomogram.mrc')
    args = ap.parse_args()
    pf, pe, po = find_volumes(HERE / args.recon)
    print('full:', pf.name, '| EVN:', pe.name, '| ODD:', po.name)
    full, evn, odd = load(pf), load(pe), load(po)
    dep = load(HERE / args.dep)

    rep = {}
    reg = register(full, dep)
    rep['gate1_registration'] = reg
    print('gate 1 registration:', reg, '(expect corr well above chance; report as measured)')

    fullm = apply_transform(full, reg, dep.shape)
    evnm = apply_transform(evn, reg, dep.shape)
    oddm = apply_transform(odd, reg, dep.shape)
    w = WORK_WIN
    fw, ew, ow = fullm[w], evnm[w], oddm[w]

    mean_corr = float(np.corrcoef(((ew + ow) / 2).ravel(), fw.ravel())[0, 1])
    rep['gate2_mean_vs_full_corr'] = mean_corr
    print(f'gate 2 (EVN+ODD)/2 vs full corr: {mean_corr:.5f} (expect > 0.999)')

    fsc = radial_fsc(ew, ow)
    top = float(np.mean(fsc[-2:]))
    rep['gate3_fsc'] = dict(shells=fsc, top_decile_mean=top, ok=bool(abs(top) < 0.1))
    print('gate 3 FSC(EVN,ODD):', ' '.join(f'{v:.2f}' for v in fsc))
    print(f'  top-decile mean {top:.3f} -> {"OK" if abs(top) < 0.1 else "FAILED: STOP, split is not independent"}')

    n = NOISE_WIN
    f_full = high_band_floor(fullm[n])
    f_half = high_band_floor(evnm[n])
    rep['gate4_floor'] = dict(full=f_full, half=f_half, ratio=f_half / f_full,
                              predicted=float(np.sqrt(2)))
    print(f'gate 4 half/full high-band floor ratio: {f_half / f_full:.3f} (predicted 1.414)')

    json.dump(rep, open(HERE / 'run5_verify_report.json', 'w'), indent=1)
    print('wrote run5_verify_report.json')


if __name__ == '__main__':
    main()
