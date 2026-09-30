"""Run 5 part C, step 2 (laptop): quality-ranking transfer, the experiment's centerpiece.

Real side:  each panel denoiser applied to half_A (EVN, frozen work window); quality =
            PSNR(denoised A, B) and FSC-AUC(denoised A, B) over k = 0.02-0.45 cyc/px
            (Noise2Noise argument: the independent-noise reference preserves ranking).
Synth side: same denoisers applied to the half-dose pair render (noisy_hd); quality =
            PSNR vs the exact clean GT and the same FSC-AUC vs GT.
Control:    same computed with white_hd replacing the v4 pair.

Deliverable: per quality measure, the denoiser orderings real vs pair (and real vs
white), Kendall tau and exact pairwise concordance. Pre-registered tie rules: PSNR
deltas < 0.1 dB and FSC-AUC deltas < 0.005 are not discordant. PSNR uses the dev
formula (range of the reference volume), FSC is 3-D radial.

Optional --extra scores.json merges additional denoisers (e.g. the part D networks
applied to the same inputs on the workstation): {"denoiser": {"real": {"psnr":..,
"fsc_auc":..}, "pair": {...}, "white": {...}}}.

Run:  python run5_partC_rank.py [--deliv ...] [--extra ml_scores.json]
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import mrcfile
import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'workstation_package'))
sys.path.insert(0, str(HERE.parent / 'renderer_code'))
from ws_t1 import DEN                                                 # noqa: E402

MARGIN_META = 'windows_meta.json'
K_LO, K_HI = 0.02, 0.45
TIE_PSNR, TIE_FSC = 0.1, 0.005


def psnr(ref, x):
    mse = float(np.mean((np.asarray(ref, np.float64) - np.asarray(x, np.float64)) ** 2))
    rng = float(ref.max() - ref.min())
    return 10 * np.log10(rng * rng / max(mse, 1e-12))


def fsc_auc(a, b, nshell=40):
    A, B = np.fft.fftn(a - a.mean()), np.fft.fftn(b - b.mean())
    kz = np.fft.fftfreq(a.shape[0])[:, None, None]
    ky = np.fft.fftfreq(a.shape[1])[None, :, None]
    kx = np.fft.fftfreq(a.shape[2])[None, None, :]
    k = np.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
    edges = np.linspace(0, 0.5, nshell + 1)
    vals = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= K_LO or lo >= K_HI:
            continue
        m = (k >= max(lo, K_LO)) & (k < min(hi, K_HI))
        num = np.real((A[m] * np.conj(B[m])).sum())
        den = np.sqrt((np.abs(A[m]) ** 2).sum() * (np.abs(B[m]) ** 2).sum())
        vals.append(float(num / max(den, 1e-30)))
    return float(np.mean(vals))


def load_win(p, off, shape):
    with mrcfile.open(str(p), permissive=True) as m:
        v = np.asarray(m.data, np.float32)
    mz, my, mx = off
    return v[mz:mz + shape[0], my:my + shape[1], mx:mx + shape[2]]


def concordance(sr, ss, tie):
    """Pairwise ordering agreement of two score dicts (higher = better)."""
    names = sorted(sr)
    agree = disagree = ties = 0
    for a, b in itertools.combinations(names, 2):
        dr, ds = sr[a] - sr[b], ss[a] - ss[b]
        if abs(dr) < tie or abs(ds) < tie:
            ties += 1
        elif (dr > 0) == (ds > 0):
            agree += 1
        else:
            disagree += 1
    n = agree + disagree
    tau = (agree - disagree) / n if n else 0.0
    return dict(agree=agree, disagree=disagree, ties_excluded=ties, kendall_tau=tau)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deliv', default=str(HERE.parent / 'workstation_run5_deliverables'
                                           / 'deliverables_run5b_v2'))
    ap.add_argument('--extra')
    args = ap.parse_args()
    W = Path(args.deliv) / 'windows'
    meta = json.load(open(W / MARGIN_META))
    (z0, _), (y0, _), (x0, _) = meta['work_win']
    off, shape = (125 - z0, 84 - y0, 18 - x0), (100, 399, 399)
    half_a = load_win(W / 'EVN_work.mrc', off, shape)
    half_b = load_win(W / 'ODD_work.mrc', off, shape)
    clean = tifffile.imread(HERE / 'stacks' / 'clean.tif').astype(np.float32)
    noisy_hd = tifffile.imread(HERE / 'stacks' / 'noisy_hd.tif').astype(np.float32)
    white_hd = tifffile.imread(HERE / 'stacks' / 'white_hd.tif').astype(np.float32)

    scores = {}
    for dn, fn in DEN.items():
        t0 = time.time()
        d_real = fn(half_a)
        d_pair = fn(noisy_hd)
        d_white = fn(white_hd)
        scores[dn] = dict(
            real=dict(psnr=psnr(half_b, d_real), fsc_auc=fsc_auc(d_real, half_b)),
            pair=dict(psnr=psnr(clean, d_pair), fsc_auc=fsc_auc(d_pair, clean)),
            white=dict(psnr=psnr(clean, d_white), fsc_auc=fsc_auc(d_white, clean)))
        s = scores[dn]
        print(f"{dn:>8}: real {s['real']['psnr']:6.2f} dB / {s['real']['fsc_auc']:.3f} | "
              f"pair {s['pair']['psnr']:6.2f} dB / {s['pair']['fsc_auc']:.3f} | "
              f"white {s['white']['psnr']:6.2f} dB / {s['white']['fsc_auc']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    if args.extra:
        scores.update(json.load(open(args.extra)))

    out = dict(scores=scores, tie_rules=dict(psnr_db=TIE_PSNR, fsc_auc=TIE_FSC))
    for measure, tie in (('psnr', TIE_PSNR), ('fsc_auc', TIE_FSC)):
        sr = {d: scores[d]['real'][measure] for d in scores}
        for side in ('pair', 'white'):
            ss = {d: scores[d][side][measure] for d in scores}
            out[f'{measure}_real_vs_{side}'] = concordance(sr, ss, tie)
            c = out[f'{measure}_real_vs_{side}']
            print(f"{measure} real-vs-{side}: {c['agree']}/{c['agree'] + c['disagree']} "
                  f"agree (ties excl {c['ties_excluded']}), tau {c['kendall_tau']:+.2f}")
    json.dump(out, open(HERE / 'run5_partC_results.json', 'w'), indent=1, default=float)
    print('wrote run5_partC_results.json')


if __name__ == '__main__':
    main()
