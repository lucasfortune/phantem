"""F4 — C1 purity separation, all 47 renders (the 'full' by-source layout).

Panel A: output purity score by source volume, colored by input class.
Panel B: dose-response, input contamination vs output purity, 1:1 line.
Scores cached in f4_scores.json (delete to recompute, ~2 min). The stratified
permutation test (labels shuffled within source) is recomputed each run.

Usage: python f4_purity.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BASE = ROOT / 'noise_samples'
CACHE = HERE / 'f4_scores.json'

# sample s1..s6 -> source volume (alphabetical over the six)
SRC = {1: 'Brno', 2: 'C.eleg', 3: 'Enco', 4: 'jurkat1', 5: 'macrophage2', 6: 'S.pombe'}
BAD = {1: [3], 2: [3], 3: [1],
       4: [1, 4, 5, 6, 7, 8, 9, 11, 12, 13],
       5: [2, 4, 5, 6, 7, 8, 9, 10, 11, 12],
       6: [1, 5, 6, 7, 9, 10, 11, 13]}
STATIC = {(4, 11), (6, 10)}
NS = {1: 3, 2: 3, 3: 3, 4: 13, 5: 12, 6: 13}

C_CLEAN, C_BAD = '#1a6faf', '#b1382f'


def lowfreq_frac(vol, k_cut=0.03):
    ny, nx = vol.shape[-2:]
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    mask = (np.hypot(kx, ky) > 0) & (np.hypot(kx, ky) < k_cut)
    fr = []
    for sl in vol:
        p = np.abs(np.fft.fft2(sl - sl.mean())) ** 2
        fr.append(p[mask].sum() / p.sum())
    return float(np.mean(fr))


def build():
    rows = []
    for s in range(1, 7):
        d = BASE / f'sample{s}'
        fo, fi = {}, {}
        for n in range(1, NS[s] + 1):
            fo[n] = lowfreq_frac(np.load(d / f'sample{s}_noise{n}.npy').astype(np.float64))
            fi[n] = lowfreq_frac(np.load(d / 'input_stacks' / f'sample{s}_input{n}.npy').astype(np.float64))
        co = np.mean([fo[n] for n in fo if n not in BAD[s]])
        ci = np.mean([fi[n] for n in fi if n not in BAD[s]])
        for n in fo:
            rows.append(dict(s=s, n=n, bad=(n in BAD[s]), static=((s, n) in STATIC),
                             out=fo[n] / co, inp=fi[n] / ci))
        print(f'sample{s} ({SRC[s]}) scored', flush=True)
    json.dump(rows, open(CACHE, 'w'), indent=0)


def perm_test(rows, nperm=499_999, seed=11):
    """Stratified permutation: within each source, shuffle which renders carry the
    'contaminated' label; statistic = difference of mean log output score."""
    rng = np.random.default_rng(seed)
    logs = {s: np.log([r['out'] for r in rows if r['s'] == s]) for s in NS}
    nbad = {s: sum(1 for r in rows if r['s'] == s and r['bad']) for s in NS}
    n_b = sum(nbad.values())
    n_c = sum(len(v) for v in logs.values()) - n_b
    tot = sum(v.sum() for v in logs.values())
    obs_b = sum(np.log([r['out'] for r in rows if r['s'] == s and r['bad']]).sum()
                for s in NS)
    t_obs = obs_b / n_b - (tot - obs_b) / n_c
    badsum = np.zeros(nperm)
    for s, v in logs.items():
        pick = np.argpartition(rng.random((nperm, len(v))), nbad[s] - 1,
                               axis=1)[:, :nbad[s]]
        badsum += v[pick].sum(axis=1)
    t_perm = badsum / n_b - (tot - badsum) / n_c
    p = (1 + np.sum(t_perm >= t_obs)) / (1 + nperm)
    return t_obs, p


def main():
    rows = json.load(open(CACHE))
    t_obs, p = perm_test(rows)
    print(f'permutation: T={t_obs:.2f} (log units), p={p:.1e}')

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.4, 3.4),
        gridspec_kw=dict(left=0.085, right=0.985, bottom=0.155, top=0.90, wspace=0.28))
    rng = np.random.default_rng(7)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7.5)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.grid(True, axis='y', color='#e8e8e8', lw=0.6)

    def dot(ax, x, y, r):
        if r['static']:
            ax.plot(x, y, 'o', ms=6, mfc='none', mec=C_BAD, mew=1.5, zorder=4)
        else:
            c = C_BAD if r['bad'] else C_CLEAN
            ax.plot(x, y, 'o', ms=5, mfc=c, mec='white', mew=0.9, zorder=3)

    for r in rows:
        dot(ax1, r['s'] + rng.uniform(-0.26, 0.26), r['out'], r)
    ax1.set_yscale('log')
    ax1.axhline(1, color='#bbbbbb', lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax1.set_xticks(range(1, 7))
    ax1.set_xticklabels([SRC[s] for s in range(1, 7)], fontsize=7, rotation=30,
                        ha='right')
    ax1.set_ylabel('output purity score (rel. to source clean baseline)', fontsize=8)
    ax1.set_title('A   purity of all 47 renders by source', fontsize=9, loc='left')
    ax1.text(0.03, 0.965, 'stratified permutation (within source)\np < 10⁻⁵',
             transform=ax1.transAxes, ha='left', va='top', fontsize=7, color='#555555')

    lims = [0.3, 130]
    ax2.plot(lims, lims, color='#bbbbbb', lw=0.8, ls=(0, (4, 3)), zorder=1)
    for r in rows:
        dot(ax2, r['inp'], r['out'], r)
    ax2.set_xscale('log'); ax2.set_yscale('log')
    ax2.set_xlim(lims); ax2.set_ylim(lims)
    ax2.grid(True, axis='x', color='#e8e8e8', lw=0.6)
    ax2.set_xlabel('input contamination (rel. to source clean baseline)', fontsize=8)
    ax2.set_ylabel('output purity score', fontsize=8)
    ax2.set_title('B   contamination propagates input → output', fontsize=9, loc='left')
    ax2.text(58, 38, '1 : 1', fontsize=7, color='#999999', rotation=39, ha='center')
    handles = [
        plt.Line2D([], [], marker='o', ls='', ms=5, mfc=C_CLEAN, mec='white', mew=0.9,
                   label='clean input crop'),
        plt.Line2D([], [], marker='o', ls='', ms=5, mfc=C_BAD, mec='white', mew=0.9,
                   label='contaminated input crop'),
        plt.Line2D([], [], marker='o', ls='', ms=6, mfc='none', mec=C_BAD, mew=1.5,
                   label='static-only contamination')]
    ax2.legend(handles=handles, loc='upper left', frameon=False, fontsize=6.8)

    for ext in ('png', 'pdf'):
        fig.savefig(HERE.parent / 'figures' / f'f4_purity.{ext}', dpi=300)
    print('wrote f4_purity.png')


if __name__ == '__main__':
    if not CACHE.exists():
        build()
    main()
