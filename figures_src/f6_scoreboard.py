"""F6 — C3 classical-tier scoreboard heatmap.

Cell value: log2(gap / criterion threshold). 0 = exactly at the frozen criterion,
negative (blue) = inside, positive (red) = outside. Two blocks: the artificial pair
and the white-noise control, same thresholds, so the control's uniform red carries
the "controls outside 18/18" message visually.

Input format A (now): classical_tier_merged.json  (claim3_extended_* structure)
Input format B (later): ../../workstation ws_t1_scores.json — adds bm3d + v1ctrl;
the loader detects the format. Re-run with that file when the workstation lands.

Usage: python f6_scoreboard.py [scores.json] [out_stem]
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
METRICS = ('sd', 'low', 'mid', 'high', 'axial')
MET_LABEL = {'sd': 'amplitude', 'low': 'low band', 'mid': 'mid band',
             'high': 'high band', 'axial': 'axial'}
VOL_ORDER = ('macrophage2', 'Brno', 'jurkat1', 'C.eleg', 'Enco', 'S.pombe')
DEN_ORDER = ('median3', 'gauss1', 'nlm', 'bm3d')
DEN_LABEL = {'median3': 'median', 'gauss1': 'gauss', 'nlm': 'NLM', 'bm3d': 'BM3D'}
CLIP = 3.0  # log2 ratio color clip


def thresholds(env):
    """The frozen product-mode criterion (CLAIM3_PROTOCOL.md §4)."""
    t = {'sd': 0.2, 'axial': max(0.05, env['axial'])}
    for k in ('low', 'mid', 'high'):
        t[k] = max(2 * env[k], 0.2)
    return t


def load(path):
    """-> rows: list of dicts {vol, den, env, blocks: {label: gaps}}"""
    d = json.load(open(path))
    rows = []
    for vol in VOL_ORDER:
        if vol not in d:
            continue
        entry = d[vol]
        if 'results' in entry:                      # format A (claim3_extended)
            for den in DEN_ORDER:
                r = entry['results'].get(den)
                if r is None:
                    continue
                rows.append(dict(vol=vol, den=den, env=r['env'],
                                 blocks={'pair': r['synth_gaps'],
                                         'white': r['white_gaps']}))
        else:                                        # format B (ws_t1_scores)
            for den in DEN_ORDER:
                r = entry.get(den)
                if r is None:
                    continue
                blocks = {'pair': r['noisy']['gaps'], 'white': r['white']['gaps']}
                if 'v1ctrl' in r:
                    blocks['v1 model'] = r['v1ctrl']['gaps']
                rows.append(dict(vol=vol, den=den, env=r['env'], blocks=blocks))
    return rows


def main(path, stem):
    rows = load(path)
    block_names = list(rows[0]['blocks'])
    n, m = len(rows), len(METRICS)
    mats, verdicts = {}, []
    for b in block_names:
        mats[b] = np.zeros((n, m))
    for i, row in enumerate(rows):
        t = thresholds(row['env'])
        for b in block_names:
            g = row['blocks'][b]
            for j, k in enumerate(METRICS):
                mats[b][i, j] = np.log2(max(g[k], 1e-6) / t[k])
    verdicts = {b: [bool(np.all(mats[b][i] <= 0)) for i in range(n)]
                for b in block_names}

    gap_w = 0.5
    fig_w = 2.3 + len(block_names) * (m * 0.42 + gap_w) + 0.8
    fig_h = 1.7 + n * 0.30
    fig, axes = plt.subplots(
        1, len(block_names), figsize=(fig_w, fig_h),
        gridspec_kw=dict(wspace=0.30, left=1.95 / fig_w, right=1 - 0.85 / fig_w,
                         top=1 - 0.75 / fig_h, bottom=0.62 / fig_h))
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap('RdBu_r')
    outside = {b: int(np.sum(np.any(mats[b] > 0, axis=1))) for b in block_names}
    for ax, b in zip(axes, block_names):
        im = ax.imshow(np.clip(mats[b], -CLIP, CLIP), cmap=cmap,
                       vmin=-CLIP, vmax=CLIP, aspect='auto')
        title = {'pair': 'artificial pair', 'white': 'white-noise control',
                 'v1 model': 'v1-model control'}.get(b, b)
        if b != 'pair':
            title += f'  (outside {outside[b]}/{n})'
        ax.set_title(title, fontsize=10, pad=8)
        ax.set_xticks(range(m))
        ax.set_xticklabels([MET_LABEL[k] for k in METRICS], fontsize=7.5,
                           rotation=40, ha='right')
        ax.tick_params(length=0)
        # cell annotations: the raw gap value on the pair block only
        if b == 'pair':
            for i, row in enumerate(rows):
                for j, k in enumerate(METRICS):
                    v = row['blocks'][b][k]
                    dark = abs(mats[b][i, j]) > 0.55 * CLIP
                    txt = f'{v:.3f}' if v < 0.01 else f'{v:.2f}'
                    ax.text(j, i, txt, ha='center', va='center', fontsize=6,
                            color='white' if dark else '#222222')
        # separators between volume groups
        for i in range(1, n):
            if rows[i]['vol'] != rows[i - 1]['vol']:
                ax.axhline(i - 0.5, color='white', lw=2.2)
        for j in range(1, m):
            ax.axvline(j - 0.5, color='white', lw=0.6)
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        # per-block verdict chips, directly right of the block
        for i, ok in enumerate(verdicts[b]):
            ax.text(m - 0.28, i, 'PASS' if ok else 'fail', ha='left', va='center',
                    fontsize=6.5, fontweight='bold' if ok else 'normal',
                    clip_on=False, color='#1a6faf' if ok else '#b1382f')

    # row labels + verdicts on the left axis
    ax0 = axes[0]
    labels = [f"{DEN_LABEL[r['den']]}" for r in rows]
    ax0.set_yticks(range(n))
    ax0.set_yticklabels(labels, fontsize=7.5)
    seen = set()
    for i, r in enumerate(rows):
        if r['vol'] not in seen:
            seen.add(r['vol'])
            grp = [j for j, q in enumerate(rows) if q['vol'] == r['vol']]
            ax0.text(-2.6, (min(grp) + max(grp)) / 2, r['vol'], fontsize=8.5,
                     fontweight='bold', ha='right', va='center', rotation=0)
    cb = fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.10)
    cb.set_label('log$_2$(gap / criterion)', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.ax.axhline(0, color='#222222', lw=0.8)
    fig.suptitle('Residual-behavior gaps vs the frozen criterion '
                 '(blue inside, red outside; 0 = at criterion)', fontsize=10, y=0.97)
    for ext in ('png', 'pdf'):
        fig.savefig(HERE.parent / 'figures' / f'{stem}.{ext}', dpi=300)
    print('wrote', HERE.parent / 'figures' / f'{stem}.png')


if __name__ == '__main__':
    src = sys.argv[1] if len(sys.argv) > 1 else str(HERE / 'classical_tier_merged.json')
    stem = sys.argv[2] if len(sys.argv) > 2 else 'f6_scoreboard'
    main(src, stem)
