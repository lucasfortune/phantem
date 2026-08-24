"""F7 — the ML tier (CAREamics N2V / structN2V on the ML subset).

Panel A: T2 training transfer — PSNR gap on the artificial pair between the
synth-trained and real-trained model (positive = home-domain advantage).
Panel B: T1 residual-behavior gaps vs the frozen criterion, same encoding as F6
(log2(gap/criterion), blue inside / red outside), pair vs white vs v1 blocks.

Usage: python f7_ml_tier.py [ws_t2_scores.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
METRICS = ('sd', 'low', 'mid', 'high', 'axial')
MET_LABEL = {'sd': 'amplitude', 'low': 'low band', 'mid': 'mid band',
             'high': 'high band', 'axial': 'axial'}
VOL_ORDER = ('macrophage2', 'Brno', 'jurkat1')
VAR_LABEL = {'n2v': 'N2V', 'struct_n2v': 'structN2V'}
CLIP = 3.0
C_N2V, C_STRUCT = '#1a6faf', '#7c4d9f'


def thresholds(env):
    t = {'sd': 0.2, 'axial': max(0.05, env['axial'])}
    for k in ('low', 'mid', 'high'):
        t[k] = max(2 * env[k], 0.2)
    return t


def main(path):
    d = json.load(open(path))
    d.pop('_versions', None)
    rows = [dict(vol=v, var=var, **d[v][var]) for v in VOL_ORDER for var in
            ('n2v', 'struct_n2v') if var in d.get(v, {})]

    fig = plt.figure(figsize=(9.2, 3.1))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 4.4],
                          left=0.07, right=0.945, bottom=0.21, top=0.83, wspace=0.52)
    axA = fig.add_subplot(gs[0])
    gsB = gs[1].subgridspec(1, 3, wspace=0.38)
    axesB = [fig.add_subplot(gsB[i]) for i in range(3)]

    # ---- panel A: transfer gaps ----
    xs, height, cols, labels = [], [], [], []
    for i, v in enumerate(VOL_ORDER):
        for j, var in enumerate(('n2v', 'struct_n2v')):
            xs.append(i + (j - 0.5) * 0.36)
            height.append(d[v][var]['t2']['transfer_gap_db'])
            cols.append(C_N2V if var == 'n2v' else C_STRUCT)
    bars = axA.bar(xs, height, width=0.32, color=cols, zorder=3)
    for x, h in zip(xs, height):
        axA.text(x, h + 0.05, f'{h:+.2f}', ha='center', va='bottom', fontsize=6.5,
                 color='#444444')
    axA.axhline(0, color='#888888', lw=0.9)
    axA.set_xticks(range(len(VOL_ORDER)))
    axA.set_xticklabels(VOL_ORDER, fontsize=8)
    axA.set_ylabel('T2 transfer gap (dB)\nsynth-trained − real-trained, on the pair',
                   fontsize=7.5)
    axA.set_ylim(0, max(height) * 1.30)
    axA.set_title('A   training transfer (T2)', fontsize=9, loc='left')
    axA.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=C_N2V, label='N2V'),
                        plt.Rectangle((0, 0), 1, 1, fc=C_STRUCT, label='structN2V')],
               fontsize=7, frameon=False, loc='upper center')
    axA.tick_params(labelsize=7.5)
    for s in ('top', 'right'):
        axA.spines[s].set_visible(False)

    # ---- panel B: T1 heatmap, F6 encoding ----
    n = len(rows)
    blocks = ('noisy', 'white', 'v1ctrl')
    mats = {b: np.zeros((n, len(METRICS))) for b in blocks}
    for i, r in enumerate(rows):
        t = thresholds(r['t1']['env'])
        for b in blocks:
            g = r['t1'][b]['gaps']
            for j, k in enumerate(METRICS):
                mats[b][i, j] = np.log2(max(g[k], 1e-6) / t[k])
    cmap = plt.get_cmap('RdBu_r')
    titles = {'noisy': 'pair', 'white': 'white ctrl', 'v1ctrl': 'v1 ctrl'}
    for ax, b in zip(axesB, blocks):
        im = ax.imshow(np.clip(mats[b], -CLIP, CLIP), cmap=cmap, vmin=-CLIP,
                       vmax=CLIP, aspect='auto')
        out = int(np.sum(np.any(mats[b] > 0, axis=1)))
        ax.set_title(titles[b] + ('' if b == 'noisy' else f'  ({out}/{n} out)'),
                     fontsize=8, pad=4)
        ax.set_xticks(range(len(METRICS)))
        ax.set_xticklabels([MET_LABEL[k] for k in METRICS], fontsize=6, rotation=50,
                           ha='right')
        ax.set_yticks([])
        ax.tick_params(length=0)
        for i in range(1, n):
            if rows[i]['vol'] != rows[i - 1]['vol']:
                ax.axhline(i - 0.5, color='white', lw=2.0)
        for j in range(1, len(METRICS)):
            ax.axvline(j - 0.5, color='white', lw=0.5)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(n):
            ok = bool(np.all(mats[b][i] <= 0))
            ax.text(len(METRICS) - 0.30, i, 'PASS' if ok else 'fail', ha='left',
                    va='center', fontsize=5.8, clip_on=False,
                    fontweight='bold' if ok else 'normal',
                    color='#1a6faf' if ok else '#b1382f')
    axesB[0].set_yticks(range(n))
    axesB[0].set_yticklabels([f"{r['vol']}  {VAR_LABEL[r['var']]}" for r in rows],
                             fontsize=6.5)
    fig.text(0.40, 0.93, 'B   residual behavior (T1)', fontsize=9, ha='left')
    cb = fig.colorbar(im, ax=axesB, fraction=0.05, pad=0.16)
    cb.set_label('log$_2$(gap / criterion)', fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.ax.axhline(0, color='#222222', lw=0.8)

    for ext in ('png', 'pdf'):
        fig.savefig(HERE.parent / 'figures' / f'f7_ml_tier.{ext}', dpi=300)
    print('wrote f7_ml_tier.png')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else
         str(ROOT / 'workstation_run1_deliverables' / 'ws_t2_scores.json'))
