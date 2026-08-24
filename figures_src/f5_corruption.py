"""F5 — C2 corruption suite: damage vs detectability, 102 corrupted inputs.

Scoring identical to phantom_analysis.py (project root); this script only restyles
the figure for the manuscript set and adds the quadrant counts.

Usage: python f5_corruption.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
D = json.load(open(ROOT / 'phantom_validation_scores.json'))

TH_S, TH_M, TH_R = 1.5, 0.005, 0.05
DMG_TH = 0.10
FAMILY = {t: 'geometry' for t in ('sx1', 'sx2', 'sx4', 'sx8', 'sx16',
                                  'sz1', 'sz2', 'sz4', 'zflip')}
FAMILY.update({t: 'completeness' for t in ('del05', 'del10', 'del20', 'del50', 'del80')})
FAMILY.update({t: 'boundary' for t in ('ero1', 'ero2', 'dil2')})
COL = dict(geometry='#1a6faf', completeness='#c26d21', boundary='#178f65')
LAB = dict(geometry='geometry (shift / flip)', completeness='completeness (deletion)',
           boundary='boundary (erode / dilate)')


def score(res):
    clean = res['clean']
    out = []
    for tag, r in res.items():
        if tag in ('clean', '_meta'):
            continue
        s_score = 0.0
        for ci, v in r['per_class'].items():
            c = clean['per_class'].get(ci)
            if c is None:
                s_score = max(s_score, 3.0)
                continue
            vr_ratio = max(v['vr'] / c['vr'], c['vr'] / max(v['vr'], 1e-9))
            t_ratio = max((v['tail'] + 1e-4) / (c['tail'] + 1e-4),
                          (c['tail'] + 1e-4) / (v['tail'] + 1e-4))
            s_score = max(s_score, vr_ratio, t_ratio)
        for ci in clean['per_class']:
            if ci not in r['per_class']:
                s_score = max(s_score, 3.0)
        m_score = 0.0
        if r['m_argmin'] != clean['m_argmin']:
            m_score = max(m_score, r['m_depth'])
        if r['mz_argmin'] != clean['mz_argmin']:
            m_score = max(m_score, r['mz_depth'])
        r_score = 0.0
        for ci, v in r['per_class'].items():
            c = clean['per_class'].get(ci)
            if c is not None:
                r_score = max(r_score, abs(v['off'] - c['off']))
        det = max(s_score / TH_S, m_score / TH_M, r_score / TH_R)
        out.append(dict(tag=tag, fam=FAMILY[tag], damage=r['damage'], det=det))
    return out


rows = [r for res in D.values() for r in score(res)]
n_hd = sum(1 for r in rows if r['damage'] >= DMG_TH and r['det'] >= 1)
n_hu = sum(1 for r in rows if r['damage'] >= DMG_TH and r['det'] < 1)
n_od = sum(1 for r in rows if r['damage'] < DMG_TH and r['det'] >= 1)
n_ou = sum(1 for r in rows if r['damage'] < DMG_TH and r['det'] < 1)
print(f'harmful: detected {n_hd}, undetected {n_hu}; '
      f'harmless: detected {n_od}, undetected {n_ou}')

fig, ax = plt.subplots(figsize=(5.6, 4.2),
                       gridspec_kw=dict(left=0.105, right=0.975, bottom=0.125, top=0.93))
ax.grid(True, color='#e8e8e8', lw=0.6)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
ax.tick_params(labelsize=7.5)
XF, YF = 2e-4, 5e-1                      # floors for log display
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(1.2e-4, 1.2); ax.set_ylim(0.42, 60)
ax.axhline(1.0, color='#bbbbbb', lw=0.9, ls=(0, (4, 3)))
ax.axvline(DMG_TH, color='#bbbbbb', lw=0.9, ls=(0, (4, 3)))
for r in rows:
    ax.plot(max(r['damage'], XF), max(r['det'], YF), 'o', ms=5,
            mfc=COL[r['fam']], mec='white', mew=0.9, zorder=3, alpha=0.9)
ax.set_xlabel('phantom damage (mean voxel error, noise-sd units)', fontsize=8)
ax.set_ylabel('detection score (max test response / threshold)', fontsize=8)
ax.set_title('C2 corruption suite: damage vs detectability '
             f'(102 corrupted inputs, 6 sources)', fontsize=9, loc='left')
ax.text(1.4e-4, 1.09, 'detected ↑', fontsize=7, color='#666666')
ax.text(DMG_TH * 1.12, 0.445, 'harmful →', fontsize=7, color='#666666', va='bottom')
ax.text(0.985, 0.985, f'harmful & detected  {n_hd}/{n_hd + n_hu}',
        transform=ax.transAxes, ha='right', va='top', fontsize=7, color='#555555')
handles = [plt.Line2D([], [], marker='o', ls='', ms=5, mfc=COL[f], mec='white',
                      mew=0.9, label=LAB[f]) for f in COL]
ax.legend(handles=handles, loc='upper left', frameon=False, fontsize=6.8)

for ext in ('png', 'pdf'):
    fig.savefig(HERE.parent / 'figures' / f'f5_corruption.{ext}', dpi=300)
print('wrote f5_corruption.png')
