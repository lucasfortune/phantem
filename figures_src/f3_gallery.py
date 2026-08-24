"""F3 — comparison gallery: real | clean render | noisy render for all six sources.

Center slice of each volume's claim-3 evaluation block, cropped to the evaluation
window (ws_common registry), each tile percentile-normalized individually.
Assets cached in f3_assets.npz (delete to force re-render).

Usage: python f3_gallery.py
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
PKG = ROOT / 'workstation_package'
CONFIG_DIR = ([a for a in sys.argv[1:] if not a.startswith('-')] or ['configs_final'])[0]
ASSETS = HERE / (f'f3_assets.npz' if CONFIG_DIR == 'configs_final'
                 else f'f3_assets_{CONFIG_DIR}.npz')
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / 'renderer_code'))
from ws_common import VOLUMES


def build():
    import render_layers as RL
    import tifffile
    out = {}
    for name, spec in VOLUMES.items():
        sdir = PKG / 'renderer_code' / 'samples' / name
        src = RL.load_source_from_files(str(sdir / 'tomogram.tif'), str(sdir / 'labels.tif'),
                                        spec['nmpp'], str(PKG / 'noise_crops' / spec['crop']))
        cfg = json.load(open(PKG / CONFIG_DIR / f'{name}.json'))
        r = RL.Renderer(src)
        z = (spec['z'][0] + spec['z'][1]) // 2
        a = r.render_arrays(z, cfg)
        real = tifffile.imread(sdir / 'tomogram.tif')[z].astype(np.float32)
        for tag, img in (('real', real), ('clean', a['clean']), ('noisy', a['noisy'])):
            w = img
            if spec['ywin']:
                (y0, y1), (x0, x1) = spec['ywin'], spec['xwin']
                w = w[y0:y1, x0:x1]
            out[f'{name}|{tag}'] = np.asarray(w, np.float32)
        print(f'{name}: z={z} rendered', flush=True)
    np.savez_compressed(ASSETS, **out)


def norm(img, lims):
    a, b = lims
    return np.clip((img - a) / (b - a + 1e-9), 0, 1)


def main():
    d = np.load(ASSETS)
    names = list(VOLUMES)
    ratios = [d[f'{n}|real'].shape[0] / d[f'{n}|real'].shape[1] for n in names]
    fig, axes = plt.subplots(
        len(names), 3, figsize=(6.2, 1.95 * sum(ratios)),
        gridspec_kw=dict(left=0.10, right=0.985, top=0.965, bottom=0.006,
                         wspace=0.03, hspace=0.06, height_ratios=ratios))
    for j, col in enumerate(('real tomogram', 'clean render', 'noisy render')):
        axes[0, j].set_title(col, fontsize=9, pad=4)
    for i, name in enumerate(names):
        # one intensity window per row (all three tiles live in the tomogram's
        # intensity space), so the clean render keeps its true, lower contrast
        lims = np.percentile(np.concatenate(
            [d[f'{name}|{t}'].ravel() for t in ('real', 'clean', 'noisy')]), [1, 99])
        for j, tag in enumerate(('real', 'clean', 'noisy')):
            ax = axes[i, j]
            ax.imshow(norm(d[f'{name}|{tag}'], lims), cmap='gray', vmin=0, vmax=1,
                      interpolation='bilinear')
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor('#aaaaaa'); s.set_linewidth(0.5)
        axes[i, 0].set_ylabel(name, fontsize=8.5, fontweight='bold', labelpad=6)
    for ext in ('png', 'pdf'):
        fig.savefig(HERE.parent / 'figures' / f'f3_gallery.{ext}', dpi=300)
    print('wrote f3_gallery.png')


if __name__ == '__main__':
    if not ASSETS.exists() or '--regen' in sys.argv:
        build()
    main()
