"""S6 — corruption-suite catalog: one clean-phantom thumbnail per corruption category.

macrophage2 exemplar. The pristine phantom plus all 17 corruptions of its LABEL input
(the corruption functions imported verbatim from phantom_qc.py), each rendered as the
clean phantom at the evaluation window's center slice. Shared intensity window.

Usage: python s6_corruption_catalog.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tifffile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PKG = ROOT / 'workstation_package'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / 'renderer_code'))
from ws_common import VOLUMES
import render_layers as RL
from phantom_qc import conditions

NAME = 'macrophage2'
LABEL = {'sx1': 'shift x 1', 'sx2': 'shift x 2', 'sx4': 'shift x 4', 'sx8': 'shift x 8',
         'sx16': 'shift x 16', 'sz1': 'shift z 1', 'sz2': 'shift z 2', 'sz4': 'shift z 4',
         'zflip': 'z-flip', 'del05': 'delete 5%', 'del10': 'delete 10%',
         'del20': 'delete 20%', 'del50': 'delete 50%', 'del80': 'delete 80%',
         'ero1': 'erode 1', 'ero2': 'erode 2', 'dil2': 'dilate 2'}
ASSETS = HERE / 's6_assets.npz'


def build():
    spec = VOLUMES[NAME]
    sdir = PKG / 'renderer_code' / 'samples' / NAME
    img = tifffile.imread(sdir / 'tomogram.tif').astype(np.float32)
    lab0 = tifffile.imread(sdir / 'labels.tif').astype(np.int32)
    cfg = json.load(open(PKG / 'configs_final' / f'{NAME}.json'))
    z = (spec['z'][0] + spec['z'][1]) // 2
    out = {}
    cc_cache = {}

    import tempfile
    tmp = Path(tempfile.mkdtemp()) / 'labels.tif'

    def render_with(lab):
        # through the STANDARD loading path (label handling identical to every real render)
        tifffile.imwrite(tmp, lab.astype(np.uint16))
        src = RL.load_source_from_files(str(sdir / 'tomogram.tif'), str(tmp),
                                        spec['nmpp'], str(PKG / 'noise_crops' / spec['crop']))
        return RL.Renderer(src).render_arrays(z, cfg)['clean']

    out['clean'] = render_with(lab0)
    for tag, lab in conditions(lab0, cc_cache):
        out[tag] = render_with(np.ascontiguousarray(lab.astype(np.int32)))
        print(tag, 'rendered', flush=True)
    np.savez_compressed(ASSETS, **out)


def main():
    d = np.load(ASSETS)
    tags = ['clean'] + list(LABEL)
    lims = np.percentile(d['clean'], [1, 99])
    fig, axes = plt.subplots(3, 6, figsize=(7.4, 3.9),
                             gridspec_kw=dict(left=0.005, right=0.995, top=0.94,
                                              bottom=0.005, wspace=0.04, hspace=0.16))
    for ax, tag in zip(axes.ravel(), tags):
        img = np.clip((d[tag] - lims[0]) / (lims[1] - lims[0] + 1e-9), 0, 1)
        ax.imshow(img, cmap='gray', vmin=0, vmax=1, interpolation='bilinear')
        title = 'pristine' if tag == 'clean' else LABEL[tag]
        ax.set_title(title, fontsize=7,
                     color='#1a6faf' if tag == 'clean' else '#333333',
                     fontweight='bold' if tag == 'clean' else 'normal', pad=2)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor('#1a6faf' if tag == 'clean' else '#bbbbbb')
            s.set_linewidth(1.4 if tag == 'clean' else 0.5)
    for ext in ('png', 'pdf'):
        fig.savefig(HERE.parent / 'figures' / f's6_corruption_catalog.{ext}', dpi=300)
    print('wrote s6_corruption_catalog.png')


if __name__ == '__main__':
    if not ASSETS.exists() or '--regen' in sys.argv:
        build()
    main()
