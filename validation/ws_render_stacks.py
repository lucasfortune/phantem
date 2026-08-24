"""Step 1 — render every stack the ML tier needs, deterministically, to stacks/{volume}/.

Per volume: clean.tif, noisy.tif (the product-mode pair), and the two negative controls:
white.tif (clean + white noise at the deployed sd) and v1ctrl.tif (the pair rendered with the
v1 noise model — axial correlation disabled). float32 TIFFs, full label-stack depth.

Run:  python ws_render_stacks.py                          (all six volumes, configs_final)
      python ws_render_stacks.py Brno ...                 (a subset)
      python ws_render_stacks.py --configs configs_v2     (run 3: the retuned config set)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

from ws_common import PKG, VOLUMES
import render_layers as RL

CONFIG_DIR = 'configs_final'


def render(name):
    spec = VOLUMES[name]
    src = RL.load_source_from_files(str(PKG / 'renderer_code' / 'samples' / name / 'tomogram.tif'),
                                    str(PKG / 'renderer_code' / 'samples' / name / 'labels.tif'),
                                    spec['nmpp'], str(PKG / 'noise_crops' / spec['crop']))
    cfg = json.load(open(PKG / CONFIG_DIR / f'{name}.json'))
    raw_sd = cfg['noise']['sd']
    sd_eff = (float(src.noise['sd']) if (raw_sd is None or str(raw_sd).lower() == 'auto')
              else float(raw_sd)) * float(cfg['noise'].get('gain', 1))
    r = RL.Renderer(src)
    Z = src.shape[0]
    out = Path(PKG / 'stacks' / name)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    clean, noisy = [], []
    for z in range(Z):
        a = r.render_arrays(z, cfg)
        clean.append(a['clean']); noisy.append(a['noisy'])
    clean = np.stack(clean); noisy = np.stack(noisy)
    # v1 control: same pair with the axial term disabled (the noise model claim 3's history
    # proved wrong -- a mandatory negative control, see CLAIM3_PROTOCOL.md §2)
    cfg_v1 = json.loads(json.dumps(cfg))
    prm = dict(cfg_v1['noise'].get('params') or {})
    # v1 control = NO axial correlation at all. Under the v4 model that means zeroing BOTH
    # axial terms — zeroing only zc_amp leaves the short-range zc2 component active and the
    # "no-axial" control is mis-specified (caught in run 2: the broken control landed inside
    # for several cells). Fixed 2026-08-24; run-2 v1 numbers before this fix are not citable.
    prm['zc_amp'] = 0.0
    prm['zc2_amp'] = 0.0
    cfg_v1['noise']['params'] = prm
    r1 = RL.Renderer(src)
    v1 = np.stack([r1.render_arrays(z, cfg_v1)['noisy'] for z in range(Z)])
    rng = np.random.default_rng(3)
    white = clean + rng.normal(0, sd_eff, clean.shape).astype(np.float32)
    for tag, vol in (('clean', clean), ('noisy', noisy), ('white', white), ('v1ctrl', v1)):
        tifffile.imwrite(out / f'{tag}.tif', vol.astype(np.float32))
    json.dump(dict(sd_eff=sd_eff, shape=list(clean.shape), config_dir=CONFIG_DIR,
                   seconds=round(time.time() - t0, 1)),
              open(out / 'meta.json', 'w'), indent=1)
    print(f'{name}: {clean.shape} rendered in {time.time()-t0:.0f}s (sd_eff {sd_eff:.3f}, '
          f'{CONFIG_DIR})', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('volumes', nargs='*', default=list(VOLUMES))
    ap.add_argument('--configs', default='configs_final',
                    help='config directory inside the package (e.g. configs_v2 for run 3)')
    args = ap.parse_args()
    CONFIG_DIR = args.configs
    for n in args.volumes:
        render(n)
