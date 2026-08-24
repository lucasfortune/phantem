"""Step 3 — the ML tier: N2V / structN2V via CAREamics. T2 transfer scoring + T1 behavior.

Per volume in the ML subset, per variant (n2v, struct_n2v):
  1. train model_real  on the REAL tomogram          (self-supervised, no GT touched)
  2. train model_synth on the artificial NOISY pair  (identical budget, identical seed)
  3. T2: apply BOTH to the artificial pair; score each against the CLEAN ground truth
     (PSNR + residual metrics). transfer_gap = score(model_real on synth) vs
     score(model_synth on synth). Small gap => the real data taught the network the same
     noise statistics the renderer produces.
  4. T1: apply both models to real / pair / white / v1ctrl; residual-behavior gaps + the
     frozen verdicts, exactly as the classical tier.

⚠️ TRAINING BUDGETS ARE PART OF THE PROTOCOL: model_real and model_synth use the same patch
count, epochs, batch size and seed, or T2 is confounded. Record library versions in the output.

⚠️ The CAREamics API surface moves between versions -- this script targets the
`create_n2v_configuration` / `CAREamist` interface (careamics >= 0.1.0). If an import or
argument fails, fix it HERE (the Claude instance on this machine has the context; see
WORKSTATION_BRIEF.md) rather than downgrading the design.

Run:  python ws_t2_careamics.py                       (ML subset, both variants)
      python ws_t2_careamics.py Brno --variant struct  (subset)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile

from ws_common import (PKG, VOLUMES, ML_SUBSET, window, describe_residual, gaps, verdict)
import render_layers as RL

EPOCHS = 30
PATCH = (64, 64)
BATCH = 64
SEED = 42


def train_and_predict(train_vol, predict_vols, name, struct_axis, use_struct):
    """Train one N2V(-ish) model on `train_vol`, return predictions for each entry of
    `predict_vols` (dict tag -> volume). 2-D training on Z slices (axes SYX)."""
    from careamics import CAREamist
    from careamics.config import create_n2v_configuration
    cfg = create_n2v_configuration(
        experiment_name=name,
        data_type='array',
        axes='SYX',
        patch_size=list(PATCH),
        batch_size=BATCH,
        num_epochs=EPOCHS,
        use_n2v2=False,
        struct_n2v_axis=(struct_axis if use_struct else 'none'),
        struct_n2v_span=5,
    )
    eng = CAREamist(source=cfg, work_dir=str(PKG / 'careamics_runs' / name))
    eng.train(train_source=np.asarray(train_vol, np.float32))
    out = {}
    for tag, v in predict_vols.items():
        pred = eng.predict(source=np.asarray(v, np.float32))
        out[tag] = np.squeeze(np.asarray(pred, np.float32))
    return out


def psnr(gt, x):
    mse = float(np.mean((np.asarray(gt, np.float64) - np.asarray(x, np.float64)) ** 2))
    rng = float(gt.max() - gt.min())
    return 10 * np.log10(rng * rng / max(mse, 1e-12))


def run(name, use_struct):
    spec = VOLUMES[name]
    tag = 'struct_n2v' if use_struct else 'n2v'
    sdir = PKG / 'stacks' / name
    real = RL._read_volume(
        str(PKG / 'renderer_code' / 'samples' / name / 'tomogram.tif')).astype(np.float32)
    stacks = {t: tifffile.imread(sdir / f'{t}.tif') for t in ('clean', 'noisy', 'white', 'v1ctrl')}
    crop = RL._read_volume(str(PKG / 'noise_crops' / spec['crop'])).astype(np.float32)

    np.random.seed(SEED)
    apply_to = dict(real=real, noisy=stacks['noisy'], white=stacks['white'],
                    v1ctrl=stacks['v1ctrl'], crop=crop)
    print(f'[{name}/{tag}] training on REAL…', flush=True)
    pred_real = train_and_predict(real, apply_to, f'{name}_{tag}_real',
                                  spec['struct_axis'], use_struct)
    print(f'[{name}/{tag}] training on SYNTH…', flush=True)
    pred_synth = train_and_predict(stacks['noisy'], apply_to, f'{name}_{tag}_synth',
                                   spec['struct_axis'], use_struct)

    w = lambda v: window(v, spec)
    clean_w = w(stacks['clean'])
    out = dict(variant=tag)
    # T2: both models scored on the synthetic pair against clean GT
    out['t2'] = {
        'psnr_model_real': psnr(clean_w, w(pred_real['noisy'])),
        'psnr_model_synth': psnr(clean_w, w(pred_synth['noisy'])),
    }
    out['t2']['transfer_gap_db'] = out['t2']['psnr_model_synth'] - out['t2']['psnr_model_real']
    # T1: behavioral gaps for the model trained on real (the deployed-model scenario);
    # the envelope is the same trained model run on the real source crop
    d_real = describe_residual(w(real), w(pred_real['real']))
    env = gaps(describe_residual(crop, pred_real['crop']), d_real)
    out['t1'] = dict(env=env)
    for t in ('noisy', 'white', 'v1ctrl'):
        g = gaps(describe_residual(w(stacks[t]), w(pred_real[t])), d_real)
        out['t1'][t] = dict(gaps=g, ok=verdict(g, env))
    print(f"[{name}/{tag}] T2 transfer gap {out['t2']['transfer_gap_db']:+.2f} dB "
          f"(synth-trained {out['t2']['psnr_model_synth']:.2f} vs "
          f"real-trained {out['t2']['psnr_model_real']:.2f})", flush=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('volumes', nargs='*', default=list(ML_SUBSET))
    ap.add_argument('--variant', choices=['n2v', 'struct', 'both'], default='both')
    args = ap.parse_args()
    import careamics, torch
    versions = dict(careamics=careamics.__version__, torch=torch.__version__,
                    cuda=torch.cuda.is_available())
    print('versions:', versions, flush=True)
    results = dict(_versions=versions)
    for n in args.volumes:
        results[n] = {}
        for use_struct in ([False, True] if args.variant == 'both'
                           else [args.variant == 'struct']):
            key = 'struct_n2v' if use_struct else 'n2v'
            t0 = time.time()
            results[n][key] = run(n, use_struct)
            results[n][key]['seconds'] = round(time.time() - t0, 1)
            json.dump(results, open(PKG / 'ws_t2_scores.json', 'w'), indent=1, default=float)
    print('wrote ws_t2_scores.json')
