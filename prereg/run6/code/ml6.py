"""Run-6 ML helper (workstation): one place for every network the run trains.

Frozen budget (RUN6_PLAN §2, identical to runs 2-5): 30 epochs, 64 x 64 patches, batch 64,
structN2V span 5, n2v2 off, 2-D training on z-slices (axes SYX). Training seeds: 42, 43, 44
(42 = the run-2 seed). The seed is set for numpy, torch and Lightning before every training.
3-D networks (A12 dev 3-D N2V, 10456 N2N): patches 32 x 64 x 64, 30 epochs, batch 8 (a 64-batch
of 3-D patches does not fit typical GPU memory; declared here before any training).

⚠️ CAREamics API. The configuration calls below follow the laptop copy of ws_t2_careamics.py.
The workstation's own ws_t2_careamics.py carries a local API fix for the installed version
(e.g. `create_structn2v_config(struct_n2v_axes=..., ...)`). PORT THAT FIX INTO `_n2v_config`
ONLY; do not change epochs, patch, batch, span, n2v2 or the axis values.

Plumbing test without CAREamics: PHANTEM_FAKE_ML=1 replaces every network by a seed-dependent
Gaussian filter, so the drivers can be run end to end on the laptop. Fake results are
meaningless and are never shipped.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

EPOCHS, PATCH, BATCH, SPAN = 30, (64, 64), 64, 5
EPOCHS_3D, PATCH_3D, BATCH_3D = 30, (32, 64, 64), 8
SEEDS = (42, 43, 44)
FAKE = os.environ.get("PHANTEM_FAKE_ML") == "1"
WORK = Path(os.environ.get("PHANTEM_ML_WORK", Path(__file__).resolve().parent / "careamics_runs"))


def psnr(gt, x):
    """ws_t2_careamics.psnr, verbatim (range of the reference volume)."""
    mse = float(np.mean((np.asarray(gt, np.float64) - np.asarray(x, np.float64)) ** 2))
    rng = float(gt.max() - gt.min())
    return 10 * np.log10(rng * rng / max(mse, 1e-12))


def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    if FAKE:
        return
    import torch
    torch.manual_seed(seed)
    try:
        from lightning.pytorch import seed_everything
    except ImportError:                                                   # pragma: no cover
        from pytorch_lightning import seed_everything
    seed_everything(seed, workers=True)


class Model:
    """A trained network; predict() returns float32 of the input's shape."""

    def __init__(self, engine=None, fake_sigma=None, dims=2):
        self.engine, self.fake_sigma, self.dims = engine, fake_sigma, dims

    def predict(self, vol):
        v = np.asarray(vol, np.float32)
        if self.fake_sigma is not None:
            from scipy import ndimage
            s = (0, self.fake_sigma, self.fake_sigma) if self.dims == 2 else self.fake_sigma
            return ndimage.gaussian_filter(v, s).astype(np.float32)
        kw = {} if self.dims == 2 else dict(tile_size=(32, 128, 128), tile_overlap=(8, 32, 32))
        return np.squeeze(np.asarray(self.engine.predict(source=v, **kw), np.float32)).reshape(v.shape)


def _fake(seed, dims=2):
    return Model(fake_sigma=0.8 + 0.1 * (seed % 3), dims=dims)


def _n2v_config(name, struct_axis, use_struct, dims):
    from careamics.config import create_n2v_configuration
    return create_n2v_configuration(
        experiment_name=name, data_type="array", axes="SYX" if dims == 2 else "ZYX",
        patch_size=list(PATCH if dims == 2 else PATCH_3D),
        batch_size=BATCH if dims == 2 else BATCH_3D,
        num_epochs=EPOCHS if dims == 2 else EPOCHS_3D, use_n2v2=False,
        struct_n2v_axis=(struct_axis if use_struct else "none"), struct_n2v_span=SPAN)


def train_n2v(train_vol, name, struct_axis, use_struct, seed, dims=2):
    """N2V (use_struct False) or structN2V; 2-D on slices or 3-D."""
    seed_all(seed)
    if FAKE:
        return _fake(seed, dims)
    from careamics import CAREamist
    eng = CAREamist(source=_n2v_config(name, struct_axis, use_struct, dims), work_dir=str(WORK / name))
    eng.train(train_source=np.asarray(train_vol, np.float32))
    return Model(eng, dims=dims)


def train_care(noisy, clean, name, seed):
    """Supervised CARE (A8), 2-D on slices, same budget."""
    seed_all(seed)
    if FAKE:
        return _fake(seed)
    from careamics import CAREamist
    from careamics.config import create_care_configuration
    cfg = create_care_configuration(experiment_name=name, data_type="array", axes="SYX",
                                    patch_size=list(PATCH), batch_size=BATCH, num_epochs=EPOCHS)
    eng = CAREamist(source=cfg, work_dir=str(WORK / name))
    eng.train(train_source=np.asarray(noisy, np.float32), train_target=np.asarray(clean, np.float32))
    return Model(eng)


def train_n2n_3d(a, b, name, seed):
    """Noise2Noise on paired 3-D volumes (A12, the cryo-CARE principle): input a, target b."""
    seed_all(seed)
    if FAKE:
        return _fake(seed, dims=3)
    from careamics import CAREamist
    from careamics.config import create_n2n_configuration
    cfg = create_n2n_configuration(experiment_name=name, data_type="array", axes="ZYX",
                                   patch_size=list(PATCH_3D), batch_size=BATCH_3D, num_epochs=EPOCHS_3D)
    eng = CAREamist(source=cfg, work_dir=str(WORK / name))
    eng.train(train_source=np.asarray(a, np.float32), train_target=np.asarray(b, np.float32))
    return Model(eng, dims=3)


def versions():
    if FAKE:
        return dict(fake=True)
    import careamics
    import torch
    return dict(careamics=careamics.__version__, torch=torch.__version__, cuda=torch.cuda.is_available())
