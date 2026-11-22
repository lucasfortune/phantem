"""Loading and rendering a stored volume with its config.

  load(vol)                  the renderer source and the config of a volume, with the noise sd of the pair
  render(src, cfg, ...)      the clean and the noisy render
  strip_structure(cfg, ...)  the config without objects and membranes (and without texture)
  sidecar, model_kw          the fitted noise model stored next to the noise crop (`<crop>.noisefit.json`)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

import paths as PATHS                                                     # noqa: E402
import volumes as VR                                                      # noqa: E402
import render_layers as RL                                                # noqa: E402
import noise_fit as NF                                                    # noqa: E402
import spectral_noise as SN                                               # noqa: E402
import empirical_noise as EMP                                                   # noqa: E402

BAND = [(0.2, 0.5)]


def sidecar(vol):
    return json.load(open(str(VR.spec(vol)["crop"]) + ".noisefit.json"))


def model_kw(side):
    return dict(**side["params"], **{k: side["band"][k] for k in ("band_amp", "band_ax", "band_lz",
                                                                  "band_axis")}, **side["zc"])


def unit_floor_model(kw, n=24, hw=256):
    g = SN.spectral_noise((n, hw, hw), seed=5, **kw)
    return float(NF._band_power(g, 0, BAND)[0])


def unit_floor_field(f):
    return float(NF._band_power(np.asarray(f[:24], np.float64), 0, BAND)[0])


def load(vol, labels_path=None, fit_noise=True):
    """(source, config, noise sd) of a volume. `fit_noise=False` is for callers that use the
    clean render only: the noise stack is not fitted (`render_layers.resolve_noise`)."""
    spec = VR.spec(vol)
    src = RL.load_source_from_files(str(spec["tomogram"]), str(labels_path or spec["labels"]),
                                    spec["nmpp"], str(spec["crop"]), fit_noise=fit_noise)
    cfg = json.load(open(spec["config"]))
    raw = cfg["noise"]["sd"]
    sd = (float(src.noise["sd"]) if raw is None or str(raw).lower() == "auto" else float(raw))
    return src, cfg, sd * float(cfg["noise"].get("gain", 1))


def render(src, cfg, noise_params=None, sd=None, seed=None):
    c = copy.deepcopy(cfg)
    if noise_params is not None:
        c["noise"]["params"] = dict(noise_params)
    if sd is not None:
        c["noise"]["sd"] = float(sd)
    if seed is not None:
        c["noise"]["seed"] = int(seed)
    r = RL.Renderer(src)
    out = [r.render_arrays(z, c) for z in range(src.shape[0])]
    return np.stack([o["clean"] for o in out]), np.stack([o["noisy"] for o in out])


def strip_structure(cfg, texture):
    c = copy.deepcopy(cfg)
    for e in c["classes"].values():
        e["objects"] = []
        if e.get("membrane"):
            e["membrane"]["enabled"] = False
        if not texture and e.get("smooth"):
            e["smooth"]["enabled"] = False
    return c
