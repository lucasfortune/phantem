"""Render the run-6 arms (RUN6_PLAN §3) for one volume.

    python arms.py <volume> <arm> [<arm> ...] [--out DIR] [--seed N] [--half-dose]

Arms: pair white v1 swap_in swap_x emp abl_aniso abl_band abl_slow abl_short abl_wk flat nofeat donor
Volumes: any entry of `volumes.py` (development and held-out). For a held-out volume `swap_in`
expands to one arm per declared donor, tagged `swap_in-<donor>`; `swap_in-<donor>` can also be
requested directly. `--half-dose` deploys the pair at the volume's frozen half-dose amplitude (part C,
§5.4) and writes to `<out>/<volume>_hd/`; every other arm is floor-matched to that amplitude.
Every noise arm is deployed at the SAME high-frequency floor as the pair (0.2-0.5 cyc/px, the
frozen floor estimator): sd_arm = sd_pair * sqrt(unit_floor(pair model) / unit_floor(arm noise)),
so an arm differs from the pair only in spectral/axial shape, never in floor amplitude.
Structural arms (flat, nofeat, donor) keep the pair's noise exactly.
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

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "workstation_package"
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / "renderer_code")); sys.path.insert(0, str(HERE))
import volumes as VR                                                      # noqa: E402
import render_layers as RL                                                # noqa: E402
import noise_fit as NF                                                    # noqa: E402
import spectral_noise as SN                                               # noqa: E402
import emp_noise as EMP                                                   # noqa: E402

ABL = {"abl_aniso": {"B": 0.0}, "abl_band": {"band_amp": 0.0}, "abl_slow": {"zc_amp": 0.0},
       "abl_short": {"zc2_amp": 0.0}, "abl_wk": {"zc_kc": 0.0},
       "v1": {"zc_amp": 0.0, "zc2_amp": 0.0}}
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


def load(vol, labels_path=None):
    spec = VR.spec(vol)
    src = RL.load_source_from_files(str(spec["tomogram"]), str(labels_path or spec["labels"]),
                                    spec["nmpp"], str(spec["crop"]))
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


def donor_labels(vol, donor, tmpdir):
    """Donor label geometry rescaled to this volume's nm/px and cropped/tiled to its shape; donor
    classes mapped to this volume's classes by area rank (largest -> largest)."""
    tgt = RL._read_volume(str(VR.spec(vol)["labels"]))
    dl = RL._read_volume(str(VR.spec(donor)["labels"]))
    f = VR.spec(donor)["nmpp"] / VR.spec(vol)["nmpp"]
    dl = ndimage.zoom(dl, f, order=0)
    reps = [int(np.ceil(t / d)) for t, d in zip(tgt.shape, dl.shape)]
    dl = np.tile(dl, reps)[:tgt.shape[0], :tgt.shape[1], :tgt.shape[2]]
    rank = lambda lab: [int(c) for c, _ in sorted(zip(*np.unique(lab, return_counts=True)),
                                                    key=lambda t: -t[1])]
    rt, rd = rank(tgt), rank(dl)
    lut = {d: rt[min(i, len(rt) - 1)] for i, d in enumerate(rd)}
    out = np.zeros_like(tgt)
    for d, t in lut.items():
        out[dl == d] = t
    p = Path(tmpdir) / f"donor_labels_{vol}_from_{donor}.tif"
    tifffile.imwrite(p, out)
    return p, {str(k): int(v) for k, v in lut.items()}, float(f)


def expand(vol, arms):
    """Arm names -> concrete arm tags (held-out swap arms fan out over their declared donors)."""
    s, out = VR.spec(vol), []
    for a in arms:
        if a in ("swap_in", "swap_x") and s["kind"] == "held_out":
            out += [f"{a}-{d}" for d in VR.swap_donors(s, a)]
        else:
            out.append(a)
    return out


def make(vol, arm, out_dir, seed=None, half_dose=False):
    spec = VR.spec(vol)
    src, cfg, sd = load(vol)
    if half_dose:
        if spec["half_dose_sd"] is None:
            raise SystemExit(f"{vol}: no frozen half-dose amplitude yet (part B)")
        sd = float(spec["half_dose_sd"])
    own = model_kw(sidecar(vol))
    meta = dict(volume=vol, arm=arm, sd_pair=sd, seed=seed, half_dose=bool(half_dose))
    base, _, explicit = arm.partition("-")
    if arm in ("pair", "white") or arm in ABL:
        prm = dict(ABL.get(arm, {}))
        clean, noisy = render(src, cfg, noise_params=prm or None, sd=sd if half_dose else None,
                              seed=seed)
        if arm == "white":
            rng = np.random.default_rng(3 if seed is None else seed)
            noisy = clean + rng.normal(0, sd, clean.shape).astype(np.float32)
        meta["noise_override"] = prm
    elif base in ("swap_in", "swap_x"):
        donors = VR.swap_donors(spec, base)
        donor = explicit or donors[0]
        if donor not in donors or (len(donors) > 1 and not explicit):
            raise SystemExit(f"{vol} {arm}: declared {base} donors are {donors}")
        kw = model_kw(sidecar(donor))
        sd_arm = sd * np.sqrt(unit_floor_model(own) / unit_floor_model(kw))
        clean, noisy = render(src, cfg, noise_params=kw, sd=sd_arm, seed=seed)
        meta.update(donor=donor, sd_arm=float(sd_arm))
    elif arm == "emp":
        clean, _ = render(src, cfg, seed=seed)
        crop = RL._read_volume(str(spec["crop"])).astype(np.float64)
        f = EMP.emp_noise(crop, clean.shape, seed=0 if seed is None else seed)
        sd_arm = sd * np.sqrt(unit_floor_model(own) / unit_floor_field(f))
        noisy = clean + (sd_arm * f).astype(np.float32)
        meta.update(sd_arm=float(sd_arm))
    elif arm in ("flat", "nofeat", "donor") and half_dose:
        raise SystemExit("structural arms are development-tier T1 only")
    elif arm in ("flat", "nofeat"):
        clean, noisy = render(src, strip_structure(cfg, texture=(arm == "nofeat")), seed=seed)
    elif arm == "donor":
        if not spec["donor"]:
            raise SystemExit(f"{vol}: no DONOR assignment (development volumes only)")
        p, lut, f = donor_labels(vol, spec["donor"], out_dir)
        src_d, _, _ = load(vol, labels_path=p)
        clean, noisy = render(src_d, cfg, seed=seed)
        meta.update(donor=spec["donor"], class_map=lut, zoom=f)
    else:
        raise SystemExit(f"unknown arm {arm}")
    d = Path(out_dir) / (vol + ("_hd" if half_dose else ""))
    d.mkdir(parents=True, exist_ok=True)
    tag = arm if seed is None else f"{arm}_s{seed}"
    tifffile.imwrite(d / f"{tag}_noisy.tif", noisy.astype(np.float32))
    tifffile.imwrite(d / f"{tag}_clean.tif", clean.astype(np.float32))
    json.dump(meta, open(d / f"{tag}_meta.json", "w"), indent=1)
    print(f"{vol} {tag}: {noisy.shape} {json.dumps({k: v for k, v in meta.items() if k in ('donor', 'sd_arm')})}",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("volume"); ap.add_argument("arms", nargs="+")
    ap.add_argument("--out", default=str(HERE / "stacks")); ap.add_argument("--seed", type=int)
    ap.add_argument("--half-dose", action="store_true")
    a = ap.parse_args()
    for arm in expand(a.volume, a.arms):
        make(a.volume, arm, a.out, a.seed, a.half_dose)
