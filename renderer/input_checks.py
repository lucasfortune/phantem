"""Input-integrity and residual checks for an opened source (the tuner's input-check panel).

Used by tuner_server.py (POST /api/validate) through `validate_source`. The checks are split
by what they may depend on:

  Test M   misalignment by shift recovery: residual variance of (real - class-mean fill) vs a
           trial shift of the labels, x and z, restricted to a boundary shell. Baseline-free
           and config-free: misalignment is a property of the labels, so this is computed once
           per source and cached, whatever the tuning state.
  Test S   per-class block-mean variance of the residual against a mask-matched null rendered
           from the source's own noise model, plus the tail fraction (|residual| > 4 noise-sd).
  Test R   per-class |mean residual| in noise-sd units.

  S and R are config-aware. With a `config`, the real image is compared with the current tuned
  render (see `_test_sr`), so tuning that explains a class's texture moves its numbers and the
  advisory clears. Without a config they read `real - class-mean fill` (input-only).

S is a diagnostic, not a verdict: real classes carry genuine texture, so input-only block
variances sit well above the noise null. The advisory flags the class most elevated relative to
the volume's own reference (median for >= 4 classes, else the minimum).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render_layers as RL                                            # noqa: E402

BLK = 8
ERODE = 2
PLANES = 16
SHELL = 4
XR, ZR = 12, 3
M_DEPTH_TH = 0.005
MIN_CLASS_PX = 5000


def _config_key(config):
    """Everything S/R depend on: the clean render's inputs plus the effective noise amplitude.
    The noise sd/gain are part of the key because the match statistic compares against the
    noisy render, so a config with a manual sd must be checked at that sd."""
    nz = config.get("noise") or {}
    return json.dumps({"classes": config.get("classes"), "psf_sigma": config.get("psf_sigma"),
                       "zero_sum": config.get("zero_sum"),
                       "nm_per_px": config.get("nm_per_px"),
                       "noise_sd": nz.get("sd"), "noise_gain": nz.get("gain")},
                      sort_keys=True, default=float)


def _effective_sd(src, config):
    """The noise amplitude the CONFIG actually renders with: manual sd x gain, 'auto' -> the
    model's sd. This is what S/R must compare at -- see `_config_key`'s note."""
    model_sd = float(src.noise["sd"])
    if config is None:
        return model_sd
    nz = config.get("noise") or {}
    sd = nz.get("sd")
    if sd is None or (isinstance(sd, str) and sd.strip().lower() == "auto"):
        sd = model_sd
    return float(sd) * float(nz.get("gain", 1.0))


def _zs(src, planes):
    Z = src.shape[0]
    return np.unique(np.linspace(0, Z - 1, min(planes, Z)).round().astype(int))


def _class_lut(src):
    meas = RL.measure_classes(src)
    lut = np.zeros(len(src.class_names), np.float32)
    for name, m in meas.items():
        lut[src.class_names.index(name)] = m["mean"]
    return lut


def _test_m(src, planes=PLANES):
    """Shift recovery. Config-free; cached on the source."""
    got = getattr(src, "_c2_m", None)
    if got is not None:
        return got
    Z, Y, X = src.shape
    zs = _zs(src, planes)
    lut = _class_lut(src)
    cls_planes = {int(z): src.cls_of[np.asarray(src.labels[int(z)])] for z in zs}
    img_planes = {int(z): np.asarray(src.image[int(z)], np.float32) for z in zs}
    if "background" in src.ids_of:
        bg_ci = int(src.cls_of[src.ids_of["background"][0]])
    else:
        bg_ci = int(src.cls_of[0])
    shells = {}
    for z in zs:
        sl = cls_planes[int(z)] != bg_ci
        if sl.any() and not sl.all():
            shells[int(z)] = ndimage.binary_dilation(sl, iterations=SHELL) \
                ^ ndimage.binary_erosion(sl, iterations=SHELL)
    out = dict(available=bool(shells))
    if shells:
        cx = {}
        for s in range(-XR, XR + 1):
            tot = cnt = 0.0
            for z, sh in shells.items():
                v = (img_planes[z] - lut[np.roll(cls_planes[z], s, axis=1)])[sh]
                tot += float((v.astype(np.float64) ** 2).sum()); cnt += v.size
            cx[s] = tot / max(cnt, 1)
        cz = {}
        for s in range(-ZR, ZR + 1):
            tot = cnt = 0.0
            for z, sh in shells.items():
                zz = z - s
                if not (0 <= zz < Z):
                    continue
                czz = cls_planes[zz] if zz in cls_planes \
                    else src.cls_of[np.asarray(src.labels[int(zz)])]
                v = (img_planes[z] - lut[czz])[sh]
                tot += float((v.astype(np.float64) ** 2).sum()); cnt += v.size
            cz[s] = tot / max(cnt, 1)
        ax_, az_ = min(cx, key=cx.get), min(cz, key=cz.get)
        dx = (cx[0] - cx[ax_]) / cx[0] if cx[0] > 0 else 0.0
        dz = (cz[0] - cz[az_]) / cz[0] if cz[0] > 0 else 0.0

        def _subvoxel(curve, s0, lim):
            # parabolic refinement of the integer argmin. A label offset can be a fraction of a
            # voxel, which no integer shift can remove; report the fractional value, mark
            # 0.25 <= |x*| < 0.75 as sub-voxel and flag as misaligned only offsets a shift could
            # actually fix (|x*| >= 0.75).
            if abs(s0) >= lim:
                return float(s0)
            a, b, c = curve[s0 - 1], curve[s0], curve[s0 + 1]
            den = a - 2 * b + c
            return float(s0) + (0.5 * (a - c) / den if den > 0 else 0.0)

        xf = _subvoxel(cx, ax_, XR)
        zf = _subvoxel(cz, az_, ZR)
        out.update(x_argmin=int(ax_), x_depth=round(float(dx), 4), x_frac=round(xf, 2),
                   z_argmin=int(az_), z_depth=round(float(dz), 4), z_frac=round(zf, 2),
                   subvoxel=bool((abs(xf) >= 0.25 and abs(xf) < 0.75 and dx >= M_DEPTH_TH)
                                 or (abs(zf) >= 0.25 and abs(zf) < 0.75 and dz >= M_DEPTH_TH)),
                   misaligned=bool((abs(xf) >= 0.75 and dx >= M_DEPTH_TH)
                                   or (abs(zf) >= 0.75 and dz >= M_DEPTH_TH)))
    src._c2_m = out
    return out


def _test_sr(src, renderer, config, planes=PLANES, pipe=None):
    """Block-variance + tails + offsets.

    pipe: when given, the checks are computed on what the pipeline preview shows. The noisy
    render is the pipeline's output for the plane (wedge + contrast transfer + the volume's floor-matched empirical
    noise, `pipe["render"](z)` -> dict(real, clean, noisy, labels) full frame), the noise null is the empirical field
    itself (`pipe["emp"](z)`) and `sd` its sd. Without it the plain render and the renderer's own noise model are used.
    The plain render keeps the full low-frequency weight of objects that the real image has lost in the microscope's
    high-pass, so its match values differ from the pipeline's. The smooth-field suggestion is not computed in
    pipeline mode (the field's block variance would be the unfiltered one).

    With a config this is a distributional comparison, not a voxelwise residual: a simulated
    texture is uncorrelated with the real texture, so voxelwise variances would add. The
    phantom matches statistics, not voxels. So the same block-mean-variance statistic is
    computed on the real image and on the noisy render (the model's noise forced on, seed
    fixed), per class, and `match` = real / render: 1.0 when the tuning explains the class,
    > 1 under-textured, < 1 over-textured. `vr` (real vs the bare-noise null) is the amount of
    real texture there is to explain. Without a config, the input-only reading is used.
    """
    sd = float(pipe["sd"]) if pipe is not None else _effective_sd(src, config)
    zs = _zs(src, planes)
    nc = len(src.class_names)
    Z, Y, X = src.shape
    cfgn = dict(noise=dict(enabled=True, gain=1.0, sd=sd, seed=77))
    null_zs = np.linspace(0, Z - 1, min(8, Z)).round().astype(int)
    if pipe is not None:
        nulls = [np.asarray(pipe["emp"](int(z)), np.float32) for z in null_zs]
    else:
        nulls = [renderer._noise_plane(cfgn, int(z), (0, 0, X, Y))[0] * sd for z in null_zs]
    lut = _class_lut(src)
    rcfg = None
    if config is not None:
        rcfg = dict(config)
        rcfg["noise"] = dict(enabled=True, gain=1.0, sd=sd, seed=77)
        icfg = {n: float((c or {}).get("intensity", 0.0))
                for n, c in (config.get("classes") or {}).items()}
        rlut = np.zeros(nc, np.float32)
        for name, v in icfg.items():
            if name in src.ids_of:
                rlut[src.class_names.index(name)] = v

    npx = np.zeros(nc, np.int64)
    cls_planes = {}
    for z in zs:
        cls_planes[int(z)] = src.cls_of[np.asarray(src.labels[int(z)])]
        npx += np.bincount(cls_planes[int(z)].ravel(), minlength=nc)
    # per-class smooth shape (for the texture suggestion): unit-sd field of the class's own
    # smooth parameters, whether or not the smooth layer is currently enabled
    smooth_shape = {}
    if config is not None:
        for name, cdef in (config.get("classes") or {}).items():
            if name not in src.ids_of:
                continue
            sm = (cdef or {}).get("smooth") or {}
            smooth_shape[int(src.cls_of[src.ids_of[name][0]])] = (
                float(sm.get("a", -2.0)), float(sm.get("kc", 0.5)), float(sm.get("b", 2.0)),
                int(sm.get("seed", 11)),
                float(sm.get("sd", 0.0)) if sm.get("enabled", False) else 0.0)
    bm, bn, br, bs, tails, tails_r = {}, {}, {}, {}, {}, {}
    off1 = np.zeros(nc); off0 = np.zeros(nc)
    for j, z in enumerate(zs):
        cls = cls_planes[int(z)]
        img = np.asarray(src.image[int(z)], np.float32)
        real_res = img - lut[cls]
        rend = None
        if rcfg is not None:
            a = pipe["render"](int(z)) if pipe is not None else renderer.render_arrays(int(z), rcfg)
            rend = np.asarray(a["noisy"], np.float32)
            clean = np.asarray(a["clean"], np.float32)
            off_res = (img - clean).ravel().astype(np.float64)
        else:
            off_res = real_res.ravel().astype(np.float64)
        c = cls.ravel()
        off1 += np.bincount(c, weights=off_res, minlength=nc)
        off0 += np.bincount(c, minlength=nc)
        nres = nulls[j % len(nulls)]
        for ci in range(nc):
            if npx[ci] / len(zs) < MIN_CLASS_PX:
                continue
            m = ndimage.binary_erosion(cls == ci, iterations=ERODE)
            if not m.any():
                continue
            Yb, Xb = Y // BLK * BLK, X // BLK * BLK
            m4 = m[:Yb, :Xb].reshape(Yb // BLK, BLK, Xb // BLK, BLK)
            inside = m4.all(axis=(1, 3))
            if inside.any():
                def _blocks(arr):
                    return arr[:Yb, :Xb].reshape(Yb // BLK, BLK, Xb // BLK, BLK
                                                 ).mean(axis=(1, 3))[inside]
                bm.setdefault(ci, []).append(_blocks(real_res))
                bn.setdefault(ci, []).append(_blocks(nres))
                if rend is not None:
                    br.setdefault(ci, []).append(_blocks(rend))
                    if ci in smooth_shape and pipe is None:
                        aa, kk, bb, sdseed, _cur = smooth_shape[ci]
                        uf = renderer._smooth_field(aa, kk, bb, sdseed, int(z), (0, 0, X, Y))
                        bs.setdefault(ci, []).append(_blocks(uf))
            tails.setdefault(ci, []).append(np.abs(real_res[m]) > 4.0 * sd)
            if rend is not None:
                tails_r.setdefault(ci, []).append(np.abs((rend - rlut[cls])[m]) > 4.0 * sd)
    classes = {}
    for ci in bm:
        a = np.concatenate(bm[ci]); b = np.concatenate(bn[ci])
        if len(a) < 30:
            continue
        row = dict(vr=round(float(a.var() / max(b.var(), 1e-12)), 2),
                   tail=round(float(np.concatenate(tails[ci]).mean()), 5),
                   off_sd=round(float(abs(off1[ci] / max(off0[ci], 1)) / sd), 4),
                   n_blocks=int(len(a)))
        if ci in br:
            rv = float(np.concatenate(br[ci]).var())
            row["match"] = round(float(a.var()) / max(rv, 1e-12), 2)
            row["tail_render"] = round(float(np.concatenate(tails_r[ci]).mean()), 5)
            # texture suggestion: solve the match statistic itself for the smooth sd.
            # render_bv(sd) = rv - sd_cur^2*u + sd^2*u  ->  sd^2 = sd_cur^2 + (real_bv - rv)/u.
            # This solves in block-variance space rather than using the pixel-sd `texture` from
            # measure_classes: pixel sd misses low-frequency texture (it can sit below the noise
            # sd) and does not scale with the smooth field's block variance. Solving for the
            # match statistic corrects in both directions and accounts for whatever objects are
            # already placed.
            if ci in bs:
                u = float(np.concatenate(bs[ci]).var())
                if u > 1e-12:
                    sd_cur = smooth_shape[ci][4]
                    tgt = sd_cur ** 2 + (float(a.var()) - rv) / u
                    row["suggest_sd"] = round(float(np.sqrt(max(tgt, 0.0))), 4)
        classes[src.class_names[ci]] = row
    advisory = None
    if config is not None:
        scored = {n: v for n, v in classes.items() if "match" in v}
        if scored:
            worst = max(scored.items(), key=lambda kv: max(kv[1]["match"],
                                                           1.0 / max(kv[1]["match"], 1e-9)))
            mt = worst[1]["match"]
            if mt >= 2.5:
                advisory = (f"class {worst[0]!r}: the real image carries {mt:.1f}x the render's "
                            f"block variance -- under-textured: strengthen its object "
                            f"populations / smooth field, or it holds unlabelled structure")
            elif mt <= 0.4:
                advisory = (f"class {worst[0]!r}: the render carries {1/mt:.1f}x the real "
                            f"image's block variance -- over-textured: reduce its object "
                            f"populations / smooth field")
    elif len(classes) >= 2:
        vrs = [v["vr"] for v in classes.values()]
        # median only when a median means something; below 4 classes use the minimum (with two
        # classes the midpoint would hide a large spread)
        ref = float(np.median(vrs)) if len(vrs) >= 4 else float(min(vrs))
        worst = max(classes.items(), key=lambda kv: kv[1]["vr"])
        if ref > 0 and worst[1]["vr"] / ref >= 2.5:
            advisory = (f"class {worst[0]!r}: block variance {worst[1]['vr']}x noise is "
                        f"{worst[1]['vr'] / ref:.1f}x this volume's reference -- check it for "
                        f"unlabelled structure")
    return dict(classes=classes, advisory=advisory)


def validate_source(src, config=None, renderer=None, planes: int = PLANES, pipe=None) -> dict:
    """Tests M / S / R. M is cached per source; S / R follow the given config (memoised by its
    render-relevant hash, so repeating the check without tuning changes is free)."""
    if getattr(src, "noise", None) is None or float(src.noise.get("sd", 0)) <= 0:
        return dict(error="no noise model loaded -- Tests S and R need its sd")
    r = renderer if renderer is not None else RL.Renderer(src)
    m = _test_m(src, planes)
    key = (_config_key(config) + ("|pipeline:" + str(pipe.get("key")) if pipe is not None else "")) if config is not None else "__input_only__"
    memo = getattr(src, "_c2_sr", None)
    if memo is None:
        memo = src._c2_sr = {}
    sr = memo.get(key)
    if sr is None:
        sr = _test_sr(src, r, config, planes, pipe=pipe if config is not None else None)
        if len(memo) > 4:
            memo.pop(next(iter(memo)))
        memo[key] = sr
    mode = ("vs-pipeline" if pipe is not None else "vs-render") if config is not None else "input-only"
    note = ("M is label-only and cached; S/R compare the real image against the CURRENT PIPELINE output (wedge, "
            "contrast transfer, empirical noise), i.e. what the pipeline preview shows."
            if (config is not None and pipe is not None) else
            "M is label-only and cached; S/R compare the real image against the CURRENT clean "
            "render, so tuning a class's texture moves its numbers."
            if config is not None else
            "M is baseline-free; S/R read real - class-mean fill (no config supplied) -- "
            "calibrated verdicts need clean baselines (see PHANTOM_VALIDATION_REPORT.md).")
    return dict(m=m, classes=sr["classes"], advisory=sr["advisory"], mode=mode,
                sd=float(pipe["sd"]) if pipe is not None else _effective_sd(src, config),
                planes=[int(z) for z in _zs(src, planes)], note=note)
