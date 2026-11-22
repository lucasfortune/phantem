#!/usr/bin/env python
"""Phantom tuner HTTP server: serves tuner.html and exposes ``render_layers.py`` over a JSON API.

Usage:
    python tuner_server.py --port 8765 [--config-dir DIR] [--debug]
    python tuner_server.py --selftest

Routes:

    GET  /                      tuner.html
    GET  /api/sources           an empty list (sources are opened with /api/open)
    POST /api/open              {image, labels, noise, nm_per_px} -> the source handle and its per-source payload
    POST /api/render            {source, config, z, roi, want, ...} -> base64 PNG layers, levels, timing
    POST /api/levels            pre-transfer class levels solved for the current slab and ROI
    POST /api/validate          the label alignment test of an opened source (input_checks)
    POST /api/save              {name, config} -> writes JSON, returns its path
    GET  /api/load?name=        a saved config  (no ``name`` -> the list of saved names)
    GET  /api/load?path=        a config JSON anywhere on the server (the load dialog's browse button)
    GET  /api/browse?path=&exts= a server-side directory listing for the file picker
    POST /api/start             start screen: open + declare (modality, cryo-ET tilt) -> a session (a stored volume), the class page's pre-fill
    POST /api/roles             class screen: the class roles, the double-membrane flags and the display names, stored in the session
    GET  /api/volumes           the stored volumes
    POST /api/prepare           processing screen: start the branch measurements of the session's volume (prepare_jobs, background thread)
    GET  /api/recipe?source=    FIB-SEM: the recipe config's steps with switches and record summaries; POST {source, enabled, rerun} writes the switches (and reruns the chain)
    POST /api/build             {source, tag, config, overwrite} -> the tuner config saved as results/stacks/<vol>/<tag>_config.json, the build job started (build_jobs)
    POST /api/score             {source, tag} -> the criteria job on that build (score_criteria --only tag)
    GET  /api/job?source=&kind= the job's step list: kind prepare (default), build or score (polled by the processing overlay)
    GET  /api/builds?source=    the volume's built tags (clean, noisy seeds, panel, scored)
    GET  /api/file?path=        a PNG / JSON under data/results (the review panel)

No third-party dependencies beyond numpy: ``http.server`` serves the requests.

This module owns no pixel path: the grey mapping, the PNG encoder and the label palette all
live in ``render_layers.py`` and are called from there, so the real and rendered panels always
share one mapping.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import paths as PATHS                                                     # noqa: E402

# --------------------------------------------------------------------------------------
# render_layers import
# --------------------------------------------------------------------------------------

RL = None  # the render_layers module, bound in main()


def _import_render_layers(path: str | None):
    """Import render_layers, either from an explicit file path or from sys.path.

    The script directory goes first on sys.path so the sibling render_layers.py wins over
    anything else installed.  ``--render-layers`` overrides that for testing against a stub.
    """
    import importlib
    import importlib.util

    if path:
        path = os.path.abspath(path)
        spec = importlib.util.spec_from_file_location("render_layers", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load render_layers from {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["render_layers"] = mod
        spec.loader.exec_module(mod)
        return mod
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    return importlib.import_module("render_layers")


# --------------------------------------------------------------------------------------
# Grey mapping / PNG / label colours live in render_layers (to_u8, png_b64, label_colors);
# render() applies them and returns base64 PNGs.
# --------------------------------------------------------------------------------------

DEFAULT_LEVEL_PCT = (0.5, 99.5)


# --------------------------------------------------------------------------------------
# JSON sanitising: numpy scalars, tuple keys, NaN/Inf
# --------------------------------------------------------------------------------------

def json_safe(obj, _depth: int = 0):
    if _depth > 24:
        return "<max depth>"
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None          # NaN / Inf are not JSON
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(k, (tuple, list)):            # describe()['en'] keys are float tuples
                k = "-".join(str(json_safe(x, _depth + 1)) for x in k)
            elif not isinstance(k, str):
                k = str(json_safe(k, _depth + 1))
            out[k] = json_safe(v, _depth + 1)
        return out
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v, _depth + 1) for v in obj]
    return str(obj)


class BadRequest(Exception):
    """Client error -> HTTP 400 with a JSON body."""


# --------------------------------------------------------------------------------------
# State: cached source list, cached Source objects, cached Renderers
# --------------------------------------------------------------------------------------

class State:
    def __init__(self, config_dir: str, png_level: int = 1, eager_classes: bool = False):
        self.config_dir = config_dir
        self.png_level = png_level
        self.eager_classes = eager_classes
        self._measured = {}                         # sid -> measure_classes() result
        self._lock = threading.Lock()               # guards the caches below
        self._sources = None                        # list_sources() result
        self._src = {}                              # sid -> Source
        self._renderer = {}                         # sid -> Renderer
        self._rlock = {}                            # sid -> Lock (Renderer caches are not thread-safe)
        self._files = {}                            # sid -> {image, labels, noise} (volume lookup)
        self._session = {}                          # sid -> {volume, modality, kind} (what /api/start declared)
        self.mod_preview = None                     # pipeline_preview module
        self.mod_sessions = None                    # session_registry module (start and class screens)
        self.mod_prepare = None                     # prepare_jobs module (the branch measurements as a background job)
        self.mod_build = None                       # build_jobs module (BUILD / SCORE jobs)

    def sources(self):
        # Sources are opened from files via /api/open; there is no enumeration.
        return []

    def source_lock(self, sid: str) -> threading.Lock:
        with self._lock:
            return self._rlock.setdefault(sid, threading.Lock())

    def source(self, sid: str):
        with self._lock:
            s = self._src.get(sid)
        if s is None:
            raise BadRequest(f"source {sid!r} is not open; POST /api/open with the file "
                             f"paths first")
        return s

    def open_source(self, image: str, labels: str, nm_per_px: float, noise: str):
        """Build (and cache) a Source from three user files. Returns (sid, Source).

        The sid is a stable hash of the three paths + nm/px, so re-opening the same inputs reuses
        the caches; changing any of them yields a fresh source.
        """
        key = "|".join([os.path.abspath(image), os.path.abspath(labels),
                        os.path.abspath(noise), repr(float(nm_per_px))])
        sid = "file:" + hashlib.sha1(key.encode()).hexdigest()[:12]
        with self._lock:
            s = self._src.get(sid)
        if s is None:
            s = RL.load_source_from_files(image, labels, float(nm_per_px), noise, sid=sid, fit_noise=False)
            with self._lock:
                self._src[sid] = s
                self._measured.pop(sid, None)
                self._renderer.pop(sid, None)
        with self._lock:
            self._files[sid] = dict(image=os.path.abspath(image), labels=os.path.abspath(labels), noise=os.path.abspath(noise))
        return sid, s

    def files(self, sid: str):
        with self._lock:
            return dict(self._files.get(sid) or {})

    def measured(self, sid: str):
        with self._lock:
            m = self._measured.get(sid)
        if m is None:
            with self.source_lock(sid):
                m = json_safe(RL.measure_classes(self.source(sid)))
            with self._lock:
                self._measured[sid] = m
        return m

    def renderer(self, sid: str):
        with self._lock:
            r = self._renderer.get(sid)
        if r is None:
            r = RL.Renderer(self.source(sid))
            if self.mod_preview is not None and hasattr(self.mod_preview, "CACHE"):
                # zero-sum basis cached on disk from the first (plain) render on
                r._basis_cache_dir = str(self.mod_preview.CACHE / "zsum")
            with self._lock:
                r = self._renderer.setdefault(sid, r)
        return r


# --------------------------------------------------------------------------------------
# /api/render
# --------------------------------------------------------------------------------------

def _as_roi(v):
    if v is None:
        return None
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        raise BadRequest("roi must be [x0, y0, w, h]")
    try:
        roi = [int(x) for x in v]
    except (TypeError, ValueError):
        raise BadRequest("roi entries must be integers")
    if roi[2] <= 0 or roi[3] <= 0:
        raise BadRequest(f"roi width/height must be positive, got w={roi[2]} h={roi[3]}")
    return roi


_WANT_OK = ("real", "labels", "clean", "noisy", "noise")


def _as_want(v):
    if isinstance(v, str):
        v = [v]
    if v is None:
        v = list(_WANT_OK)
    if not isinstance(v, (list, tuple)) or not all(isinstance(w, str) for w in v):
        raise BadRequest("'want' must be a list of strings")
    bad = [w for w in v if w not in _WANT_OK]
    if bad:
        raise BadRequest(f"unknown 'want' entries {bad}; allowed: {list(_WANT_OK)}")
    return tuple(v)


def _as_level_pct(v):
    """[lo_pct, hi_pct] for the auto grey mapping, validated here and passed to Renderer.render().

    It is not applied here: render_layers computes the mapping and encodes the PNGs, so the
    validated pair must reach the renderer to have any effect.
    """
    if v is None:
        return DEFAULT_LEVEL_PCT
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise BadRequest("'level_pct' must be [lo_pct, hi_pct]")
    try:
        lo, hi = float(v[0]), float(v[1])
    except (TypeError, ValueError):
        raise BadRequest("'level_pct' entries must be numbers")
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise BadRequest("'level_pct' entries must be finite")
    if not (0.0 <= lo < hi <= 100.0):
        raise BadRequest(f"'level_pct' must satisfy 0 <= lo < hi <= 100, got [{lo}, {hi}]")
    return (lo, hi)


def _as_levels(v):
    if v is None:
        return None
    try:
        pin = {"lo": float(v["lo"]), "hi": float(v["hi"])}
    except (KeyError, IndexError, TypeError, ValueError):
        raise BadRequest("'levels' must be {lo: number, hi: number}")
    if not (math.isfinite(pin["lo"]) and math.isfinite(pin["hi"]) and pin["hi"] > pin["lo"]):
        raise BadRequest(f"'levels' must satisfy hi > lo, got {pin}")
    return pin


def parse_render_request(st: State, body: dict) -> dict:
    """Validate the /api/render request body.  Every rejection is a 400, never a 500."""
    sid = body.get("source")
    if not isinstance(sid, str) or not sid:
        raise BadRequest("'source' is required and must be a string")
    src = st.source(sid)                              # raises BadRequest if not opened via /api/open

    cfg = body.get("config")
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise BadRequest("'config' must be an object")
    if "source" not in cfg:
        cfg = dict(cfg, source=sid)

    try:
        z = int(body.get("z", 0))
    except (TypeError, ValueError):
        raise BadRequest("'z' must be an integer")
    nz = int(src.shape[0])
    if nz and not (0 <= z < nz):                     # the Renderer would clip; a config typo
        raise BadRequest(f"z={z} is outside [0, {nz}) for {sid}")   # must not clip silently

    return {"sid": sid, "cfg": cfg, "z": z, "roi": _as_roi(body.get("roi")),
            "want": _as_want(body.get("want")),
            "want_metrics": bool(body.get("want_metrics", False)),
            "level_pct": _as_level_pct(body.get("level_pct")),
            "level_each": bool(body.get("level_each", False)),
            "pin": _as_levels(body.get("levels"))}


def call_render(st: State, req: dict):
    """One Renderer.render() call under this source's lock.  Returns (response, ms).

    The renderer owns the grey mapping, so `levels` (the UI lock button) and `level_pct` (the
    auto-mapping percentiles) are both passed to it rather than applied to the reported numbers here.
    """
    import time
    t0 = time.perf_counter()
    with st.source_lock(req["sid"]):                 # Renderer layer caches are not thread-safe
        res = st.renderer(req["sid"]).render(
            req["z"], req["cfg"], roi=req["roi"], want=req["want"],
            want_metrics=req["want_metrics"], levels=req["pin"],
            png_level=st.png_level, level_pct=req["level_pct"],
            level_each=req.get("level_each", False))
    return res, (time.perf_counter() - t0) * 1e3


def render_response(req: dict, res, t_render_ms: float) -> dict:
    """Check what render() returned and shape the /api/render reply.

    The checks below are the ones that can actually fail against a wrong renderer:
      * a non-str image  -> render() did not encode (the server has no encoder);
      * a missing/!finite `levels` -> the UI would have no mapping to pin or display;
      * a pin that came back changed -> the lock button would be a silent no-op.
    `_selftest_response_checks()` drives each one with a deliberately wrong response.
    """
    if not isinstance(res, dict):
        raise RuntimeError(f"Renderer.render returned {type(res).__name__}, expected dict")
    images = res.get("images") or {}
    if not isinstance(images, dict):
        raise RuntimeError("Renderer.render returned a non-dict 'images'")
    for key, val in images.items():
        if not isinstance(val, str):
            raise RuntimeError(
                f"images[{key!r}] is {type(val).__name__}, expected a base64 PNG string -- "
                "render_layers.render() owns the encode path")

    levels = res.get("levels")
    try:
        levels = {"lo": float(levels["lo"]), "hi": float(levels["hi"])}
    except (KeyError, IndexError, TypeError, ValueError):
        raise RuntimeError(f"Renderer.render returned no usable 'levels': {res.get('levels')!r}")
    if not (math.isfinite(levels["lo"]) and math.isfinite(levels["hi"])):
        raise RuntimeError(f"Renderer.render returned non-finite levels: {levels}")
    if not (levels["hi"] > levels["lo"]):
        raise RuntimeError(f"Renderer.render returned levels with hi <= lo: {levels}")
    pin = req["pin"]
    if pin is not None and (abs(levels["lo"] - pin["lo"]) > 1e-9
                            or abs(levels["hi"] - pin["hi"]) > 1e-9):
        raise RuntimeError(f"Renderer.render ignored the levels pin {pin}, returned {levels}")

    timing = dict(res.get("timing_ms") or {})
    timing["render_call"] = round(float(t_render_ms), 2)

    out = {
        "images": images,
        "levels": levels,
        "placement": res.get("placement") or [],      # always present
        "metrics": res.get("metrics") if req["want_metrics"] else None,
        "timing_ms": timing,                          # always present
        "level_pct": list(req["level_pct"]),          # echo: the mapping actually asked for
        "level_each": bool(req.get("level_each", False)),
    }
    for extra in ("shape", "roi", "z", "warnings", "classes", "nm_per_px", "label_colors",
                  "per_levels", "pipeline"):
        if extra in res:
            out[extra] = res[extra]
    out.setdefault("roi", req["roi"])
    out.setdefault("z", req["z"])
    return out


def do_render(st: State, body: dict) -> dict:
    req = parse_render_request(st, body)
    if body.get("pipeline"):
        res, ms = call_render_pipeline(st, req)
    else:
        res, ms = call_render(st, req)
    return json_safe(render_response(req, res, ms))


def call_render_pipeline(st: State, req: dict):
    """The slice after the pipeline: the renderer's clean arrays of a 33-slice slab, the volume's soft wedge (cryo-ET)
    applied to the slab, the floor-matched empirical noise of the volume added; for FIB-SEM, the chain's base stack plus
    the config's object delta plus the empirical noise. Encoded with the same levels rule as render() (levels from the
    REAL pixels of the ROI). Needs a source whose files are a stored volume."""
    import time
    if st.mod_preview is None:
        raise BadRequest("pipeline preview unavailable: the job modules could not be loaded (see the messages at server start)")
    files = st.files(req["sid"]); vol = st.mod_preview.volume_for_paths(files.get("image", ""), files.get("labels")) if files else None
    if vol is None:
        raise BadRequest("the preview needs a stored volume: start it from the first page")
    t0 = time.perf_counter(); t = {}
    with st.source_lock(req["sid"]):
        r = st.renderer(req["sid"])
        if st.mod_preview.VR.spec(vol)["modality"] == "fibsem":
            # the FIB-SEM preview = the chain's base stack + the config's object delta + the empirical noise
            if st.mod_prepare is None:
                raise BadRequest("the FIB-SEM preview is unavailable: the job modules could not be loaded (see the messages at server start)")
            base = st.mod_prepare.base_stack_out(vol)
            if base is None:
                raise BadRequest("no base stack yet: the chain has not run for this volume (processing overlay, 'run again')")
            a = st.mod_preview.preview_fibsem(vol, r, req["cfg"], req["z"], req["roi"], base_path=base)
        else:
            a = st.mod_preview.preview(vol, r, req["cfg"], req["z"], req["roi"])
    t["pipeline"] = (time.perf_counter() - t0) * 1e3; t.update(a["info"].pop("timing_ms", {}) or {}); t1 = time.perf_counter()
    lo = hi = None; pin = req["pin"]
    if isinstance(pin, dict):
        lo, hi = float(pin["lo"]), float(pin["hi"])
    if lo is None:
        plo, phi = (req["level_pct"] if req["level_pct"] is not None else (0.5, 99.5))
        lo, hi = (float(x) for x in np.percentile(a["real"], (plo, phi)))
        if not (hi > lo):
            hi = lo + 1.0
    images, per = {}, {}
    for nmk in (req["want"] or ("real", "labels", "clean", "noisy")):
        if nmk == "labels":
            images["labels"] = RL.png_b64(RL._label_rgb(a["labels"], r.src.cls_of), st.png_level)
        elif nmk in ("real", "clean", "noisy"):
            l0, l1 = lo, hi
            if req.get("level_each") and nmk != "real":
                l0, l1 = (float(x) for x in np.percentile(a[nmk], (0.5, 99.5))); l1 = l1 if l1 > l0 else l0 + 1.0; per[nmk] = dict(lo=l0, hi=l1)
            images[nmk] = RL.png_b64(RL.to_u8(a[nmk], l0, l1), st.png_level)
        elif nmk == "noise":
            m = float(np.percentile(np.abs(a["noise"]), 99.5)) or 1.0; per["noise"] = dict(lo=-m, hi=m); images["noise"] = RL.png_b64(RL.to_u8(a["noise"], -m, m), st.png_level)
    t["encode"] = (time.perf_counter() - t1) * 1e3
    x0, y0, w, h = r._roi(req["roi"])
    res = dict(images=images, levels=dict(lo=lo, hi=hi), per_levels=per, placement=a.get("placement") or [], metrics=None, timing_ms={k: round(v, 3) for k, v in t.items()},
               shape=list(r.src.shape), roi=[x0, y0, w, h], z=req["z"], warnings=[], classes=RL.class_colors(r.src) if hasattr(RL, "class_colors") else None,
               # label_colors as render() sends them, so the page's colour -> class-name map (hover readout,
               # sidebar swatches) matches the current volume
               label_colors=RL.class_colors(r.src), nm_per_px=r.src.nm_per_px, pipeline=a["info"])
    return res, (time.perf_counter() - t0) * 1e3


def do_levels(st: State, body: dict) -> dict:
    """Pre-transfer class levels solved so the pipeline output reproduces the real's class means
    on the current slab and ROI, for the config's transfer and elements (pipeline_preview.solve_levels). Body as /api/render."""
    if st.mod_preview is None:
        raise BadRequest("levels unavailable: the job modules could not be loaded (see the messages at server start)")
    req = parse_render_request(st, body)
    files = st.files(req["sid"]); vol = st.mod_preview.volume_for_paths(files.get("image", ""), files.get("labels")) if files else None
    if vol is None:
        raise BadRequest("levels need a stored volume")
    import time
    t0 = time.perf_counter()
    target = "keep" if body.get("target") == "keep" else "real"
    prev = body.get("prev_config") if isinstance(body.get("prev_config"), dict) else None
    with st.source_lock(req["sid"]):
        out = st.mod_preview.solve_levels(vol, st.renderer(req["sid"]), req["cfg"], req["z"], req["roi"], target=target, prev_cfg=prev)
    out["ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    return json_safe(out)


def do_volumes(st: State) -> dict:
    if st.mod_preview is None:
        return {"volumes": [], "note": "the job modules could not be loaded (see the messages at server start)"}
    return {"volumes": json_safe(st.mod_preview.stored_volumes())}


def do_browse(st: State, path: str | None, exts: str | None) -> dict:
    """List a server-side directory for the UI's file picker.

    The tuner's paths are SERVER paths (the server opens the files), so a browser file input
    cannot supply them -- it yields sandboxed contents, never a path. `path` defaults to the
    server's working directory; `exts` is a comma-separated extension filter for the file rows
    (directories are always listed). This is a local tool: the server already reads any path the
    user types into /api/open, so listing grants nothing new.
    """
    p = os.path.abspath(os.path.expanduser(path.strip() if path else "."))
    if not os.path.isdir(p):
        raise BadRequest(f"not a directory: {p}")
    want = None
    if exts:
        want = tuple(e.strip().lower() for e in exts.split(",") if e.strip())
    dirs, files = [], []
    try:
        entries = sorted(os.listdir(p), key=str.lower)
    except OSError as exc:
        raise BadRequest(f"cannot list {p}: {exc}")
    for name in entries:
        if name.startswith("."):
            continue
        full = os.path.join(p, name)
        if os.path.isdir(full):
            dirs.append(name)
        elif want is None or name.lower().endswith(want):
            try:
                sz = os.path.getsize(full)
            except OSError:
                sz = 0
            h = (f"{sz/1e9:.1f} GB" if sz >= 1e9 else f"{sz/1e6:.1f} MB" if sz >= 1e6
                 else f"{sz/1e3:.0f} kB")
            files.append({"name": name, "size": sz, "size_h": h})
    return {"path": p, "dirs": dirs, "files": files}


def do_validate(st: State, body: dict) -> dict:
    """The label alignment test of an opened source. Body: {source}.

    Runs `input_checks._test_m`: the residual of (real - class-mean fill) at the class boundaries
    against a trial shift of the labels in x and z. It depends on the labels and the real stack
    only, and the result is cached on the Source. The first run reads a plane sample of the volume.
    """
    sid = body.get("source")
    if not isinstance(sid, str) or not sid:
        raise BadRequest("'source' is required -- the handle /api/open returned")
    src = st.source(sid)
    sys.path.insert(0, HERE)
    import input_checks as IC
    with st.source_lock(sid):
        return json_safe(dict(m=IC._test_m(src)))


# --------------------------------------------------------------------------------------
# /api/sources, /api/save, /api/load
# --------------------------------------------------------------------------------------

def classes_array(measured) -> list:
    """Normalise measure_classes() to the wire shape: [{name, frac, mean, sd, ...}].

    ``measure_classes`` returns a name-keyed dict; the UI reads ``classes`` as a list of records,
    so everything is normalised here, in one place.
    """
    if measured is None:
        return []
    if isinstance(measured, dict):
        out = [{"name": str(k), **(v if isinstance(v, dict) else {"value": v})}
               for k, v in measured.items()]
    elif isinstance(measured, (list, tuple)):
        out = [dict(v) for v in measured if isinstance(v, dict)]
    else:
        return []
    out.sort(key=lambda c: -(c.get("frac") or 0.0))     # biggest class first
    return out


def do_sources(st: State, sid: str | None, measure_on: str | None = None) -> object:
    # Sources are opened from files via /api/open; GET /api/sources returns an (empty) list
    # instead of a 404.
    return [dict(e) for e in st.sources() if isinstance(e, dict)]


def do_open(st: State, body: dict) -> dict:
    """Open a source from three user-supplied files and return the per-source payload the UI needs.

    Body: {image, labels, noise, nm_per_px}. `image`/`labels`/`noise` are server-side file PATHS
    (the server reads them); `nm_per_px` is the pixel size the render sizes objects and the PSF in.
    """
    paths = {}
    for k in ("image", "labels", "noise"):
        v = body.get(k)
        if not isinstance(v, str) or not v.strip():
            raise BadRequest(f"'{k}' is required and must be a non-empty file path")
        paths[k] = v.strip()
    nm = body.get("nm_per_px")
    try:
        nm = float(nm)
    except (TypeError, ValueError):
        raise BadRequest("'nm_per_px' is required and must be a number")
    if not (nm > 0) or not math.isfinite(nm):
        raise BadRequest(f"'nm_per_px' must be a positive number, got {body.get('nm_per_px')!r}")
    import time
    T = {}; t = time.perf_counter()
    sid, src = st.open_source(paths["image"], paths["labels"], nm, paths["noise"]); T["load_source"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    with st.source_lock(sid):
        measured = RL.measure_classes(src); T["measure_classes"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
        cfg = json_safe(RL.default_config(src)); T["default_config"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    arr = classes_array(json_safe(measured))
    return {"id": sid, "arm": src.arm, "label": src.label,
            "shape": list(src.shape), "nm_per_px": src.nm_per_px, "n_classes": len(arr),
            "classes": arr, "classes_map": json_safe(measured), "default_config": cfg,
            "value_range": json_safe(RL.value_range(src)),
            "noise_auto": json_safe(RL.noise_sd_auto(src)),
            "noise_model": json_safe(src.noise),
            "files": {k: os.path.abspath(p) for k, p in paths.items()},
            "timing_ms": {**{k: round(v, 1) for k, v in T.items()}, "value_range_noise_auto": round((time.perf_counter() - t) * 1e3, 1)}}


# --------------------------------------------------------------------------------------
# The screens' routes: the start screen = /api/start, the class screen = /api/roles.
# --------------------------------------------------------------------------------------

_SESSION_ID_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _class_ids(det) -> list:
    """the label ids of an open payload's classes (the renderer names a file source's classes by label id, 0 = 'background')"""
    out = []
    for c in det.get("classes") or []:
        n = str(c.get("name"))
        out.append(0 if n == "background" else int(n))
    return out


def _cfg_key(k: str) -> str:
    return "background" if str(k) == "0" else str(k)


def _id_key(k: str) -> str:
    return "0" if str(k) == "background" else str(k)


def do_start(st: State, body: dict) -> dict:
    """The start screen's confirm. Body: the /api/open body + modality ('fibsem' | 'cryoet'), optional session (id), name, tilt_axis (1 | 2),
    tilt_range [lo, hi]. Opens the source (the root's hidden measurements: class levels, the noise model, the value
    range), then registers / resumes a SESSION
    (session_registry.register: session.json + config.json). Returns the open payload plus `session` = {volume, display_name, kind, status,
    modality, role_options, role_help, roles, mitochondrial, interior, floor_class, names, tilt}; the default config
    carries roles / double_membrane / class_names / session so a saved config records the declarations."""
    modality = body.get("modality")
    if modality not in ("fibsem", "cryoet"):
        raise BadRequest("'modality' must be 'fibsem' or 'cryoet'")
    det = do_open(st, body)
    sid, files = det["id"], det["files"]; ids = _class_ids(det)
    sess = dict(volume=None, display_name=det.get("label"), kind="plain", status=None, modality=modality, tilt=None,
                role_options=None, role_help=None,
                roles={}, double_membrane=[], interior=None, floor_class=None, names={}, note=None)
    SR, PV = st.mod_sessions, st.mod_preview
    if SR is None:
        sess["note"] = "the session module could not be loaded: the declarations are kept in the config only"
        import_roles = None
    else:
        vol = PV.volume_for_paths(files["image"], files["labels"]) if PV is not None else None
        vid = vol if vol is not None else (body.get("session") or "")
        if not vid:
            vid = "s_" + re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(os.path.basename(files["image"]))[0])[:40]
        if not _SESSION_ID_OK.match(str(vid)):
            raise BadRequest("'session' must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")
        tr = body.get("tilt_range")
        if tr is not None:
            try:
                tr = [float(tr[0]), float(tr[1])]
            except (TypeError, ValueError, IndexError):
                raise BadRequest("'tilt_range' must be [lo, hi] in degrees")
        ta = body.get("tilt_axis")
        if ta is not None and int(ta) not in (1, 2):
            raise BadRequest("'tilt_axis' must be 1 or 2")
        d, status = SR.register(str(vid), files["image"], files["labels"], files["noise"], float(det["nm_per_px"]), modality,
                                name=(body.get("name") or None), cfg=det["default_config"], tilt_axis=(int(ta) if ta is not None else None),
                                tilt_range=tr, shape=det["shape"])
        sess.update(volume=str(vid), kind="session", status=status, display_name=d.get("name") or vid,
                    tilt=({k: v for k, v in d["tilt"].items() if k != "profiles"} if d.get("tilt") else None))
        rf = SR.roles_for(sess["volume"], ids)
        for i in ids:
            rf["roles"].setdefault(str(i), "other")
        sess.update(roles={_cfg_key(k): v for k, v in rf["roles"].items()}, double_membrane=[int(c) for c in rf["double_membrane"]], interior=rf["interior"],
                    floor_class=rf["floor_class"], names={_cfg_key(k): v for k, v in rf["names"].items()}, source=rf["source"])
        sess["role_options"] = list(SR.ROLE_OPTIONS[modality]); sess["role_help"] = dict(SR.ROLE_HELP)
    cfg = det["default_config"]
    cfg["roles"] = {k: sess["roles"].get(k, "generic") for k in cfg["classes"]}
    cfg["double_membrane"] = list(sess["double_membrane"]); cfg["class_names"] = dict(sess["names"])
    cfg["session"] = dict(volume=sess["volume"], modality=modality, kind=sess["kind"])
    with st._lock:
        st._session[sid] = dict(volume=sess["volume"], modality=modality, kind=sess["kind"])
    det["session"] = json_safe(sess)
    return det


def do_roles(st: State, body: dict) -> dict:
    """The class screen's confirm. Body: {source, roles: {class key: role}, double_membrane: [label ids], names: {class key: name}}.
    Validates the roles against the modality's options, stores them in the session (session_registry.set_roles: session.json + the
    session's config.json) and returns the derived interior / floor class."""
    sid = body.get("source")
    if not isinstance(sid, str) or not sid:
        raise BadRequest("'source' is required -- the handle /api/start returned")
    st.source(sid)
    with st._lock:
        sess = dict(st._session.get(sid) or {})
    if not sess:
        raise BadRequest("this source was opened without /api/start; start a session first")
    modality = sess["modality"]; SR = st.mod_sessions
    roles = body.get("roles")
    if not isinstance(roles, dict) or not roles:
        raise BadRequest("'roles' must be {class: role}")
    opts = SR.ROLE_OPTIONS[modality] if SR is not None else None
    for k, r in roles.items():
        if opts is not None and r not in opts:
            raise BadRequest(f"role {r!r} for class {k} is not one of {opts} ({modality})")
    dbl = body.get("double_membrane") or []
    if not isinstance(dbl, (list, tuple)):
        raise BadRequest("'double_membrane' must be a list of label ids")
    try:
        dbl = sorted({int(v) for v in dbl})
    except (TypeError, ValueError):
        raise BadRequest("'double_membrane' entries must be label ids")
    for v in dbl:
        if roles.get(_cfg_key(str(v))) != "membrane":
            raise BadRequest(f"double membrane flag on class {v}, but its role is {roles.get(_cfg_key(str(v)))!r}, not 'membrane'")
    if modality == "cryoet":
        n_matrix = sum(1 for r in roles.values() if r == "matrix")
        if n_matrix != 1:
            raise BadRequest(f"cryo-ET needs exactly one 'matrix' class, got {n_matrix}")
        if sum(1 for r in roles.values() if r == "interior") > 1:
            raise BadRequest("at most one 'interior' class")
    else:
        if sum(1 for r in roles.values() if r == "cytosol") > 1:
            raise BadRequest("at most one 'cytosol' class")
    names = body.get("names") or {}
    if not isinstance(names, dict):
        raise BadRequest("'names' must be {class: display name}")
    names = {str(k): str(v).strip() for k, v in names.items() if str(v).strip()}
    roles_id = {_id_key(k): r for k, r in roles.items()}; names_id = {_id_key(k): v for k, v in names.items()}
    if sess.get("kind") == "session" and SR is not None:
        d = SR.set_roles(sess["volume"], roles_id, dbl, None, None, names_id)
        interior, floor = d.get("interior"), d.get("floor_class")
    elif SR is not None:
        d = SR._derived(dict(roles=roles_id, modality=modality, interior=None, floor_class=None))
        interior, floor = d.get("interior"), d.get("floor_class")
    else:
        interior = floor = None
    return json_safe(dict(volume=sess.get("volume"), kind=sess.get("kind"), modality=modality, roles=roles, double_membrane=dbl, names=names,
                          interior=interior, floor_class=floor))


def _session_of(st: State, body_or_sid) -> dict:
    sid = body_or_sid.get("source") if isinstance(body_or_sid, dict) else body_or_sid
    if not isinstance(sid, str) or not sid:
        raise BadRequest("'source' is required -- the handle /api/start returned")
    st.source(sid)
    with st._lock:
        sess = dict(st._session.get(sid) or {})
    if not sess or not sess.get("volume"):
        raise BadRequest("this source has no stored volume; start it with /api/start")
    if st.mod_prepare is None:
        raise BadRequest("the job modules could not be loaded (see the messages at server start)")
    return sess


def do_prepare(st: State, body: dict) -> dict:
    """The processing screen: start the branch measurements of the session's volume as a background job (prepare_jobs.start); returns the step
    list. {force: true} measures again what was found on disk; {chain_only: true} reruns the FIB-SEM chain (the recipe section)."""
    sess = _session_of(st, body)
    j = st.mod_prepare.start(sess["volume"], force=bool(body.get("force")), chain_only=bool(body.get("chain_only")))
    return json_safe(j.snapshot())


def do_job(st: State, sid: str | None, kind: str | None = None) -> dict:
    sess = _session_of(st, sid); kind = kind or "prepare"
    if kind == "prepare":
        snap = st.mod_prepare.snapshot(sess["volume"])
    elif kind in ("build", "score"):
        if st.mod_build is None:
            raise BadRequest("build and score are unavailable: the job modules could not be loaded (see the messages at server start)")
        snap = st.mod_build.snapshot(sess["volume"], kind)
    else:
        raise BadRequest("'kind' must be prepare, build or score")
    return json_safe(snap if snap is not None else dict(volume=sess["volume"], kind=kind, state="none", steps=[]))


def _build_module(st: State):
    if st.mod_build is None:
        raise BadRequest("build and score are unavailable: the job modules could not be loaded (see the messages at server start)")
    return st.mod_build


def do_build(st: State, body: dict) -> dict:
    """BUILD: the tuner config saved next to the volume's stacks as <tag>_config.json, then the build job (the clean, three
    empirical seeds, the review panel) through the same command lines as the terminal. {overwrite: true} replaces a tag's stacks."""
    sess = _session_of(st, body); PB = _build_module(st); vol = sess["volume"]
    tag = str(body.get("tag") or "").strip()
    if not PB.TAG_OK.match(tag):
        raise BadRequest("'tag' must match [A-Za-z0-9][A-Za-z0-9._-]{0,31}")
    cfg = body.get("config")
    if not isinstance(cfg, dict) or not cfg.get("classes"):
        raise BadRequest("'config' must be the tuner's config object")
    out = PB.STK / vol / f"{tag}_clean.tif"
    if out.exists() and not body.get("overwrite"):
        raise BadRequest(f"exists: {out.name} was built before ({time.strftime('%Y-%m-%d %H:%M', time.localtime(out.stat().st_mtime))}); choose another tag or overwrite")
    j = PB.snapshot(vol, "build")
    if j and j.get("state") in ("queued", "running") and not j.get("from_record"):
        raise BadRequest(f"a build of {vol} is running ({j.get('result', {}).get('tag') or 'tag pending'})")
    cp = PB.STK / vol / f"{tag}_config.json"; cp.parent.mkdir(parents=True, exist_ok=True)
    c = json_safe(cfg); c["build"] = dict(tag=tag, volume=vol, saved=time.strftime("%Y-%m-%d %H:%M"))
    with open(cp, "w") as fh:
        json.dump(c, fh, indent=1)
    j = PB.start(vol, "build", tag, str(cp))
    return json_safe(dict(j.snapshot(), config_path=str(cp)))


def do_score(st: State, body: dict) -> dict:
    sess = _session_of(st, body); PB = _build_module(st); vol = sess["volume"]
    tag = str(body.get("tag") or "").strip()
    if not PB.TAG_OK.match(tag):
        raise BadRequest("'tag' must match [A-Za-z0-9][A-Za-z0-9._-]{0,31}")
    if not (PB.STK / vol / f"{tag}__emp_noisy.tif").exists():
        raise BadRequest(f"no noisy stacks for {tag}: build it first")
    return json_safe(PB.start(vol, "score", tag).snapshot())


def do_builds(st: State, sid: str | None) -> dict:
    sess = _session_of(st, sid); PB = _build_module(st)
    return json_safe(dict(volume=sess["volume"], builds=PB.builds_of(sess["volume"])))


def do_file(st: State, path: str | None):
    """a PNG / JSON under data/results, for the review panel link; anything else is refused"""
    if not path:
        raise BadRequest("'path' is required")
    if st.mod_prepare is None:
        raise BadRequest("the job modules could not be loaded (see the messages at server start)")
    root = os.path.realpath(str(st.mod_prepare.OUT)); p = os.path.realpath(path)
    if not p.startswith(root + os.sep) or not p.lower().endswith((".png", ".json")):
        raise BadRequest("only PNG / JSON files under the results directory are served")
    if not os.path.isfile(p):
        raise BadRequest(f"no such file: {p}")
    with open(p, "rb") as fh:
        return ("image/png" if p.lower().endswith(".png") else "application/json"), fh.read()


def do_recipe_get(st: State, sid: str | None) -> dict:
    sess = _session_of(st, sid)
    if sess.get("modality") != "fibsem":
        raise BadRequest("the recipe section is FIB-SEM only")
    v = st.mod_prepare.recipe_view(sess["volume"])
    return json_safe(v if v is not None else dict(volume=sess["volume"], steps=[], note="no recipe config yet: run the preparation"))


def do_recipe_post(st: State, body: dict) -> dict:
    sess = _session_of(st, body)
    en = body.get("enabled") or {}
    if not isinstance(en, dict):
        raise BadRequest("'enabled' must be {step: bool}")
    n = st.mod_prepare.set_recipe_enabled(sess["volume"], {str(k): bool(v) for k, v in en.items()})
    out = dict(volume=sess["volume"], written=n)
    if body.get("rerun"):
        out["job"] = json_safe(st.mod_prepare.start(sess["volume"], force=False, chain_only=True).snapshot())
    return out


_NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _config_path(st: State, name) -> str:
    if not isinstance(name, str):
        raise BadRequest("'name' must be a string")
    name = name.strip()
    if name.endswith(".json"):
        name = name[:-5]
    if not _NAME_OK.match(name) or ".." in name:
        raise BadRequest("'name' must match [A-Za-z0-9][A-Za-z0-9._-]{0,127} (no path separators)")
    return os.path.join(st.config_dir, name + ".json")


def do_save(st: State, body: dict) -> dict:
    path = _config_path(st, body.get("name"))
    cfg = body.get("config")
    if not isinstance(cfg, dict):
        raise BadRequest("'config' must be an object")
    os.makedirs(st.config_dir, exist_ok=True)        # created on first save, never at startup
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(json_safe(cfg), fh, indent=2, sort_keys=False)
        fh.write("\n")
    os.replace(tmp, path)
    return {"path": os.path.abspath(path), "name": os.path.basename(path)[:-5],
            "bytes": os.path.getsize(path)}


def do_load(st: State, name: str | None, path: str | None = None) -> dict:
    if path:                                         # the load dialog's browse button: any config JSON on the server (a local tool, like /api/open)
        p = os.path.abspath(os.path.expanduser(path.strip()))
        if not p.lower().endswith(".json"):
            raise BadRequest("'path' must name a .json file")
        if not os.path.isfile(p):
            raise BadRequest(f"no such file: {p}")
        with open(p) as fh:
            try:
                cfg = json.load(fh)
            except json.JSONDecodeError as exc:
                raise BadRequest(f"{p} is not valid JSON: {exc}")
        return {"name": os.path.basename(p)[:-5], "path": p, "config": cfg}
    if not name:                                     # no name -> what is available
        try:
            names = sorted(f[:-5] for f in os.listdir(st.config_dir) if f.endswith(".json"))
        except FileNotFoundError:
            names = []
        return {"configs": names, "dir": os.path.abspath(st.config_dir)}
    path = _config_path(st, name)
    if not os.path.exists(path):
        raise BadRequest(f"no saved config named {name!r} in {os.path.abspath(st.config_dir)}")
    with open(path) as fh:
        try:
            cfg = json.load(fh)
        except json.JSONDecodeError as exc:
            raise BadRequest(f"saved config {name!r} is not valid JSON: {exc}")
    return {"name": os.path.basename(path)[:-5], "path": os.path.abspath(path), "config": cfg}


# --------------------------------------------------------------------------------------
# HTTP plumbing
# --------------------------------------------------------------------------------------

MAX_BODY = 16 * 1024 * 1024

_ERR_HINT = {
    ValueError: "check the config values",
    KeyError: "a required config key is missing",
    TypeError: "a config value has the wrong type",
    IndexError: "an index (z or roi) is out of range",
}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128                         # default 5 -> the 6th+ connection eats a
                                                     # ~1 s SYN retransmit under a burst


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"                    # explicit Content-Length, keep-alive
    server_version = "PhantomTuner/1.0"
    timeout = 900                                    # pipeline previews can be slow on large volumes; a queued keep-alive connection must not time out meanwhile
    disable_nagle_algorithm = True                   # small JSON replies must not wait on ACKs
    state: State = None                              # set in main()
    debug = False

    # -- responses ---------------------------------------------------------------------
    def _send(self, code: int, payload: bytes, ctype: str, extra: dict | None = None):
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass                                     # client navigated away mid-render

    def _json(self, code: int, obj):
        try:
            payload = json.dumps(obj, allow_nan=False).encode()
        except (ValueError, TypeError):
            payload = json.dumps(json_safe(obj), allow_nan=False).encode()
        self._send(code, payload, "application/json")

    def _error(self, code: int, exc: BaseException, where: str):
        body = {"error": {"type": type(exc).__name__,
                          "message": str(exc) or type(exc).__name__,
                          "where": where}}
        hint = _ERR_HINT.get(type(exc))
        if hint and code == 400:
            body["error"]["hint"] = hint
        if self.debug:
            body["error"]["traceback"] = traceback.format_exc()
        sys.stderr.write(f"[{code}] {where}: {type(exc).__name__}: {exc}\n")
        if self.debug:
            traceback.print_exc()
        self._json(code, body)

    def log_message(self, fmt, *args):               # one tidy line, not two
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    # -- body --------------------------------------------------------------------------
    def _body(self) -> dict:
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            self.close_connection = True
            raise BadRequest("chunked request bodies are not supported; send Content-Length")
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise BadRequest("bad Content-Length header")
        if n <= 0:
            raise BadRequest("empty request body")
        if n > MAX_BODY:
            self.close_connection = True             # body stays unread: the connection is dead
            raise BadRequest(f"request body too large ({n} bytes > {MAX_BODY})")
        raw = self.rfile.read(n)
        if len(raw) != n:
            self.close_connection = True
            raise BadRequest(f"short request body: got {len(raw)} of {n} bytes")
        try:
            obj = json.loads(raw.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise BadRequest(f"request body is not utf-8: {exc}")
        except json.JSONDecodeError as exc:
            raise BadRequest(f"request body is not valid JSON: {exc}")
        if not isinstance(obj, dict):
            raise BadRequest(f"request body must be a JSON object, got {type(obj).__name__}")
        return obj

    # -- routing -----------------------------------------------------------------------
    def _guard(self, where, fn, *a):
        """Every route runs inside this: a JSON error always goes back, never a traceback."""
        try:
            self._json(200, fn(*a))
        except BadRequest as exc:
            self._error(400, exc, where)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            self._error(400, exc, where)             # malformed config surfaces as one of these
        except MemoryError as exc:
            self._error(400, exc, where)
        except Exception as exc:                     # genuine server-side fault
            self._error(500, exc, where)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        path = u.path.rstrip("/") or "/"
        if path in ("/", "/tuner.html", "/index.html"):
            return self._serve_html()
        if path == "/api/sources":
            return self._guard("sources", do_sources, self.state, (q.get("id") or [None])[0],
                               (q.get("measure_on") or [None])[0])
        if path == "/api/load":
            return self._guard("load", do_load, self.state, (q.get("name") or [None])[0], (q.get("path") or [None])[0])
        if path == "/api/browse":
            return self._guard("browse", do_browse, self.state,
                               (q.get("path") or [None])[0], (q.get("exts") or [None])[0])
        if path == "/api/volumes":
            return self._guard("volumes", do_volumes, self.state)
        if path == "/api/job":
            return self._guard("job", do_job, self.state, (q.get("source") or [None])[0], (q.get("kind") or [None])[0])
        if path == "/api/builds":
            return self._guard("builds", do_builds, self.state, (q.get("source") or [None])[0])
        if path == "/api/file":
            try:
                ctype, payload = do_file(self.state, (q.get("path") or [None])[0])
            except BadRequest as exc:
                return self._error(400, exc, "file")
            except Exception as exc:
                return self._error(500, exc, "file")
            return self._send(200, payload, ctype)
        if path == "/api/recipe":
            return self._guard("recipe", do_recipe_get, self.state, (q.get("source") or [None])[0])
        if path in ("/api/render", "/api/save", "/api/open", "/api/validate", "/api/start", "/api/roles", "/api/levels", "/api/prepare", "/api/build", "/api/score"):
            return self._send(405, json.dumps({"error": {
                "type": "MethodNotAllowed",
                "message": f"{u.path} is POST-only"}}).encode(),
                "application/json", {"Allow": "POST"})
        self._json(404, {"error": {"type": "NotFound", "message": f"no route {u.path}",
                                   "routes": ["/", "/api/sources", "/api/open", "/api/start", "/api/roles", "/api/prepare", "/api/job", "/api/recipe",
                                              "/api/build", "/api/score", "/api/builds", "/api/file", "/api/render", "/api/levels", "/api/save", "/api/load",
                                              "/api/validate", "/api/volumes", "/api/browse"]}})

    do_HEAD = do_GET

    def do_POST(self):
        u = urlparse(self.path)
        path = u.path.rstrip("/") or "/"
        if path not in ("/api/render", "/api/save", "/api/open", "/api/validate", "/api/levels", "/api/start", "/api/roles", "/api/prepare", "/api/recipe", "/api/build", "/api/score"):
            return self._json(404, {"error": {"type": "NotFound", "message": f"no route {u.path}"}})
        try:
            body = self._body()
        except BadRequest as exc:
            return self._error(400, exc, path)
        except Exception as exc:
            return self._error(400, exc, path)
        if path == "/api/render":
            return self._guard("render", do_render, self.state, body)
        if path == "/api/open":
            return self._guard("open", do_open, self.state, body)
        if path == "/api/validate":
            return self._guard("validate", do_validate, self.state, body)
        if path == "/api/levels":
            return self._guard("levels", do_levels, self.state, body)
        if path == "/api/start":
            return self._guard("start", do_start, self.state, body)
        if path == "/api/roles":
            return self._guard("roles", do_roles, self.state, body)
        if path == "/api/prepare":
            return self._guard("prepare", do_prepare, self.state, body)
        if path == "/api/recipe":
            return self._guard("recipe", do_recipe_post, self.state, body)
        if path == "/api/build":
            return self._guard("build", do_build, self.state, body)
        if path == "/api/score":
            return self._guard("score", do_score, self.state, body)
        return self._guard("save", do_save, self.state, body)

    def _serve_html(self):
        path = os.path.join(HERE, "tuner.html")
        try:
            with open(path, "rb") as fh:
                payload = fh.read()
        except FileNotFoundError:
            msg = (f"<h1>tuner.html not found</h1><p>expected at <code>{path}</code></p>"
                   ).encode()
            return self._send(404, msg, "text/html; charset=utf-8")
        self._send(200, payload, "text/html; charset=utf-8")


def _selftest_request_checks() -> list:                                  # pragma: no cover
    """level_pct / want validation: reject garbage, and accept every pair the UI can send.

    The accept half matters as much as the reject half -- a validator that 400s everything
    would pass a reject-only test while making the control dead.
    """
    fails = []
    for bad in ("x", [1], [50, 50], [60, 40], [-1, 50], [0, 101], ["a", "b"], [float("nan"), 1]):
        try:
            _as_level_pct(bad)
        except BadRequest:
            pass
        else:
            fails.append(f"_as_level_pct accepted {bad!r}")
    for good in ([0.5, 99.5], [40, 60], [0, 100], [49.9, 50.1]):
        got = _as_level_pct(good)
        if got != (float(good[0]), float(good[1])):
            fails.append(f"_as_level_pct({good}) -> {got}")
    if _as_level_pct(None) != DEFAULT_LEVEL_PCT:
        fails.append("_as_level_pct(None) is not the default")
    for bad in (["real", "bogus"], [1, 2], "nope"):
        try:
            _as_want(bad)
        except BadRequest:
            pass
        else:
            fails.append(f"_as_want accepted {bad!r}")
    if _as_want(["real", "noisy"]) != ("real", "noisy"):
        fails.append("_as_want mangled a valid want")
    return fails


def _selftest_response_checks() -> int:                                  # pragma: no cover
    """Drive every guard in `render_response` / the request parser with input that MUST fail.

    A check nobody has watched fail is not a check.  Each case below states the wrong input and
    the guard it is supposed to trip; the run prints PASS only when the wrong input raised AND
    the matching right input did not.  `python tuner_server.py --selftest` runs it; it needs no
    render_layers, no data and no port.
    """
    ok_img = {"real": "AAAA", "noisy": "BBBB"}
    ok_res = {"images": ok_img, "levels": {"lo": 200.0, "hi": 240.0}, "timing_ms": {"blur": 1.0},
              "placement": [], "roi": [0, 0, 8, 8], "z": 3}
    base = {"sid": "s", "cfg": {}, "z": 3, "roi": [0, 0, 8, 8], "want": ("real", "noisy"),
            "want_metrics": False, "level_pct": (0.5, 99.5), "pin": None}
    pinned = dict(base, pin={"lo": 10.0, "hi": 20.0})

    cases = [
        ("images[real] is an ndarray (server has no encoder)",
         base, {**ok_res, "images": {"real": np.zeros((4, 4), np.uint8)}}, "expected a base64"),
        ("images[real] is raw PNG bytes",
         base, {**ok_res, "images": {"real": b"\x89PNG"}}, "expected a base64"),
        ("render() returned no levels",
         base, {k: v for k, v in ok_res.items() if k != "levels"}, "no usable 'levels'"),
        ("levels hi <= lo",
         base, {**ok_res, "levels": {"lo": 240.0, "hi": 200.0}}, "hi <= lo"),
        ("levels are NaN",
         base, {**ok_res, "levels": {"lo": float("nan"), "hi": 1.0}}, "non-finite levels"),
        ("render() ignored the levels pin",
         pinned, ok_res, "ignored the levels pin"),
        ("render() returned a list, not a dict",
         base, [1, 2, 3], "expected dict"),
    ]
    fails = []
    for name, req, res, needle in cases:
        try:
            render_response(req, res, 1.0)
        except RuntimeError as exc:
            if needle in str(exc):
                print(f"  RAISED  {name}\n            -> {exc}")
            else:
                fails.append(f"{name}: raised, but not the expected guard: {exc}")
        else:
            fails.append(f"{name}: DID NOT RAISE -- the guard is dead")

    # ... and the matching right inputs, so the guards are not simply always-on
    try:
        good = render_response(base, ok_res, 1.0)
        assert good["levels"] == {"lo": 200.0, "hi": 240.0}, good["levels"]
        assert good["images"] == ok_img
        assert good["timing_ms"]["render_call"] == 1.0
        assert good["level_pct"] == [0.5, 99.5]
        goodpin = render_response(pinned, {**ok_res, "levels": {"lo": 10.0, "hi": 20.0}}, 1.0)
        assert goodpin["levels"] == {"lo": 10.0, "hi": 20.0}
        print("  PASSED  a correct response (both pinned and unpinned)")
    except Exception as exc:
        fails.append(f"correct response rejected: {type(exc).__name__}: {exc}")

    fails += _selftest_request_checks()
    if fails:
        print("\nFAILED:")
        for f in fails:
            print("  ✗ " + f)
        return 1
    print(f"\nall {len(cases)} wrong-input cases raised; correct input accepted.  OK")
    return 0


def make_state(config_dir, png_level=1, eager_classes=False) -> State:
    """the server's State with the preview, session, preparation and build modules loaded. Used by main()."""
    global RL
    if RL is None:
        RL = _import_render_layers(None)
    st = State(config_dir, png_level=png_level, eager_classes=eager_classes)
    import importlib
    try:
        st.mod_preview = importlib.import_module("pipeline_preview")
        print(f"stored volumes: {[v['id'] for v in st.mod_preview.stored_volumes() if v['exists']]}")
    except Exception as exc:                       # the plain tuner keeps working without it
        print(f"WARNING: pipeline_preview could not be imported: {exc!r} (no preview)")
    try:
        st.mod_sessions = importlib.import_module("session_registry")
    except Exception as exc:
        print(f"WARNING: session_registry could not be imported: {exc!r} (the start page works without sessions)")
    try:
        st.mod_prepare = importlib.import_module("prepare_jobs")
    except Exception as exc:
        print(f"WARNING: prepare_jobs could not be imported: {exc!r} (no measured nodes)")
    try:
        st.mod_build = importlib.import_module("build_jobs")
    except Exception as exc:
        print(f"WARNING: build_jobs could not be imported: {exc!r} (no build, no score)")
    return st


def main(argv=None):
    global RL
    ap = argparse.ArgumentParser(description="Phantom tuner server (stdlib http.server).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--config-dir", default=str(PATHS.RESULTS / "tuner_configs"),
                    help="where POST /api/save writes (created on first save)")
    ap.add_argument("--png-level", type=int, default=1, choices=range(0, 10), metavar="0-9",
                    help="zlib level for PNGs; 0 = fastest/largest, 1 = default")
    ap.add_argument("--render-layers", default=None,
                    help="explicit path to render_layers.py (testing)")
    ap.add_argument("--eager-classes", action="store_true",
                    help="measure every source's classes on the first GET /api/sources so the "
                         "list carries 'classes'; costs one load per source")
    ap.add_argument("--debug", action="store_true", help="include tracebacks in JSON errors")
    ap.add_argument("--selftest", action="store_true",
                    help="drive every response/request guard with input that must fail, and "
                         "with input that must pass; no render_layers, no data, no port")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest_response_checks()

    try:
        RL = _import_render_layers(args.render_layers)
    except Exception as exc:
        sys.stderr.write(
            f"cannot import render_layers: {type(exc).__name__}: {exc}\n"
            f"  looked in: {args.render_layers or HERE}\n"
            f"  (--render-layers PATH points at an explicit file)\n")
        return 2

    Handler.state = make_state(args.config_dir, png_level=args.png_level, eager_classes=args.eager_classes)
    Handler.debug = args.debug

    httpd = Server((args.host, args.port), Handler)
    host = args.host if args.host not in ("0.0.0.0", "::") else "127.0.0.1"
    port = httpd.server_address[1]
    print(f"PhantEM  ->  http://{host}:{port}/", flush=True)
    print(f"  render_layers : {getattr(RL, '__file__', '?')}", flush=True)
    print(f"  configs       : {os.path.abspath(args.config_dir)}", flush=True)
    print(f"  png level     : {args.png_level}", flush=True)
    print(f"  eager classes : {args.eager_classes}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    sys.exit(main() or 0)
