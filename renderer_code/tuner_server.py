#!/usr/bin/env python
"""Phantom tuner HTTP server -- stdlib only.

Exposes ``render_layers.py`` (contract section H) over the contract section 6 HTTP API:

    GET  /                      tuner.html
    GET  /api/sources           source list (cached); ``?id=<sid>`` -> per-source detail
    POST /api/render            contract section 6.1
    POST /api/save              {name, config} -> writes JSON, returns its path
    GET  /api/load?name=        a saved config  (no ``name`` -> the list of saved names)

No third-party dependencies: ``http.server`` + numpy.

⚠️ ONE RENDERER (contract section 8).  This module owns **no** pixel path: the grey mapping,
the PNG encoder and the label palette all live in ``render_layers.py`` and are called from
there, never re-implemented here.  A second copy of the lo/hi mapping is the specific failure
section 6.1 calls "worthless" -- the real and render panels would drift apart silently.

Run:
    python tuner_server.py --port 8765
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
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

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
# Grey mapping / PNG / label colours: NOT HERE.  render_layers.to_u8, png_b64 and
# label_colors are the only implementations; render() applies them and returns base64 PNGs.
# --------------------------------------------------------------------------------------

DEFAULT_LEVEL_PCT = (0.5, 99.5)


# --------------------------------------------------------------------------------------
# JSON sanitising -- numpy scalars, tuple keys, NaN/Inf  (contract addendum G)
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

    def sources(self):
        # Source enumeration is retired: sources are opened from files via /api/open.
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
            s = RL.load_source_from_files(image, labels, float(nm_per_px), noise, sid=sid)
            with self._lock:
                self._src[sid] = s
                self._measured.pop(sid, None)
                self._renderer.pop(sid, None)
        return sid, s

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
    """[lo_pct, hi_pct] for the auto grey mapping -- passed STRAIGHT to Renderer.render().

    ⚠️ It is not applied here.  render_layers computes the mapping and encodes the PNGs, so a
    percentile pair the server merely validated and dropped would look live (garbage still 400s)
    while every value produced byte-identical images.  That is exactly how it shipped dead.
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
    """Validate the section 6.1 request body.  Every rejection is a 400, never a 500."""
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
    """One call, the agreed signature, under this source's lock.  Returns (response, ms).

    The renderer -- not this module -- owns the grey mapping, so `levels` (the UI lock button)
    and `level_pct` (the auto-mapping percentiles) both have to reach it: rewriting only the
    reported numbers here would leave the PIXELS on some other mapping.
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
    """Check what render() returned and shape the section 6.1 reply.

    The checks below are the ones that can actually fail against a wrong renderer:
      * a non-str image  -> render() did not encode (the server no longer has an encoder);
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
                "render_layers.render() owns the encode path (contract section 8)")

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
                  "per_levels"):
        if extra in res:
            out[extra] = res[extra]
    out.setdefault("roi", req["roi"])
    out.setdefault("z", req["z"])
    return out


def do_render(st: State, body: dict) -> dict:
    req = parse_render_request(st, body)
    res, ms = call_render(st, req)
    return json_safe(render_response(req, res, ms))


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
    """C2 -- input-integrity checks on an opened source. Body: {source}.

    Runs `input_checks.validate_source` (Tests M / S / R of the claim-2 study, reduced to what
    is decidable without a clean baseline) and returns its dict. The result is cached on the
    Source, so re-pressing the button is free; re-opening the files re-runs it. The first run
    reads a plane sample of the volume and can take seconds to ~a minute on the largest stacks --
    the UI shows its busy state.
    """
    sid = body.get("source")
    if not isinstance(sid, str) or not sid:
        raise BadRequest("'source' is required -- the handle /api/open returned")
    cfg = body.get("config")
    if cfg is not None and not isinstance(cfg, dict):
        raise BadRequest("'config', when given, must be the config object -- S/R then compare "
                         "against the CURRENT clean render instead of the class-mean fill")
    src = st.source(sid)
    sys.path.insert(0, HERE)
    import input_checks as IC
    with st.source_lock(sid):
        # the server's cached Renderer, so the layer caches (zero-sum basis, placements,
        # rasters) warmed by normal rendering are reused rather than rebuilt
        return json_safe(IC.validate_source(src, config=cfg, renderer=st.renderer(sid)))


# --------------------------------------------------------------------------------------
# /api/sources, /api/save, /api/load
# --------------------------------------------------------------------------------------

def classes_array(measured) -> list:
    """Normalise measure_classes() to the section 6 shape: [{name, frac, mean, sd, ...}].

    Section 6 declares ``classes`` as a list of records; section H's ``measure_classes``
    returns a name-keyed dict.  The list form is the wire format -- it is what the UI reads --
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
    # Source enumeration is retired: sources are opened from files via /api/open. This endpoint
    # stays only so a stray GET /api/sources returns an (empty) list instead of a 404.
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
    sid, src = st.open_source(paths["image"], paths["labels"], nm, paths["noise"])
    with st.source_lock(sid):
        measured = RL.measure_classes(src)
        cfg = json_safe(RL.default_config(src))
    arr = classes_array(json_safe(measured))
    return {"id": sid, "arm": src.arm, "label": src.label,
            "shape": list(src.shape), "nm_per_px": src.nm_per_px, "n_classes": len(arr),
            "classes": arr, "classes_map": json_safe(measured), "default_config": cfg,
            "value_range": json_safe(RL.value_range(src)),
            "noise_auto": json_safe(RL.noise_sd_auto(src)),
            "noise_model": json_safe(src.noise),
            "files": {k: os.path.abspath(p) for k, p in paths.items()}}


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


def do_load(st: State, name: str | None) -> dict:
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
    timeout = 30                                     # a stalled client cannot hang a thread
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
            return self._guard("load", do_load, self.state, (q.get("name") or [None])[0])
        if path == "/api/browse":
            return self._guard("browse", do_browse, self.state,
                               (q.get("path") or [None])[0], (q.get("exts") or [None])[0])
        if path in ("/api/render", "/api/save", "/api/open", "/api/validate"):
            return self._send(405, json.dumps({"error": {
                "type": "MethodNotAllowed",
                "message": f"{u.path} is POST-only"}}).encode(),
                "application/json", {"Allow": "POST"})
        self._json(404, {"error": {"type": "NotFound", "message": f"no route {u.path}",
                                   "routes": ["/", "/api/sources", "/api/open", "/api/render",
                                              "/api/save", "/api/load", "/api/validate"]}})

    do_HEAD = do_GET

    def do_POST(self):
        u = urlparse(self.path)
        path = u.path.rstrip("/") or "/"
        if path not in ("/api/render", "/api/save", "/api/open", "/api/validate"):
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


def main(argv=None):
    global RL
    ap = argparse.ArgumentParser(description="Phantom tuner server (stdlib http.server).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--config-dir", default=os.path.join(HERE, "configs"),
                    help="where POST /api/save writes (created on first save)")
    ap.add_argument("--png-level", type=int, default=1, choices=range(0, 10), metavar="0-9",
                    help="zlib level for PNGs; 0 = fastest/largest, 1 = default")
    ap.add_argument("--render-layers", default=None,
                    help="explicit path to render_layers.py (testing)")
    ap.add_argument("--eager-classes", action="store_true",
                    help="measure every source's classes on the first GET /api/sources so the "
                         "list carries section 6 'classes'; costs one load per source")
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

    Handler.state = State(args.config_dir, png_level=args.png_level,
                          eager_classes=args.eager_classes)
    Handler.debug = args.debug

    httpd = Server((args.host, args.port), Handler)
    host = args.host if args.host not in ("0.0.0.0", "::") else "127.0.0.1"
    port = httpd.server_address[1]
    print(f"phantom tuner  ->  http://{host}:{port}/", flush=True)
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
