"""The volumes of the application: every volume a user declares on the first page.

`spec(vol)` returns one dict per volume, so the other modules do not need to know where a volume lives:

  tomogram, labels, crop     raw volume, label volume, noise-only crop
  config                     the render config of the volume
  nmpp                       nm per pixel
  z, ywin, xwin              window (`window_metrics.window` semantics); the whole volume by default
  shape                      shape of the raw volume (Z, Y, X)
  modality                   'fibsem' | 'cryoet'
  roles, double_membrane, class_names, interior, floor_class    the declarations of the class page
  tilt, transfer             cryo-ET: tilt geometry and measured contrast transfer

A volume is stored as data/results/sessions/<id>/session.json. All stored volumes are loaded at import;
`register_session(path)` adds one at runtime. `NAME` maps volume ids to display names.
"""
from __future__ import annotations

import json
from pathlib import Path

import paths as PATHS

SESSIONS = {}
SESSION_DIR = PATHS.RESULTS / "sessions"
NAME = {}
ALL = []


def _session_spec(d):
    s = dict(kind="session", tomogram=Path(d["tomogram"]), labels=Path(d["labels"]), crop=Path(d["crop"]), config=Path(d["config"]),
             nmpp=float(d["nmpp"]), z=tuple(d.get("z") or (0, d["shape"][0])), ywin=tuple(d["ywin"]) if d.get("ywin") else None,
             xwin=tuple(d["xwin"]) if d.get("xwin") else None, shape=tuple(d["shape"]), modality=d["modality"])
    for k in ("id", "name", "roles", "mitochondrial", "double_membrane", "class_names", "tilt", "interior", "floor_class", "transfer"):
        if k in d:
            s[k] = d[k]
    return s


def register_session(path):
    d = json.load(open(path)); vid = str(d["id"]); SESSIONS[vid] = _session_spec(d)
    NAME[vid] = d.get("name") or vid
    if vid not in ALL:
        ALL.append(vid)
    return vid


for _p in (sorted(SESSION_DIR.glob("*/session.json")) if SESSION_DIR.exists() else []):
    try:
        register_session(_p)
    except Exception as _e:                                               # a broken session file must not take the others down
        print(f"volumes: session {_p} not loaded: {_e!r}")


def spec(vol):
    if vol in SESSIONS:
        return dict(SESSIONS[vol])
    raise SystemExit(f"unknown volume {vol}; known: {ALL}")


def window_spec(s):
    """The subset `window_metrics.window` reads."""
    return dict(z=s["z"], ywin=s["ywin"], xwin=s["xwin"])


if __name__ == "__main__":                                                # pragma: no cover
    for _v in ALL:
        _s = spec(_v); print(_v, NAME[_v], _s["modality"], _s["shape"], _s["tomogram"])
