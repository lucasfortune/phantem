"""Dot populations handed to the config instead of baked into the stack.
Shared by ribosome_tool and smalldots_tool in --to-config mode: the tools calibrate, convert the result
into renderer object specs, verify them THROUGH THE RENDERER (delta render of the spec on the levels config, the same
composition compose_fibsem uses for the build and the tuner for the preview), correct the coverage once against
the tool's own detector, and write the specs into config["classes"][cl]["objects"] (replacing entries of the same
source). The chain stack stays without those dots; the build composes them back.
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import render_layers as RL                                                # noqa: E402


def class_key(cl):
    return "background" if int(cl) == 0 else str(int(cl))


def existing(config_path, cl, exclude_source=None):
    """the config's populations of class cl (enabled), without those of `exclude_source`"""
    cfg = json.load(open(config_path)); e = (cfg.get("classes") or {}).get(class_key(cl)) or {}
    return [o for o in e.get("objects", []) if o.get("enabled", True) and o.get("source") != exclude_source]


def delta(vol, cl, specs):
    """windowed float32 delta render of `specs` on class cl (None if no spec)"""
    from compose_fibsem import population_delta
    d, _ = population_delta(vol, {class_key(cl): specs})
    return d


def coverage_for(n, r_nm, host_vox, nmpp):
    """the coverage that asks the renderer for n objects of radius range r_nm (nm) in a host of host_vox voxels"""
    g = RL._spec_geom(dict(r_nm=list(r_nm)), nmpp)
    return float(n * g["vbar"] / max(host_vox, 1))


def write(config_path, cl, specs, source):
    cfg = json.load(open(config_path)); cfg.setdefault("classes", {}); e = cfg["classes"].setdefault(class_key(cl), {})
    e["objects"] = [o for o in e.get("objects", []) if o.get("source") != source] + [dict(o, source=source) for o in specs]
    json.dump(cfg, open(config_path, "w"), indent=1)
    return e["objects"]
