"""Compose a FIB-SEM clean from a base stack and the config's object populations.
    python compose_fibsem.py <volume> --config PATH [--base PATH] [--tag TAG]
    python compose_fibsem.py <volume> --tuner-config PATH --tag TAG [--base PATH]      (the build of a FIB-SEM leaf)
clean = base + delta, delta = render(levels config + the populations in config["classes"][cl]["objects"]) - render(levels
config alone), masked to the host classes (+2 px halo, as in `dots_off_tool`: the renderer places all classes'
objects in one joint pass, and the zero-sum fill shifts the host class means; both are part of the delta). The levels
config is the volume's config stripped of structure (`arms.strip_structure(texture=False)`), with the config's
"levels" overrides if any. The tuner's FIB-SEM preview (slice-wise) and the build (whole window) share this
composition, so what the user sees is what the build makes.
Base: --base PATH, else config["base_stack"], else results/stacks/<vol>/BASE_clean.tif (the chain's output).
Populations are the renderer's object specs (kind, coverage, r_nm, contrast, min_sep_nm, cluster_frac, cluster_r_nm,
seed, overlap), written there by the ribosome and small-dot tools in --to-config mode, or by the user in the tuner.
Outputs data/results/stacks/<vol>/<TAG>_clean.tif (default TAG = config["tag"] or FINAL), results/compose_<vol>_<TAG>.json.
`compose_tuner` (--tuner-config, default tag TUNED): the same composition from the tuner's config (the renderer's config
with the user's populations, membranes, smooth fields and levels): delta = render(config, noise off) - render(levels
only), masked to every class that carries structure (+2 px), on the chain's output stack (BASE_clean.tif, else
BASE4_clean.tif). It is what the tuner's FIB-SEM preview shows per slice (pipeline_preview.preview_fibsem), on the
whole window.
"""
import copy, json, sys, time
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL, arms as ARMS                   # noqa: E402
from window_metrics import window                                              # noqa: E402
from tool_common import read_base                                           # noqa: E402
OUT = PATHS.RESULTS; STK = OUT / "stacks"
HALO = 2


def population_delta(vol, populations, levels=None, src=None, cfg0=None):
    """(delta windowed float32, placement reports) for `populations` = {class name: [spec, ...]} on the levels render"""
    if src is None or cfg0 is None:
        src, cfg0, _ = ARMS.load(vol, fit_noise=False)
    s = VR.spec(vol); ws = VR.window_spec(s)
    base_cfg = ARMS.strip_structure(cfg0, texture=False)
    for cl, lv in (levels or {}).items():
        base_cfg["classes"][str(cl)]["intensity"] = float(lv)
    pop_cfg = copy.deepcopy(base_cfg); hosts = []
    for cl, specs in populations.items():
        live = [o for o in specs if o.get("enabled", True)]
        if not live:
            continue
        pop_cfg["classes"][str(cl)]["objects"] = copy.deepcopy(live); hosts.append(cl)
    if not hosts:
        return None, []
    rp, rb = RL.Renderer(src), RL.Renderer(src); with_, without, reports = [], [], []
    for z in range(src.shape[0]):
        a = rp.render_arrays(z, pop_cfg); with_.append(a["clean"]); reports = a.get("placement") or reports
        without.append(rb.render_arrays(z, base_cfg)["clean"])
    delta = window(np.stack(with_).astype(np.float32) - np.stack(without).astype(np.float32), ws)
    labels = window(RL._read_volume(str(s["labels"])), ws)
    mask = np.zeros(labels.shape, bool)
    for cl in hosts:
        ci = 0 if cl == "background" else int(cl)
        mask |= ndimage.binary_dilation(labels == ci, iterations=HALO)
    return np.where(mask, delta, 0).astype(np.float32), reports


def compose(vol, config, base=None, tag=None):
    t0 = time.time(); cfg = json.load(open(config)); assert cfg.get("volume") == vol, f"{config} is for {cfg.get('volume')}, not {vol}"
    s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]; tag = tag or cfg.get("tag") or "FINAL"
    base_path = Path(base) if base else Path(cfg.get("base_stack") or (STK / vol / "BASE_clean.tif"))
    assert base_path.exists(), f"base stack missing: {base_path}"
    b = read_base(base_path, s, ws)
    pops = {cl: e.get("objects", []) for cl, e in (cfg.get("classes") or {}).items() if e.get("objects")}
    delta, reports = population_delta(vol, pops, cfg.get("levels"))
    clean = b if delta is None else (b + delta).astype(np.float32)
    (STK / vol).mkdir(parents=True, exist_ok=True); out = STK / vol / f"{tag}_clean.tif"; tifffile.imwrite(out, clean)
    rec = dict(volume=vol, display_name=name, config=str(config), base=str(base_path), tag=tag, populations={cl: len(v) for cl, v in pops.items()},
               delta_sd=(None if delta is None else float(delta.std())), delta_min=(None if delta is None else float(delta.min())), placement=reports, seconds=round(time.time() - t0, 1), out=str(out))
    json.dump(rec, open(OUT / f"compose_{vol}_{tag}.json", "w"), indent=1)
    print(f"{name}: {tag} = {base_path.name} + populations {rec['populations']} (delta sd {rec['delta_sd']}) -> {out} [{rec['seconds']}s]", flush=True)
    return out


def default_base(vol):
    """the chain's output stack: BASE_clean.tif of this volume"""
    for tag in ("BASE",):
        p = STK / vol / f"{tag}_clean.tif"
        if p.exists():
            return p
    return None


def compose_tuner(vol, config, tag, base=None, log=print):
    t0 = time.time(); cfg = json.load(open(config)); s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]
    base_path = Path(base) if base else default_base(vol)
    assert base_path is not None and base_path.exists(), f"{name}: no base stack (the chain has not run)"
    src = RL.load_source_from_files(str(s["tomogram"]), str(s["labels"]), float(s["nmpp"]), str(s["crop"]), sid=vol, fit_noise=False)
    cfg_pop = dict(cfg, noise=dict(cfg.get("noise") or {}, enabled=False)); cfg_pop.pop("transfer", None)
    cfg_lv = ARMS.strip_structure(cfg_pop, texture=False)
    hosts = [n for n, c in (cfg.get("classes") or {}).items() if (c.get("objects") and any(o.get("enabled", True) for o in c["objects"])) or (c.get("membrane") or {}).get("enabled") or (c.get("smooth") or {}).get("enabled")]
    log(f"{name}: composing {tag} = {base_path.name} + the config's structure on {len(hosts)} classes {hosts}")
    with_, _ = ARMS.render(src, cfg_pop); without, _ = ARMS.render(src, cfg_lv)
    delta = window(with_.astype(np.float32) - without.astype(np.float32), ws); labels = window(RL._read_volume(str(s["labels"])), ws)
    if hosts:
        mask = np.zeros(labels.shape, bool)
        for n in hosts:
            mask |= labels == (0 if n == "background" else int(n))
        mask = ndimage.binary_dilation(mask, iterations=HALO); delta = np.where(mask, delta, 0).astype(np.float32)
    else:
        delta = np.zeros_like(delta)
    b = read_base(base_path, s, ws); clean = (b + delta).astype(np.float32)
    (STK / vol).mkdir(parents=True, exist_ok=True); out = STK / vol / f"{tag}_clean.tif"; tifffile.imwrite(out, clean)
    rec = dict(volume=vol, display_name=name, config=str(config), base=str(base_path), tag=tag, hosts=hosts, delta_sd=float(delta.std()), seconds=round(time.time() - t0, 1), out=str(out), mode="tuner")
    json.dump(rec, open(OUT / f"compose_{vol}_{tag}.json", "w"), indent=1)
    log(f"{name}: {tag} = {base_path.name} + delta (sd {rec['delta_sd']:.3f}) -> {out} [{rec['seconds']}s]")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]; base = a[a.index("--base") + 1] if "--base" in a else None
    tag = a[a.index("--tag") + 1] if "--tag" in a else None
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] not in ("--config", "--tuner-config", "--base", "--tag")]
    if "--tuner-config" in a:
        compose_tuner(pos[0], a[a.index("--tuner-config") + 1], tag or "TUNED", base)
    else:
        compose(pos[0], a[a.index("--config") + 1], base, tag)
