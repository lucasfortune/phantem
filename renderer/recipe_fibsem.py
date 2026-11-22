"""The FIB-SEM chain: a list of tool steps run on a volume, by class role.
    python recipe_fibsem.py <volume> --config PATH [--from STEP] [--base PATH] [--final TAG]
    python recipe_fibsem.py <volume> --write-config PATH
--write-config PATH writes the default recipe of the volume and exits: the role-based chain (recipe_from_roles());
every step has its tool, classes, arguments, an enabled flag and a one-line explanation.
--config PATH runs the recipe of that file: enabled steps with classes run in the listed order, disabled steps are
logged and skipped, "donor_rule" true runs the donor step at the end.
--from STEP: restart at the first step whose name starts with STEP (earlier steps' stacks are reused);
--base PATH: the stack the chain starts from (default: the config's base_stack, the flat render of the class levels);
--final TAG: name of the final stack (default FINAL).
Every step is one tool invocation (subprocess, same python); a step whose classes are absent from the window is
skipped; the texture tool's own fallback (8 px patches) and, where even that finds no object-free patches, the donor
step (spectrum shape of the next larger class measured in this chain, amplitude from the class's voxel-level excess)
cover the small classes. The ribosome and small-dot steps write their object populations into the config.
Outputs data/results/stacks/<vol>/<step>_clean.tif per step, <final tag>_clean.tif, the record
results/recipe_<vol>[_<tag>].json with its log in results/logs/, and the review panel of the final stack
(review_panel.py).
"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, tifffile
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL                                   # noqa: E402
from window_metrics import window                                                # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]; STK = OUT / "stacks"; PY = sys.executable
TOOLS = HERE                                              # the tools live in this folder
TOOL = {"membrane": "membrane_tool.py", "level": "level_tool.py", "ribosome": "ribosome_tool.py",
        "smalldots": "smalldots_tool.py", "texture": "texture_tool.py", "slow": "slow_tool.py", "double": "double_membrane_tool.py"}
EXPLAIN = {"membrane": "membrane cross-section measured on the real per thickness bin and facing side, imposed on the label (2 sweeps, 6 px skirt)",
           "level": "class level from the eroded interior of the label, so membrane bleed into thin labels does not pull it down",
           "ribosome": "cytosol ribosome-like dark dots: count and clustering of the real's detections, placed as grouped spheres until the same detector matches",
           "smalldots": "small dark dots of a class: the real's detection-excess histogram, two populations (dark, fainter) calibrated to it; --level-by-mode adds a constant so the class mode matches",
           "texture": "background texture of a class: the real's object-free spectrum deficit as a 3-D Gaussian field (--remove-only takes the old texture out, --no-remove adds on an already stripped base, --spectrum-from D borrows the shape of class D with the class's own amplitude)",
           "slow": "slow variation of a class: the low-frequency power deficit (scales of 20 px and longer) as a 3-D Gaussian field",
           "double": "double membrane of a thick membrane class: the contrast variation along the band, modulated as a smooth field (core lighter / darker)"}
# ---- the recipe by CLASS ROLE on the CLEAN BASE -------------------------------------------------------------------
# Roles: membrane, lumen, cytosol, extracellular, nucleoplasm, other; a membrane class flagged DOUBLE (a double membrane
# labelled as one band: the mitochondrial envelope, a nuclear envelope) gets its own membrane pass, the double-membrane
# tool and the half-scale speckle; the treatment is a property of the band, not of the organelle. The roles and
# flags are declared on the class page of the application.
TEXTURE_ROUNDS = 0              # outer rounds of the texture tool (0 = off)
TEXTURE_SCALE = 1.0             # texture / slow-field multipliers; below 1 reduces the low-frequency power in lumen and
SLOW_SCALE = 1.0                # cytosol (an under-textured starting point for manual tuning); 1.0 = unscaled
MIN_VOXELS_DOTS = 50_000        # a lumen class gets small dots and a slow field only above this size in the window
def recipe_from_roles(roles, voxels, double=None):
    """the chain on the clean base (levels only): no object structure to undo, so no dots-off and no texture-removal
    steps; ribosome and small-dot steps keep what is there; texture + slow on every class that can be measured.
    `double` = the membrane classes flagged as double membranes (own membrane pass, double-membrane tool, half speckle)."""
    present = {c for c in voxels if voxels[c] > 0}
    double = [int(c) for c in (double or []) if int(c) in present and roles.get(int(c)) == "membrane"]
    of = lambda role: sorted(c for c in present if roles.get(c) == role)
    S = []
    def add(tag, tool, classes, args=()):
        args = list(args)
        if tool == "texture" and TEXTURE_SCALE != 1.0 and "--scale" not in args:
            args += ["--scale", str(TEXTURE_SCALE)]
        if tool == "slow" and SLOW_SCALE != 1.0:
            args += ["--scale", str(SLOW_SCALE)]
        S.append((tag, tool, [int(c) for c in classes], args))
    membranes = [c for c in of("membrane") if c not in double]
    if membranes:
        add("r01_membranes", "membrane", membranes)
    levels = [c for c in present if roles.get(c) in ("lumen", "extracellular", "nucleoplasm", "other") and c != 0]
    if levels:
        add("r02_levels", "level", sorted(levels), ["--erode", "2"])
    for c in double:
        add(f"r03_mem_double_{c}", "membrane", [c])
    for c in of("cytosol"):
        add(f"r04_ribosomes_{c}", "ribosome", [c], ["--depth", "-30", "--keep-existing"])
        add(f"r05_dots_level_{c}", "smalldots", [c], ["--keep-existing", "--level-by-mode"])
        add(f"r06_tex_{c}", "texture", [c], ["--no-remove"] + (["--rounds", str(TEXTURE_ROUNDS)] if TEXTURE_ROUNDS else []))
        add(f"r07_slow_{c}", "slow", [c])
    for c in of("lumen"):
        big = voxels[c] >= MIN_VOXELS_DOTS
        if big:
            add(f"r08_dots_{c}", "smalldots", [c], ["--keep-existing"])
        add(f"r09_tex_{c}", "texture", [c], ["--no-remove"] + (["--rounds", str(TEXTURE_ROUNDS)] if TEXTURE_ROUNDS else []))
        if big:
            add(f"r10_slow_{c}", "slow", [c])
    for role in ("extracellular", "nucleoplasm", "other"):
        for c in of(role):
            if c == 0:
                continue
            add(f"r11_tex_{c}", "texture", [c], ["--no-remove"] + (["--rounds", str(TEXTURE_ROUNDS)] if TEXTURE_ROUNDS else []))
            if voxels[c] >= MIN_VOXELS_DOTS:
                add(f"r12_slow_{c}", "slow", [c])
    for c in double:
        add(f"r13_double_{c}", "double", [c], ["--cell", "12"])
        add(f"r14_halfspeckle_{c}", "texture", [c], ["--no-remove", "--scale", "0.5"] + (["--rounds", str(TEXTURE_ROUNDS)] if TEXTURE_ROUNDS else []))
    return S
def default_recipe_clean(roles, voxels, double=None):
    return [dict(step=tag, tool=tool, classes=classes, args=extra, enabled=True, explain=EXPLAIN[tool], note="")
            for tag, tool, classes, extra in recipe_from_roles(roles, voxels, double)]
def double_of(s, voxels):
    """the double-membrane classes of a session spec: its `double_membrane` list, else the membrane class of its `mitochondrial` entry"""
    d = s.get("double_membrane")
    if d is None and (s.get("mitochondrial") or {}).get("membrane") is not None:
        d = [s["mitochondrial"]["membrane"]]
    return [int(c) for c in (d or []) if int(c) in voxels]
def write_config(vol, path):
    """write the default recipe config to path: the role-based chain on the flat render (levels only through the PSF),
    with the roles and the double-membrane flags of the volume."""
    s = VR.spec(vol); ws = VR.window_spec(s); labels = window(RL._read_volume(str(s["labels"])), ws)
    ids, cnt = np.unique(labels, return_counts=True); voxels = {int(i): int(c) for i, c in zip(ids, cnt)}
    roles = {c: (s.get("roles") or {}).get(str(c), "other") for c in voxels}; dbl = double_of(s, voxels)
    cfg = dict(volume=vol, display_name=VR.NAME[vol], modality="fibsem", base_stack=str(STK / vol / "flat_clean.tif"),
               roles={str(c): r for c, r in roles.items()}, double_membrane=dbl, voxels=voxels, donor_rule=True,
               min_voxels_dots=MIN_VOXELS_DOTS, recipe=default_recipe_clean(roles, voxels, dbl), classes={})
    Path(path).parent.mkdir(parents=True, exist_ok=True); json.dump(cfg, open(path, "w"), indent=1); print(f"{VR.NAME[vol]}: default recipe ({sum(1 for r in cfg['recipe'] if r['enabled'])} enabled of {len(cfg['recipe'])} steps) -> {path}")
    return cfg

def run_tool(tool, base, tag, classes, extra, vol, log, to_config):
    args = [PY, str(TOOLS / TOOL[tool]), str(base), tag]
    if tool in ("ribosome", "smalldots"):
        extra = list(extra) + ["--to-config", str(to_config)]      # the populations go into the config, not the stack
    if tool in ("membrane", "level"):
        args += ["--classes", ",".join(str(c) for c in classes)]
    else:
        args += ["--class", str(classes[0])]
    args += extra + [vol]
    log(f"$ {' '.join(a if ' ' not in a else repr(a) for a in args[1:])}")
    t = time.time(); r = subprocess.run(args, cwd=str(HERE), capture_output=True, text=True)
    for line in (r.stdout + r.stderr).rstrip().splitlines():
        if line.strip():
            log("    " + line)
    if r.returncode != 0:
        raise SystemExit(f"{tool} failed on {tag} (exit {r.returncode})")
    log(f"  [{time.time() - t:.0f}s] {tag} done")
    out = STK / vol / f"{tag}_clean.tif"
    assert out.exists(), out
    return out

def main(vol, config, start=None, base=None, final_tag="FINAL"):
    t0 = time.time(); s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]
    labels = window(RL._read_volume(str(s["labels"])), ws); ids, cnt = np.unique(labels, return_counts=True); voxels = {int(i): int(c) for i, c in zip(ids, cnt)}
    present = set(voxels); lines = []
    rec = f"recipe_{vol}" + ("" if final_tag == "FINAL" else f"_{final_tag}")
    def log(*a):
        t = " ".join(str(x) for x in a); lines.append(t); print(t, flush=True); open((OUT / "logs") / f"{rec}.log", "a").write(t + "\n")
    open((OUT / "logs") / f"{rec}.log", "w").close()
    log(f"{name}: FIB-SEM chain; classes in the window: " + ", ".join(f"{c}:{voxels[c]}" for c in sorted(present)))
    cfg = json.load(open(config)); assert cfg.get("volume") == vol, f"{config} is for {cfg.get('volume')}, not {vol}"
    recipe = cfg["recipe"]; donor_rule = bool(cfg.get("donor_rule", True)); to_config = Path(config)
    membrane = {int(c) for c, r in (cfg.get("roles") or {}).items() if r == "membrane"}
    log(f"  recipe from {config}: {sum(1 for r in recipe if r.get('enabled'))} enabled of {len(recipe)} steps, donor rule {'on' if donor_rule else 'off'}")
    (STK / vol).mkdir(parents=True, exist_ok=True); base = Path(base) if base else Path(cfg.get("base_stack") or STK / vol / "flat_clean.tif")
    assert base.exists(), f"base missing: {base}"
    started = start is None; record = []
    for r in recipe:
        tag, tool, classes, extra = r["step"], r["tool"], [int(c) for c in r.get("classes", [])], list(r.get("args", []))
        if not started:
            if tag.startswith(start):
                started = True
            else:
                prev = STK / vol / f"{tag}_clean.tif"
                if prev.exists():
                    base = prev
                record.append(dict(step=tag, tool=tool, classes=classes, extra=extra, restored=True))   # a restart keeps the earlier steps' records (the donor rule reads them)
                continue
        if not classes:
            log(f"  {tag}: skipped (classes absent)"); record.append(dict(step=tag, tool=tool, skipped="classes absent")); continue
        if not r.get("enabled", True):
            log(f"  {tag}: disabled in the recipe"); record.append(dict(step=tag, tool=tool, classes=classes, skipped="disabled")); continue
        base = run_tool(tool, base, tag, classes, extra, vol, log, to_config); record.append(dict(step=tag, tool=tool, classes=classes, extra=extra, out=base.name))
    # --- donor step: every non-membrane class without a texture of its own takes a donor spectrum ---
    measured = {}
    for r in record:                                              # this run's texture records only
        if r.get("tool") != "texture" or r.get("skipped"):
            continue
        f = OUT / f"texture_tool_{r['step']}_{vol}.json"
        if not f.exists():
            continue
        d = json.load(open(f))
        if not d.get("skipped") and "kc" in d and "donor" not in d and d.get("field_sd", 0) > 0:
            measured[int(d["cl"])] = f.name
    untextured = sorted(c for c in present if c not in membrane and c not in measured and c != 0) if donor_rule else []
    log(f"  donor step: classes with a measured texture {sorted(measured)}; non-membrane classes without one {untextured}" + ("" if donor_rule else " (donor rule off)"))
    for i, c in enumerate(untextured):
        larger = [m for m in measured if voxels[m] > voxels[c]]
        donor = min(larger, key=lambda m: voxels[m]) if larger else max(measured, key=lambda m: voxels[m])
        tag = f"r17{chr(97 + i)}_donor_{c}"
        dargs = ["--spectrum-from", str(donor), "--no-remove"]              # nothing to remove before the donor field
        base = run_tool("texture", base, tag, [c], dargs, vol, log, to_config); record.append(dict(step=tag, tool="texture", classes=[c], donor=donor, extra=dargs, out=base.name))
    final = STK / vol / f"{final_tag}_clean.tif"; tifffile.imwrite(final, tifffile.imread(base).astype(np.float32)); log(f"{final_tag} = {base.name} -> {final}")
    r = subprocess.run([PY, str(TOOLS / "review_panel.py"), str(final), final_tag, vol], cwd=str(HERE), capture_output=True, text=True); log("    " + (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "")
    json.dump(dict(volume=vol, display_name=name, base=str(base), voxels=voxels, config=(str(config) if config else None), steps=record, final=str(final)), open(OUT / f"{rec}.json", "w"), indent=1)
    log(f"[{time.time() - t0:.0f}s] done")

if __name__ == "__main__":
    a = sys.argv[1:]; start = a[a.index("--from") + 1] if "--from" in a else None; base = a[a.index("--base") + 1] if "--base" in a else None
    final = a[a.index("--final") + 1] if "--final" in a else "FINAL"
    config = a[a.index("--config") + 1] if "--config" in a else None
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] not in ("--from", "--base", "--final", "--config", "--write-config")]
    if "--write-config" in a:
        write_config(pos[0], a[a.index("--write-config") + 1])
    else:
        main(pos[0], config, start, base, final)
