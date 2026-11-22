"""FIB-SEM recipe step: measure the small dark dots of a lumen class (default class 4) on the real
volume by depth and size, and impose two matching dot populations on a phantom: dark dots (A) and
smaller, fainter ones (B).
    python smalldots_tool.py <base_clean.tif> <out_tag> [--class 4] [--keep-existing] [--contrast-a -22.6] [--level-by-mode] [--to-config PATH] [volume]
Reads the real volume, its labels, the noise crop and the volume's renderer config
and the base phantom. Grey-valued constants (depth bins, contrasts) are given for a reference volume with a
real noise sd of 5.03 and scaled by the volume's grey scale (its real noise sd relative to 5.03).
Options: --keep-existing leaves the class's current objects in place (nothing removed from the base);
--contrast-a sets population A's contrast (default: the class's 'small' spec in the renderer config,
else -22.6); --level-by-mode adds, after the dots, one constant over the whole label so that the MODE
of the class interior with the empirical noise equals the real's mode (the most frequent background
level), mean reported alongside.
--to-config PATH (needs --keep-existing): populations A and B are not baked into the stack; they are
converted to renderer specs (coverage from the counts, radius, contrast), calibrated through the
renderer's delta render with this tool's detector (joint radius grid, up to one coverage correction
per cell) and written into config["classes"][cl]["objects"] with source "smalldots" (dot_populations).
The config's existing populations of the class are included in the measurement through the renderer.
The output stack is then the input stack plus the level-by-mode shift, if asked.
Measurement (real and phantom alike, through the noise, class interior at 3-D distance > 3 px): LoG
(sigma 1.2 px) local maxima above 2.5 sd of the noise response, their depth (centre minus the 4 px
shell) binned [-100,-22), [-22,-16), [-16,-12), [-12,-8) grey, as the EXCESS over a flat class plus the
same noise (which gives the false positives); and the mean radial profile of the detections deeper
than 16 grey (0..4 px). Build: without --keep-existing, the renderer config's population of the class
is removed (config rendered with and without it, difference masked to the class + 2 px). Population A
(dark: contrast as above, radius from a grid against the real's radial profile) and population B
(fainter: half that contrast, radius 1 px), both uniform in the class at 3-D distance > 2 px; counts
calibrated so that the added excess fills the deficit of the real's excess over the current phantom
(A from the bins below -16, B from the -16..-12 bin), two correction rounds. Nothing else changes.
Writes data/results/stacks/<vol>/<out_tag>_clean.tif, data/results/smalldots_tool_<out_tag>_<vol>.json,
data/results/logs/smalldots_tool_<out_tag>_<vol>.log, data/results/zooms/zoom_<out_tag>_<vol>.png
"""
import copy, json, sys, time
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL, arms as ARMS                    # noqa: E402
from window_metrics import window                                               # noqa: E402
from tool_common import read_base                                            # noqa: E402
import class_spectra as CS, noise_arms as PN                              # noqa: E402
from membrane_tool import zoom                                          # noqa: E402
from ribosome_tool import random_pts, ball                              # noqa: E402
import dot_populations as POP                                               # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]; STK = OUT / "stacks"; SG = 1.2; K = 2.5; MARGIN = 3; SHELL = 4; EDGES0 = np.array([-100, -22, -16, -12, -8]); DEEP0 = -16; EDGES = EDGES0.copy(); DEEP = DEEP0   # reference volume grey; rescaled per volume in run()

def detections(vol, mask, crop, f):
    L = ndimage.gaussian_laplace(np.asarray(vol, np.float64), SG) * SG ** 2; sd = (ndimage.gaussian_laplace(np.asarray(crop, np.float64), SG) * SG ** 2).std() * np.sqrt(f)
    pts = np.argwhere((L == ndimage.maximum_filter(L, size=3)) & mask & (L >= K * sd)); Z, Y, X = vol.shape; v = np.asarray(vol, np.float64)
    zz, yy, xx = np.mgrid[-SHELL:SHELL + 1, -SHELL:SHELL + 1, -SHELL:SHELL + 1]; rr = np.round(np.sqrt(zz ** 2 + yy ** 2 + xx ** 2)).astype(int); shells = [rr == r for r in range(SHELL + 1)]
    depths = []; prof = np.zeros(SHELL + 1); npf = 0
    for z, y, x in pts:
        if SHELL <= z < Z - SHELL and SHELL <= y < Y - SHELL and SHELL <= x < X - SHELL:
            cube = v[z - SHELL:z + SHELL + 1, y - SHELL:y + SHELL + 1, x - SHELL:x + SHELL + 1]; pr = np.array([cube[s].mean() for s in shells]); dep = pr[0] - pr[-1]; depths.append(dep)
            if dep < DEEP:
                prof += pr - pr[-1]; npf += 1
    depths = np.array(depths); h = np.histogram(depths, EDGES)[0].astype(float)
    return h, (prof / max(npf, 1)), npf

def layer_of(mask, n, r, contrast, psf, rng):
    pts = random_pts(mask, n, rng); lay = np.zeros(mask.shape, np.float32); Z, Y, X = mask.shape; kern = ball(r); h = kern.shape[0] // 2
    for z, y, x in pts:
        z0, z1, y0, y1, x0, x1 = max(0, z - h), min(Z, z + h + 1), max(0, y - h), min(Y, y + h + 1), max(0, x - h), min(X, x + h + 1)
        lay[z0:z1, y0:y1, x0:x1] = np.minimum(lay[z0:z1, y0:y1, x0:x1], -kern[z0 - z + h:z1 - z + h, y0 - y + h:y1 - y + h, x0 - x + h:x1 - x + h])
    lay *= abs(contrast); lay = np.where(mask, lay, 0); return np.stack([ndimage.gaussian_filter(sl, psf) for sl in lay]).astype(np.float32)

def mode_of(x, smooth_grey=2.0):
    """histogram peak: 300 bins over the 0.5..99.5 percentile range, smoothed by `smooth_grey` grey."""
    lo, hi = np.percentile(x, [0.5, 99.5]); h, e = np.histogram(x, 300, (lo, hi)); c = 0.5 * (e[1:] + e[:-1]); hs = ndimage.gaussian_filter1d(h.astype(float), smooth_grey / (c[1] - c[0])); return float(c[np.argmax(hs)])

def grey_scale(vol, s=None):
    """Scale factor for the tools' grey-valued constants, which are given for a reference volume (noise sd 5.03 on the real):
    the volume's own noise sd on the real (crop sd times the square root of the floor ratio) divided by 5.03."""
    s = VR.spec(vol) if s is None else s; ws = VR.window_spec(s)
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float64), ws); crop = CS.load_crop(s)
    return float(crop.std() * np.sqrt(CS.floor_ratio(real, crop)) / 5.03)

def run(base_path, tag, cl, vol=None, keep=False, contrast_a=None, level_by_mode=False, to_config=None):
    global EDGES, DEEP
    gs = grey_scale(vol); EDGES = EDGES0 * gs; DEEP = DEEP0 * gs
    if contrast_a is not None:
        contrast_a = float(contrast_a) * gs
    print(f"  grey scale factor {gs:.3f} (reference constants scaled by this volume's noise sd)", flush=True)
    t0 = time.time(); s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]; lines = []
    def say(*a):
        t = " ".join(str(x) for x in a); lines.append(t); print(t, flush=True)
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); labels = window(RL._read_volume(str(s["labels"])), ws); base = read_base(base_path, s, ws)
    crop = CS.load_crop(s); f = CS.floor_ratio(real.astype(np.float64), crop); emp = PN.fields(vol, s, real.shape, 0)[0]["emp"]
    m = labels == cl; din = ndimage.distance_transform_edt(m); deep = din > MARGIN; nvox = int(deep.sum()); per = lambda h: h / nvox * 1e3
    flat = np.where(m, float(real[deep].mean()), base) + emp; h0, _, _ = detections(flat, deep, crop, f); hr, pr, nr = detections(real, deep, crop, f); hb, pb, nb = detections(base + emp, deep, crop, f)
    bins = " ".join(f"[{EDGES[i]},{EDGES[i + 1]})" for i in range(len(EDGES) - 1))
    say(f"{name}: small dark dots in class {cl}: LoG sigma {SG} px local maxima above {K} sd, depth bins {bins} (grey), per 1000 voxels, EXCESS over flat class + noise")
    say(f"  noise-only (flat + noise): " + " ".join(f"{x:5.2f}" for x in per(h0))); say(f"  real                 excess: " + " ".join(f"{x:5.2f}" for x in per(hr - h0)) + f"; profile of the detections deeper than {-DEEP} grey, r=0..4: " + " ".join(f"{x:.1f}" for x in pr) + f" ({nr})")
    say(f"  base (config population) excess: " + " ".join(f"{x:5.2f}" for x in per(hb - h0)) + "; profile: " + " ".join(f"{x:.1f}" for x in pb))
    src, cfg0, _ = ARMS.load(vol, fit_noise=False); n = str(cl); spec = cfg0["classes"][n]["objects"]; cfg = copy.deepcopy(cfg0); cfg["classes"][n]["objects"] = []; psf = float(cfg0.get("psf_sigma", 0.85))
    ex_specs, d_ex = [], None
    if keep:
        nodots = base; say("  existing objects kept (no layer removed)")
        if to_config:
            ex_specs = POP.existing(to_config, cl, "smalldots"); d_ex = POP.delta(vol, cl, ex_specs) if ex_specs else None
            if d_ex is not None:
                nodots = base + d_ex; say(f"  config populations of class {cl} included through the renderer: {len(ex_specs)} spec(s)")
    else:
        assert not to_config, "--to-config needs --keep-existing (clean base)"
        layer = window(ARMS.render(src, cfg0)[0].astype(np.float32), ws) - window(ARMS.render(src, cfg)[0].astype(np.float32), ws); nodots = base - np.where(ndimage.binary_dilation(m, iterations=2), layer, 0).astype(np.float32); say(f"  config population removed (layer masked to the class + 2 px): {[(o['kind'], o['coverage'], o['r_nm'], o['contrast']) for o in spec]}")
    cA = float(contrast_a) if contrast_a is not None else (float(spec[0]["contrast"]) if spec else -22.6 * gs); cB = cA / 2; say(f"  A: contrast {cA}, radius from the grid; B: contrast {cB:.1f}, radius 1.0 px")
    hn, pn_, _ = detections(nodots + emp, deep, crop, f); exn = per(hn - h0); say(f"  current phantom (before the new dots) excess: " + " ".join(f"{x:5.2f}" for x in exn))
    place = m & (din > 2); target = np.clip(per(hr - h0) - exn, 0, None); tA = target[:2].sum(); tB = target[2]; best = None; say(f"  deficit to fill (real minus current): " + " ".join(f"{x:5.2f}" for x in target))
    for rA in (1.0, 1.5, 2.0):
        nA, nB = int(tA * nvox / 1e3 / 0.7), int(tB * nvox / 1e3 / 0.5)
        for rnd in range(2):
            lay = layer_of(place, nA, rA, cA, psf, np.random.default_rng(3 + rnd)) + layer_of(place, nB, 1.0, cB, psf, np.random.default_rng(30 + rnd)); h, p, npf = detections(nodots + lay + emp, deep, crop, f); ex = per(h - h0)
            gA = ex[:2].sum() / max(tA, 1e-6); gB = ex[2] / max(tB, 1e-6); say(f"  radius A {rA:.1f}: placed A {nA} B {nB} -> excess " + " ".join(f"{x:5.2f}" for x in ex) + f"; profile " + " ".join(f"{x:.1f}" for x in p) + f"; A ratio {gA:.2f}, B ratio {gB:.2f}")
            nA = int(nA / np.clip(gA, 0.3, 3)); nB = int(nB / np.clip(gB, 0.3, 3))
        rms = float(np.sqrt(np.mean((p[:4] - pr[:4]) ** 2))) if not keep else float(abs(gA - 1) + abs(gB - 1))
        if best is None or rms < best["rms"]:
            best = dict(rA=rA, nA=nA, nB=nB, rms=rms, lay=lay, excess=ex.tolist(), profile=p.tolist())
    ph = nodots + best["lay"]; say(f"  chosen radius A {best['rA']:.1f} px (score {best['rms']:.2f}): A {best['nA']} B {best['nB']} dots; added excess " + " ".join(f"{x:5.2f}" for x in best["excess"]) + " (deficit " + " ".join(f"{x:5.2f}" for x in target) + ")")
    hf, _, _ = detections(ph + emp, deep, crop, f); say(f"  final excess: " + " ".join(f"{x:5.2f}" for x in per(hf - h0)) + " (real " + " ".join(f"{x:5.2f}" for x in per(hr - h0)) + ")")
    stack_out = ph; rend = None
    if to_config:
        # ---- populations A and B as renderer specs, verified through the renderer, written into the config ----
        nmpp = float(s["nmpp"]); host = int(m.sum()); rA_nm = best["rA"] * nmpp; rB_nm = 1.0 * nmpp; specs = []
        if best["nA"] > 0:
            specs.append(dict(kind="small", enabled=True, coverage=POP.coverage_for(best["nA"], [rA_nm, rA_nm], host, nmpp), r_nm=[rA_nm, rA_nm], contrast=float(cA), min_sep_nm=0.0, seed=3, overlap=False, pop="A"))
        if best["nB"] > 0:
            specs.append(dict(kind="small", enabled=True, coverage=POP.coverage_for(best["nB"], [rB_nm, rB_nm], host, nmpp), r_nm=[rB_nm, rB_nm], contrast=float(cB), min_sep_nm=0.0, seed=30, overlap=False, pop="B"))
        # The renderer rasterises spheres antialiased per slice (a plane sees a sphere only strictly inside its radius), so
        # a 1 px sphere is a 5-voxel cross where the tool's kernel is a 7-voxel ball: shallower after the PSF, fewer
        # detections. Radius and count are therefore calibrated THROUGH the renderer: per population a small radius
        # grid (x1, x1.25, x1.5 the tool's radius), two count corrections each, the radius whose excess ratio is closest to 1.
        rend = dict(specs0=[dict(x) for x in specs], grid=[])
        specs = [x for x in specs if (tA if x["pop"] == "A" else tB) >= 0.05]         # a population without a clear deficit (per 1000) is not placed
        def measure(sp):
            d_all = POP.delta(vol, cl, ex_specs + sp) if sp else d_ex; cur_ = base if d_all is None else base + d_all
            h, _, _ = detections(cur_ + emp, deep, crop, f); exv = per(h - h0); return cur_, exv, exv[:2].sum() / max(tA, 1e-6), exv[2] / max(tB, 1e-6)
        import itertools
        pops = [x["pop"] for x in specs]; best_c = None
        for frs in itertools.product((1.0, 1.25, 1.5), repeat=len(specs)):            # joint radius grid, both populations at once
            trial = [dict(x, r_nm=[x["r_nm"][0] * fr, x["r_nm"][0] * fr]) for x, fr in zip(specs, frs)]
            for rnd in range(2):
                cur, exv, gA, gB = measure(trial); gs_ = {"A": gA, "B": gB}; ts = {"A": tA, "B": tB}
                dev = sum(abs(gs_[q] - 1) for q in pops)
                rend["grid"].append(dict(radii_px=[t["r_nm"][0] / nmpp for t in trial], coverages=[t["coverage"] for t in trial], excess=exv.tolist(), A_ratio=float(gA), B_ratio=float(gB), deviation=float(dev)))
                say(f"  renderer radii " + " ".join(f"{q} {t['r_nm'][0] / nmpp:.2f} px" for q, t in zip(pops, trial)) + f" round {rnd}: excess " + " ".join(f"{v:5.2f}" for v in exv) + f" (deficit " + " ".join(f"{v:5.2f}" for v in target) + f"); A ratio {gA:.2f}, B ratio {gB:.2f}, deviation {dev:.2f}")
                if rnd == 0 and any(abs(gs_[q] - 1) > 0.1 for q in pops):
                    for t in trial:
                        t["coverage"] = float(t["coverage"] / np.clip(gs_[t["pop"]], 0.3, 3.0))
                else:
                    break
            if best_c is None or dev < best_c[0]:
                best_c = (dev, [dict(t) for t in trial], exv.tolist(), float(gA), float(gB))
        specs = best_c[1] if best_c else []
        if specs:                                                                      # a population whose final ratio is negative adds nothing measurable: dropped
            gfin = {"A": best_c[3], "B": best_c[4]}; specs = [x for x in specs if gfin[x["pop"]] > 0]
        cur, exv, gA, gB = measure(specs)
        rend["final"] = dict(excess=exv.tolist(), A_ratio=float(gA), B_ratio=float(gB), deviation=best_c[0] if best_c else None)
        say("  chosen: " + (", ".join(f"{x['pop']} radius {x['r_nm'][0] / nmpp:.2f} px coverage {x['coverage']:.5f}" for x in specs) or "no population") + f"; renderer final excess " + " ".join(f"{v:5.2f}" for v in exv) + f" (deficit " + " ".join(f"{v:5.2f}" for v in target) + f"); A ratio {gA:.2f}, B ratio {gB:.2f}")
        rend["specs"] = [dict(x) for x in specs]
        if specs:
            objs = POP.write(to_config, cl, specs, "smalldots"); say(f"  written to {Path(to_config).name}: class {cl} now has {len(objs)} population(s); stack output = input stack (dots live in the config)")
        else:
            say("  nothing to write (no deficit); stack output = input stack")
        ph = cur; stack_out = base
    lvl = dict()
    if level_by_mode:
        mr_, mp_ = mode_of(real[deep]), mode_of((ph + emp)[deep]); shift = mr_ - mp_; ph = ph + np.where(m, shift, 0).astype(np.float32); stack_out = stack_out + np.where(m, shift, 0).astype(np.float32)
        lvl = dict(shift=float(shift), real_mode=mr_, real_mean=float(real[deep].mean()), after_mode=mode_of((ph + emp)[deep]), after_mean=float((ph + emp)[deep].mean()), before_mode=mp_, before_mean=float((nodots + emp)[deep].mean()))
        say(f"  level by mode: shift {shift:+.2f} grey; deep interior with noise: real mode {mr_:.1f} mean {lvl['real_mean']:.1f} | before mode {mp_:.1f} mean {lvl['before_mean']:.1f} | after mode {lvl['after_mode']:.1f} mean {lvl['after_mean']:.1f}")
    tifffile.imwrite(STK / vol / f"{tag}_clean.tif", stack_out.astype(np.float32)); json.dump(dict(cl=cl, edges=EDGES.tolist(), noise_only=per(h0).tolist(), real_excess=target.tolist(), base_excess=per(hb - h0).tolist(), real_profile=pr.tolist(), base_profile=pb.tolist(), contrast_A=cA, contrast_B=cB, best={k: v for k, v in best.items() if k != "lay"}, level=lvl, final_excess=per(hf - h0).tolist(), renderer=rend, to_config=(str(to_config) if to_config else None)), open(OUT / f"smalldots_tool_{tag}_{vol}.json", "w"), indent=1)
    open((OUT / "logs") / f"smalldots_tool_{tag}_{vol}.log", "w").write("\n".join(lines) + "\n"); zoom(real, base, ph, labels, [cl], tag, vol, name, s); say(f"[{time.time() - t0:.0f}s] done")

if __name__ == "__main__":
    a = sys.argv[1:]; cl = int(a[a.index("--class") + 1]) if "--class" in a else 4; ca = float(a[a.index("--contrast-a") + 1]) if "--contrast-a" in a else None
    to_config = a[a.index("--to-config") + 1] if "--to-config" in a else None
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] not in ("--class", "--contrast-a", "--to-config")]
    run(pos[0], pos[1], cl, pos[2], keep="--keep-existing" in a, contrast_a=ca, level_by_mode="--level-by-mode" in a, to_config=to_config)
