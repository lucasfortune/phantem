"""FIB-SEM recipe step: measure the count and grouping of the dark ribosome-like dots of a class
(default the cytosol, class 35) on the real volume and impose a matching dot population on a phantom.
    python ribosome_tool.py <base_clean.tif> <out_tag> [--class 35] [--depth -30] [--keep-existing] [--to-config PATH] [volume]
Reads the real volume, its labels, the noise crop and the volume's renderer config
and the base phantom. Grey-valued constants (depth, contrast) are given for a reference volume with a real noise sd of 5.03
and scaled by the volume's grey scale (its real noise sd relative to 5.03).
Measurement on the real (class, 3-D distance > 3 px from other classes), through the noise:
detections = LoG (sigma 2 px) local maxima above 4 sd of the noise response whose depth (centre
minus the 6 px shell) is below `depth` grey: the black dots, not the texture grains. Count per 1000
voxels; grouping = the nearest-neighbour distance of the detections against a random placement of
the same count in the same mask (median, fraction below 6 px).
Build: without --keep-existing, the renderer config's populations of the class are removed from the
base (config rendered with and without them, difference masked to the class + 2 px). One population
of dark spheres (the config's 'small' spec, else radius 8 to 13 nm and contrast -41.5 grey, grey-scaled;
PSF from the config, default 0.85 px) is placed as a Thomas process (random cluster centres, members
1 + Poisson(mu - 1), members at a centre distance above two radii, grouped but not touching), count
and grouping calibrated so that the SAME detector on the phantom + the empirical noise gives the
real's count and nearest-neighbour statistics (small grid over the cluster size and spread, then one
count correction). Nothing else changes.
--keep-existing: nothing is removed from the base (for a clean base without populations).
--to-config PATH (needs --keep-existing): the calibrated population is not baked into the stack; it
is converted to a renderer object spec (coverage from the count, radius, contrast, clustering),
calibrated through the renderer's own delta render with the same detector (grid over the cluster
fraction and radius, up to one coverage correction per cell) and written into
config["classes"][cl]["objects"] with source "ribosome" (dot_populations). The output stack is then
the input stack; the config's existing populations of the class are included in the measurement
through the renderer.
Writes data/results/stacks/<vol>/<out_tag>_clean.tif, data/results/ribosome_tool_<out_tag>_<vol>.json,
data/results/logs/ribosome_tool_<out_tag>_<vol>.log, data/results/zooms/zoom_<out_tag>_<vol>.png
"""
import copy, json, sys, time
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL, arms as ARMS                    # noqa: E402
from window_metrics import window                                               # noqa: E402
from tool_common import read_base                                            # noqa: E402
import dot_populations as POP                                               # noqa: E402
import class_spectra as CS, noise_arms as PN                              # noqa: E402
from membrane_tool import zoom                                          # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]; STK = OUT / "stacks"; SG = 2.0; K = 4.0; MARGIN = 3; SHELL = 6

def detect(vol, mask, crop, f, depth):
    L = ndimage.gaussian_laplace(np.asarray(vol, np.float64), SG) * SG ** 2; sd = (ndimage.gaussian_laplace(np.asarray(crop, np.float64), SG) * SG ** 2).std() * np.sqrt(f)
    pts = np.argwhere((L == ndimage.maximum_filter(L, size=5)) & mask & (L >= K * sd)); Z, Y, X = vol.shape; keep = []
    zz, yy, xx = np.mgrid[-SHELL:SHELL + 1, -SHELL:SHELL + 1, -SHELL:SHELL + 1]; shell = np.round(np.sqrt(zz ** 2 + yy ** 2 + xx ** 2)).astype(int) == SHELL; v = np.asarray(vol, np.float64)
    for z, y, x in pts:
        if SHELL <= z < Z - SHELL and SHELL <= y < Y - SHELL and SHELL <= x < X - SHELL:
            cube = v[z - SHELL:z + SHELL + 1, y - SHELL:y + SHELL + 1, x - SHELL:x + SHELL + 1]
            if cube[SHELL, SHELL, SHELL] - cube[shell].mean() < depth:
                keep.append((z, y, x))
    return np.array(keep).reshape(-1, 3)

def nn_stats(pts):
    if len(pts) < 10:
        return dict(n=int(len(pts)), median_nn=np.nan, frac_below_6=np.nan)
    d, _ = cKDTree(pts).query(pts, k=2); d = d[:, 1]; return dict(n=int(len(pts)), median_nn=float(np.median(d)), frac_below_6=float((d < 6).mean()))

def random_pts(mask, n, rng):
    idx = np.flatnonzero(mask); return np.stack(np.unravel_index(rng.choice(idx, n, replace=False), mask.shape), 1)

def ball(r):
    n = int(np.ceil(r)); zz, yy, xx = np.mgrid[-n:n + 1, -n:n + 1, -n:n + 1]; return (zz ** 2 + yy ** 2 + xx ** 2 <= r ** 2).astype(np.float32)

def thomas_layer(mask, n_total, mu, spread, r_px, contrast, psf, rng):
    """clusters: centres uniform in mask, members ~ 1 + Poisson(mu - 1); the first member at the centre, the
    others at a centre distance of MIN_SEP .. MIN_SEP + spread px in random directions (grouped, not
    touching: MIN_SEP = two radii + 0.5); dark spheres, PSF-blurred; returns layer and the member positions."""
    n_clusters = max(1, int(round(n_total / mu))); centres = random_pts(mask, n_clusters, rng); pts = []; min_sep = 2 * r_px[1] + 0.5
    for c in centres:
        k = 1 + rng.poisson(max(mu - 1, 0)); dirs = rng.normal(size=(k, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True); offs = dirs * rng.uniform(min_sep, min_sep + spread, (k, 1)); offs[0] = 0
        for o in offs:
            p = np.round(c + o).astype(int)
            if (0 <= p).all() and (p < np.array(mask.shape)).all() and mask[tuple(p)]:
                pts.append(p)
    pts = np.array(pts).reshape(-1, 3); lay = np.zeros(mask.shape, np.float32); rs = rng.uniform(r_px[0], r_px[1], len(pts)); Z, Y, X = mask.shape
    for (z, y, x), r in zip(pts, rs):
        kern = ball(r); h = kern.shape[0] // 2; z0, z1, y0, y1, x0, x1 = max(0, z - h), min(Z, z + h + 1), max(0, y - h), min(Y, y + h + 1), max(0, x - h), min(X, x + h + 1)
        lay[z0:z1, y0:y1, x0:x1] = np.minimum(lay[z0:z1, y0:y1, x0:x1], -kern[z0 - z + h:z1 - z + h, y0 - y + h:y1 - y + h, x0 - x + h:x1 - x + h])
    lay *= -contrast if contrast < 0 else contrast; lay = np.where(mask, lay, 0); lay = np.stack([ndimage.gaussian_filter(sl, psf) for sl in lay]) if psf > 0 else lay
    return lay.astype(np.float32), pts

def grey_scale(vol, s=None):
    """Scale factor for the tools' grey-valued constants, which are given for a reference volume (noise sd 5.03 on the real):
    the volume's own noise sd on the real (crop sd times the square root of the floor ratio) divided by 5.03."""
    s = VR.spec(vol) if s is None else s; ws = VR.window_spec(s)
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float64), ws); crop = CS.load_crop(s)
    return float(crop.std() * np.sqrt(CS.floor_ratio(real, crop)) / 5.03)

def run(base_path, tag, cl, depth, vol=None, keep=False, to_config=None):
    gs = grey_scale(vol); depth = float(depth) * gs; print(f"  grey scale factor {gs:.3f}: depth threshold {depth:.2f} grey", flush=True)
    t0 = time.time(); s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]; lines = []
    def say(*a):
        t = " ".join(str(x) for x in a); lines.append(t); print(t, flush=True)
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); labels = window(RL._read_volume(str(s["labels"])), ws); base = read_base(base_path, s, ws)
    crop = CS.load_crop(s); f = CS.floor_ratio(real.astype(np.float64), crop); emp = PN.fields(vol, s, real.shape, 0)[0]["emp"]
    m = labels == cl; din = ndimage.distance_transform_edt(m); deep = din > MARGIN; nvox = int(deep.sum()); rng = np.random.default_rng(55)
    # --- measurement on the real ---
    pr = detect(real, deep, crop, f, depth); st_r = nn_stats(pr); st_rand = nn_stats(random_pts(deep, len(pr), rng))
    say(f"{name}: ribosome-like dots in class {cl} (3-D distance > {MARGIN} px), detections deeper than {depth} grey; noise-only phantom gives (flat + noise) ...")
    flat = np.where(m, float(real[deep].mean()), base) + emp; p0 = detect(flat, deep, crop, f, depth); say(f"  noise-only: {len(p0) / nvox * 1e3:.3f} per 1000 (false positives at this depth)")
    say(f"  real: {len(pr)} = {len(pr) / nvox * 1e3:.2f} per 1000; nearest neighbour median {st_r['median_nn']:.1f} px, fraction below 6 px {st_r['frac_below_6']:.2f}; random placement of the same count: median {st_rand['median_nn']:.1f} px, below 6 px {st_rand['frac_below_6']:.2f}")
    pb = detect(base + emp, deep, crop, f, depth); st_b = nn_stats(pb); say(f"  base (the config's populations): {len(pb) / nvox * 1e3:.2f} per 1000; median NN {st_b['median_nn']:.1f} px, below 6 px {st_b['frac_below_6']:.2f}")
    # --- remove the config's populations of the class ---
    src, cfg0, _ = ARMS.load(vol, fit_noise=False); n = "background" if cl == 0 else str(cl); spec = cfg0["classes"][n]["objects"]; cfg = copy.deepcopy(cfg0); cfg["classes"][n]["objects"] = []
    if keep:
        nodots = base; say("  existing objects kept (no layer removed)")
        if to_config:
            ex = POP.existing(to_config, cl, "ribosome"); d_ex = POP.delta(vol, cl, ex) if ex else None
            if d_ex is not None:
                nodots = base + d_ex; say(f"  config populations of class {cl} included through the renderer: {len(ex)} spec(s)")
    else:
        assert not to_config, "--to-config needs --keep-existing (clean base)"
        layer = window(ARMS.render(src, cfg0)[0].astype(np.float32), ws) - window(ARMS.render(src, cfg)[0].astype(np.float32), ws); layer = np.where(ndimage.binary_dilation(m, iterations=2), layer, 0).astype(np.float32); nodots = base - layer   # masked to the class (+2 px): the renderer's joint placement moves other classes' dots
    smalls = [o for o in spec if o["kind"] == "small"]; small = smalls[0] if smalls else dict(r_nm=[8.0, 13.0], contrast=-41.5 * gs); nmpp = s["nmpp"]; r_px = (small["r_nm"][0] / nmpp, small["r_nm"][1] / nmpp); contrast = float(small["contrast"]); psf = float(cfg0.get("psf_sigma", 0.85))
    say(("  existing objects kept" if keep else f"  config populations removed: {[(o['kind'], o['coverage'], o['contrast']) for o in spec]}") + f"; new population from the 'small' spec{'' if smalls else ' (default, grey-scaled)'}: radius {r_px[0]:.2f} to {r_px[1]:.2f} px, contrast {contrast}, PSF {psf}")
    # --- calibrate: grid over cluster size and spread, count from the detection ratio ---
    place = m & (din > 2); n_target = len(pr); best = None; grid = []
    for mu in (1.0, 2.0, 3.0, 4.0):
        for spread in ((1.0, 3.0) if mu > 1 else (0.0,)):
            lay, pts = thomas_layer(place, n_target, mu, spread, r_px, contrast, psf, np.random.default_rng(7)); pp = detect(nodots + lay + emp, deep, crop, f, depth); st = nn_stats(pp)
            score = abs(st["median_nn"] - st_r["median_nn"]) / max(st_r["median_nn"], 1) + abs(st["frac_below_6"] - st_r["frac_below_6"]); grid.append(dict(mu=mu, spread=spread, placed=int(len(pts)), detected=int(len(pp)), **{k: st[k] for k in ("median_nn", "frac_below_6")}, score=float(score)))
            say(f"  grid mu {mu:.0f} spread {spread:.0f}: placed {len(pts)}, detected {len(pp)} ({len(pp) / nvox * 1e3:.2f} per 1000), median NN {st['median_nn']:.1f}, below 6 px {st['frac_below_6']:.2f}, score {score:.2f}")
            if best is None or score < best["score"]:
                best = dict(mu=mu, spread=spread, score=float(score), ratio=len(pp) / max(len(pts), 1))
    n_place = int(round(n_target / max(best["ratio"], 0.05))); lay, pts = thomas_layer(place, n_place, best["mu"], best["spread"], r_px, contrast, psf, np.random.default_rng(11)); ph = nodots + lay
    pa = detect(ph + emp, deep, crop, f, depth); st_a = nn_stats(pa)
    say(f"  chosen: cluster size {best['mu']:.0f}, spread {best['spread']:.0f} px, detection ratio {best['ratio']:.2f} -> {len(pts)} dots placed; after: {len(pa) / nvox * 1e3:.2f} per 1000 (real {len(pr) / nvox * 1e3:.2f}), median NN {st_a['median_nn']:.1f} px (real {st_r['median_nn']:.1f}), below 6 px {st_a['frac_below_6']:.2f} (real {st_r['frac_below_6']:.2f})")
    stack_out = ph; rend = None
    if to_config:
        # ---- the population as a renderer spec, verified through the renderer, written into the config ----
        host = int(m.sum()); r_nm = [r_px[0] * nmpp, r_px[1] * nmpp]; min_sep_px = 2 * r_px[1] + 0.5; mu, spread = best["mu"], best["spread"]
        # min_sep 0: the renderer's prune keeps the spheres from touching on its own (r_i + r_j), so satellites may sit as close as
        # the grouping allows; the cluster radius = touching distance + the tool's spread
        spec = dict(kind="small", enabled=True, coverage=POP.coverage_for(n_place, r_nm, host, nmpp), r_nm=r_nm, contrast=contrast, min_sep_nm=0.0,
                    cluster_frac=(1.0 - 1.0 / mu) if mu > 1 else 0.0, cluster_r_nm=((2 * r_px[1] + spread) * nmpp) if mu > 1 else 0.0, seed=7, overlap=False)
        # grouping and count calibrated THROUGH the renderer: grid over the cluster fraction and radius (the renderer's
        # satellites go through the non-overlap prune, so its grouping differs from the tool's own Thomas layer), the
        # tool's score (median NN and below-6-px fraction against the real), one count correction per cell
        rend = dict(spec0=dict(spec), grid=[]); best_g = None; real_per = len(pr) / nvox * 1e3
        cells = [(0.0, 0.0)] + [(cf, cr) for cf in (0.5, 0.75, 0.9) for cr in (1.5 * r_px[1], 2 * r_px[1] + 1.5, 2 * r_px[1] + 3)] if mu > 1 else [(0.0, 0.0)]
        for cf, cr_px in cells:
            trial = dict(spec, cluster_frac=cf, cluster_r_nm=cr_px * nmpp)
            for rnd in range(2):
                d_new = POP.delta(vol, cl, [trial]); pv = detect(nodots + d_new + emp, deep, crop, f, depth); st_v = nn_stats(pv); got = len(pv) / nvox * 1e3; ratio = got / max(real_per, 1e-9)
                score = abs(st_v["median_nn"] - st_r["median_nn"]) / max(st_r["median_nn"], 1) + abs(st_v["frac_below_6"] - st_r["frac_below_6"]) + abs(ratio - 1)
                rend["grid"].append(dict(cluster_frac=cf, cluster_r_px=cr_px, coverage=trial["coverage"], detected=int(len(pv)), per_1000=got, ratio=ratio, score=float(score), **{k: st_v[k] for k in ("median_nn", "frac_below_6")}))
                say(f"  renderer cluster frac {cf:.2f} r {cr_px:.1f} px round {rnd}: coverage {trial['coverage']:.5f} -> {len(pv)} detected = {got:.2f} per 1000 (real {real_per:.2f}, ratio {ratio:.2f}), median NN {st_v['median_nn']:.1f} px (real {st_r['median_nn']:.1f}), below 6 px {st_v['frac_below_6']:.2f} (real {st_r['frac_below_6']:.2f}), score {score:.2f}")
                if abs(ratio - 1) <= 0.1 or rnd == 1:
                    break
                trial["coverage"] = float(trial["coverage"] / np.clip(ratio, 0.5, 2.0))
            if best_g is None or score < best_g[0]:
                best_g = (score, dict(trial), d_new)
        spec = best_g[1]; d_new = best_g[2]; rend["spec"] = dict(spec); say(f"  chosen through the renderer: cluster frac {spec['cluster_frac']:.2f}, cluster r {spec['cluster_r_nm'] / nmpp:.1f} px, coverage {spec['coverage']:.5f} (score {best_g[0]:.2f})"); objs = POP.write(to_config, cl, [spec], "ribosome"); say(f"  written to {Path(to_config).name}: class {cl} now has {len(objs)} population(s); stack output = input stack (dots live in the config)")
        ph = nodots + d_new; stack_out = base
    tifffile.imwrite(STK / vol / f"{tag}_clean.tif", stack_out.astype(np.float32)); json.dump(dict(depth=depth, real=st_r, random=st_rand, base=st_b, grid=grid, best=best, placed=int(len(pts)), after=st_a, per_1000=dict(real=len(pr) / nvox * 1e3, base=len(pb) / nvox * 1e3, after=len(pa) / nvox * 1e3), renderer=rend, to_config=(str(to_config) if to_config else None)), open(OUT / f"ribosome_tool_{tag}_{vol}.json", "w"), indent=1)
    open((OUT / "logs") / f"ribosome_tool_{tag}_{vol}.log", "w").write("\n".join(lines) + "\n"); zoom(real, base, ph, labels, [cl], tag, vol, name, s); say(f"[{time.time() - t0:.0f}s] done")

if __name__ == "__main__":
    a = sys.argv[1:]; cl = int(a[a.index("--class") + 1]) if "--class" in a else 35; depth = float(a[a.index("--depth") + 1]) if "--depth" in a else -30.0
    to_config = a[a.index("--to-config") + 1] if "--to-config" in a else None
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] not in ("--class", "--depth", "--to-config")]; run(pos[0], pos[1], cl, depth, pos[2], keep="--keep-existing" in a, to_config=to_config)
