"""FIB-SEM recipe step: measure the background texture of a class on the real volume's object-free
patches and impose it on a phantom as a 3-D Gaussian field with the same radial spectrum.
    python texture_tool.py <base_clean.tif> <out_tag> --class 35 [--dilate 3] [--remove-only | --no-remove] [--scale 1.0] [--spectrum-from 19] [--rounds N] [volume]
Reads the real volume, its labels, the noise crop and the volume's renderer config,
the base phantom and the remainder texture layer data/measurements/stacks/<vol>/remainder_texture.tif.
--remove-only: take the class's current texture out and stop; --no-remove: add the measured field on
the base as it is (for a base whose texture was already removed).
--scale S: the final field is multiplied by S before it is added.
--rounds N: N outer correction rounds on the final estimator (whole phantom + noise, object-free
patches), see the code note.
--spectrum-from D (donor option, for classes too small to hold object-free patches; the donor is
the next larger class that could be measured): the radial spectrum SHAPE is the donor class D's saved
target (its newest non-skipped texture_tool json; the correction rounds are measured on the donor's
interior so the field's slice-patch spectrum matches the donor's as in the donor's own run), and the
AMPLITUDE is measured on the class itself at the voxel level: the sd of the class interior (3-D
distance > 1 px) through the noise, each connected piece demeaned, real against
phantom-without-texture + noise; the field is scaled so that its own per-piece-demeaned interior sd
equals the excess sqrt(real^2 - phantom^2).
Removes the class's current texture: the renderer config's smooth field (config rendered with and
without it, masked to the class) and the remainder texture layer (masked to the class).
Measurement: the real's signal spectrum (Hann patches, crop noise subtracted) on OBJECT-FREE patches
of the class interior (16 px patches at 3-D distance > 4 px from other classes, or 8 px patches at
> 2 px if the first setting gives fewer than 20 patches; LoG sigma 2 px detections above 4 sd dilated
by `dilate` px excluded), and the same on the phantom without its texture (its own detections
excluded); the target is the difference. If no setting gives enough patches, no field is added and
the json is marked skipped. Render: a 3-D Gaussian field with that radial spectrum (build_clean.TexGen,
three correction rounds against the same patch measurement), added over the whole class. Nothing else
changes. Checks: object-free band powers real | base | after; blurred-sd ladder (6 / 12 / 24 / 48 px)
of the deep interior.
Writes data/results/stacks/<vol>/<out_tag>_clean.tif, data/results/texture_tool_<out_tag>_<vol>.json,
data/results/logs/texture_tool_<out_tag>_<vol>.log, data/results/zooms/zoom_<out_tag>_<vol>.png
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
import class_spectra as CS, build_clean as B, noise_arms as PN               # noqa: E402
from membrane_tool import zoom                                          # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]; STK = OUT / "stacks"; BLURS = (6, 12, 24, 48); SETTINGS = ((16, 4), (8, 2)); MIN_PATCHES = 20   # (patch px, interior margin px): the first with enough object-free patches is used

def log_points(vol, mask, crop, f, sg=2.0, k=4.0):
    L = ndimage.gaussian_laplace(np.asarray(vol, np.float64), sg) * sg ** 2; sd = (ndimage.gaussian_laplace(np.asarray(crop, np.float64), sg) * sg ** 2).std() * np.sqrt(f)
    return np.argwhere((L == ndimage.maximum_filter(L, size=5)) & mask & (L >= k * sd))

def object_free(vol, deep, crop, f, dilate):
    pts = log_points(vol, deep, crop, f); ex = np.zeros(deep.shape, bool); ex[tuple(pts.T)] = True
    zz, yy, xx = np.mgrid[-dilate:dilate + 1, -dilate:dilate + 1, -dilate:dilate + 1]; ex = ndimage.binary_dilation(ex, structure=(zz ** 2 + yy ** 2 + xx ** 2) <= dilate ** 2)
    return deep & ~ex

def bands_of(vol, mask, Pn, ps):
    Pr, n = CS.patch_psd(np.asarray(vol, np.float64), mask, 2, ps=ps)
    if not n:
        return None, None, 0
    Ps = np.clip(Pr - Pn, 0, None); return CS.bands(Ps, CS.AS._kgrid(ps)), np.array(CS.radial(Ps, ps)), n

def blurred(v, core):
    return [float(ndimage.gaussian_filter(np.asarray(v, np.float64), sg)[core].std()) for sg in BLURS]

def piece_sd(v, inside, pieces):
    """sd of v over `inside`, each connected piece (label image `pieces`) demeaned"""
    x = np.asarray(v, np.float64)[inside]; ids = pieces[inside]; n = np.bincount(ids); su = np.bincount(ids, x)
    mean = su / np.maximum(n, 1); return float((x - mean[ids]).std())

def donor_json(donor, vol):
    cands = [(f.stat().st_mtime, f) for f in OUT.glob(f"texture_tool_*_{vol}.json") if (d := json.load(open(f))).get("cl") == donor and not d.get("skipped") and "kc" in d]
    if not cands:
        raise SystemExit(f"no texture tool result for donor class {donor}")
    return sorted(cands)[-1][1]

def run(base_path, tag, cl, dilate, vol=None, remove_only=False, no_remove=False, scale=1.0, donor=None, rounds=0):
    t0 = time.time(); s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]; lines = []
    def say(*a):
        t = " ".join(str(x) for x in a); lines.append(t); print(t, flush=True)
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); labels_full = RL._read_volume(str(s["labels"])); labels = window(labels_full, ws); base = read_base(base_path, s, ws)
    crop = CS.load_crop(s); f = CS.floor_ratio(real.astype(np.float64), crop); emp = PN.fields(vol, s, real.shape, 0)[0]["emp"]
    m = labels == cl; din = ndimage.distance_transform_edt(m); deep = din > 4
    # --- remove the current texture of the class ---
    src, cfg0, _ = ARMS.load(vol, fit_noise=False); n = "background" if cl == 0 else str(cl); cfg = copy.deepcopy(cfg0); had_smooth = bool(cfg0["classes"][n].get("smooth", {}).get("enabled"))
    if no_remove:
        smooth_layer = np.zeros_like(base); rem = np.zeros_like(base); had_smooth = False
    elif had_smooth:
        cfg["classes"][n]["smooth"]["enabled"] = False; smooth_layer = np.where(m, window(ARMS.render(src, cfg0)[0].astype(np.float32), ws) - window(ARMS.render(src, cfg)[0].astype(np.float32), ws), 0).astype(np.float32)
    else:
        smooth_layer = np.zeros_like(base)
    if not no_remove:
        rem = np.where(m, window(tifffile.imread(PATHS.MEASURED / "stacks" / vol / "remainder_texture.tif").astype(np.float32), ws), 0).astype(np.float32)
    notex = base - smooth_layer - rem; say(f"{name}: texture of class {cl}: removed the config's smooth field (sd in class {smooth_layer[m].std():.2f}, {'on' if had_smooth else 'off'} in the config) and the remainder texture (sd in class {rem[m].std():.2f})")
    if remove_only:
        tifffile.imwrite(STK / vol / f"{tag}_clean.tif", notex.astype(np.float32)); say(f"  removed only; written {tag}_clean.tif"); zoom(real, base, notex, labels, [cl], tag, vol, name, s); return
    if donor is not None:
        # --- donor option: spectrum shape from the donor class, amplitude from the class's voxel-level excess ---
        jf = donor_json(donor, vol); dj = json.load(open(jf)); kc = np.array(dj["kc"]); T = np.array(dj["target_radial"]); dps = int(dj.get("patch_px", 16)); dmargin = 4 if dps >= 16 else 2
        pieces, npc = ndimage.label(m); inside = din > 1
        sd_r = piece_sd(real, inside, pieces); sd_p = piece_sd(notex + emp, inside, pieces); sd_b = piece_sd(base + emp, inside, pieces); excess = float(np.sqrt(max(sd_r ** 2 - sd_p ** 2, 0.0)))
        say(f"  donor class {donor} ({jf.name}, {dps} px patches): spectrum shape borrowed; class {cl}: {npc} pieces, {int(inside.sum())} interior voxels (distance > 1 px)")
        say(f"  interior sd through the noise, pieces demeaned: real {sd_r:.2f} | base {sd_b:.2f} | without texture {sd_p:.2f} | excess to add {excess:.2f} grey")
        g = B.TexGen(labels_full.shape, kc, T, 700 + cl); dmask = ndimage.distance_transform_edt(labels == donor) > dmargin
        for it in range(3):
            fld = g.field(); meas, _ = B.class_radial(window(fld, ws), dmask, dps); g.correct(meas)
        fld = np.where(m, window(g.field(), ws), 0).astype(np.float32); sd_f = piece_sd(fld, inside, pieces); fac = scale * excess / max(sd_f, 1e-6); fld = (fac * fld).astype(np.float32); ph = notex + fld
        sd_a = piece_sd(ph + emp, inside, pieces); say(f"  field scaled by {fac:.3f} (unit field interior sd {sd_f:.2f}); field sd in class {fld[m].std():.2f}; after: {sd_a:.2f} (real {sd_r:.2f})")
        tifffile.imwrite(STK / vol / f"{tag}_clean.tif", ph.astype(np.float32)); json.dump(dict(cl=cl, donor=donor, donor_json=jf.name, donor_patch_px=dps, pieces=int(npc), interior_voxels=int(inside.sum()), sd_real=sd_r, sd_base=sd_b, sd_notex=sd_p, excess=excess, sd_after=sd_a, factor=fac, field_sd=float(fld[m].std()), target_radial=T.tolist(), kc=kc.tolist()), open(OUT / f"texture_tool_{tag}_{vol}.json", "w"), indent=1)
        open((OUT / "logs") / f"texture_tool_{tag}_{vol}.log", "w").write("\n".join(lines) + "\n"); zoom(real, base, ph, labels, [cl], tag, vol, name, s); say(f"[{time.time() - t0:.0f}s] done"); return
    # --- measure on object-free patches: the first patch setting with enough patches ---
    chosen = None
    for ps, margin in SETTINGS:
        Pn = CS.patch_psd(crop, np.ones(crop.shape, bool), 1, ps=ps)[0] * f; deep_m = din > margin
        mr = object_free(real, deep_m, crop, f, dilate); mp = object_free(notex + emp, deep_m, crop, f, dilate)
        br, Tr, nr = bands_of(real, mr, Pn, ps); bp, Tp, npp = bands_of(notex + emp, mp, Pn, ps)
        say(f"  patches {ps} px, margin {margin} px: object-free patches real {nr}, phantom without texture {npp}")
        if nr >= MIN_PATCHES and npp >= MIN_PATCHES:
            chosen = (ps, margin, Pn, mr, br, Tr, bp, Tp); break
    if chosen is None:
        say("  too few object-free patches at every setting: no texture field added (class left without its texture)"); ph = notex
        tifffile.imwrite(STK / vol / f"{tag}_clean.tif", ph.astype(np.float32)); json.dump(dict(cl=cl, skipped=True), open(OUT / f"texture_tool_{tag}_{vol}.json", "w"), indent=1)
        open((OUT / "logs") / f"texture_tool_{tag}_{vol}.log", "w").write("\n".join(lines) + "\n"); zoom(real, base, ph, labels, [cl], tag, vol, name, s); return
    ps, margin, Pn, mr, br, Tr, bp, Tp = chosen; bb, _, nb = bands_of(base + emp, object_free(base + emp, din > margin, crop, f, dilate), Pn, ps)
    say(f"  signal power low / mid / high (noise subtracted): real {br['low']:.0f} / {br['mid']:.0f} / {br['high']:.0f} | base {bb['low']:.0f} / {bb['mid']:.0f} / {bb['high']:.0f} | phantom without texture {bp['low']:.0f} / {bp['mid']:.0f} / {bp['high']:.0f}")
    T = np.clip(Tr - Tp, 0, None); kc = CS.kcentres(ps); g = B.TexGen(labels_full.shape, kc, T, 700 + cl)
    for it in range(3):
        fld = g.field(); meas, _ = B.class_radial(window(fld, ws), mr, ps); g.correct(meas)
    # OUTER rounds on the final estimator. The three rounds above match the FIELD's own slice-patch PSD on the real's
    # patches; the check below measures the whole phantom + noise on ITS object-free patches with the noise subtracted,
    # which can fall short of the real's power. Each outer round corrects the field's spectrum by
    # (target) / (phantom-with-field minus phantom-without), measured exactly as the check.
    for it in range(rounds):
        fld_o = (scale * np.where(m, window(g.field(), ws), 0)).astype(np.float32); ph_o = notex + fld_o
        ba_o, Ta_o, na_o = bands_of(ph_o + emp, object_free(ph_o + emp, din > margin, crop, f, dilate), Pn, ps)
        got = np.asarray(Ta_o) - np.asarray(Tp); ratio = np.where(T > 0, T / np.maximum(got, 1e-6 * max(float(T.max()), 1e-6)), 0.0); ratio = np.clip(ratio, 0.0, 10.0)
        g.S = g.S * np.interp(g.k3, kc, ratio, left=ratio[0], right=0.0).astype(np.float32)
        say(f"  outer round {it}: after / real low {ba_o['low'] / max(br['low'], 1e-9):.2f} mid {ba_o['mid'] / max(br['mid'], 1e-9):.2f} high {ba_o['high'] / max(br['high'], 1e-9):.2f} on {na_o} patches; spectrum corrected by {np.median(ratio[T > 0]) if (T > 0).any() else 0:.2f} (median over the target's bins)")
    fld = (scale * np.where(m, window(g.field(), ws), 0)).astype(np.float32); ph = notex + fld
    if scale != 1.0:
        say(f"  field scaled by {scale:.2f} (a deliberately weakened speckle)")
    ba, _, na = bands_of(ph + emp, object_free(ph + emp, din > margin, crop, f, dilate), Pn, ps)
    say(f"  field added: sd in class {fld[m].std():.2f}; after: {ba['low']:.0f} / {ba['mid']:.0f} / {ba['high']:.0f} on {na} patches")
    say("  blurred sd of the deep interior at 6 / 12 / 24 / 48 px, with noise: real " + " ".join(f"{x:.2f}" for x in blurred(real, deep)) + " | base " + " ".join(f"{x:.2f}" for x in blurred(base + emp, deep)) + " | after " + " ".join(f"{x:.2f}" for x in blurred(ph + emp, deep)))
    say(f"  class sd through the noise, deep interior: real {real[deep].std():.2f} | base {(base + emp)[deep].std():.2f} | after {(ph + emp)[deep].std():.2f}")
    tifffile.imwrite(STK / vol / f"{tag}_clean.tif", ph.astype(np.float32)); json.dump(dict(cl=cl, dilate=dilate, patch_px=ps, margin=margin, real=br, base=bb, notex=bp, after=ba, target_radial=T.tolist(), kc=kc.tolist(), field_sd=float(fld[m].std()), blurred=dict(real=blurred(real, deep), base=blurred(base + emp, deep), after=blurred(ph + emp, deep))), open(OUT / f"texture_tool_{tag}_{vol}.json", "w"), indent=1)
    open((OUT / "logs") / f"texture_tool_{tag}_{vol}.log", "w").write("\n".join(lines) + "\n"); zoom(real, base, ph, labels, [cl], tag, vol, name, s); say(f"[{time.time() - t0:.0f}s] done")

if __name__ == "__main__":
    a = sys.argv[1:]; cl = int(a[a.index("--class") + 1]) if "--class" in a else 35; dil = int(a[a.index("--dilate") + 1]) if "--dilate" in a else 3
    sc = float(a[a.index("--scale") + 1]) if "--scale" in a else 1.0; donor = int(a[a.index("--spectrum-from") + 1]) if "--spectrum-from" in a else None
    rounds = int(a[a.index("--rounds") + 1]) if "--rounds" in a else 0
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] not in ("--class", "--dilate", "--scale", "--spectrum-from", "--rounds")]; run(pos[0], pos[1], cl, dil, pos[2], remove_only="--remove-only" in a, no_remove="--no-remove" in a, scale=sc, donor=donor, rounds=rounds)
