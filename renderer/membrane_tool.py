"""FIB-SEM recipe step: measure the membrane cross-section on the real volume and impose it on a phantom.
    python membrane_tool.py <base_clean.tif> <out_tag> --classes 2,16 [volume]
Measurement, per membrane class, 2-D per slice, on the real and on the current phantom:
  outside the label  mean intensity against the distance to the label, 1..6 px, per thickness bin
                     of the nearest label piece and per SIDE (the neighbouring class), relative to
                     that side's 6 px bin (so the surroundings' level is not part of it);
  inside the label   mean intensity against the local half-thickness of the label at that pixel
                     (largest disc inside the label covering it, rim bumps taking their piece's thickness; bins 1, 2, 3, 4, 5-6, 7+ px) and the
                     pixel's depth as a fraction of it (0 at the edge, 1 at the centre; 4 bins), relative
                     to the same 6 px outside bin. A thin membrane therefore only takes what thin
                     membranes in the real have; a thick piece of label gets the thick pieces' profile;
                     also per side (the class of the nearest pixel outside the label), so a band
                     between two different classes has one profile per facing half. The inside is
                     measured in ABSOLUTE grey (the membrane is one physical thing whichever side it
                     faces); the correction blends from the side's own profile at the edge to the
                     all-sides profile at the centre, so the halves meet without a step.
Enclosed islands of other classes smaller than 300 px inside a label are filled for the geometry
(thickness, depth, skirt) and left untouched in intensity, so they do not act as membrane edges.
Render: the difference real - phantom is added, outside as a smooth function of the continuous
distance (zero at 6 px), inside interpolated in the depth fraction within the pixel's thickness bin.
Classes one after the other, each measured on the phantom as updated by the previous one, two
sweeps. Nothing else changes; the neighbouring classes keep their levels.
Reads the real volume and its labels (the window of the volume) and the base phantom <base_clean.tif>.
Writes data/results/stacks/<vol>/<out_tag>_clean.tif, data/results/membrane_tool_<out_tag>_<vol>.json,
data/results/logs/membrane_tool_<out_tag>_<vol>.log and
data/results/zooms/zoom_<out_tag>_<vol>.png (per class: the slice with its largest piece, 120 px crop, real |
base | <out_tag>, clean and + empirical noise).
"""
import json, sys, time
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL                                  # noqa: E402
from window_metrics import window                                               # noqa: E402
from tool_common import read_base                                            # noqa: E402
import noise_arms as PN                                                      # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]; STK = OUT / "stacks"; DMAX = 6

HOLE_PX = 300; H_EDGES = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 6.5, 1e9]); H_NAMES = ["1", "2", "3", "4", "5-6", "7+"]; NU = 4; UC = (np.arange(NU) + 0.5) / NU

def local_halfwidth(m):
    """per inside pixel, the radius of the largest disc inside the label that covers it (2-D)."""
    e = ndimage.distance_transform_edt(m); hw = np.zeros(m.shape, np.float32)
    for r in range(1, int(np.ceil(e.max())) + 1):
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; disc = (yy ** 2 + xx ** 2) <= r ** 2
        cov = ndimage.binary_dilation(e >= r, structure=disc); hw[cov] = r
    hw = np.where(m, ndimage.grey_dilation(hw, size=5), 0)       # rim bumps of the label take the thickness of the piece they sit on
    return e, np.maximum(hw, 1.0)

def fill_small_holes(m, max_px=HOLE_PX):
    """label mask with the enclosed islands of other classes smaller than max_px filled (geometry only)."""
    cc, n = ndimage.label(~m)
    if n == 0:
        return m
    sizes = ndimage.sum(np.ones_like(cc), cc, range(1, n + 1)); small = np.flatnonzero(np.array(sizes) < max_px) + 1
    return m | np.isin(cc, small)

def geometry(labels, cl):
    """per slice: outside distance (0 inside), inside depth fraction u in (0, 1], thickness bin index
    (inside: own; outside: of the nearest label pixel; -1 where there is no label in the slice) and
    the SIDE: the class of the pixel itself outside, of the nearest non-label pixel inside."""
    Z = labels.shape[0]; dout = np.zeros(labels.shape, np.float32); u = np.zeros(labels.shape, np.float32); hb = -np.ones(labels.shape, np.int8); side = np.full(labels.shape, -1, np.int16)
    for z in range(Z):
        m = labels[z] == cl
        if not m.any():
            continue
        mf = fill_small_holes(m); d, (iy, ix) = ndimage.distance_transform_edt(~mf, return_indices=True); d[mf & ~m] = DMAX + 1; dout[z] = d; e, hw = local_halfwidth(mf)
        u[z][m] = np.clip((e[m] - 0.5) / np.maximum(hw[m] - 0.5, 0.5), 0, 1); hbz = (np.digitize(hw, H_EDGES) - 1).astype(np.int8); hb[z] = hbz[iy, ix]
        _, (ky, kx) = ndimage.distance_transform_edt(mf, return_indices=True); sz = labels[z].astype(np.int16).copy(); sz[m] = labels[z][ky, kx][m]; side[z] = sz
    return dout, u, hb, side

def sides_of(dout, side, min_px=5000):
    sel = (dout <= DMAX) & (side >= 0); ids, n = np.unique(side[sel], return_counts=True)
    return [int(i) for i, c in zip(ids, n) if c >= min_px]

def measure(vol, dout, u, hb, side, sides, ref_mask):
    """per side: outside profile [thickness, 1..6 px] and inside table [thickness, depth bin], relative to that side's 6 px bin."""
    out = {}; out_b = np.round(dout).astype(int); ub = np.clip((u * NU).astype(int), 0, NU - 1); inside = (dout == 0) & (hb >= 0)
    for sd in sides:
        rm = ref_mask & (side == sd); ref = float(vol[rm].mean()) if rm.sum() > 50 else float(vol[ref_mask].mean())
        prof = np.full((len(H_NAMES), DMAX + 1), np.nan); cnt = np.zeros((len(H_NAMES), DMAX + 1)); tab = np.full((len(H_NAMES), NU), np.nan); n = np.zeros((len(H_NAMES), NU), int)
        for i in range(len(H_NAMES)):
            for d in range(1, DMAX + 1):
                sel = (out_b == d) & (dout > 0) & (hb == i) & (side == sd)
                if sel.sum() > 50:
                    prof[i, d] = vol[sel].mean() - ref; cnt[i, d] = sel.sum()
            for j in range(NU):
                sel = inside & (hb == i) & (ub == j) & (side == sd)
                if sel.sum() > 50:
                    tab[i, j] = vol[sel].mean(); n[i, j] = sel.sum()            # inside: ABSOLUTE grey (one physical membrane, whichever side)
        out[sd] = dict(prof=prof, cnt=cnt, tab=tab, n=n, ref=ref)
    tab = np.full((len(H_NAMES), NU), np.nan)
    for i in range(len(H_NAMES)):
        for j in range(NU):
            sel = inside & (hb == i) & (ub == j)
            if sel.sum() > 50:
                tab[i, j] = vol[sel].mean()
    out["all"] = dict(tab=tab)
    return out

def impose(real, ph, labels, cl):
    dout, u, hb, side = geometry(labels, cl); ref_mask = np.round(dout) == DMAX; sides = sides_of(dout, side)
    mr = measure(real, dout, u, hb, side, sides, ref_mask); mp = measure(ph, dout, u, hb, side, sides, ref_mask); out = ph.copy(); inside = (dout == 0) & (hb >= 0)
    for sd in sides:
        pr, pp, tr, tp = mr[sd]["prof"], mp[sd]["prof"], mr[sd]["tab"], mp[sd]["tab"]
        for i in range(len(H_NAMES)):
            ok = ~np.isnan(pr[i]) & ~np.isnan(pp[i])
            if ok.sum():
                xs = np.append(np.flatnonzero(ok).astype(float), DMAX); ys = np.append((pr[i] - pp[i])[ok], 0.0)
                sel = (dout > 0) & (dout <= DMAX) & (hb == i) & (side == sd); out[sel] += np.interp(dout[sel], xs, ys).astype(np.float32)
            row = tr[i] - tp[i]; okr = ~np.isnan(row); rowa = mr["all"]["tab"][i] - mp["all"]["tab"][i]; oka = ~np.isnan(rowa)
            if okr.sum() and oka.sum():
                sel = inside & (hb == i) & (side == sd); us = u[sel]
                out[sel] += ((1 - us) * np.interp(us, UC[okr], row[okr]) + us * np.interp(us, UC[oka], rowa[oka])).astype(np.float32)   # own side at the edge, common value at the centre
    info = {str(sd): dict(outside_real=mr[sd]["prof"].tolist(), outside_before=mp[sd]["prof"].tolist(), outside_n=mr[sd]["cnt"].tolist(), inside_real=(mr[sd]["tab"] - mr[sd]["ref"]).tolist(), inside_before=(mp[sd]["tab"] - mp[sd]["ref"]).tolist(), inside_n=mr[sd]["n"].tolist(), inside_real_abs=mr[sd]["tab"].tolist(), inside_before_abs=mp[sd]["tab"].tolist()) for sd in sides}
    return out, info

def zoom(real, base, ph, labels, classes, tag, vol, name, s):
    """per class: the slice with its largest piece, 120 px crop, real | base | tag, clean and + empirical noise."""
    emp = PN.fields(vol, s, real.shape, 0)[0]["emp"]; Z, Y, X = real.shape; fig, ax = plt.subplots(2 * len(classes), 3, figsize=(10, 6.6 * len(classes)))
    for i, cl in enumerate(classes):
        m = labels == cl; per_z = m.reshape(Z, -1).sum(1); z = int(np.argmax(per_z)); cc, nn = ndimage.label(m[z]); big = np.argmax(ndimage.sum(m[z], cc, range(1, nn + 1))) + 1
        yy, xx = ndimage.center_of_mass(cc == big); y0 = int(np.clip(yy - 60, 0, Y - 120)); x0 = int(np.clip(xx - 60, 0, X - 120)); reg = (slice(y0, y0 + 120), slice(x0, x0 + 120)); v = np.percentile(real[z], [1, 99])
        for j, (t, im) in enumerate((("real", real), ("base", base), (tag, ph))):
            for row, img in ((2 * i, im), (2 * i + 1, im if t == "real" else im + emp)):
                ax[row, j].imshow(img[z][reg], cmap="gray", vmin=v[0], vmax=v[1], interpolation="nearest"); ax[row, j].set_xticks([]); ax[row, j].set_yticks([])
            ax[2 * i, j].set_title(f"class {cl}, z = {z}: {t}" + ("" if t == "real" else ", clean"), fontsize=9); ax[2 * i + 1, j].set_title("" if t == "real" else f"{t} + empirical noise", fontsize=9)
    fig.suptitle(f"{name}: zoom on the classes changed by {tag}, 120 px crops, contrast = real slice 1 to 99 %", fontsize=10); fig.tight_layout(); fig.savefig((OUT / "zooms") / f"zoom_{tag}_{vol}.png", dpi=100); plt.close(fig)
    print("zoom written", (OUT / "zooms") / f"zoom_{tag}_{vol}.png")

def run(base_path, tag, classes, vol=None):
    t0 = time.time(); s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]; d = STK / vol
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); labels = window(RL._read_volume(str(s["labels"])), ws)
    base = read_base(base_path, s, ws); ph = base.copy(); info = {}
    for sweep in range(2):
        for cl in classes:
            ph, i = impose(real, ph, labels, cl); info.setdefault(str(cl), i)
    tifffile.imwrite(d / f"{tag}_clean.tif", ph.astype(np.float32)); lines = [f"{name}: membrane cross-section imposed on classes {classes}, base {Path(base_path).name}, {time.time() - t0:.0f} s"]
    lines.append("all values grey relative to that side's 6 px outside bin; real | base | after; per SIDE = neighbouring class")
    for cl in classes:
        dout, u, hb, side = geometry(labels, cl); ref_mask = np.round(dout) == DMAX; sides = sides_of(dout, side); ma = measure(ph, dout, u, hb, side, sides, ref_mask)
        for sd in sides:
            i = info[str(cl)][str(sd)]; i["outside_after"] = ma[sd]["prof"].tolist(); i["inside_after"] = (ma[sd]["tab"] - ma[sd]["ref"]).tolist(); i["inside_after_abs"] = ma[sd]["tab"].tolist()
            lines.append(f"class {cl}, side {sd}: outside, distance 1..6 px, by thickness of the nearest piece")
            for hi, hn in enumerate(H_NAMES):
                if np.array(i["outside_n"])[hi].sum() == 0:
                    continue
                lines.append(f"   thickness {hn:4s} " + " | ".join(f"{k} " + " ".join("  nan" if v is None or np.isnan(v) else f"{v:5.1f}" for v in np.array(p)[hi][1:]) for k, p in (("real", i["outside_real"]), ("base", i["outside_before"]), ("after", i["outside_after"]))))
            lines.append(f"class {cl}, side {sd}: inside, by local half-thickness (px) x depth fraction (edge .. centre); n = pixels")
            for hi, hn in enumerate(H_NAMES):
                n = np.array(i["inside_n"])[hi]
                if n.sum() == 0:
                    continue
                lines.append(f"   thickness {hn:4s} n {int(n.sum()):8d}  " + " | ".join(f"{k} " + " ".join("  nan" if np.isnan(v) else f"{v:5.1f}" for v in np.array(tab)[hi]) for k, tab in (("real", i["inside_real"]), ("base", i["inside_before"]), ("after", i["inside_after"]))))
    print("\n".join(lines)); open((OUT / "logs") / f"membrane_tool_{tag}_{vol}.log", "w").write("\n".join(lines) + "\n"); json.dump(info, open(OUT / f"membrane_tool_{tag}_{vol}.json", "w"), indent=1)
    zoom(real, base, ph, labels, classes, tag, vol, name, s)

if __name__ == "__main__":
    a = sys.argv[1:]; classes = [int(x) for x in a[a.index("--classes") + 1].split(",")]; pos = [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] != "--classes"]
    run(pos[0], pos[1], classes, pos[2])
