"""FIB-SEM recipe step: measure how the core-edge contrast of a thick membrane class varies along the
band on the real volume, and impose that variation on a phantom. A double membrane shows two dark lines
with a lighter core in some stretches and an evenly dark band in others, which a mean cross-section
does not hold.
    python double_membrane_tool.py <base_clean.tif> <out_tag> --class 3 [--cell 12] [volume]
Reads the real volume and its labels (the window of the volume) and the base phantom.
Measurement: the band is cut into stretches (per slice: connected piece x 12 px grid cell); in each
stretch with enough pixels in both halves, the contrast = mean of the core pixels (depth fraction
> 0.5) minus the mean of the edge pixels (depth fraction <= 0.5), measured on the real and on the
phantom + empirical noise (whose band is uniform: its contrasts are the noise-only reference). The
fraction of stretches that are 'double' = the real's excess above the reference's 95th percentile,
their amplitude = the real's mean contrast above that threshold minus the reference's, and their
coherence = the correlation of the contrast between neighbouring stretches. The thresholded view is
reported; the imposed model is CONTINUOUS (the real's contrast varies along the band in both
directions): a smooth zero-mean random field along the band (blur
length set so that neighbouring stretches correlate as in the real) modulates the cross-section with
zero mean per thickness bin, core lighter where the field is positive and darker where negative, its
amplitude set so that the stretch-contrast sd matches the real's (one correction round). Thin pieces
have no core and stay even. Nothing else changes.
Writes data/results/stacks/<vol>/<out_tag>_clean.tif, data/results/double_membrane_tool_<out_tag>_<vol>.json,
data/results/logs/double_membrane_tool_<out_tag>_<vol>.log, data/results/zooms/zoom_<out_tag>_<vol>.png
"""
import json, sys, time
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL                                  # noqa: E402
from window_metrics import window                                               # noqa: E402
from tool_common import read_base                                            # noqa: E402
import noise_arms as PN                                                      # noqa: E402
from membrane_tool import geometry, zoom, H_NAMES                       # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]; STK = OUT / "stacks"; MIN_PX = 12

def stretches(labels, cl, cell):
    """per voxel a stretch id (per slice: connected piece of the band x cell of a `cell` px grid), -1 outside the class."""
    Z, Y, X = labels.shape; sid = -np.ones(labels.shape, np.int64); ncx = X // cell + 1; base = 0
    for z in range(Z):
        m = labels[z] == cl
        if not m.any():
            continue
        cc, n = ndimage.label(m); yy, xx = np.nonzero(m); key = (cc[yy, xx] - 1) * (ncx * (Y // cell + 1)) + (yy // cell) * ncx + xx // cell
        u, inv = np.unique(key, return_inverse=True); sid[z][yy, xx] = base + inv; base += len(u)
    return sid, base

def contrasts(vol, sid, nst, inside, u):
    """per stretch: core mean - edge mean, nan where a half has fewer than MIN_PX pixels; also the stretch centroids for neighbour pairing."""
    core = inside & (u > 0.5); edge = inside & (u <= 0.5); v = np.asarray(vol, np.float64)
    sc = np.bincount(sid[core], v[core], nst); nc = np.bincount(sid[core], minlength=nst); se = np.bincount(sid[edge], v[edge], nst); ne = np.bincount(sid[edge], minlength=nst)
    ok = (nc >= MIN_PX) & (ne >= MIN_PX); c = np.full(nst, np.nan); c[ok] = sc[ok] / nc[ok] - se[ok] / ne[ok]; return c, ok

def neighbour_corr(c, sid, inside, ok, cell):
    """correlation of the contrast between stretches whose centroids are one cell apart in the same slice."""
    zz, yy, xx = np.nonzero(inside); ids = sid[zz, yy, xx]; n = len(c)
    cz = np.bincount(ids, zz, n) / np.maximum(np.bincount(ids, minlength=n), 1); cy = np.bincount(ids, yy, n) / np.maximum(np.bincount(ids, minlength=n), 1); cx = np.bincount(ids, xx, n) / np.maximum(np.bincount(ids, minlength=n), 1)
    from scipy.spatial import cKDTree
    good = np.flatnonzero(ok & ~np.isnan(c)); pts = np.stack([cz[good] * 1000, cy[good], cx[good]], 1); tree = cKDTree(pts); pairs = tree.query_pairs(cell * 1.5, output_type="ndarray")
    if len(pairs) < 50:
        return np.nan, 0
    a, b = c[good[pairs[:, 0]]], c[good[pairs[:, 1]]]; return float(np.corrcoef(a, b)[0, 1]), int(len(pairs))

def run(base_path, tag, cl, cell, vol=None):
    t0 = time.time(); s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]; lines = []
    def say(*a):
        t = " ".join(str(x) for x in a); lines.append(t); print(t, flush=True)
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); labels = window(RL._read_volume(str(s["labels"])), ws); base = read_base(base_path, s, ws); emp = PN.fields(vol, s, real.shape, 0)[0]["emp"]
    m = labels == cl; dout, u, hb, side = geometry(labels, cl); inside = (dout == 0) & (hb >= 0); sid, nst = stretches(labels, cl, cell)
    cr, okr = contrasts(real, sid, nst, inside, u); cp, okp = contrasts(base + emp, sid, nst, inside, u); ok = okr & okp & ~np.isnan(cr) & ~np.isnan(cp)
    thr = float(np.percentile(cp[ok], 95)); fr = float((cr[ok] > thr).mean() - 0.05); amp = float(cr[ok][cr[ok] > thr].mean() - cp[ok][cp[ok] > thr].mean()); rr, npair = neighbour_corr(cr, sid, inside, ok, cell); rp, _ = neighbour_corr(cp, sid, inside, ok, cell)
    say(f"{name}: double membrane of class {cl}: {int(ok.sum())} stretches ({cell} px cells) with both halves; contrast = core mean - edge mean (grey)")
    say(f"  real: mean {np.mean(cr[ok]):+.2f}, sd {np.std(cr[ok]):.2f}; phantom (uniform band + noise): mean {np.mean(cp[ok]):+.2f}, sd {np.std(cp[ok]):.2f}; 95th percentile of the phantom {thr:+.2f}")
    say(f"  double stretches: fraction {fr:.2f} (real above the threshold minus the 5 % the noise gives), amplitude {amp:+.2f} grey; neighbour correlation real {rr:+.2f} ({npair} pairs), phantom {rp:+.2f}")
    # continuous model: the core-edge contrast varies along the band as a
    # coherent zero-mean field; target = the real's excess sd of stretch contrasts over the uniform band + noise
    sd_target = float(np.sqrt(max(np.std(cr[ok]) ** 2 - np.std(cp[ok]) ** 2, 0))); say(f"  continuous model: excess sd of the stretch contrast to reproduce {sd_target:.2f} grey (real {np.std(cr[ok]):.2f}, uniform band + noise {np.std(cp[ok]):.2f})")
    rng = np.random.default_rng(300 + cl); white = rng.standard_normal(m.shape, dtype=np.float32); best = None
    for sg in (3.0, 6.0, 12.0):
        g = ndimage.gaussian_filter(white, sg); g = g / max(g[m].std(), 1e-6); gm = np.bincount(sid[inside], g[inside], nst) / np.maximum(np.bincount(sid[inside], minlength=nst), 1); rG, _ = neighbour_corr(gm, sid, inside, ok, cell)
        if best is None or abs(rG - rr) < abs(best[1] - rr):
            best = (sg, rG, g)
    sg, rG, g = best; say(f"  along-band field: blur {sg:.0f} px gives neighbour correlation {rG:+.2f} (real {rr:+.2f}, uniform band {rp:+.2f})")
    def modulation(A):
        lay = np.zeros(m.shape, np.float32)
        for i in range(len(H_NAMES)):
            sel = inside & (hb == i)
            if sel.sum() < 100:
                continue
            uu = u[sel]; lay[sel] = A * g[sel] * (uu - uu.mean())          # zero mean per thickness bin; thin bins have one depth value -> zero
        return lay
    A = 2.0 * sd_target; lay = modulation(A); ph = base + lay; ca, _ = contrasts(ph + emp, sid, nst, inside, u); ok2 = ok & ~np.isnan(ca); sd0 = float(np.std(ca[ok2]))
    got = float(np.sqrt(max(sd0 ** 2 - np.std(cp[ok]) ** 2, 0))); say(f"  round 0: amplitude {A:.2f} -> stretch-contrast sd {sd0:.2f}, excess {got:.2f} (target {sd_target:.2f})")
    if got > 0.05:
        A = A * sd_target / got; lay = modulation(A); ph = base + lay; ca, _ = contrasts(ph + emp, sid, nst, inside, u); ok2 = ok & ~np.isnan(ca); sd1 = float(np.std(ca[ok2])); got = float(np.sqrt(max(sd1 ** 2 - np.std(cp[ok]) ** 2, 0)))
        say(f"  round 1: amplitude {A:.2f} -> stretch-contrast sd {sd1:.2f}, excess {got:.2f}; mean contrast real {np.mean(cr[ok]):+.2f}, after {np.mean(ca[ok2]):+.2f}; neighbour correlation after {neighbour_corr(ca, sid, inside, ok2, cell)[0]:+.2f}")
    fa, aa = float((ca[ok2] > thr).mean() - 0.05), float(ca[ok2][ca[ok2] > thr].mean() - cp[ok][cp[ok] > thr].mean()) if (ca[ok2] > thr).any() else 0.0
    say(f"  for reference, the thresholded view after: fraction {fa:.2f}, amplitude {aa:+.2f} (real {fr:.2f}, {amp:+.2f})")
    deep = ndimage.distance_transform_edt(m) > 4
    say(f"  class {cl} sd with noise (3-D distance > 4 px): real {real[deep].std():.2f} | base {(base + emp)[deep].std():.2f} | after {(ph + emp)[deep].std():.2f}; layer sd in class {lay[m].std():.2f}, mean {lay[m].mean():+.3f}")
    tifffile.imwrite(STK / vol / f"{tag}_clean.tif", ph.astype(np.float32)); json.dump(dict(cl=cl, cell=cell, n_stretches=int(ok.sum()), threshold=thr, fraction=fr, amplitude=amp, corr_real=rr, corr_phantom=rp, sd_target=sd_target, blur=sg, corr_field=rG, A=A, excess_after=got, after=dict(fraction=fa, amplitude=aa), layer_sd=float(lay[m].std())), open(OUT / f"double_membrane_tool_{tag}_{vol}.json", "w"), indent=1)
    open((OUT / "logs") / f"double_membrane_tool_{tag}_{vol}.log", "w").write("\n".join(lines) + "\n"); zoom(real, base, ph, labels, [cl], tag, vol, name, s); say(f"[{time.time() - t0:.0f}s] done")

if __name__ == "__main__":
    a = sys.argv[1:]; cl = int(a[a.index("--class") + 1]) if "--class" in a else 3; cell = int(a[a.index("--cell") + 1]) if "--cell" in a else 12
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] not in ("--class", "--cell")]; run(pos[0], pos[1], cl, cell, pos[2])
