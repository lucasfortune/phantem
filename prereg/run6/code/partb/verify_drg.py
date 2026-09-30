"""Part B for CZ-DRG-1 [36185] / CZ-DRG-2 [36176], step 3: registration, gates, halves, half-dose sd.

    python verify_drg.py 36185 [--recon recon/36185] [--dep raw/36185/deposited_tomogram.mrc]
    python verify_drg.py --selftest

Addendum §4.1 (locked). In order:
  R  REGISTRATION of our full reconstruction onto the deposited tomogram: 6 axis orders x 8 flips
     at bin 4 (FFT cross-correlation), offset refined at bin 2. Every window below is the frozen
     deposited-grid window mapped through this transform.
  S  SANITY: the deposited tomogram's work window equals the shipped evaluation volume
     (held_out_cz/<run>/tomogram.tif, corr > 0.999); catches an MRC-vs-zarr orientation mismatch.
  D  DRIFT gate (STOP): per z-slab in-plane shift of ours vs deposited (low-passed slab means,
     phase correlation) must not drift with z by more than 0.02 px/px in x or y. A drift is the
     run-5 failure (a tilt-angle offset rotating the volume about the tilt axis).
  G1 INDEPENDENCE gate (STOP): radial FSC(EVN, ODD) in the work window; mean of the top two shells
     |.| < 0.1 (run 5 gate).
  G2 CONSISTENCY gate (STOP): corr(EVN + ODD, full) in the work window >= 0.95.
  G3 BRIDGE gate (STOP): corr of Gaussian(sigma 2)-low-passed full vs deposited in the work window
     >= 0.5 (run 5 bridge rule).
  A  HALF A = the 3-fraction half, identified as the half with the lower gain-normalised noise
     floor. Floors: 0.2-0.5 cyc/px band of lag-25 slice differences in the mapped noise window;
     gain = regression slope of the low-passed half on the low-passed full in the work window;
     ratio_norm = (floor(half) / gain) / floor(full). Predicted sqrt(5/3) = 1.29 (A), sqrt(5/2) =
     1.58 (B); reported, not gated.
  sd half_dose_sd = frozen full-dose sd x ratio_norm(A)   (run 5 rule, run5_partC_render.py).

Writes ../../workstation_run6_deliverables/partb/<run>/: half_A_work.tif, half_B_work.tif,
full_work.tif (frozen work window, float32) and partb_<run>.json (all numbers, gates_passed).
`volumes.py` registers the halves and the amplitude from that file only if gates_passed.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "workstation_run6_deliverables" / "partb"
WIN = {"36185": dict(work=((91, 191), (156, 556), (328, 728)), noise=((91, 191), (610, 890), (330, 690))),
       "36176": dict(work=((82, 182), (292, 692), (456, 856)), noise=((150, 250), (760, 1024), (0, 264)))}
DRIFT_MAX, FSC_MAX, CONS_MIN, BRIDGE_MIN = 0.02, 0.1, 0.95, 0.5


def sl(w):
    return tuple(slice(a, b) for a, b in w)


def load(p):
    import mrcfile
    with mrcfile.open(str(p), permissive=True) as m:
        return np.asarray(m.data, np.float32)


def _fit(v, shape):
    out = np.zeros(shape, np.float32)
    s = tuple(slice(0, min(a, b)) for a, b in zip(v.shape, shape))
    out[s] = v[s]
    return out


def _xcorr_peak(d, o):
    c = np.fft.irfftn(np.fft.rfftn(d) * np.conj(np.fft.rfftn(o)), s=d.shape, axes=(0, 1, 2))
    pk = np.unravel_index(np.argmax(c), c.shape)
    v = float(c[pk] / (d.std() * o.std() * d.size))
    return v, [int(p - n) if p > n // 2 else int(p) for p, n in zip(pk, d.shape)]


def orient(v, perm, flips):
    v = np.transpose(v, perm)
    return v[::flips[0], ::flips[1], ::flips[2]]


def window_of(v_or, off, W):
    """The frozen window W (deposited coordinates) of an oriented volume placed at `off`."""
    out = np.zeros(tuple(x.stop - x.start for x in W), np.float32)
    src = [slice(max(0, w.start - o), min(n, w.stop - o)) for w, o, n in zip(W, off, v_or.shape)]
    if any(x.stop <= x.start for x in src):
        return out
    dst = [slice(x.start + o - w.start, x.stop + o - w.start) for x, w, o in zip(src, W, off)]
    out[tuple(dst)] = v_or[tuple(src)]
    return out


def _lpcorr(a, b):
    la = ndimage.gaussian_filter(a.astype(np.float64), 2).ravel()
    lb = ndimage.gaussian_filter(b.astype(np.float64), 2).ravel()
    return float(np.corrcoef(la, lb)[0, 1]) if la.std() > 0 and lb.std() > 0 else -1.0


def register(own, dep, W, ncand=3):
    """Axis order + flips + integer offset (own origin in deposited coordinates). The top bin-4
    candidates (6 axis orders x 8 flips) are refined at bin 2 and ranked by the low-passed
    agreement inside the work window W; the winner's offset is refined at full resolution."""
    d4 = dep[::4, ::4, ::4].astype(np.float64); d4 -= d4.mean()
    cands = []
    for perm in itertools.permutations(range(3)):
        for flips in itertools.product((1, -1), repeat=3):
            o = orient(own, perm, flips)[::4, ::4, ::4].astype(np.float64)
            v, _ = _xcorr_peak(d4, _fit(o - o.mean(), d4.shape))
            cands.append((v, list(perm), list(flips)))
    cands.sort(key=lambda c: -c[0])
    d2 = dep[::2, ::2, ::2].astype(np.float64); d2 -= d2.mean()
    best = None
    for v4, perm, flips in cands[:ncand]:
        vo = orient(own, perm, flips)
        o2 = vo[::2, ::2, ::2].astype(np.float64)
        v2, off = _xcorr_peak(d2, _fit(o2 - o2.mean(), d2.shape))
        off = [2 * x for x in off]
        lp = _lpcorr(window_of(vo, off, W), dep[W])
        if best is None or lp > best["work_lowpass_corr"]:
            best = dict(perm=perm, flips=flips, corr_bin4=v4, corr_bin2=v2, offset_zyx=off,
                        work_lowpass_corr=lp, _vo=vo)
    vo, off0 = best.pop("_vo"), best["offset_zyx"]
    dw = dep[W]
    scores = {}
    for dz, dy, dx in itertools.product((-1, 0, 1), repeat=3):
        off = [off0[0] + dz, off0[1] + dy, off0[2] + dx]
        scores[tuple(off)] = float(np.corrcoef(window_of(vo, off, W).ravel(), dw.ravel())[0, 1])
    bo = max(scores, key=scores.get)
    best.update(offset_zyx=list(bo), corr_full_res=scores[bo], candidates=[c[:1] + c[1:] for c in cands[:ncand]])
    return best


def apply(own, reg, shape):
    v = orient(own, reg["perm"], reg["flips"])
    out = np.zeros(shape, np.float32)
    oz, oy, ox = reg["offset_zyx"]
    src = v[max(0, -oz):, max(0, -oy):, max(0, -ox):]
    z0, y0, x0 = max(0, oz), max(0, oy), max(0, ox)
    z1, y1, x1 = (min(n, a + b) for n, a, b in zip(shape, (z0, y0, x0), src.shape))
    out[z0:z1, y0:y1, x0:x1] = src[:z1 - z0, :y1 - y0, :x1 - x0]
    return out


def _shift2d(a, b):
    """Sub-pixel shift of b relative to a: cross-correlation of low-passed, mean-free images."""
    a = ndimage.gaussian_filter(a, 2); b = ndimage.gaussian_filter(b, 2)
    c = np.real(np.fft.ifft2(np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean()))))
    py, px = np.unravel_index(np.argmax(c), c.shape)
    out = []
    for ax, p, n in ((0, py, c.shape[0]), (1, px, c.shape[1])):
        m1 = c[(p - 1) % n, px] if ax == 0 else c[py, (p - 1) % n]
        p1 = c[(p + 1) % n, px] if ax == 0 else c[py, (p + 1) % n]
        den = m1 - 2 * c[py, px] + p1
        q = p + (0.5 * (m1 - p1) / den if den != 0 else 0.0)
        out.append(q - n if q > n / 2 else q)
    return out


def drift(own_m, dep, work, nsamp=7, thick=3):
    """In-plane shift of ours vs deposited at `nsamp` z positions inside the work window (3-slice
    means, so a shear is not blurred away); slope vs z in px per slice."""
    (z0, z1), ys, xs = work
    cz, dy, dx = [], [], []
    for zc in np.linspace(z0 + thick, z1 - thick - 1, nsamp).round().astype(int):
        zz = slice(zc - thick // 2, zc + thick // 2 + 1)
        sy, sx = _shift2d(dep[zz, ys[0]:ys[1], xs[0]:xs[1]].mean(0), own_m[zz, ys[0]:ys[1], xs[0]:xs[1]].mean(0))
        cz.append(float(zc)); dy.append(float(sy)); dx.append(float(sx))
    slope_y, slope_x = np.polyfit(cz, dy, 1)[0], np.polyfit(cz, dx, 1)[0]
    return dict(z=cz, dy=dy, dx=dx, slope_y=float(slope_y), slope_x=float(slope_x),
                ok=bool(abs(slope_y) <= DRIFT_MAX and abs(slope_x) <= DRIFT_MAX))


def radial_fsc(a, b, nshell=20):
    A, B = np.fft.fftn(a - a.mean()), np.fft.fftn(b - b.mean())
    k = np.sqrt(sum(np.meshgrid(*[np.fft.fftfreq(n) ** 2 for n in a.shape], indexing="ij")))
    out = []
    for lo, hi in zip(np.linspace(0, .5, nshell + 1)[:-1], np.linspace(0, .5, nshell + 1)[1:]):
        m = (k >= lo) & (k < hi)
        out.append(float(np.real((A[m] * np.conj(B[m])).sum())
                         / max(np.sqrt((np.abs(A[m]) ** 2).sum() * (np.abs(B[m]) ** 2).sum()), 1e-30)))
    return out


def floor(vol, lag=25):
    """run5_partC_render.floor, verbatim."""
    d = (vol[lag:] - vol[:-lag]) / np.sqrt(2.0)
    ny, nx = d.shape[-2:]
    k = np.hypot(np.fft.fftfreq(ny)[:, None], np.fft.fftfreq(nx)[None, :])
    msk = (k >= 0.2) & (k < 0.5)
    return float(np.sqrt(np.mean([(np.abs(np.fft.fft2(s - s.mean())) ** 2)[msk].mean() for s in d[::4]])))


def gain(half, full):
    a = ndimage.gaussian_filter(full.astype(np.float64), 2).ravel()
    b = ndimage.gaussian_filter(half.astype(np.float64), 2).ravel()
    return float(np.cov(a, b)[0, 1] / np.var(a))


def verify(full, evn, odd, dep, run, frozen_sd, shipped=None, win=None):
    w, nw = (win or WIN[run])["work"], (win or WIN[run])["noise"]
    rep = dict(run=run)
    W, N = sl(w), sl(nw)
    reg = register(full, dep, W)
    rep["registration"] = reg
    fm, em, om = (apply(v, reg, dep.shape) for v in (full, evn, odd))
    if shipped is not None:
        rep["sanity_dep_vs_shipped_corr"] = float(np.corrcoef(dep[W].ravel(), shipped.ravel())[0, 1])
    rep["drift"] = drift(fm, dep, w)
    fsc = radial_fsc(em[W], om[W])
    rep["g1_fsc"] = dict(shells=fsc, top_mean=float(np.mean(fsc[-2:])), ok=bool(abs(np.mean(fsc[-2:])) < FSC_MAX))
    c = float(np.corrcoef((em[W] + om[W]).ravel(), fm[W].ravel())[0, 1])
    rep["g2_consistency"] = dict(corr=c, ok=bool(c >= CONS_MIN))
    lp = lambda v: ndimage.gaussian_filter(v.astype(np.float64), 2).ravel()
    b = float(np.corrcoef(lp(fm[W]), lp(dep[W]))[0, 1])
    rep["g3_bridge"] = dict(corr=b, ok=bool(b >= BRIDGE_MIN))
    f_full = floor(fm[N])
    halves = {}
    for name, v in (("EVN", em), ("ODD", om)):
        g = gain(v[W], fm[W])
        halves[name] = dict(gain=g, floor=floor(v[N]), ratio_norm=(floor(v[N]) / g) / f_full)
    a_name = min(halves, key=lambda k: halves[k]["ratio_norm"])
    b_name = "ODD" if a_name == "EVN" else "EVN"
    rep["halves"] = dict(full_floor=f_full, **halves, half_A=a_name, half_B=b_name,
                         predicted_A=float(np.sqrt(5 / 3)), predicted_B=float(np.sqrt(5 / 2)))
    rep["frozen_sd"] = frozen_sd
    rep["half_dose_sd"] = frozen_sd * halves[a_name]["ratio_norm"]
    rep["gates_passed"] = bool(rep["drift"]["ok"] and rep["g1_fsc"]["ok"] and rep["g2_consistency"]["ok"]
                               and rep["g3_bridge"]["ok"])
    vols = dict(half_A_work={"EVN": em, "ODD": om}[a_name][W], half_B_work={"EVN": em, "ODD": om}[b_name][W],
                full_work=fm[W])
    return rep, vols


def find(recon):
    evn = glob.glob(str(Path(recon) / "*_EVN.mrc")); odd = glob.glob(str(Path(recon) / "*_ODD.mrc"))
    full = [p for p in glob.glob(str(Path(recon) / "*.mrc")) if "_EVN" not in p and "_ODD" not in p and "CTF" not in p]
    assert evn and odd and full, f"need full, _EVN, _ODD in {recon}"
    return full[0], evn[0], odd[0]


# =============================================================================================
def _selftest():                                                          # pragma: no cover
    """Synthetic: the shipped DRG-1 volume stands in for the deposited tomogram; 'our'
    reconstruction is it transposed + flipped + shifted, with independent half noise (3 vs 2
    fractions) and the full = sum of halves. Checks registration, gates, half A identification and
    the ratio prediction; then a sheared version must fail the drift gate."""
    import tifffile
    ok = True
    rng = np.random.default_rng(0)
    shipped = tifffile.imread(ROOT / "held_out_cz" / "36185" / "tomogram.tif").astype(np.float32)
    dep = np.zeros((130, 520, 520), np.float32)                            # small synthetic grid
    win = dict(work=((15, 115), (60, 460), (60, 460)), noise=((15, 115), (465, 520), (60, 460)))
    w, nw = win["work"], win["noise"]
    dep[sl(w)] = shipped
    dep[sl(nw)] = rng.normal(0, shipped.std() * 0.5, dep[sl(nw)].shape)    # background noise field
    sig = ndimage.gaussian_filter(dep, 1.5)
    s0 = dep.std() * 0.3
    na = rng.normal(0, s0 * np.sqrt(3), dep.shape).astype(np.float32)      # 3 fractions
    nb = rng.normal(0, s0 * np.sqrt(2), dep.shape).astype(np.float32)      # 2 fractions
    a = (0.6 * sig + na).astype(np.float32); b = (0.4 * sig + nb).astype(np.float32)
    full = a + b
    tf = lambda v: np.roll(v.transpose(0, 2, 1)[:, ::-1, :], (3, -6, 10), axis=(0, 1, 2))
    rep, vols = verify(tf(full), tf(b), tf(a), dep, "36185", 10.0, shipped=shipped, win=win)
    r = rep["registration"]
    print(f"[1] registration perm {r['perm']} flips {r['flips']} offset {r['offset_zyx']} "
          f"full-res corr {r['corr_full_res']:.3f}")
    good = rep["gates_passed"] and rep["halves"]["half_A"] == "ODD"      # a (3 fractions) was passed as ODD
    ra = rep["halves"][rep["halves"]["half_A"]]["ratio_norm"]
    print(f"[2] gates: drift {rep['drift']['ok']} ({rep['drift']['slope_x']:+.4f}, {rep['drift']['slope_y']:+.4f}) "
          f"fsc {rep['g1_fsc']['ok']} ({rep['g1_fsc']['top_mean']:+.3f}) cons {rep['g2_consistency']['corr']:.3f} "
          f"bridge {rep['g3_bridge']['corr']:.3f}; half A = {rep['halves']['half_A']}, ratio {ra:.3f} "
          f"(pred {np.sqrt(5 / 3):.3f})")
    good &= abs(ra - np.sqrt(5 / 3)) < 0.1 and rep["sanity_dep_vs_shipped_corr"] > 0.999
    good &= float(np.corrcoef(vols["full_work"].ravel(), full[sl(w)].ravel())[0, 1]) > 0.999
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] registration, gates, half A, ratio, window cut")
    sh = full.copy()
    for z in range(sh.shape[0]):
        sh[z] = np.roll(sh[z], int(round(0.06 * (z - 65))), axis=1)           # 3.4 deg shear in x
    rep2, _ = verify(sh, sh * 0.6, sh * 0.4, dep, "36185", 10.0, win=win)
    good = not rep2["gates_passed"] and not rep2["drift"]["ok"]
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] sheared reconstruction (true slope 0.06) is stopped: drift "
          f"slope_x {rep2['drift']['slope_x']:+.3f} ok={rep2['drift']['ok']}, bridge {rep2['g3_bridge']['corr']:.3f}")
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", choices=list(WIN))
    ap.add_argument("--recon"); ap.add_argument("--dep")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(_selftest())
    import tifffile
    run = a.run
    cfg = json.load(open(ROOT / "held_out_cz" / run / "config_frozen.json"))
    pf, pe, po = find(a.recon or HERE / "recon" / run)
    rep, vols = verify(load(pf), load(pe), load(po), load(a.dep or HERE / "raw" / run / "deposited_tomogram.mrc"),
                       run, float(cfg["noise"]["sd"]),
                       shipped=tifffile.imread(ROOT / "held_out_cz" / run / "tomogram.tif").astype(np.float32))
    rep["files"] = dict(full=Path(pf).name, EVN=Path(pe).name, ODD=Path(po).name)
    d = OUT / run; d.mkdir(parents=True, exist_ok=True)
    for k, v in vols.items():
        tifffile.imwrite(d / f"{k}.tif", v.astype(np.float32))
    json.dump(rep, open(d / f"partb_{run}.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("g1_fsc", "drift")}, indent=1, default=float))
    print("GATES", "PASSED" if rep["gates_passed"] else "FAILED -> part C does not run for this volume")
