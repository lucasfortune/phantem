"""Measure the contrast transfer of a cryo-ET volume (a radial band-pass on the structure) for the clean side.
    python contrast_transfer.py <volume> [...] [--grid-only] [--from-json] [--near] [--write-config]
--grid-only: grid search only, no Nelder-Mead refinement; --from-json: take the transfer from the saved record and
redo levels and panel; --near: also fit the bins within 8 px of the label edge; --write-config: write
data/results/stacks/<vol>/C_config.json from the saved fit (write_config).
On weighted-back-projection depositions the structure carries a band-pass: little transmission at zero frequency
(large bodies sit at the mean, their boundaries carry the contrast), a high-pass knee, and a steep low-pass cutoff
set by the reconstruction filter and the binning. This script measures that transfer per volume; build_clean and
pipeline_preview apply it in the soft-wedge pass (wedge.apply_angular(..., radial=...), 3-D, |k|), with the
renderer's PSF at 0.

Model:
    T(k) = H(k) L(k),   H(k) = A + (1 - A) (1 - exp(-(k / k_h)^2)),   L(k) = raised cosine from 1 at k_c (1 - w) to 0 at k_c (1 + w)
A = zero-frequency transmission relative to the pass band, k_h = high-pass knee, k_c = low-pass cutoff (1/A), w = 0.3.
A = 1 and k_c beyond Nyquist is the identity, so the wedge-only fit is nested and the gain is well defined.

Measurement, on the real at the label boundaries. Reads the volume's tomogram and labels (window), the noise crop,
and the volume's config. Regressors: the indicator of every class in the
window (classes below 0.2 % pooled) plus the membrane shell of every class whose config draws a membrane element.
Each regressor goes through the build's own filter (soft wedge x candidate transfer, filter bank: regressor FFTs
once, one inverse FFT per candidate); the real and the filtered regressors are averaged in bins of the signed 2-D
distance to every class boundary (1 px bins to 15 nm, coarse bins to 100 nm: the far bins see the fading of large
bodies); bins within 8 px of the label edge are excluded unless --near. The class levels are solved by weighted
least squares (no offset: the indicators partition the window). The low-pass cutoff is measured on the real/crop
spectrum (spectral_cutoff); A and the knee minimise the weighted residual over a grid and a Nelder-Mead refinement.
The fitted levels are absolute pre-transfer levels in the real's units (a starting point for the tuner, which
tunes pre-transfer contrasts).
Where a label boundary sits several px off the real membrane, the boundary profiles mix the rim and the lumen and
the fit is unreliable; it needs exact labels.
Outputs: data/results/transfer_<vol>.json, results/panels/transfer_<vol>.png, results/logs/transfer_<vol>.log.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy import fft as sfft, optimize
from scipy.ndimage import distance_transform_edt, binary_dilation, binary_erosion
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL                                   # noqa: E402
from window_metrics import window                                                # noqa: E402
import wedge as WG                                                          # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]; STK = OUT / "stacks"

# ------------------------------------------------------------------ the transfer -----------------------------------
def transfer(k_nm, A, kh_A, kc_A, nyq_A=None, w=0.3):
    """band-pass at spatial frequency k (1/nm): H (zero-frequency transmission A, knee kh_A in 1/A) x raised-cosine
    low-pass (cutoff kc_A in 1/A, relative width w). nyq_A given: normalised to unit PEAK over 0..nyq_A, so the
    fitted levels are 'relative to the best-transmitted frequency' whatever the shape (without it, A and the knee
    trade against the levels' scale once the knee passes the cutoff)."""
    def raw(kA):
        H = A + (1.0 - A) * (1.0 - np.exp(-(kA / kh_A) ** 2))
        lo, hi = kc_A * (1.0 - w), kc_A * (1.0 + w)
        Lp = np.where(kA <= lo, 1.0, np.where(kA >= hi, 0.0, 0.5 * (1.0 + np.cos(np.pi * (np.clip(kA, lo, hi) - lo) / max(hi - lo, 1e-9)))))
        return H * Lp
    T = raw(np.asarray(k_nm, np.float64) / 10.0)
    return T if nyq_A is None else T / max(float(raw(np.linspace(0, nyq_A, 1024)).max()), 1e-12)

KEYS = ("A", "kh_A", "kc_A", "nyq_A", "w")       # the transfer's parameters (w optional, default 0.3: relative width of the cutoff's raised cosine;
                                                 # wider = softer fringes)
def params(prm):
    return {k: float(prm[k]) for k in KEYS if k in prm and prm[k] is not None}

def radial_weight(nmpp, prm):
    """callable for wedge.apply_angular(radial=...): padded FFT shape -> float32 3-D weight T(|k|)"""
    def f(shape):
        kz, ky, kx = [np.fft.fftfreq(n).astype(np.float32) / nmpp for n in shape]
        k = np.sqrt(kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2)
        return transfer(k, **params(prm)).astype(np.float32)
    return f

def apply_transfer(vol, nmpp, prm, pad=16):
    """the transfer alone (no wedge), 3-D radial, mean preserved; for FIB-SEM or checks"""
    v = np.asarray(vol, np.float64); mu = v.mean(); vp = np.pad(v, pad, mode="reflect"); vp -= vp.mean()
    out = np.real(sfft.ifftn(sfft.fftn(vp, workers=-1) * radial_weight(nmpp, prm)(vp.shape), workers=-1))
    return (out[pad:-pad, pad:-pad, pad:-pad] + mu).astype(np.float32)

def describe(prm):
    return (f"A {prm['A']:.3f}, knee {1 / prm['kh_A']:.0f} A, cutoff {1 / prm['kc_A']:.0f} A" + (f", width {prm['w']:.2f}" if prm.get("w") is not None else "")
            + (f" (peak = 1 within {1 / prm['nyq_A']:.0f} A)" if prm.get("nyq_A") else ""))

def spectral_cutoff(real, crop, nmpp, floor_scale, thresh=0.25, p=128):
    """the low-pass cutoff WITHOUT the labels: radial power of the real window minus that of the noise crop (floor-matched),
    both on p x p slice patches (Hann); the cutoff is the finest resolution at which the structure's excess power is still
    `thresh` of the noise power (linear interpolation in log k). Returns dict(kc_A, table)."""
    def patches(vol, p):
        Z, Y, X = vol.shape; out = []
        for z in range(0, Z, max(1, Z // 16)):
            for y in range(0, Y - p + 1, p):
                for x in range(0, X - p + 1, p):
                    out.append(vol[z, y:y + p, x:x + p])
        return np.array(out)
    def radial(v, nb):
        v = np.asarray(v, np.float64); n = v.shape[1:]; h = np.outer(np.hanning(n[0]), np.hanning(n[1])); ps = np.zeros(n)
        for z in range(v.shape[0]):
            ps += np.abs(np.fft.fft2((v[z] - v[z].mean()) * h)) ** 2
        ps /= v.shape[0]; ky, kx = np.meshgrid(np.fft.fftfreq(n[0]), np.fft.fftfreq(n[1]), indexing="ij"); k = np.sqrt(ky ** 2 + kx ** 2)
        e = np.linspace(0, 0.5, nb + 1); b = np.digitize(k.ravel(), e) - 1; ok = (b >= 0) & (b < nb)
        return 0.5 * (e[1:] + e[:-1]), np.bincount(b[ok], ps.ravel()[ok], minlength=nb) / np.maximum(np.bincount(b[ok], minlength=nb), 1) / (h ** 2).mean()
    pc_size = p if min(crop.shape[1:]) >= p else 64
    kr, Pr = radial(patches(real, p), 48); kc_, Pc = radial(patches(crop, pc_size), 48 if pc_size == p else 24)
    if pc_size != p:
        Pc = np.interp(kr, kc_, Pc)
    snr = (Pr - Pc * floor_scale ** 2) / np.maximum(Pc * floor_scale ** 2, 1e-12)
    above = np.where(snr > thresh)[0]; j = int(above.max()) if above.size else 0
    if j + 1 < len(kr) and snr[j] > snr[j + 1]:                          # interpolate the crossing between bin j and j+1
        t = (snr[j] - thresh) / max(snr[j] - snr[j + 1], 1e-12); kcross = kr[j] + t * (kr[j + 1] - kr[j])
    else:
        kcross = kr[j]
    kc_A = float(kcross / (10 * nmpp))
    return dict(kc_A=kc_A, cutoff_A=1 / kc_A, thresh=thresh, resolution_A=(10 * nmpp / np.maximum(kr, 1e-9)).tolist(), snr=snr.tolist())


# ------------------------------------------------------------------ the measurement --------------------------------
def regressors(labels, cfg, nmpp, min_frac=0.002):
    """{name: bool mask}: class indicators (small classes pooled into 'rest') + membrane shells of the classes whose
    config has the membrane element enabled (shell straddling the class boundary, thickness as the renderer)"""
    ids, cnt = np.unique(labels, return_counts=True); frac = {int(i): c / labels.size for i, c in zip(ids, cnt)}
    R = {}; rest = np.zeros(labels.shape, bool)
    for i in ids:
        m = labels == i
        if frac[int(i)] >= min_frac:
            R[f"class {int(i)}"] = m
        else:
            rest |= m
    if rest.any():
        R["rest"] = rest
    for key, cl in cfg.get("classes", {}).items():
        mb = cl.get("membrane") or {}
        if not mb.get("enabled"):
            continue
        i = 0 if key == "background" else int(key)
        if i not in frac:
            continue
        m = labels == i; t_px = max(float(mb.get("thickness_nm", 8.0)) / nmpp, 1.0); ho = int(np.ceil(t_px / 2)); hi = int(np.floor(t_px / 2))
        inner = binary_erosion(m, iterations=hi) if hi > 0 else m
        R[f"membrane of {key}"] = binary_dilation(m, iterations=ho) & ~inner       # shell straddling the boundary, t_px wide
    return R, frac

def profile_index(labels, ids, D, Dfar=None):
    """signed 2-D distance (per slice) to the boundary of every class: inside negative; 1 px bins out to D, then ~8
    geometric bins out to Dfar (the low-frequency loss shows as large bodies fading toward the mean far from their
    boundary, which the near bins cannot see). Returns (flat voxel indices, global bin ids, bin offsets per class,
    counts, bins per class, mean signed distance per bin in px)."""
    Dfar = D if Dfar is None else max(Dfar, D + 1)
    edges = np.r_[np.arange(0, D + 1), np.unique(np.rint(np.geomspace(D + 1, Dfar, 8)).astype(int))].astype(float) if Dfar > D else np.arange(0, D + 1, dtype=float)
    nbh = len(edges) - 1; nb = 2 * nbh
    gidx, gbin, gs, offs = [], [], [], {}; off = 0
    for c in ids:
        m = labels == c
        if not m.any() or m.all():
            continue
        s = np.empty(labels.shape, np.float32)
        for z in range(labels.shape[0]):
            mz = m[z]
            din = distance_transform_edt(mz) if mz.any() else np.zeros(mz.shape); dout = distance_transform_edt(~mz) if (~mz).any() else np.zeros(mz.shape)
            s[z] = np.where(mz, -din, dout)
        s[m] += 0.5; s[~m] -= 0.5                        # boundary between voxel centres: inside voxels at -0.5, -1.5 ...
        a = np.abs(s); b = np.digitize(a.ravel(), edges) - 1; keep = (b >= 0) & (b < nbh)
        idx = np.flatnonzero(keep); bb = b[idx]; inside = s.ravel()[idx] < 0
        gbin.append(np.where(inside, nbh - 1 - bb, nbh + bb) + off); gidx.append(idx); gs.append(s.ravel()[idx]); offs[int(c)] = off; off += nb
    gidx = np.concatenate(gidx); gbin = np.concatenate(gbin); gs = np.concatenate(gs); counts = np.bincount(gbin, minlength=off)
    xpos = np.bincount(gbin, gs, minlength=off) / np.maximum(counts, 1)
    return gidx, gbin, offs, counts, nb, xpos

def bin_profile(img, gidx, gbin, counts):
    s = np.bincount(gbin, np.asarray(img, np.float64).ravel()[gidx], minlength=counts.size)
    return s / np.maximum(counts, 1)

def solve_levels(p_real, P_model, w):
    """weighted least squares p_real ~ sum_r m_r P_model[r]; returns (m, weighted RSS, weighted R^2). No constant column:
    the class indicators partition the window, so their (mean-preserving) filtered sum IS the constant and an offset would
    be collinear; the levels are absolute pre-transfer levels in the real's units."""
    A = P_model.T * w[:, None]; y = p_real * w
    coef, *_ = np.linalg.lstsq(A, y, rcond=None); fit = A @ coef
    rss = float(((y - fit) ** 2).sum()); tss = float(((y - (y * w).sum() / max((w * w).sum(), 1e-12) * w) ** 2).sum())
    return coef, rss, 1.0 - rss / max(tss, 1e-12)

def fit(vol, grid_only=False, D_nm=15.0, from_json=False, near_px=8, use_near=False):
    import pipeline_preview as PP
    t0 = time.time(); s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]; nmpp = float(s["nmpp"]); knyq = 1.0 / (2 * nmpp * 10)
    lines = []
    def log(*a):
        t = " ".join(str(x) for x in a); lines.append(t); print(f"[{time.time() - t0:5.0f}s] {name}: {t}", flush=True)
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); labels = window(RL._read_volume(str(s["labels"])), ws)
    cfg = json.load(open(s["config"]))
    g = PP.geometry(vol); wd = g["wedge"]
    if wd is None:
        raise SystemExit(f"{name}: not a cryo-ET volume (no wedge)")
    R, frac = regressors(labels, cfg, nmpp); names = list(R)
    D = int(np.clip(round(D_nm / nmpp), 6, 24)); ids = [int(i) for i in np.unique(labels) if frac[int(i)] >= 0.002]
    Dfar = int(min(100.0 / nmpp, 0.25 * min(labels.shape[1:]))); gidx, gbin, offs, counts, nb, xpos = profile_index(labels, ids, D, Dfar)
    w = np.sqrt(np.minimum(counts, np.percentile(counts[counts > 0], 90))); w[counts == 0] = 0
    if not use_near:                                       # bins within near_px of the label edge carry the label offset and the
        w[np.abs(xpos) < near_px] = 0                      # labels' own thickness; the far field (fading of large bodies) sets A and the knee
    import class_spectra as CS
    sc = spectral_cutoff(real, CS.load_crop(s).astype(np.float32), nmpp, g["floor_scale"]); kc_fixed = sc["kc_A"]
    p_real = bin_profile(real, gidx, gbin, counts)
    log(f"window {real.shape}, {nmpp} nm/px, Nyquist {20 * nmpp:.0f} A; regressors {names}; profiles of classes {ids} at 1 px bins to {D} px ({D * nmpp:.0f} nm) and coarse bins to {Dfar} px ({Dfar * nmpp:.0f} nm), {int(counts.sum())} voxel-bin entries" + f"; fit on bins beyond {near_px} px" + ("" if use_near else " only") + f"; low-pass cutoff from the real/crop spectrum: {sc['cutoff_A']:.0f} A (excess power {sc['thresh']:.2f} of the noise)")
    filt = lambda v, prm: WG.apply_angular(v, wd["axis"], wd["ac"], wd["aw"], radial=None if prm is None else radial_weight(nmpp, prm))
    # filter bank: the regressors' padded FFTs once (complex64), the wedge grid once; a candidate costs one inverse FFT per regressor
    pw = WG.pad_widths(labels.shape, wd["axis"]); pshape = tuple(n + a + b for n, (a, b) in zip(labels.shape, pw)); psl = tuple(slice(a, n - b) for (a, b), n in zip(pw, pshape))
    Wg = WG.angular_grid(pshape, wd["axis"], wd["ac"], wd["aw"]).astype(np.float32)
    kz_, ky_, kx_ = [np.fft.fftfreq(n).astype(np.float32) / nmpp for n in pshape]; kgrid = np.sqrt(kz_[:, None, None] ** 2 + ky_[None, :, None] ** 2 + kx_[None, None, :] ** 2)
    bank = {}
    for n in names:
        m = R[n].astype(np.float64); mu = m.mean(); bank[n] = (sfft.fftn(np.pad(m - mu, pw, mode="reflect"), workers=-1).astype(np.complex64), mu)
    log(f"filter bank: {len(names)} regressors on the padded grid {pshape} ({sum(b[0].nbytes for b in bank.values()) / 1e9:.1f} GB)")
    def model_profiles(prm):
        W = Wg if prm is None else Wg * transfer(kgrid, **params(prm)).astype(np.float32)
        return np.array([bin_profile(np.real(sfft.ifftn(bank[n][0] * W, workers=-1))[psl] + bank[n][1], gidx, gbin, counts) for n in names])
    def cost(prm):
        m, rss, r2 = solve_levels(p_real, model_profiles(prm), w); return rss, r2, m
    rss0, r20, m0 = cost(None); log(f"baseline (soft wedge, no transfer): weighted R^2 {r20:.4f}")
    AA = [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]; KH = [1 / a for a in (400.0, 280.0, 200.0, 140.0, 100.0, 70.0)]
    KC = [kc_fixed]                                        # the cutoff is measured on the spectrum, not fitted
    if from_json:                                        # --from-json: the transfer of the saved record, levels and panel redone
        prev = json.load(open(OUT / f"transfer_{vol}.json")); prm = params(prev["transfer"]); grid = prev["grid"]
        log(f"transfer from the saved record: {describe(prm)}")
    else:
        g3 = np.full((len(AA), len(KH), len(KC)), np.nan); best = (np.inf, None)
        for i, A in enumerate(AA):
            for j, kh in enumerate(KH):
                for l, kc in enumerate(KC):
                    rss, r2, _ = cost(dict(A=A, kh_A=kh, kc_A=kc, nyq_A=knyq)); g3[i, j, l] = r2
                    if rss < best[0]:
                        best = (rss, dict(A=A, kh_A=kh, kc_A=kc, nyq_A=knyq))
            log(f"grid A {A:4.2f}: best R^2 {np.nanmax(g3[i]):.4f} at knee {1 / KH[int(np.nanargmax(g3[i]) // len(KC))]:.0f} A, cutoff {1 / KC[int(np.nanargmax(g3[i]) % len(KC))]:.0f} A")
        prm = dict(best[1]); log(f"grid best: {describe(prm)} (R^2 {np.nanmax(g3):.4f} vs baseline {r20:.4f})")
        grid = dict(A=AA, kh_A=KH, kc_A=KC, r2=g3.tolist())
        if not grid_only:
            def unpack(x):
                return dict(A=float(1.0 / (1.0 + np.exp(-x[0]))), kh_A=float(np.clip(np.exp(x[1]), 1 / 2000.0, 2 * knyq)), kc_A=kc_fixed, nyq_A=knyq)
            x0 = [np.log(prm["A"] / (1 - prm["A"])) if prm["A"] < 1 else 6.0, np.log(prm["kh_A"])]
            res = optimize.minimize(lambda x: cost(unpack(x))[0], x0, method="Nelder-Mead", options=dict(maxfev=90, xatol=0.02, fatol=1e-6))
            prm = unpack(res.x); log(f"refined ({res.nfev} evaluations): {describe(prm)}")
    rss, r2, m = cost(prm); log(f"final weighted R^2 {r2:.4f} (baseline {r20:.4f}); levels: " + ", ".join(f"{n} {v:+.4g}" for n, v in zip(names, m)))
    Pm = model_profiles(prm); P0m = model_profiles(None)
    model = sum(mi * filt(R[n].astype(np.float32), prm) for mi, n in zip(m, names))
    model0 = sum(mi * filt(R[n].astype(np.float32), None) for mi, n in zip(m0, names))
    out = dict(volume=vol, display_name=name, nm_per_px=nmpp, D_px=D, Dfar_px=Dfar, near_px=(0 if use_near else near_px), spectral_cutoff=sc, regressors=names, class_fraction=frac, transfer=prm, nyquist_A=20 * nmpp,
               r2=r2, r2_baseline=r20, levels={n: float(v) for n, v in zip(names, m)}, levels_baseline={n: float(v) for n, v in zip(names, m0)}, grid=grid,
               profiles=dict(bins=nb, offsets=offs, x_nm=(xpos * nmpp).tolist(), counts=counts.tolist(), real=p_real.tolist(), model=(m @ Pm).tolist(), baseline=(m0 @ P0m).tolist()),
               seconds=time.time() - t0)
    json.dump(out, open(OUT / f"transfer_{vol}.json", "w"), indent=1); (OUT / "logs" / f"transfer_{vol}.log").write_text("\n".join(lines) + "\n")
    panel(vol, out, real, labels, model, model0, ids, offs, nb, D, nmpp); log(f"done -> results/transfer_{vol}.json, results/panels/transfer_{vol}.png")
    return out

def panel(vol, out, real, labels, model, model0, ids, offs, nb, D, nmpp):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    name = out["display_name"]; prm = out["transfer"]; counts = np.array(out["profiles"]["counts"]); pr = np.array(out["profiles"]["real"]); pm = np.array(out["profiles"]["model"]); pb = np.array(out["profiles"]["baseline"])
    top = sorted(ids, key=lambda c: -counts[offs[c]:offs[c] + nb].sum())[:4]
    fig, ax = plt.subplots(3, 4, figsize=(20, 14)); ax = ax.ravel()
    kA = np.linspace(0, 1 / (2 * nmpp * 10), 400); T = transfer(kA * 10, **params(prm))
    ax[0].plot(kA, T, "r"); ax[0].axhline(0, color="0.6", lw=0.5); ax[0].set_ylim(-0.05, 1.1)
    ax[0].set_xlabel("spatial frequency (1/A)"); ax[0].set_title(f"{name}: measured transfer  {describe(prm)}\nNyquist {out['nyquist_A']:.0f} A; R^2 {out['r2']:.3f} vs wedge-only {out['r2_baseline']:.3f}", fontsize=9)
    tk = [k for k in (1 / 200, 1 / 100, 1 / 60, 1 / 40, 1 / 30, 1 / 20, 1 / 15) if k <= kA[-1]]; ax2 = ax[0].twiny(); ax2.set_xlim(ax[0].get_xlim()); ax2.set_xticks(tk); ax2.set_xticklabels([f"{1 / k:.0f}" for k in tk], fontsize=7); ax2.set_xlabel("resolution (A)", fontsize=8)
    X = np.array(out["profiles"]["x_nm"]); lin = D * nmpp; ok = counts > 0            # empty bins (small objects have no far-inside voxels) are not drawn
    def prof(a, c, legend):
        sl = slice(offs[c], offs[c] + nb); k = ok[sl]; x = X[sl][k]
        a.plot(x, pr[sl][k], "k.-", ms=3, label="real"); a.plot(x, pm[sl][k], "r", label="fit with transfer"); a.plot(x, pb[sl][k], "0.6", ls="--", label="fit wedge only")
        a.set_xscale("symlog", linthresh=lin, linscale=1.5); a.axvline(0, color="0.8", lw=0.5); a.set_title(f"profile across the boundary of class {c} (inside < 0)", fontsize=9); a.set_xlabel("nm")
        if out.get("near_px"):
            a.axvspan(-out["near_px"] * nmpp, out["near_px"] * nmpp, color="0.92", zorder=0)
        if legend:
            a.legend(fontsize=8)
    for a, c in zip(ax[1:4], top[:3]):
        prof(a, c, True)
    def radial_ps(v):
        v = np.asarray(v, np.float64); n = v.shape[1:]; h = np.outer(np.hanning(n[0]), np.hanning(n[1]))
        ps = np.zeros(n)
        for z in range(0, v.shape[0], max(1, v.shape[0] // 24)):
            ps += np.abs(np.fft.fft2((v[z] - v[z].mean()) * h)) ** 2
        ky, kx = np.meshgrid(np.fft.fftfreq(n[0]), np.fft.fftfreq(n[1]), indexing="ij"); k = np.sqrt(ky ** 2 + kx ** 2)
        e = np.linspace(0, 0.5, 41); b = np.digitize(k.ravel(), e) - 1; okb = (b >= 0) & (b < 40)
        return 0.5 * (e[1:] + e[:-1]) / nmpp / 10, np.bincount(b[okb], ps.ravel()[okb], minlength=40) / np.maximum(np.bincount(b[okb], minlength=40), 1)
    kk, Pr = radial_ps(real); _, Pm_ = radial_ps(model); _, Pb_ = radial_ps(model0)
    a = ax[4]; a.semilogy(kk, Pr, "k", label="real"); a.semilogy(kk, Pm_, "r", label="model with transfer"); a.semilogy(kk, Pb_, "0.6", ls="--", label="model wedge only"); a.axvline(out["spectral_cutoff"]["kc_A"], color="r", lw=0.6, ls=":", label="cutoff (real/crop excess)"); a.set_xlabel("1/A"); a.set_title("radial power (slices, Hann); real includes the noise", fontsize=9); a.legend(fontsize=8)
    sc = out["spectral_cutoff"]; a2 = a.twinx(); rr = np.array(sc["resolution_A"]); kk2 = 1 / np.maximum(rr, 1e-9); a2.plot(kk2, sc["snr"], "b", lw=0.8); a2.axhline(sc["thresh"], color="b", lw=0.4, ls=":"); a2.set_ylim(-0.2, max(2.0, min(10.0, float(np.nanmax(sc["snr"][2:]))))); a2.set_ylabel("real excess / noise power", color="b", fontsize=8)
    a = ax[5]; gr = np.array(out["grid"]["r2"])[:, :, 0]; im = a.imshow(gr, aspect="auto", origin="lower", cmap="viridis")
    a.set_xticks(range(len(out["grid"]["kh_A"]))); a.set_xticklabels([f"{1 / k:.0f}" for k in out["grid"]["kh_A"]], fontsize=7); a.set_yticks(range(len(out["grid"]["A"]))); a.set_yticklabels([f"{v:g}" for v in out["grid"]["A"]], fontsize=7)
    a.set_xlabel("high-pass knee (A)"); a.set_ylabel("zero-frequency transmission A"); a.set_title(f"grid: weighted R^2 (cutoff fixed at {out['spectral_cutoff']['cutoff_A']:.0f} A from the spectrum)", fontsize=9); plt.colorbar(im, ax=a, fraction=0.04)
    if len(top) > 3:
        prof(ax[6], top[3], False)
    else:
        ax[6].axis("off")
    lv = out["levels"]; lb = out["levels_baseline"]; a = ax[7]; a.axis("off")
    a.text(0, 1, "fitted pre-transfer levels (real units)\n" + "\n".join(f"{n:>22s}: {lv[n]:+9.4g}   (wedge-only fit {lb[n]:+9.4g})" for n in out["regressors"]), va="top", family="monospace", fontsize=8, transform=a.transAxes)
    # bottom row: the slice and 240 px crop with the most label boundaries (the window centre can be a single class)
    edges = np.zeros(labels.shape, np.int32); edges[:, 1:, :] += (labels[:, 1:, :] != labels[:, :-1, :]); edges[:, :, 1:] += (labels[:, :, 1:] != labels[:, :, :-1])
    z = int(np.argmax(edges.sum((1, 2)))); h = min(120, real.shape[1] // 2, real.shape[2] // 2); best = None
    for y0 in range(0, real.shape[1] - 2 * h + 1, max(1, (real.shape[1] - 2 * h) // 6 or 1)):
        for x0 in range(0, real.shape[2] - 2 * h + 1, max(1, (real.shape[2] - 2 * h) // 6 or 1)):
            sc = edges[z, y0:y0 + 2 * h, x0:x0 + 2 * h].sum() * len(np.unique(labels[z, y0:y0 + 2 * h, x0:x0 + 2 * h]))
            if best is None or sc > best[0]:
                best = (sc, y0, x0)
    cy, cx = best[1] + h, best[2] + h; sl2 = (z, slice(cy - h, cy + h), slice(cx - h, cx + h))
    lo, hi = np.percentile(real[sl2], [0.5, 99.5])
    def show(a, img, title, lo=lo, hi=hi):
        a.imshow(img, cmap="gray", vmin=lo, vmax=hi); a.set_title(title, fontsize=9); a.axis("off")
    show(ax[8], real[sl2], f"real, slice {z}, crop at y {cy - h} x {cx - h}"); show(ax[9], model[sl2], "fit model WITH transfer (masks x fitted levels, not a render)"); show(ax[10], model0[sl2], "fit model wedge only (masks x fitted levels, not a render)")
    ax[11].imshow(labels[sl2], cmap="tab20", interpolation="nearest"); ax[11].set_title("labels", fontsize=9); ax[11].axis("off")
    fig.suptitle(f"{name} ({vol}): contrast transfer measured on the real at the class boundaries (contrast_transfer.py, {time.strftime('%Y-%m-%d')})", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "panels" / f"transfer_{vol}.png", dpi=110); plt.close(fig)

def write_config(vol, tag="C"):
    """results/stacks/<vol>/<tag>_config.json: the volume's config with the class intensities set to the fitted pre-transfer
    levels of results/transfer_<vol>.json (class regressors only; membrane elements and objects untouched), the transfer
    (the fit) stored under "transfer", psf_sigma 0. A starting point for the tuner and for `build_clean --calib none --config`."""
    s = VR.spec(vol); d = json.load(open(OUT / f"transfer_{vol}.json")); cfg = json.load(open(s["config"]))
    lv = d["levels"]; done = {}
    for key, cl in cfg["classes"].items():
        name = f"class {0 if key == 'background' else int(key)}"
        if name in lv:
            cl["intensity"] = float(lv[name]); done[key] = round(float(lv[name]), 2)
    # classes the label volume has but the config does not:
    # added with the fitted level, no elements, so the tuner shows them and the build does not fall back to the measured mean
    tmpl = next(iter(cfg["classes"].values()))
    for name, v in lv.items():
        if not name.startswith("class "):
            continue
        cid = int(name.split()[1]); key = "background" if cid == 0 else str(cid)
        if key not in cfg["classes"]:
            cl = json.loads(json.dumps(tmpl)); cl["intensity"] = float(v); cl["objects"] = []
            cl["membrane"] = dict(cl.get("membrane") or {}, enabled=False); cl["smooth"] = dict(cl.get("smooth") or {}, enabled=False)
            cfg["classes"][key] = cl; done[key] = round(float(v), 2)
    tr = params(d["transfer"]); src = f"transfer_{vol}.json"
    cfg["transfer"] = params(tr); cfg["psf_sigma"] = 0.0
    cfg.setdefault("provenance", {}); cfg["provenance"] = dict(cfg["provenance"], contrast_transfer=f"levels from transfer_{vol}.json, transfer from {src} ({time.strftime('%Y-%m-%d')}): {describe(tr)}") if isinstance(cfg["provenance"], dict) else cfg["provenance"]
    out = STK / vol / f"{tag}_config.json"; out.parent.mkdir(parents=True, exist_ok=True); json.dump(cfg, open(out, "w"), indent=1)
    print(f"{VR.NAME[vol]}: {out} intensities {done}; transfer {describe(tr)} ({src}); psf 0"); return out


if __name__ == "__main__":
    a = sys.argv[1:]; go = "--grid-only" in a; fj = "--from-json" in a; un = "--near" in a; wc = "--write-config" in a
    vols = [x for x in a if not x.startswith("--")]
    for v in vols:
        write_config(v) if wc else fit(v, grid_only=go, from_json=fj, use_near=un)
