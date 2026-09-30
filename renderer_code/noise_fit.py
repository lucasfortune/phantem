"""Server-side noise fitting from a clean background crop — the workbench's claim-1 half.

Given a background crop STACK instead of a noise .json, this fits the full noise model
(spectrum + banding + axial), runs the C1 cleanliness checks on the crop, and caches the result
as a sidecar `<crop>.noisefit.json` so the fit runs once per crop file.

**Budget.** The interactive fit uses a REDUCED multi-start (6 starts, maxiter 500): measured on
a claim-1 crop, 154 s and loss 0.0508 against the production fit's 1133 s and 0.0449 -- 7x
faster for ~13 % worse loss, a trade the waiting user owns. The sidecar records which budget
produced it (`budget: "fast"`), and a production-fit JSON pasted into the noise field always
wins over fitting.

**C1 checks** (both absolute, both validated in the claim-1/2 studies):

  static    std of the Gaussian-smoothed temporal-mean image, crop vs the fitted model's own
            renders (same shape, same statistic -- measured, not derived). The claim-1 study's
            hidden-structure case (s6-6) sat at 2.1-2.5x its clean anchors on exactly this
            number, and z-mean screening is the study's stated guard for static contamination.
  marginal  skew / excess kurtosis of the crop. The model is Gaussian by construction, and the
            claim-1 fidelity study measured clean-pair moment mismatches <= 0.06 while
            contaminated crops reached ~1 -- heavy tails in a "background" crop are structure.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.stats import kurtosis, skew

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import noise_metrics as M                                             # noqa: E402
import spectral_noise as SN                                           # noqa: E402
from fit_axial import fit_zcorr                                       # noqa: E402
from fit_banding import fit_band                                      # noqa: E402

FAST_STARTS = [(a0, t0, -0.3) for a0 in (-2.0, 0.0, 2.0) for t0 in (0.0, 90.0)]
FAST_MAXITER = 500
ROBUST_MIN_Z = 32          # difference path needs a lag beyond ALL axial persistence
ROBUST_MAX_D = 32
PLATEAU_TOL = 0.10         # |P_diff(D)/P_diff(D/2) - 1| beyond this -> not decayed, warn
ZC_LAGS = (1, 2, 3, 4, 6, 8, 12)
ZC2_MIN = 0.02             # v4 short-range weight below this -> pure v3 (zc2_amp = 0)
ZC2_MAX_A2 = 0.6           # cap on the short component's VARIANCE share
STATIC_SMOOTH = 8          # sigma of the z-mean smoothing, in px
STATIC_WARN = 2.0          # crop/model smoothed-z-mean std ratio that warns
MOMENT_WARN = 0.5          # |skew| or |excess kurtosis| that warns
CACHE_SUFFIX = ".noisefit.json"


def _c1_checks(crop, model, gen_shape=None):
    """Absolute crop-cleanliness checks against the crop's OWN fitted model."""
    Z, Y, X = crop.shape
    g = SN.spectral_noise((Z, Y, X) if gen_shape is None else gen_shape, seed=17,
                          zc_amp=model["zc"]["zc_amp"], zc_lz=model["zc"]["zc_lz"],
                          **model["band"], **model["params"]) * model["sd"]

    def static_std(v):
        zm = v.mean(axis=0)
        return float(ndimage.gaussian_filter(zm - zm.mean(), STATIC_SMOOTH).std())

    s_crop, s_model = static_std(crop), static_std(g)
    ratio = s_crop / max(s_model, 1e-12)
    sk = float(skew(crop.ravel()))
    ku = float(kurtosis(crop.ravel()))
    warnings = []
    if ratio >= STATIC_WARN:
        warnings.append(f"static structure: the crop's smoothed z-mean carries {ratio:.1f}x the "
                        f"fitted model's -- the region is probably not clean (screen crops on "
                        f"their z-mean); pick a cleaner region")
    if max(abs(sk), abs(ku)) >= MOMENT_WARN:
        warnings.append(f"non-Gaussian marginal (skew {sk:+.2f}, excess kurtosis {ku:+.2f}) -- "
                        f"heavy tails in a background crop are structure")
    return dict(static_ratio=round(ratio, 3), skew=round(sk, 4), exkurt=round(ku, 4),
                warnings=warnings, clean=not warnings)


PATCH = 48          # robust-statistics patch size; k-resolution 1/48 ~ the fit band's floor


def _diff_stack(vol, lag):
    return vol if lag == 0 else (vol[:-lag] - vol[lag:]) / np.sqrt(2.0)


def _patch_periodograms(v, P=PATCH):
    """Hann-windowed periodograms of half-overlapping P^2 patches, all planes pooled."""
    v = v[:: max(1, len(v) // 12)]
    win = np.outer(np.hanning(P), np.hanning(P))
    wnorm = float((win ** 2).mean())
    out = []
    for s in v:
        for py in range(0, s.shape[0] - P + 1, P // 2):
            for px in range(0, s.shape[1] - P + 1, P // 2):
                w = s[py:py + P, px:px + P]
                out.append(np.abs(np.fft.fft2((w - w.mean()) * win)) ** 2 / wnorm)
    return np.stack(out)


def _median_psd(v, P=PATCH):
    """(median 2-D PSD, robust/mean power ratio) of a stack -- the DOUBLE-ROBUST spectrum.

    ⛔ **Why the median, measured on the real native region (2026-08-23).** The difference
    stack cancels STATIC content exactly, but a compact 3-D structure (a dot spanning a few
    slices) is not static over the large lag -- it survives the difference at both ends. The
    feasibility experiment missed this because its synthetic dots were z-constant; the visual
    check on real data showed the surviving dots, and the mean-of-patches spectrum measured
    +14.8 % power at k 0.03-0.08 (+8.5 % mid, +4.4 % on sd) over the median-of-patches.
    Compact structures are a sparse MINORITY in patch space, so the per-frequency median across
    patches rejects them; the chi^2_2 median bias is corrected by 1/ln 2.
    """
    pats = _patch_periodograms(v, P)
    med = np.median(pats, axis=0) / np.log(2.0)
    med[0, 0] = 0.0
    ratio = float(med.sum() / max(pats.mean(axis=0).sum(), 1e-12))
    return med, min(ratio, 1.0)


def _band_power(vol, lag, bands, P=PATCH):
    """ROBUST per-band power of slice differences at `lag`: median across patches of per-patch
    band means. ⛔ Not the plain mean, for the axial fit's sake as much as the spectrum's: a
    compact dot OVERLAPS ITSELF at small lags (it cancels in a lag-1 difference but survives at
    lag 32), so structure leaks into the lag RATIOS as fake axial correlation -- the median
    keeps the ratios on the noise. Band sums over many bins need no chi^2 median correction."""
    pats = _patch_periodograms(_diff_stack(vol, lag), P)
    ky = np.fft.fftfreq(P)[:, None]
    kx = np.fft.fftfreq(P)[None, :]
    kr = np.hypot(kx, ky)
    out = np.zeros(len(bands))
    for i, (lo, hi) in enumerate(bands):
        m = (kr >= lo) & (kr < hi)
        if m.any():
            out[i] = float(np.median(pats[:, m].mean(axis=1)))
    return out


def _fit_axial_ratios(crop, D, p_D, bands):
    """The v4 axial solve from per-band difference-power lag ratios -> the `zc` dict.
    Split out of `_fit_robust` (2026-09-29) so the axial term can be re-solved alone; the
    spectral fit does not depend on it."""
    import fit_axial as FA
    # axial: per-band lag ratios -> w(k)^2 g(d); shared-length grid, then the w(k) curve fit
    lags = [d for d in ZC_LAGS if d <= D // 2]
    y = np.zeros((len(bands), len(lags)))
    for j, d in enumerate(lags):
        p_d = _band_power(crop, d, bands)
        y[:, j] = np.clip(1.0 - p_d / np.maximum(p_D, 1e-12), 0.0, 1.0)
    # v4 two-component solve: y(k, d) = A1(k) g1(d) + A2 g2(d), with g1 the slow Gaussian
    # (the v2/v3 kernel) and g2 a SHORT-range Gaussian with a k-UNIFORM weight A2. Composition
    # matches the generator's sequential mix: A1 = (1 - a2^2) w(k)^2, A2 = a2^2 (see the v4
    # note in spectral_noise). A2 < ZC2_MIN falls back to the pure v3 solve (zc2_amp = 0).
    dv = np.array(lags, float)
    best = None
    for lz in np.geomspace(0.5, 20.0, 40):
        g1 = SN.axial_kernel_acf(dv, lz)      # the SAMPLED kernel the generators apply
        for lz2 in np.r_[0.0, np.geomspace(0.3, 2.5, 13)]:
            if lz2 >= lz:
                continue
            g2 = SN.axial_kernel_acf(dv, lz2) if lz2 > 0 else np.zeros_like(dv)
            A2 = 0.0
            for _ in range(8):
                A1 = np.clip(((y - A2 * g2) * g1).sum(axis=1)
                             / max((g1 * g1).sum(), 1e-12), 0.0, 1.0)
                if lz2 > 0:
                    A2 = float(np.clip(((y - A1[:, None] * g1[None, :]) * g2).sum()
                                       / max(len(bands) * (g2 * g2).sum(), 1e-12),
                                       0.0, ZC2_MAX_A2))
            sse = float(((y - A1[:, None] * g1[None, :] - A2 * g2[None, :]) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, float(lz), float(lz2), A1, A2)
    _, zc_lz, zc2_lz, A1, A2 = best
    if A2 < ZC2_MIN:
        zc2 = dict(zc2_amp=0.0, zc2_lz=0.75)
        w2 = A1
    else:
        zc2 = dict(zc2_amp=float(np.sqrt(A2)), zc2_lz=float(zc2_lz))
        w2 = np.clip(A1 / max(1.0 - A2, 1e-9), 0.0, 1.0)
    ks = np.array([0.5 * (lo + hi) for lo, hi in bands])
    wk = FA._fit_wk_curve(ks, np.sqrt(w2))
    if wk["uniform"]:
        zc = dict(zc_amp=float(np.clip(wk["amp"], 0, 1)), zc_lz=zc_lz, zc_kc=0.0, zc_m=4.0,
                  **zc2)
    else:
        zc = dict(zc_amp=float(np.clip(wk["amp"], 0, 1)), zc_lz=zc_lz,
                  zc_kc=float(wk["zc_kc"]), zc_m=float(wk["zc_m"]), **zc2)
    return zc


def _fit_robust(crop, fast):
    """The difference-spectrum fit: static structure cancels EXACTLY, so the region needs no
    cleanliness at all -- only z-extent.

    ⛔ **Why this exists, measured (feasibility experiment, 2026-08-23).** 60 static dark dots at
    0.58x the noise sd poisoned the direct estimate by +2.17 log2 at low k and pushed the sd
    from 1.60 to 1.85; the lag-24 difference estimate recovered the spectrum to a mean 0.019
    log2 and the sd to 1.601. Structures in these volumes are STATIC across z while the noise is
    dynamic, so (x_z - x_{z+D}) / sqrt(2) at a lag D beyond all axial persistence has exactly
    the noise's statistics -- the same static/dynamic split the claim-2 boundary analysis and
    `fit_axial`'s floor are built on.

    The spectrum, anisotropy and banding are fitted on the difference stack; the axial term
    comes from the per-band lag ratios P_d(k, d) / P_d(k, D) = 1 - w(k)^2 g(d), solved with a
    shared-length grid and `fit_axial._fit_wk_curve`'s uniform-refusal gates.

    ⚠️ **The plateau is CHECKED, not assumed**: if P_d(D) still differs from P_d(D/2) by more
    than 10 % in some band, the axial correlation has not decayed inside the available lags and
    the fit is flagged -- the sd and spectrum are then lower-bound estimates, reported as such.
    ⚠️ Noise skew/kurtosis are NOT recoverable from differences (they symmetrise); the model is
    Gaussian by construction, and the raw-region moments are reported as structure-load
    diagnostics instead.
    """
    import fit_axial as FA
    Z = crop.shape[0]
    D = min(ROBUST_MAX_D, Z // 2)
    diff = (crop[:-D] - crop[D:]) / np.sqrt(2.0)
    bands = list(FA.K_BANDS)
    p_D = _band_power(crop, D, bands)
    p_half = _band_power(crop, max(D // 2, 1), bands)
    plateau = np.abs(p_D / np.maximum(p_half, 1e-12) - 1.0)
    warnings = []
    if float(plateau.max()) > PLATEAU_TOL:
        warnings.append(f"axial correlation has not decayed inside the available lags "
                        f"(P_diff(D={D}) vs P_diff(D/2) differs by "
                        f"{100 * float(plateau.max()):.0f}% in a band) -- spectrum and sd are "
                        f"LOWER-BOUND estimates; a deeper stack would fix this")
    tgt = M.describe(diff)
    x, loss = SN.fit(tgt, verbose=False,
                     starts=FAST_STARTS if fast else None,
                     maxiter=FAST_MAXITER if fast else 1200)
    prm = SN._unpack(x)
    band = fit_band(diff, prm, seed=7)

    zc = _fit_axial_ratios(crop, D, p_D, bands)
    model = dict(params={k: float(v) for k, v in prm.items()},
                 band={k: (float(v) if not isinstance(v, str) else v)
                       for k, v in band.items()
                       if k in ("band_amp", "band_ax", "band_lz", "band_axis")},
                 zc=zc, sd=float(tgt["sd"]))
    # structure-load diagnostics on the RAW region (informational -- cancelled by the estimator)
    from scipy.stats import kurtosis as _k, skew as _s
    zm = crop.mean(axis=0)
    g_stat = SN.spectral_noise(crop.shape, seed=17, **zc, **model["band"],
                               **model["params"]) * model["sd"]
    zg = g_stat.mean(axis=0)
    sr = float(ndimage.gaussian_filter(zm - zm.mean(), STATIC_SMOOTH).std()
               / max(ndimage.gaussian_filter(zg - zg.mean(), STATIC_SMOOTH).std(), 1e-12))
    c1 = dict(static_ratio=round(sr, 3), skew=round(float(_s(crop.ravel())), 4),
              exkurt=round(float(_k(crop.ravel())), 4), warnings=warnings,
              clean=not warnings, mode="robust",
              note="difference-spectrum fit: static structure cancels exactly, so the "
                   "static/moment numbers describe the REGION's structure load, not a fit "
                   "contamination; `clean` reflects only the plateau/extent checks")
    return model, float(loss), zc, c1, dict(lag_D=int(D),
                                            plateau_max=round(float(plateau.max()), 3))


def fit_noise_from_crop(path, fast=True, use_cache=True, robust=None) -> dict:
    """Fit {params, band, zc, sd} from a background-crop stack, with the C1 report.

    `robust=None` picks the path: the DIFFERENCE-SPECTRUM fit (`_fit_robust`) whenever the stack
    is deep enough (Z >= ROBUST_MIN_Z) -- it needs no cleanliness at all -- else the classic
    direct fit, which requires a genuinely clean crop and gets the full C1 verdict. Pass
    robust=True/False to override.

    The sidecar cache `<crop>.noisefit.json` is reused when it is newer than the crop file, so
    re-opening a source is instant; delete the sidecar (or pass use_cache=False) to refit.
    """
    p = Path(path)
    side = p.with_name(p.name + CACHE_SUFFIX)
    if use_cache and side.exists() and side.stat().st_mtime >= p.stat().st_mtime:
        d = json.loads(side.read_text())
        d["cached"] = True
        return d
    # local import: render_layers imports THIS module lazily, and this import is circular-safe
    # only at call time
    import render_layers as RL
    crop = RL._read_volume(str(p)).astype(np.float64)
    Z = crop.shape[0]
    note = None
    if robust is None:
        robust = Z >= ROBUST_MIN_Z
    elif robust and Z < ROBUST_MIN_Z:
        robust = False
        note = (f"robust fit requested but the stack has only {Z} planes "
                f"(needs >= {ROBUST_MIN_Z}) -- fell back to the classic direct fit")
    t0 = time.time()
    if robust:
        model, loss, zcd, c1, extra = _fit_robust(crop, fast)
        out = dict(**model, loss=loss, budget="fast" if fast else "production",
                   fitted_from=p.name, fit_seconds=round(time.time() - t0, 1),
                   crop_shape=[int(v) for v in crop.shape], mode="robust",
                   zc_state="diff-ratio", c1=c1, cached=False, **extra)
    else:
        tgt = M.describe(crop)
        x, loss = SN.fit(tgt, verbose=False,
                         starts=FAST_STARTS if fast else None,
                         maxiter=FAST_MAXITER if fast else 1200)
        prm = SN._unpack(x)
        band = fit_band(crop, prm, seed=7)
        zc = fit_zcorr(crop)
        model = dict(params={k: float(v) for k, v in prm.items()},
                     band={k: (float(v) if not isinstance(v, str) else v)
                           for k, v in band.items()
                           if k in ("band_amp", "band_ax", "band_lz", "band_axis")},
                     zc=dict(zc_amp=float(zc["zc_amp"]), zc_lz=float(zc["zc_lz"]),
                             zc_kc=float(zc.get("zc_kc", 0.0)),
                             zc_m=float(zc.get("zc_m", 4.0))),
                     sd=float(tgt["sd"]))
        c1 = _c1_checks(crop, model)
        if note:
            c1["warnings"] = [note] + list(c1.get("warnings") or [])
            c1["clean"] = False
        out = dict(**model, loss=float(loss), budget="fast" if fast else "production",
                   fitted_from=p.name, fit_seconds=round(time.time() - t0, 1),
                   crop_shape=[int(v) for v in crop.shape], mode="classic",
                   zc_state=zc["measure"]["state"], c1=c1, cached=False)
    side.write_text(json.dumps(out, indent=1))
    return out


# =============================================================================================
def _selftest():                                                      # pragma: no cover
    """The difference-spectrum fit must recover a model it was not told, THROUGH contamination
    the classic fit provably cannot survive."""
    import tempfile
    import tifffile
    global FAST_STARTS, FAST_MAXITER
    failed = []

    def check(name, ok, detail=""):
        if not ok:
            failed.append(name)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:56s} {detail}")

    FAST_STARTS = [(0.0, 0.0, -0.3), (2.0, 0.0, -0.3)]   # test budget -- plumbing, not quality
    FAST_MAXITER = 150
    prm = dict(a=-0.8, kc=0.27, b=3.0, B=1.6, theta=0.0, p=2.0, white=2.0)
    truth = SN.spectral_noise((48, 128, 128), seed=42, zc_amp=0.9, zc_lz=3.0,
                              zc_kc=0.15, zc_m=2.0, **prm) * 1.6
    rng = np.random.default_rng(7)
    dots = np.zeros((128, 128), np.float32)
    yy, xx = np.mgrid[0:128, 0:128]
    for _ in range(60):
        cy, cx, rr = rng.uniform(4, 124), rng.uniform(4, 124), rng.uniform(1.5, 4)
        dots -= 3.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rr * rr)).astype(np.float32)
    dirty = (truth + dots[None]).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "dirty.tif"
        tifffile.imwrite(cp, dirty)

        print("[1] ROBUST RECOVERY -- through 60 static dots at 0.58x the noise sd")
        r = fit_noise_from_crop(cp, use_cache=False, robust=True)
        check("sd recovered through contamination", abs(r["sd"] - 1.6) < 0.1,
              f"sd {r['sd']:.3f} vs true 1.600")
        check("k-dependent axial term detected",
              r["zc"]["zc_kc"] > 0 and 0.05 <= r["zc"]["zc_kc"] <= 0.4
              and 0.7 <= r["zc"]["zc_amp"] <= 1.0,
              f"zc {r['zc']}")
        check("robust mode reported with plateau verified",
              r["mode"] == "robust" and r["c1"]["clean"],
              f"c1 {r['c1']['warnings'] or 'clean'}")
        check("structure load still visible as a diagnostic", r["c1"]["static_ratio"] > 2.0,
              f"static ratio {r['c1']['static_ratio']}x (informational)")

        print("[2] CONTROL -- the classic path is poisoned by the same crop")
        rc = fit_noise_from_crop(cp, use_cache=False, robust=False)
        check("classic sd is inflated (so [1] verifies something)", rc["sd"] > 1.7,
              f"classic sd {rc['sd']:.3f} vs robust {r['sd']:.3f}")
        check("...and classic C1 flags the crop", not rc["c1"]["clean"])

        print("[3] THIN STACK -- robust refuses and says so")
        cp2 = Path(td) / "thin.tif"
        tifffile.imwrite(cp2, dirty[:16])
        rt = fit_noise_from_crop(cp2, use_cache=False, robust=True)
        check("falls back to classic with the reason recorded",
              rt["mode"] == "classic" and any("fell back" in w for w in rt["c1"]["warnings"]),
              f"mode {rt['mode']}")

        print("[1b] v4 RECOVERY -- the short-range axial component round-trips")
        sharp = SN.spectral_noise((48, 128, 128), seed=44, zc_amp=0.8, zc_lz=4.0,
                                  zc_kc=0.15, zc_m=2.0, zc2_amp=0.55, zc2_lz=0.75,
                                  **prm) * 1.6
        cp4 = Path(td) / "sharp.tif"
        tifffile.imwrite(cp4, (sharp + dots[None]).astype(np.float32))
        r4 = fit_noise_from_crop(cp4, use_cache=False, robust=True)
        check("zc2 detected through contamination",
              0.35 <= r4["zc"].get("zc2_amp", 0.0) <= 0.75
              and r4["zc"].get("zc2_lz", 9) <= 1.5, f"zc2 {r4['zc']}")
        check("...while the slow term survives alongside it",
              0.6 <= r4["zc"]["zc_amp"] <= 1.0, f"zc_amp {r4['zc']['zc_amp']:.2f}")
        check("...and a v3-only crop yields zc2_amp = 0 (no phantom component)",
              r["zc"].get("zc2_amp", 0.0) == 0.0, f"zc2_amp {r['zc'].get('zc2_amp')}")

        print("[4] PLATEAU GUARD -- undecayed axial correlation is flagged, not hidden")
        # ⚠️ zc_lz=8, deliberately not larger: at lz=20 in a 48-deep stack the wrap-mode
        # smoothing makes the correlated component effectively STATIC, differences cancel it
        # legitimately, and the plateau is genuinely flat -- the first version of this control
        # used lz=20 and blamed the guard for its own construction.
        slow = SN.spectral_noise((48, 128, 128), seed=43, zc_amp=0.95, zc_lz=8.0,
                                 **prm) * 1.6
        cp3 = Path(td) / "slow.tif"
        tifffile.imwrite(cp3, slow.astype(np.float32))
        rs = fit_noise_from_crop(cp3, use_cache=False, robust=True)
        check("plateau warning fires on zc_lz=8 in a 48-deep stack",
              not rs["c1"]["clean"] and any("not decayed" in w for w in rs["c1"]["warnings"]),
              f"plateau_max {rs.get('plateau_max')}")

    print("\n" + ("SELF-TEST PASSED" if not failed else f"⛔ FAILED: {failed}"))
    return 1 if failed else 0


def floor_matched_sd(model: dict, target_volume) -> dict:
    """The amplitude at which `model`'s noise matches `target_volume`'s HIGH-K noise floor.

    ⛔ **Why the floor and not the total sd (measured, claim-3 pilots 2026-08-23).** Stacks
    realise two opposite regimes: macrophage2's regions share a conserved high-k floor and
    differ by added low-k (native crop amplitude behaves correctly; scaling to the target's
    total sd inflated denoiser-removed content ~1.6x and pushed behavioural gaps to near the
    white control), while Brno's regions scale whole-spectrum (scaling is correct; native
    under-noises 2x). Matching the high band (0.2-0.5 cyc/px) -- the content denoisers act on --
    reproduces both stacks' empirically winning amplitude with one rule.

    Both sides are measured with the same estimator (median-of-patches band power): the target's
    floor from large-lag slice differences (structure cancels/rejected), the model's unit floor
    from a generated field. Returns {sd, target_floor, unit_floor, lag}.
    """
    band = [(0.2, 0.5)]
    v = np.asarray(target_volume, np.float64)
    D = min(ROBUST_MAX_D, max(v.shape[0] // 2, 1))
    # ⚠️ NO factor 2 here: `_diff_stack` already divides by sqrt(2), so the difference stack
    # carries the noise's own power once the axial ACF has decayed. A first draft halved it
    # again and both calibration anchors came back low by ~sqrt(2).
    p_t = float(_band_power(v, D, band)[0])
    g = SN.spectral_noise((min(24, v.shape[0]), 256, 256), seed=5, **model["params"],
                          **{k: model["band"][k] for k in ("band_amp", "band_ax", "band_lz",
                                                           "band_axis")})
    p_u = float(_band_power(g, 0, band)[0])
    sd = float(np.sqrt(max(p_t, 1e-12) / max(p_u, 1e-12)))
    return dict(sd=round(sd, 4), target_floor=p_t, unit_floor=p_u, lag=int(D))


if __name__ == "__main__":                                            # pragma: no cover
    if len(sys.argv) > 1:
        for pth in sys.argv[1:]:
            r = fit_noise_from_crop(pth)
            print(json.dumps(r, indent=1))
    else:
        raise SystemExit(_selftest())
