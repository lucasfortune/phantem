#!/usr/bin/env python
"""Fit the banding term from a structure-free background crop and nothing else.

    python fit_banding.py            # self-test: the estimators recover known inputs

`SN.fit` fits the 7 in-plane spectrum parameters; the banding term (`band_*` in
`spectral_noise`) is fitted here, on top of that spectrum. It is not a search: three of the four
values are measured in closed form off the crop, and the fourth is a 1-D bisection on a response
that is monotone in `band_amp`.

    band_axis   which axis, decided against `col_excess`'s calibrated null
    band_ax     measured and reported, but held at the model default (see `fit_band`)
    band_lz     from the z-decay of the profile, in closed form
    band_amp    bisection on col_excess

Three outcomes (`col_excess` is two-sided, see `noise_metrics.col_excess_null`):

    above the null band   BANDING     -> fit it
    inside the null band  NOTHING     -> band_amp = 0, and the reason is recorded
    below the null band   SUPPRESSION -> band_amp = 0. An anisotropic notch at k ~ 0 (a
                                        suppressed per-row mean). `_stripe_field` adds a
                                        constant-along-an-axis component and cannot remove one;
                                        the `B` lobe reproduces the notch. Returns 0 with the
                                        reason.

`col_excess` is window-dependent, so every number here is measured at one declared
(n_slices, H, W) and the generated field is made at that same shape. Do not compare a
`col_excess` across windows.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import noise_metrics as M                                             # noqa: E402
from spectral_noise import spectral_noise as gen                      # noqa: E402

#: lag range the z-decay is read over, and the fit band for the profile slope
LZ_MAX_LAG = 24
LZ_HALF_FACTOR = 2.0 * np.sqrt(np.log(2.0))     # d_half = 1.6651 * lz, see `_fit_lz`
AX_KLO, AX_KHI = 0.02, 0.45                     # the same band `spectral_noise._loss` reads
AMP_HI = 0.95                                   # `_stripe_field` mixes as sqrt(1-a^2)*base + a*s


def _profiles(stack, axis):
    """Per-slice line profile: the mean along `axis`, i.e. the component `col_excess` reads.

    `axis="y"` -> mean over y, a profile over x. That is what `_stripe_field(axis="y")` makes
    (constant along y, varying along x) and what `col_excess`'s `ey` measures (`d.mean(0).var()`).
    Plane-detrended first, as `col_excess` does: the smooth low-frequency background gradient is
    not banding and would otherwise dominate.
    """
    st = np.asarray(stack, np.float64)
    if st.ndim == 2:
        st = st[None]
    out = []
    for z in range(st.shape[0]):
        d = M._detrend_plane(np.asarray(st[z], np.float64))
        d = d - d.mean()
        out.append(d.mean(0) if axis == "y" else d.mean(1))
    return np.asarray(out)                       # (n_slices, len_profile)


def _stripe_fraction(excess, excess_base):
    """Fraction of the profile's variance that is banding rather than everything else.

    The baseline `excess_base` is the column excess of the fitted spectrum alone, not 1.0.
    `col_excess` is (profile variance) / (what independent noise of the same plane variance
    gives), but the `1 + B|cos|^(2p)` lobe produces column excess of its own, so assuming 1.0
    would overstate the stripe fraction and bias `_fit_lz`. The baseline is generated from the
    spectrum parameters at the same shape and sd.
    """
    if excess <= excess_base:
        return 0.0
    return float(np.clip((excess - excess_base) / excess, 0.0, 1.0))


def _fit_lz(prof, excess, excess_base, prof_base=None, max_lag=LZ_MAX_LAG):
    """`band_lz` from the z-decay of the profile, in closed form.

    `_stripe_field` smooths the lines along z with a Gaussian of sd `lz`. Convolving an
    independent sequence with a Gaussian of sd s gives an autocorrelation proportional to
    (g * g)(d) = exp(-d^2 / (4 s^2)), so the lag at which it halves is
    d_half = 2*sqrt(ln 2)*s = 1.6651*s, and s = d_half / 1.6651.

    A plain r(1) inversion does not work: at moderate lz, exp(-1/(4 lz^2)) is close to 1 and
    carries little information, while the independent part of the profile dilutes the measured
    correlation. So the correlation is divided by the stripe fraction, and the half-decay lag is
    used instead of lag 1.
    """
    f = _stripe_fraction(excess, excess_base)
    if f <= 0 or prof.shape[0] < 4:
        return None, {"reason": "the spectrum alone already accounts for the column excess"}
    # do not subtract the per-position mean across z: that is the z-constant part of the
    # stripe, the component `lz` controls, and removing it inverts the estimator. Each plane's
    # profile is already zero-mean in its own direction (`_profiles` detrends the plane and
    # subtracts its mean).
    p = np.asarray(prof, np.float64)
    v = float((p * p).mean())
    if v <= 0:
        return None, {"reason": "flat profile"}
    lags = list(range(1, min(max_lag, prof.shape[0] - 1) + 1))
    r = [float((p[:-d] * p[d:]).mean()) / v / f for d in lags]
    # first crossing of 0.5, linearly interpolated between the bracketing lags
    d_half = None
    prev_l, prev_r = 0, 1.0
    for l, rv in zip(lags, r):
        if rv <= 0.5:
            d_half = prev_l + (prev_r - 0.5) / max(prev_r - rv, 1e-12) * (l - prev_l)
            break
        prev_l, prev_r = l, rv
    info = {"r_by_lag": r[:8], "stripe_fraction": f, "d_half": d_half}
    if d_half is None:
        # never halves inside the window: a stripe that is effectively constant over the
        # available slices is only known to have lz >= this, so the bound is reported.
        info["reason"] = (f"profile correlation stays above 0.5 out to lag {lags[-1]} -- lz is a "
                          f"LOWER BOUND, not a measurement, at this slice count")
        info["lower_bound"] = True
        return float(lags[-1] / LZ_HALF_FACTOR), info
    return float(max(d_half / LZ_HALF_FACTOR, 0.0)), info


def _fit_ax(prof, excess, excess_base, prof_base=None):
    """`band_ax` from the profile's own 1-D power spectrum.

    `_stripe_field` builds the lines as |k|^(ax/2) in amplitude, so their POWER goes as |k|^ax.
    The non-banding part of the profile adds a floor, so fitting a slope to the raw spectrum
    biases `ax` toward 0. The floor is removed first (the baseline profile spectrum when
    `prof_base` is given, else a white floor at the level the stripe fraction implies), and the
    slope is fitted in log-log over the same band `_loss` reads.
    """
    f = _stripe_fraction(excess, excess_base)
    if f <= 0 or prof.shape[1] < 16:
        return None, {"reason": "the spectrum alone already accounts for the column excess"}
    n = prof.shape[1]

    def psd(pr):
        return (np.abs(np.fft.rfft(pr - pr.mean(axis=1, keepdims=True), axis=1)) ** 2).mean(0)

    P = psd(prof)
    k = np.fft.rfftfreq(n)
    # subtract the measured baseline profile spectrum where available: the lobe is not white in
    # k, so a flat floor biases the slope. `prof_base` comes from the spectrum-only field at the
    # same shape and sd.
    if prof_base is not None and prof_base.shape[1] == n:
        Q = P - psd(prof_base)
    else:
        tot = float(P[1:].sum())
        Q = P - (1.0 - f) * tot / max(len(P) - 1, 1)
    m = (k >= AX_KLO) & (k <= AX_KHI) & (Q > 0)
    if m.sum() < 5:
        return None, {"reason": f"only {int(m.sum())} usable frequency bins after floor removal"}
    a, _b = np.polyfit(np.log10(k[m]), np.log10(Q[m]), 1)
    return float(np.clip(a, -4.0, 0.0)), {"n_bins": int(m.sum()), "raw_slope": float(a)}


def measure(stack, seed=11):
    """Which axis carries banding, against `col_excess`'s calibrated null. THREE outcomes."""
    st = np.asarray(stack, np.float64)
    if st.ndim == 2:
        st = st[None]
    ey, ex = M.col_excess(st)
    shape = (min(48, st.shape[0]), st.shape[1], st.shape[2])
    nl = M.col_excess_null(shape, n=12, seed=seed)

    def state(v, ax):
        if v > nl[f"{ax}_thresh"]:
            return "band"
        return "supp" if v < nl[f"{ax}_lo"] else "none"

    sy, sx = state(ey, "y"), state(ex, "x")
    axis, reason = None, None
    if sy == "band" and sx == "band":
        axis = "y" if (ey - 1.0) >= (ex - 1.0) else "x"
        reason = f"both axes band (y {ey:.2f}, x {ex:.2f}); the stronger is {axis}"
    elif sy == "band":
        axis, reason = "y", f"y {ey:.2f} above its null ceiling {nl['y_thresh']:.2f}"
    elif sx == "band":
        axis, reason = "x", f"x {ex:.2f} above its null ceiling {nl['x_thresh']:.2f}"
    elif "supp" in (sy, sx):
        reason = (f"SUPPRESSION, not banding (y {ey:.2f}, x {ex:.2f} against a null floor of "
                  f"{nl['y_lo']:.2f}/{nl['x_lo']:.2f}) -- `_stripe_field` can only ADD a "
                  f"constant-along-an-axis component, never remove one. band_amp = 0.")
    else:
        reason = (f"neither axis departs from independent noise (y {ey:.2f}, x {ex:.2f}; null "
                  f"{nl['y_lo']:.2f}-{nl['y_thresh']:.2f}). band_amp = 0.")
    return dict(axis=axis, reason=reason, excess_y=float(ey), excess_x=float(ex),
                state_y=sy, state_x=sx, null=nl, shape=[int(v) for v in shape])


def fit_band(stack, params, seed=7, tol=1e-3, max_iter=24):
    """The whole banding term from the crop alone: {band_amp, band_ax, band_lz, band_axis}.

    `params` is the 7-parameter spectrum `SN.fit` already produced; it is not refitted here. The
    banding is generated by a separate field inside `spectral_noise`, so the two are independent
    by construction and `band_amp = 0` gives the spectrum alone.
    """
    st = np.asarray(stack, np.float64)
    if st.ndim == 2:
        st = st[None]
    m = measure(st, seed=seed + 4)
    out = dict(band_amp=0.0, band_ax=-1.0, band_lz=6.0, band_axis="y", measure=m)
    if m["axis"] is None:
        out["fit"] = {"reason": m["reason"], "n_iter": 0}
        return out
    axis = m["axis"]
    excess = m["excess_y"] if axis == "y" else m["excess_x"]
    shape = tuple(m["shape"])
    idx = 0 if axis == "y" else 1

    # the spectrum-only baseline: what `params` alone already puts into this profile. Every
    # estimator below is differential against it. Scaled to the real sd so the raw spectra are
    # comparable; `col_excess` itself is scale-free but the profile PSD is not.
    base = gen(shape, seed=seed, band_amp=0.0, **params)
    sd_real = float(np.asarray(st, np.float64).std())
    base = base / (base.std() or 1.0) * (sd_real or 1.0)
    excess_base = float(M.col_excess(base)[idx])
    prof_base = _profiles(base, axis)

    prof = _profiles(st, axis)
    lz, lz_info = _fit_lz(prof, excess, excess_base, prof_base)
    ax, ax_info = _fit_ax(prof, excess, excess_base, prof_base)
    out["band_axis"] = axis
    out["excess_base"] = excess_base
    if lz is not None:
        out["band_lz"] = float(lz)
    # `band_ax` is measured and reported but not used: this estimator does not identify it on
    # real data (it shifts with the fit band and can rail at the clip bound), and holding it at
    # the default and re-solving `band_amp` leaves `col_excess` unchanged. It stays at the model
    # default; the measured value is kept in `band_ax_measured` and `fit.ax` as a diagnostic.
    out["band_ax_measured"] = float(ax) if ax is not None else None

    def excess_at(a):
        g = gen(shape, seed=seed, band_amp=float(a), band_ax=out["band_ax"],
                band_lz=out["band_lz"], band_axis=axis, **params)
        return M.col_excess(g)[idx]

    # bisection, valid because col_excess is monotone in band_amp. If the target is not
    # bracketed, the bound is reported in `fit` rather than silently clipped to it.
    lo, hi = 0.0, AMP_HI
    e_lo, e_hi = excess_at(lo), excess_at(hi)
    if excess <= e_lo:
        out["fit"] = {"reason": f"the spectrum alone already reaches col_excess {e_lo:.2f} >= the "
                                f"real {excess:.2f}; band_amp = 0", "n_iter": 0,
                      "reachable": [e_lo, e_hi]}
        return out
    if excess >= e_hi:
        out["band_amp"] = AMP_HI
        out["fit"] = {"reason": f"⛔ NOT REACHABLE: real col_excess {excess:.2f} exceeds what the "
                                f"model gives at band_amp={AMP_HI} ({e_hi:.2f}); railed at the "
                                f"bound and DECLARED", "n_iter": 0, "railed": True,
                      "reachable": [e_lo, e_hi]}
        return out
    it = 0
    for it in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        e = excess_at(mid)
        if abs(e - excess) <= tol * max(1.0, excess):
            lo = hi = mid
            break
        if e < excess:
            lo = mid
        else:
            hi = mid
    amp = 0.5 * (lo + hi)
    out["band_amp"] = float(amp)
    out["fit"] = {"n_iter": it, "achieved": float(excess_at(amp)), "target": float(excess),
                  "reachable": [e_lo, e_hi], "lz": lz_info, "ax": ax_info, "railed": False}
    return out


# =============================================================================================
def _selftest():                                                     # pragma: no cover
    """The estimators must recover parameters they were not told, on fields built to order."""
    failed = []

    def check(name, ok, detail=""):
        if not ok:
            failed.append(name)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:46s} {detail}")

    prm = dict(a=0.86, kc=0.02, b=0.81, B=4.5, theta=0.0, p=15.56, white=0.0028)
    shape = (48, 192, 192)

    print("[1] RECOVERY -- fit a field whose banding parameters are known")
    for true_amp in (0.10, 0.16, 0.30):
        truth = gen(shape, seed=101, band_amp=true_amp, band_ax=-1.0, band_lz=6.0,
                    band_axis="y", **prm)
        got = fit_band(truth, prm, seed=7)
        e_t = M.col_excess(truth)[0]
        e_g = M.col_excess(gen(shape, seed=7, band_amp=got["band_amp"], band_ax=got["band_ax"],
                              band_lz=got["band_lz"], band_axis=got["band_axis"], **prm))[0]
        check(f"band_amp {true_amp} recovered", abs(got["band_amp"] - true_amp) < 0.06,
              f"-> {got['band_amp']:.4f}   col_excess {e_t:.2f} -> {e_g:.2f}   "
              f"lz {got['band_lz']:.2f} ax {got['band_ax']:+.2f}")

    print("[2] AXIS -- an x-banded field must not be fitted as y")
    tx = gen(shape, seed=102, band_amp=0.25, band_ax=-1.0, band_lz=6.0, band_axis="x", **prm)
    gx = fit_band(tx, prm, seed=7)
    check("axis x detected", gx["band_axis"] == "x",
          f"y {gx['measure']['excess_y']:.2f} / x {gx['measure']['excess_x']:.2f} -> "
          f"{gx['band_axis']}, amp {gx['band_amp']:.4f}")

    print("[3] THE ZERO CASES")
    # a field built with band_amp = 0 is not flat in `col_excess`: the `1 + B|cos|^(2p)` lobe
    # alone produces column excess. So "no banding" means nothing to add beyond what the
    # spectrum already produces, not "col_excess near 1".
    plain = gen(shape, seed=103, band_amp=0.0, **prm)
    g0 = fit_band(plain, prm, seed=7)
    check("a band_amp=0 field needs no banding added", g0["band_amp"] < 0.05,
          f"amp {g0['band_amp']:.4f}; spectrum alone gives col_excess "
          f"{g0.get('excess_base', float('nan')):.2f} against the target "
          f"{g0['measure']['excess_y']:.2f}")
    arm_a = dict(a=2.012, kc=0.2454, b=2.329, B=1000.0, theta=-0.035, p=0.896, white=1e-06)
    cf = gen(shape, seed=104, band_amp=0.0, **arm_a)
    gc = fit_band(cf, arm_a, seed=7)
    check("the same holds for the arm-A spectrum", gc["band_amp"] < 0.05,
          f"amp {gc['band_amp']:.4f}; spectrum alone {gc.get('excess_base', float('nan')):.2f} "
          f"vs target {gc['measure']['excess_y']:.2f}")
    # real suppression, a notch: remove every row's mean, which is what an anisotropic
    # high-pass at k ~ 0 does. This is the branch `_stripe_field` must refuse.
    rng = np.random.default_rng(9)
    supp = rng.standard_normal(shape)
    supp = supp - supp.mean(axis=2, keepdims=True)
    ms = measure(supp, seed=11)
    check("SUPPRESSION is refused, not fitted", ms["axis"] is None and "SUPPRESSION" in ms["reason"],
          f"y {ms['excess_y']:.2f} / x {ms['excess_x']:.2f} -> axis {ms['axis']}")

    print("[4] CONTROLS -- each check above must be capable of failing")
    e_hi = M.col_excess(gen(shape, seed=7, band_amp=0.6, band_ax=-1.0, band_lz=6.0,
                            band_axis="y", **prm))[0]
    e_lo = M.col_excess(gen(shape, seed=7, band_amp=0.0, **prm))[0]
    check("col_excess actually responds to band_amp", e_hi > 3 * e_lo,
          f"band_amp 0 -> {e_lo:.2f},  0.6 -> {e_hi:.2f}  ({e_hi / e_lo:.1f}x)")
    check("the zero case is not vacuous: a banded field is NOT called flat",
          fit_band(gen(shape, seed=105, band_amp=0.2, band_ax=-1.0, band_lz=6.0,
                       band_axis="y", **prm), prm, seed=7)["band_amp"] > 0.05,
          "a field WITH banding returns a non-zero amp, so `0` means something")
    print("\n" + ("SELF-TEST PASSED" if not failed else f"⛔ FAILED: {failed}"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
