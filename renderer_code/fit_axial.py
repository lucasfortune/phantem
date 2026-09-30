#!/usr/bin/env python
"""Fit the AXIAL (z) CORRELATION term automatically, from a structure-free background crop.

    python fit_axial.py            # self-test: the estimators recover known inputs

**The gap this closes (v2).** The v1 generator redraws the base field independently per slice,
while real background stacks correlate along z: adjacent-slice r of 0.15-0.95 across six
acquisition settings, measured with the static component removed, decaying over ~10-20 slices.
The validation study records this as v1's largest fidelity gap (its `zcorr` metric). The
`zc_amp` / `zc_lz` term in `spectral_noise` models it as a mix of an independent and a z-smoothed
same-spectrum field, so the measured axial ACF of a crop is

    r(d) = c + (1 - c) * zc_amp^2 * exp(-d^2 / (4 * zc_lz^2))        for lags d >= 1,

where c is the STATIC floor (the z-constant background every slice pair shares). All three
unknowns come from one fit that is a 1-D scan, not a search: for each candidate length the floor
and amplitude are a closed-form weighted least-squares solve, and the best candidate wins -- the
same 1-D-solve discipline as `fit_band`'s bisection.

⛔ **The floor is FITTED, not precomputed, and this was a real bug** caught by `_selftest` before
this file was used on anything. The closed-form static estimate (var of the temporal-mean image,
minus the dynamic part's leakage) reads slow DYNAMIC correlation as static -- at zc_lz = 10 on a
60-slice stack the temporal mean retains a large share of the correlated component, the floor is
overestimated, the subtracted ACF decays too early, and the fitted length came back at 4.1 for a
true 10. Fitting c jointly against the large-lag asymptote recovers it. The closed-form estimate
survives as `static_fraction`, a diagnostic only.

⛔ **The null is calibrated by SLICE SHUFFLING, not white noise, and this too was a real bug.**
The ACF's scatter under independence depends on the in-plane correlation of the field -- a
spectral field has far fewer effective samples per slice than H*W, so a white-noise null is too
tight and a plain zc_amp = 0 field was read as correlated. Shuffling the stack's own slice order
destroys axial correlation while preserving the in-plane spectrum exactly, so the scatter is
measured on the right field; the shuffle mean is biased by whatever true correlation exists (a
random pair keeps its correlation regardless of order), so only the per-shuffle-centred SCATTER
is used, never the shuffle mean.

⛔ **THREE OUTCOMES, not two** (the same discipline `fit_banding.measure` enforces):

    fitted amplitude above the null band   CORRELATED       -> deploy it
    inside the null band                   NOTHING          -> zc_amp = 0, reason recorded
    r(1) BELOW the static floor            ANTI-CORRELATED  -> zc_amp = 0. The mixing term can
                                           only ADD positive axial correlation; fitting here
                                           would claim a mechanism the model does not have.

⚠️ **The static component is background, not noise, and is never reproduced**: it enters the fit
only as the floor c, so a purely static pattern fits zc_amp = 0 and the term never manufactures
structure the purity test would then flag.

⚠️ For stacks whose correlation has not decayed inside the available lags, `zc_lz` is reported as
a LOWER BOUND with the reason recorded, never as a measurement (same clause as
`fit_banding._fit_lz`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from spectral_noise import spectral_noise as gen                      # noqa: E402
from spectral_noise import axial_kernel_acf                           # noqa: E402

#: longest lag the ACF is read over (bounded by the stack, pair-count weighted)
MAX_LAG = 48
#: candidate lengths for the 1-D scan; the top is the lower-bound rail
LZ_GRID = np.geomspace(0.5, 30.0, 90)
LZ_HALF_FACTOR = 2.0 * np.sqrt(np.log(2.0))


def z_acf(stack, max_lag=MAX_LAG):
    """Axial autocorrelation r(d), d = 1..max_lag: mean Pearson r between slices d apart.

    Each slice has its own mean removed (a per-slice offset is not axial correlation); the
    static component is NOT removed here -- it is the floor c the joint fit estimates.
    Returns (r, n_pairs) so callers can weight by how many slice pairs back each lag.
    """
    st = np.asarray(stack, np.float64)
    n = st.shape[0]
    sl = np.stack([s - s.mean() for s in st]).reshape(n, -1)
    sd = sl.std(axis=1)
    sd[sd == 0] = 1.0
    sl = sl / sd[:, None]
    lags = np.arange(1, min(max_lag, n - 2) + 1)
    r = np.array([float((sl[:-d] * sl[d:]).mean(axis=1).mean()) for d in lags])
    return r, (n - lags).astype(float)


def static_fraction(stack):
    """Closed-form share of variance in the z-constant component. DIAGNOSTIC ONLY --
    slow dynamic correlation leaks into it (the file docstring records the measured failure),
    which is why the deployed floor comes from the joint fit instead."""
    st = np.asarray(stack, np.float64)
    n = st.shape[0]
    st = np.stack([s - s.mean() for s in st])
    mean_img = st.mean(axis=0)
    v_e = float((st - mean_img).var() * n / max(n - 1, 1))
    v_s = max(float(mean_img.var()) - v_e / n, 0.0)
    tot = v_s + v_e
    return v_s / tot if tot > 0 else 0.0


def zacf_null(stack, n=12, seed=0, max_lag=MAX_LAG):
    """Scatter of r(d) under NO axial correlation, for THIS stack -- via slice shuffling.

    Shuffling preserves the in-plane spectrum exactly (the correct scatter) while the shuffle
    MEAN keeps whatever true pair correlation exists, so each shuffle is centred on its own mean
    and only the pooled scatter is returned. Threshold is 3 sd.
    """
    st = np.asarray(stack, np.float64)
    rng = np.random.default_rng(seed)
    pool = []
    for _ in range(n):
        r, _w = z_acf(st[rng.permutation(st.shape[0])], max_lag)
        pool.extend(r - r.mean())
    sd = float(np.std(pool, ddof=1))
    return {"sd": sd, "thresh": 3.0 * sd, "n": int(n)}


def _joint_fit(r, w, grid=LZ_GRID):
    """min over s of || sqrt(w) * (r - c - A*g_s) ||^2 with (c, A) solved in closed form per s.

    Returns (c, A, s, at_rail). A < 0 solutions are re-solved with A = 0 (c = weighted mean),
    so 'no dynamic correlation' is representable rather than clipped after the fact.
    """
    lags = np.arange(1, len(r) + 1, dtype=float)
    best = None
    for s in grid:
        g = axial_kernel_acf(lags, s)         # the SAMPLED kernel the generators apply
        X = np.stack([np.ones_like(g), g], 1)
        WX = X * w[:, None]
        try:
            beta = np.linalg.solve(X.T @ WX, WX.T @ r)
        except np.linalg.LinAlgError:
            continue
        c, A = float(beta[0]), float(beta[1])
        if A < 0:
            c, A = float(np.average(r, weights=w)), 0.0
        res = r - c - A * g
        sse = float((w * res * res).sum())
        if best is None or sse < best[0]:
            best = (sse, c, A, float(s))
    _, c, A, s = best
    return c, A, s, bool(s >= grid[-1] * 0.999)


def measure(stack, seed=11):
    """Is there dynamic axial correlation, against the shuffle-calibrated null. THREE outcomes."""
    st = np.asarray(stack, np.float64)
    r, w = z_acf(st)
    nl = zacf_null(st, seed=seed)
    c, A, s, at_rail = _joint_fit(r, w)
    if r[0] - c < -nl["thresh"]:
        state, reason = "anti", (f"ANTI-CORRELATION: r(1) {r[0]:.3f} sits {c - r[0]:.3f} below "
                                 f"the fitted floor {c:.3f} (null ±{nl['thresh']:.3f}) -- the "
                                 f"mixing term can only ADD positive axial correlation. "
                                 f"zc_amp = 0.")
    elif A > nl["thresh"]:
        state, reason = "corr", (f"dynamic amplitude {A:.3f} above the null ceiling "
                                 f"{nl['thresh']:.3f} (fitted floor {c:.3f})")
    else:
        state, reason = "none", (f"dynamic amplitude {A:.3f} inside the null band "
                                 f"±{nl['thresh']:.3f} (fitted floor {c:.3f}). zc_amp = 0.")
    return dict(state=state, reason=reason, r=r, floor=float(c), A=float(A), s=float(s),
                at_rail=at_rail, static_frac_closed_form=static_fraction(st), null=nl)


#: bands for the k-resolved amplitude measurement (v3), and the w(k) candidate grid
K_BANDS = ((0.02, 0.08), (0.08, 0.2), (0.2, 0.35), (0.35, 0.5))
KC_GRID = np.geomspace(0.02, 0.8, 25)
M_GRID = (2.0, 4.0, 8.0)


def _bandpass(stack, klo, khi):
    ny, nx = stack.shape[-2:]
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    mask = (np.hypot(kx, ky) >= klo) & (np.hypot(kx, ky) < khi)
    return np.stack([np.real(np.fft.ifft2(np.fft.fft2(s - s.mean()) * mask)) for s in stack])


def _fit_wk(stack, seed=11):
    """v3: the k-dependence of the axial amplitude -- {zc_kc, zc_m, amp_bands}.

    ⛔ **Why this exists, measured on a real tomogram background (claim-3 pilot, 2026-08-23).**
    macrophage2's axial r(1) is 0.93 at k 0.02-0.08 but 0.14 at k 0.2-0.5: the correlation is a
    LOW-frequency property, and the uniform v2 mix rendered the high-k noise at r1 0.78 where
    the real value is ~0.1 -- caught behaviourally, by the denoiser-residual equivalence test,
    before any ML denoiser ran. Per band, the same joint floor/amplitude/length fit as the full
    fit gives an amplitude; w(k) = amp/(1 + (k/kc)^m) is then a 2-D grid over (kc, m) with the
    amplitude solved in closed form per candidate -- the 1-D-solve discipline, one dimension up.
    A UNIFORM profile must stay expressible: if the flat fit is within 10 % of the best (kc, m)
    fit's SSE, the k-dependence is refused and zc_kc = 0 (bit-identical v2) -- a crop with flat
    band amplitudes (the claim-1 crops measured 0.77-0.94 in every band) fits uniform, not a
    spurious rolloff.
    """
    ks, ys = [], []
    for lo, hi in K_BANDS:
        b = _bandpass(stack, lo, hi)
        r, w = z_acf(b)
        c, A, s_, _rail = _joint_fit(r, w)
        ys.append(float(np.sqrt(np.clip(A / max(1.0 - c, 1e-9), 0.0, 1.0))))
        ks.append(0.5 * (lo + hi))
    ks = np.array(ks); ys = np.array(ys)
    return _fit_wk_curve(ks, ys)


def _fit_wk_curve(ks, ys):
    """Fit w(k) = amp / (1 + (k/kc)^m) to band amplitudes, with the uniform-refusal gates.
    Shared by the crop fit above and by `noise_fit`'s difference-spectrum path."""
    ks = np.asarray(ks, float); ys = np.asarray(ys, float)
    flat_amp = float(ys.mean())
    sse_flat = float(((ys - flat_amp) ** 2).sum())
    best = None
    for kc in KC_GRID:
        for m in M_GRID:
            f = 1.0 / (1.0 + (ks / kc) ** m)
            amp = float(np.clip((f * ys).sum() / max((f * f).sum(), 1e-12), 0.0, 1.0))
            sse = float(((ys - amp * f) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, float(kc), float(m), amp)
    sse_k, kc_, m_, amp_ = best
    # ⛔ UNIFORM IS THE DEFAULT and must be hard to leave: with dead-flat band amplitudes
    # (measured 0.692-0.703 on a uniform control) a rail-edge kc still beat the flat fit by a
    # sliver, and an SSE RATIO is meaningless when both SSEs are ~0. K-dependence is accepted
    # only on (a) an ABSOLUTE improvement worth more than the band-amplitude scatter, and
    # (b) an actual rolloff inside the measured range -- w at the top band under 0.6x w at the
    # bottom band. Both measured requirements, both from the failing control.
    f_lo = 1.0 / (1.0 + (ks[0] / kc_) ** m_)
    f_hi = 1.0 / (1.0 + (ks[-1] / kc_) ** m_)
    real_rolloff = (f_hi < 0.6 * f_lo)
    bands = list(zip([round(float(k), 3) for k in ks], [round(float(y), 3) for y in ys]))
    if (sse_flat - sse_k) <= 0.005 or not real_rolloff:
        return dict(zc_kc=0.0, zc_m=4.0, amp=flat_amp, uniform=True, bands=bands)
    return dict(zc_kc=round(kc_, 4), zc_m=m_, amp=amp_, uniform=False, bands=bands)


def fit_zcorr(stack, seed=11):
    """The whole axial term from the crop alone: {zc_amp, zc_lz}.

    Needs no spectral parameters -- the axial term is orthogonal to the in-plane spectrum by
    construction (see `spectral_noise`), which the self-test verifies. zc_amp^2 is the fitted
    dynamic amplitude renormalised by the non-static share: A / (1 - c).
    """
    m = measure(stack, seed=seed)
    out = dict(zc_amp=0.0, zc_lz=4.0, zc_kc=0.0, zc_m=4.0, measure=m)
    if m["state"] != "corr":
        out["fit"] = {"reason": m["reason"]}
        return out
    c, A, s = m["floor"], m["A"], m["s"]
    # v3: k-resolved amplitude profile; overrides the full-band amplitude when k-dependence is real
    wk = _fit_wk(stack, seed=seed)
    out["zc_kc"] = wk["zc_kc"]
    out["zc_m"] = wk["zc_m"]
    out["k_bands"] = wk["bands"]
    if not wk["uniform"]:
        out["zc_amp"] = float(np.clip(wk["amp"], 0.0, 1.0))
        out["zc_lz"] = float(s)
        out["fit"] = dict(floor=c, A=A, k_dependent=True)
        return out
    amp_raw = float(np.sqrt(A / max(1.0 - c, 1e-9)))
    out["zc_amp"] = float(np.clip(amp_raw, 0.0, 1.0))
    out["zc_lz"] = float(s)
    info = {"floor": c, "A": A}
    if amp_raw > 1.0:
        # ⛔ NOT REACHABLE, railed and DECLARED (never silently clipped): the crop's ACF decays
        # faster than the Gaussian kernel can express at any amplitude <= 1, so even zc_amp = 1
        # under-reproduces r(1). Measured on a real crop (s2: r(1) 0.65, r(2) 0.11 -- an
        # adjacent-slice-only coupling steeper than any Gaussian): fitted 0.49 against 0.65.
        # A different kernel shape would be a model change, not a fitting fix.
        info["reason"] = (f"amplitude railed: sqrt(A/(1-c)) = {amp_raw:.3f} > 1 -- the Gaussian "
                          f"kernel cannot reach the crop's r(1) at this decay rate; deployed at "
                          f"the bound")
        info["railed_amp"] = True
    if m["at_rail"]:
        # ⛔ Never halves inside the window: length and floor are degenerate out there, so the
        # value is only known to be at least this. Report the BOUND with the reason, never a
        # number the data does not support.
        info["reason"] = (f"correlation does not decay inside the available lags -- zc_lz is a "
                          f"LOWER BOUND at the scan rail ({s:.1f}), not a measurement, at this "
                          f"slice count")
        info["lower_bound"] = True
    out["fit"] = info
    return out


# =============================================================================================
def _selftest():                                                     # pragma: no cover
    """The estimators must recover parameters they were NOT told, on fields built to order."""
    failed = []

    def check(name, ok, detail=""):
        if not ok:
            failed.append(name)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:52s} {detail}")

    prm = dict(a=-1.6, kc=0.4, b=2.0, B=10.0, theta=0.0, p=1.0, white=0.1)
    shape = (60, 192, 192)

    print("[1] RECOVERY -- fit fields whose axial parameters are known")
    for true_amp, true_lz in ((0.4, 3.0), (0.7, 6.0), (0.9, 10.0)):
        f = gen(shape, seed=201, zc_amp=true_amp, zc_lz=true_lz, **prm)
        got = fit_zcorr(f)
        ok = abs(got["zc_amp"] - true_amp) < 0.08 and abs(got["zc_lz"] - true_lz) < 0.3 * true_lz
        check(f"zc_amp {true_amp} / zc_lz {true_lz} recovered", ok,
              f"-> amp {got['zc_amp']:.3f}  lz {got['zc_lz']:.2f}")

    print("[2] STATIC IMMUNITY -- a static pattern must not masquerade as axial correlation")
    rng = np.random.default_rng(9)
    f = gen(shape, seed=202, zc_amp=0.5, zc_lz=5.0, **prm)
    pattern = rng.standard_normal(shape[1:])
    fs = f + 0.6 * pattern[None]                       # strong static overlay
    got = fit_zcorr(fs)
    check("amp/lz recovered under a static overlay",
          abs(got["zc_amp"] - 0.5) < 0.1 and abs(got["zc_lz"] - 5.0) < 2.0,
          f"-> amp {got['zc_amp']:.3f}  lz {got['zc_lz']:.2f}  "
          f"floor {got['measure']['floor']:.2f}")
    purely_static = rng.standard_normal(shape) + 1.5 * pattern[None]
    g0 = fit_zcorr(purely_static)
    check("a purely static pattern fits zc_amp = 0", g0["zc_amp"] == 0.0,
          f"state {g0['measure']['state']}, floor {g0['measure']['floor']:.2f}")

    print("[3] THE ZERO AND REFUSAL CASES")
    plain = gen(shape, seed=203, zc_amp=0.0, **prm)
    gz = fit_zcorr(plain)
    check("a zc_amp=0 field needs nothing added", gz["zc_amp"] == 0.0,
          f"state {gz['measure']['state']}, A {gz['measure']['A']:.4f} vs null "
          f"{gz['measure']['null']['thresh']:.4f}")
    e = rng.standard_normal((shape[0] + 1,) + shape[1:])
    anti = e[1:] - e[:-1]                              # adjacent-slice r = -0.5 by construction
    ga = fit_zcorr(anti)
    check("ANTI-correlation is refused, not fitted",
          ga["zc_amp"] == 0.0 and ga["measure"]["state"] == "anti",
          f"r(1) {ga['measure']['r'][0]:+.3f}")

    print("[4] CONTRACTS -- bit-identity and spectrum invariance")
    a0 = gen(shape, seed=204, **prm)
    a1 = gen(shape, seed=204, zc_amp=0.0, zc_lz=7.7, **prm)
    check("zc_amp=0 is bit-identical to the revision before the term", np.array_equal(a0, a1))
    import noise_metrics as M
    d0 = M.describe(a0)
    d1 = M.describe(gen(shape, seed=204, zc_amp=0.8, zc_lz=6.0, **prm))
    ok_bins = ~(np.isnan(d0["rpsd"]) | np.isnan(d1["rpsd"]))
    drift = float(np.nanmean(np.abs(np.log10(d1["rpsd"][ok_bins] / d0["rpsd"][ok_bins]))))
    check("in-plane radial PSD unchanged at zc_amp=0.8", drift < 0.05,
          f"mean |log10 ratio| {drift:.4f}")

    print("[5] CONTROLS -- each check above must be capable of failing")
    r_hi, _ = z_acf(gen(shape, seed=205, zc_amp=0.8, zc_lz=6.0, **prm))
    check("the ACF actually responds to zc_amp", r_hi[0] > 0.3, f"r(1) at amp 0.8 = {r_hi[0]:.3f}")
    check("the zero case is not vacuous: a correlated field is NOT called flat",
          fit_zcorr(gen(shape, seed=206, zc_amp=0.5, zc_lz=5.0, **prm))["zc_amp"] > 0.1,
          "a field WITH axial correlation returns a non-zero amp, so `0` means something")

    print("[6] K-DEPENDENCE (v3) -- band-resolved amplitude recovered; uniform stays uniform")
    fk = gen(shape, seed=207, zc_amp=0.9, zc_lz=3.0, zc_kc=0.1, zc_m=4.0, **prm)
    gk = fit_zcorr(fk)
    check("k-dependent field: rolloff detected with kc in range",
          gk["zc_kc"] > 0 and 0.05 <= gk["zc_kc"] <= 0.2 and abs(gk["zc_amp"] - 0.9) < 0.12,
          f"-> amp {gk['zc_amp']:.3f}  kc {gk['zc_kc']}  m {gk['zc_m']}")
    fu = gen(shape, seed=208, zc_amp=0.7, zc_lz=4.0, **prm)
    gu = fit_zcorr(fu)
    check("uniform field is refused a spurious rolloff (zc_kc = 0)",
          gu["zc_kc"] == 0.0 and abs(gu["zc_amp"] - 0.7) < 0.1,
          f"-> amp {gu['zc_amp']:.3f}  kc {gu['zc_kc']}  bands {gu.get('k_bands')}")

    print("\n" + ("SELF-TEST PASSED" if not failed else f"⛔ FAILED: {failed}"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
