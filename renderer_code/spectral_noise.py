"""A noise generator built from a DECLARED power spectrum, and its fit to real background crops.

The two example arms (arm A, arm B) are two different real imaging modalities with distinct
noise spectra; the model is not tied to any particular instrument or subject matter.

Why this exists. The mask-based generator produces "band-limited structure + flat white": its
radial PSD is a plateau, then a cliff, then a floor. The real background of both arms is a
POWER LAW across the whole measured range. No setting of size / blur / central-peak / white can
bend a plateau-and-cliff into a power law, so metric 2 could not be matched by tuning -- it is a
shape the model cannot express. Measured, not argued.

The model here has four parameters and each one owns exactly one metric:

    P(k, th) = (1 + B * cos^2(th - theta)) * (k / K0)^(-alpha)  +  white

    alpha  radial slope         -> metric 2, scale
    B      anisotropy strength  -> metric 3, how directional
    theta  anisotropy axis      -> metric 3, which way
    white  flat floor           -> makes the anisotropy fall back to 1 at fine scales,
                                   which is what arm B does

Random Gaussian phase gives a Gaussian marginal, so metric 1's shape (skew ~ 0, excess kurtosis
~ 0) comes out right by construction -- which matches both real arms. The overall sd is a final
multiply, not a fitted parameter.

    python spectral_noise.py            # fit every target, write the figures
"""
import sys
from pathlib import Path

import json

import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import noise_metrics as M                                    # noqa: E402

# Example background crops (one .tif per arm). Point these at your own structure-free crops.
DATA = Path("./example_crops")
TARGETS = {
    "arm_a_above": DATA / "arm_a_above.tif",
    "arm_a_below": DATA / "arm_a_below.tif",
    "arm_b":       DATA / "arm_b.tif",
}



def axial_kernel_acf(d, lz, truncate=4.0):
    """Lag-d autocorrelation of the SAMPLED Gaussian z-kernel both generators actually apply.

    ⛔ **Why this exists, measured (feedback backcheck, 2026-09-29).** The fits used the
    continuous form exp(-d^2 / (4 lz^2)), but `spectral_noise` (gaussian_filter1d) and
    `render_layers._zc_plane` both smooth with a Gaussian SAMPLED at integer slices. For lz below
    ~0.75 the two disagree at d = 1: at the macrophage2 short-range length lz = 0.427 the formula
    gives 0.254, the kernel 0.128, so the rendered short-range r(1) was half the fitted one. From
    lz ~0.87 up they agree to < 0.002. Every fit now uses this function, so fit and render agree
    by construction at any length.
    """
    d = np.abs(np.asarray(d, float))
    lz = float(lz)
    if lz <= 0:
        return (d == 0).astype(float)
    K = max(1, int(np.ceil(truncate * lz)))
    j = np.arange(-K, K + 1, dtype=float)
    h = np.exp(-j ** 2 / (2.0 * lz * lz))
    h /= np.sqrt((h ** 2).sum())
    full = np.correlate(h, h, mode="full")[2 * K:]           # lags 0..2K
    di = np.rint(d).astype(int)
    return np.where(di < full.size, full[np.minimum(di, full.size - 1)], 0.0)


def _stripe_field(n, h, w, amp, ax, lz, axis, seed):
    """A BANDING field: constant along one axis, power-law along the other, persistent in z.

    ⛔ **Why this exists, measured 2026-08-19.** Arm B's background carries a component that
    is (nearly) constant along y -- a vertical line in the 2D ACF at lag_x = 0, a narrow band at
    ky ~ 0 in the PSD. The `1 + B|cos|^(2p)` term above **cannot** produce it: a constant-ANGLE
    lobe spreads in ky proportionally to kx, so it draws a bowtie, never a line. Demonstrated by
    sweep, not asserted -- holding the radial parameters fixed and sweeping (B, p), the ACF ridge
    matches real at B ~ 0.85-1.0 while the column-mean excess needs B ~ 2.0-2.8. A factor 2.5-3
    apart, both well inside the accepted fidelity budget, so it is a SHAPE mismatch and not a
    trade-off. Raising `p` does not help: p = 20 -> 400 moves column excess only 2.57 -> 2.66.

    ⚠️ **Persistent in z, not redrawn per slice.** The per-column profile correlates r = 0.71-0.87
    between adjacent slices and decays over ~10-20, against shuffled nulls of 0.28-0.64. A
    per-slice-independent stripe field would be the wrong model, so `lz` smooths along z.

    ⛔ **NOT for arm A.** Arm A's directional feature is the OPPOSITE sign -- an anisotropic
    high-pass NOTCH at kx ~ 0 from the imaging process, which removes the per-row mean (row-mean
    variance is suppressed to 0.008-0.046 of independent). The existing `B` lobe already
    reproduces that notch. Arm A needs a refit, not this term.

    `amp` is the fraction of the returned field's amplitude carried by the stripes, so the caller
    can mix it in without changing the total sd. `axis="y"` means constant along y (varies along
    x), which is the arm-B case.
    """
    from scipy.ndimage import gaussian_filter1d
    m = w if axis == "y" else h
    kx = np.fft.fftfreq(m)
    ka = np.abs(kx)
    ka[0] = 1.0
    spec = ka ** (ax / 2.0)
    spec[0] = 0.0                                   # no DC: a constant offset is not banding
    rng = np.random.default_rng(seed)
    lines = np.real(np.fft.ifft(spec * (rng.standard_normal((n, m))
                                        + 1j * rng.standard_normal((n, m))), axis=1))
    if lz and lz > 0 and n > 1:
        lines = gaussian_filter1d(lines, float(lz), axis=0, mode="wrap")
    sd = lines.std()
    if sd <= 0:
        return np.zeros((n, h, w))
    lines = lines / sd
    return (lines[:, None, :] * np.ones((1, h, 1)) if axis == "y"
            else lines[:, :, None] * np.ones((1, 1, w)))


def spectral_noise(shape=(16, 256, 256), a=-1.6, kc=0.4, b=2.0, B=10.0, theta=0.0,
                   p=1.0, white=0.1, seed=0,
                   band_amp=0.0, band_ax=-1.0, band_lz=6.0, band_axis="y",
                   zc_amp=0.0, zc_lz=4.0, zc_kc=0.0, zc_m=4.0,
                   zc2_amp=0.0, zc2_lz=0.75):
    """Noise with a declared, separable power spectrum, plus an optional banding term.

        P(k, th) = [1 + B * |cos(th - theta)|^(2p)] * k^a * exp(-(k/kc)^b)  +  white

    ⚠️ `band_amp` DEFAULTS TO 0.0 and at 0.0 this function is **bit-identical** to the revision
    before the banding term existed -- the stripe field draws from its own generator and is skipped
    entirely, so no existing preset, render or fit changes. Asserted in `_selftest_banding()`.

    RADIAL part  k^a * exp(-(k/kc)^b)  -- metric 2.
        a  < 0 gives a falling power law (arm B).
        a  > 0 gives a rising one, which with the exponential cutoff makes a BAND-PASS: the
               shape of an imaging system that suppresses low frequencies and rolls off high
               ones. Measured on arm A: the real PSD rises to a peak near k ~ 0.25 and falls.
               A pure power law cannot express it.
        kc     cutoff frequency.   b  sharpness of the cutoff.
    ANGULAR part  1 + B*|cos|^(2p)  -- metric 3.
        B  strength of the directionality.  theta  its axis.
        p  LOBE WIDTH: p = 1 is a plain cos^2 lobe (broad); larger p narrows it. The real lobes
           are narrower than cos^2, which is why p is a parameter and not a constant.
    white  flat floor, so the anisotropy falls back to 1 at fine scales.

    Gaussian phase -> Gaussian marginal, so metric 1's shape is right by construction.
    Returns a stack normalised to unit sd; the overall level is a final multiply.

    AXIAL (z) CORRELATION -- the v2 term, `zc_amp` / `zc_lz`.
        ⚠️ `zc_amp` DEFAULTS TO 0.0 and at 0.0 the base field's draws are untouched, exactly the
        `band_amp = 0` contract: the correlated component draws from its own generator
        (seed + 2_000_003) and is skipped entirely, so no existing preset, render or fit changes.
        Asserted in `fit_axial._selftest`.

        Why a MIX and not just smoothing the base along z: real crops show PARTIAL axial
        correlation -- adjacent-slice r of 0.15-0.95 (measured across six acquisition settings,
        static component removed) with decay over ~10-20 slices. A single Gaussian smoothing of
        the whole field cannot express r(1) = 0.3 with a slow tail: its r(1) saturates toward 1
        as the length grows. Mixing a z-smoothed same-spectrum field at amplitude `zc_amp` gives
        r(d) = zc_amp^2 * exp(-d^2 / (4 zc_lz^2)), so amplitude and length are separate knobs --
        the same reason `band_amp` mixes the stripe field instead of filtering the base.

        The correlated field has the SAME 2-D amplitude spectrum, and a linear mix of independent
        same-spectrum fields is a same-spectrum field -- so the in-plane fit (metrics 1-3) is
        untouched by construction, whatever `zc_amp` is.

        FREQUENCY-DEPENDENT axial correlation -- the v3 term, `zc_kc` / `zc_m`.
        ⚠️ `zc_kc` DEFAULTS TO 0.0 and at 0.0 the v2 uniform mixing runs bit-identically.
        Measured on a real tomogram background (macrophage2, claim-3 pilot 2026-08-23): the
        axial r(1) is 0.93 at k 0.02-0.08 but 0.14 at k 0.2-0.5 -- the correlation is a
        property of the LOW spatial frequencies, and a uniform mix cannot express that (it
        rendered the removed high-k noise at r1 0.78 where the real value is ~0.1, caught by
        the denoiser-residual behavioural test). With `zc_kc > 0` the mix runs per plane in
        Fourier space with the weight

            w(k) = zc_amp / (1 + (k / zc_kc)^zc_m)

        so the per-band axial ACF is r(d, k) = w(k)^2 * exp(-d^2/(4 zc_lz^2)). Both components
        share P(k), so the in-plane spectrum is still untouched for ANY w(k).
    """
    n, h, w = shape
    ky, kx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    th = np.arctan2(ky, kx)
    radial = k ** a * np.exp(-np.clip((k / max(kc, 1e-6)) ** b, 0, 700))
    angular = 1.0 + B * np.abs(np.cos(th - np.deg2rad(theta))) ** (2.0 * p)
    P = angular * radial + white
    P[0, 0] = 0.0
    P = np.clip(np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    amp = np.sqrt(P)
    rng = np.random.default_rng(seed)
    out = np.stack([
        np.real(np.fft.ifft2(amp * (rng.standard_normal((h, w))
                                    + 1j * rng.standard_normal((h, w)))))
        for _ in range(n)])
    sd = out.std()
    out = out / sd if sd > 0 else out
    if zc_amp and zc_amp > 0 and n > 1:
        # separate generator, so the base field's draws are untouched and zc_amp=0 is bit-exact
        from scipy.ndimage import gaussian_filter1d
        rng2 = np.random.default_rng(seed + 2_000_003)
        corr = np.stack([
            np.real(np.fft.ifft2(amp * (rng2.standard_normal((h, w))
                                        + 1j * rng2.standard_normal((h, w)))))
            for _ in range(n)])
        if zc_lz and zc_lz > 0:
            corr = gaussian_filter1d(corr, float(zc_lz), axis=0, mode="wrap")
        csd = corr.std()
        if csd > 0:
            corr = corr / csd
            a_ = float(np.clip(zc_amp, 0.0, 1.0))
            if zc_kc and zc_kc > 0:
                # v3: k-dependent weight, mixed in Fourier space per plane. Uses the same k
                # grid the spectrum was built on.
                wk = a_ / (1.0 + (k / float(zc_kc)) ** float(zc_m))
                wk[0, 0] = 0.0
                cw = np.sqrt(np.clip(1.0 - wk ** 2, 0.0, 1.0))
                mixed = np.empty_like(out)
                for i in range(n):
                    mixed[i] = np.real(np.fft.ifft2(cw * np.fft.fft2(out[i])
                                                    + wk * np.fft.fft2(corr[i])))
                out = mixed
            else:
                out = np.sqrt(1.0 - a_ ** 2) * out + a_ * corr
            osd = out.std()
            out = out / osd if osd > 0 else out
    if zc2_amp and zc2_amp > 0 and n > 1:
        # SHORT-RANGE axial component -- the v4 term, `zc2_amp` / `zc2_lz`.
        # ⚠️ `zc2_amp` DEFAULTS TO 0.0 and at 0.0 this block never runs: bit-identical v3.
        # Measured on the macrophage2 crop (refit pilot, 2026-08): the real axial ACF decays
        # SHARPLY at lag 1 (full-band r(1)=0.200 -> r(2)=0.089, ratio ~2.2) while the v3
        # single-Gaussian kernel with the fitted lz~4.4 is nearly flat across small lags
        # (ratio ~1.05); the short component is present at ALL k (high band r(1)=0.104,
        # r(2)~0) with a roughly uniform weight, so it mixes k-independently. Applied
        # SEQUENTIALLY after the v3 term: per band, r(d) = (1-a2^2)*w(k)^2*g1(d)
        # + a2^2*g2(d) with g2(d) = exp(-d^2/(4 zc2_lz^2)) -- the fit's composition rule.
        # Same-spectrum field from its own generator, so the in-plane spectrum is untouched.
        from scipy.ndimage import gaussian_filter1d
        rng3 = np.random.default_rng(seed + 3_000_007)
        c2 = np.stack([
            np.real(np.fft.ifft2(amp * (rng3.standard_normal((h, w))
                                        + 1j * rng3.standard_normal((h, w)))))
            for _ in range(n)])
        if zc2_lz and zc2_lz > 0:
            c2 = gaussian_filter1d(c2, float(zc2_lz), axis=0, mode="wrap")
        csd2 = c2.std()
        if csd2 > 0:
            a2 = float(np.clip(zc2_amp, 0.0, 1.0))
            out = np.sqrt(1.0 - a2 ** 2) * out + a2 * (c2 / csd2)
            osd = out.std()
            out = out / osd if osd > 0 else out
    if band_amp and band_amp > 0:
        # separate generator, so the base field's draws are untouched and band_amp=0 is bit-exact
        s = _stripe_field(n, h, w, band_amp, band_ax, band_lz, band_axis, seed + 1_000_003)
        a_ = float(np.clip(band_amp, 0.0, 1.0))
        out = np.sqrt(1.0 - a_ ** 2) * out + a_ * s      # total sd stays 1
    return out


# The frequency band the loss looks at. Everything outside it is UNFITTED and therefore a
# prediction -- S1 measured a 27x deficit in power below k = 0.02, which is why this is a named
# constant now instead of a literal.
KLO, KHI = 0.02, 0.45


def _loss(d, t):
    """radial PSD shape + anisotropy RATIO + angular CURVE.

    All three terms are needed; each covers a blind spot of the others.

      l_scale  radial PSD shape, log space, renormalised over the band.
      l_ratio  the two-sector anisotropy ratio. Without it the curve term is diluted -- most
               sectors sit near 1, so a candidate 5x off on the ratio scored BETTER than one that
               matched it (measured: 0.0226 vs 0.0298).
      l_curve  the FULL 18-sector angular curve. Without it the ratio can be matched by a lobe
               pointing the WRONG WAY -- the ratio only compares sectors at 0 and 90 deg, so a
               narrow lobe parked at 140 deg reproduces it while the noise visibly streaks
               DIAGONALLY against real data that streaks VERTICALLY. Measured on arm B
               (fit theta = -35.6 deg, p = 6.77, loss 0.0366) and caught by looking at the image,
               not at the number.
    """
    k = d["k"]
    m = (k >= KLO) & (k <= KHI) & ~np.isnan(d["rpsd"]) & ~np.isnan(t["rpsd"])
    if m.sum() < 5:
        return np.inf
    a = np.log10(d["rpsd"][m] / d["rpsd"][m].sum())
    b = np.log10(t["rpsd"][m] / t["rpsd"][m].sum())
    l_scale = float(np.mean((a - b) ** 2))

    l_ratio, l_curve = 0.0, 0.0
    for i, band in enumerate(M.BANDS):
        l_ratio += (np.log10(max(d["aniso"][i], 1e-6))
                    - np.log10(max(t["aniso"][i], 1e-6))) ** 2
        va, vb = d["en"][band], t["en"][band]
        ok = (va > 0) & (vb > 0)
        if ok.any():
            l_curve += float(np.mean((np.log10(va[ok]) - np.log10(vb[ok])) ** 2))
    l_ratio /= len(M.BANDS)
    l_curve /= len(M.BANDS)

    return 2.0 * l_scale + l_ratio + 2.0 * l_curve


NAMES = ["a", "logkc", "logb", "logB", "theta", "logp", "logw"]
LO = np.array([-4.0, -1.7, -0.7, -2.0, -90.0, -0.3, -6.0])
HI = np.array([+4.0, +0.3, +0.9, +3.0, +90.0, +1.3, +3.0])


def _clip(v):
    return np.clip(np.asarray(v, float), LO, HI)


def _unpack(v):
    a, logkc, logb, logB, theta, logp, logw = _clip(v)
    return dict(a=a, kc=10 ** logkc, b=10 ** logb, B=10 ** logB, theta=theta,
                p=10 ** logp, white=10 ** logw)


def fit(t, shape=(8, 256, 256), verbose=True, starts=None, maxiter=1200):
    """`starts` / `maxiter` tune the multi-start budget; the defaults are the production fit.

    A reduced budget (fewer starts, lower maxiter) exists for the interactive workbench, where
    a fit runs while the user waits -- callers own the quality/latency trade and should record
    which budget produced a stored fit.
    """
    def obj(v):
        try:
            n = spectral_noise(shape, **_unpack(v))
            if not np.isfinite(n).all() or n.std() == 0:
                return np.inf
            return _loss(M.describe(n), t)
        except Exception:
            return np.inf

    if starts is None:
        starts = [(a0, t0, kc0) for a0 in (-2.0, -1.0, 0.0, 1.0, 2.0)
                  for t0 in (0.0, 90.0) for kc0 in (-0.6, -0.1)]
    best, bx = None, None
    for a0, t0, kc0 in starts:
        x0 = [a0, kc0, 0.3, 1.0, t0, 0.0, -1.0]
        r = minimize(obj, x0, method="Nelder-Mead",
                     options=dict(maxiter=maxiter, fatol=1e-5, xatol=1e-3))
        if np.isfinite(r.fun) and (best is None or r.fun < best):
            best, bx = float(r.fun), _clip(r.x)
            if verbose:
                print(f"    a {bx[0]:5.2f}  loss {best:.4f}")
    return bx, best


def main():
    print(M.summary_header())
    results, fitted = {}, {}
    for name, path in TARGETS.items():
        real = tifffile.imread(path)
        t = M.describe(real)
        print(M.summary_row(f"TARGET {name}", t))
        print(f"  fitting {name} ...")
        x, L = fit(t)
        prm = _unpack(x)
        n = spectral_noise((24, 256, 256), seed=7, **prm)
        n = n / n.std() * t["sd"]
        d = M.describe(n)
        print(M.summary_row("  SPECTRAL fit", d))
        print("    " + "  ".join(f"{k}={v:.4g}" for k, v in prm.items())
              + f"   sd={t['sd']:.4f}   loss={L:.4f}\n")
        results[name] = (real, t, n, d, prm, L)
        fitted[name] = dict(**{k: float(v) for k, v in prm.items()},
                            sd=float(t["sd"]), loss=float(L),
                            target_k_half=float(t["k_half"]), fit_k_half=float(d["k_half"]),
                            target_aniso=[float(x) for x in t["aniso"]],
                            fit_aniso=[float(x) for x in d["aniso"]])

    for name, (real, t, n, d, prm, L) in results.items():
        fig, ax = plt.subplots(1, 5, figsize=(23, 4.0))
        for j, (img, ttl) in enumerate(((real[len(real) // 2], f"REAL {name}"),
                                        (n[len(n) // 2], "SPECTRAL fit"))):
            lo, hi = np.percentile(img, (1, 99))
            ax[j].imshow(img, cmap="gray", vmin=lo, vmax=hi)
            ax[j].set_title(ttl, fontsize=10); ax[j].set_xticks([]); ax[j].set_yticks([])
        ax[2].loglog(t["k"], t["rpsd"], "k-", lw=2.4, label="real")
        ax[2].loglog(d["k"], d["rpsd"], "r-", lw=1.6, label="fit")
        ax[2].set_title("2 — radial PSD", fontsize=10)
        ax[2].set_xlabel("k (cycles/px)"); ax[2].set_ylabel("power")
        for j, band in enumerate(M.BANDS[:2]):
            ax[3 + j].plot(t["ang"], t["en"][band], "k-o", lw=2.4, ms=3, label="real")
            ax[3 + j].plot(d["ang"], d["en"][band], "r-o", lw=1.6, ms=3, label="fit")
            ax[3 + j].set_yscale("log"); ax[3 + j].set_xlim(0, 180)
            ax[3 + j].set_xticks([0, 45, 90, 135, 180])
            ax[3 + j].set_title(f"3 — direction k {band[0]:.2f}–{band[1]:.2f}", fontsize=10)
            ax[3 + j].set_xlabel("angle of k (deg)")
        for x in ax[2:]:
            x.grid(alpha=.3); x.legend(fontsize=8)
        fig.suptitle(f"{name} — spectral model   "
                     + "  ".join(f"{k}={v:.3g}" for k, v in prm.items())
                     + f"   loss {L:.4f}", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .92))
        fig.savefig(HERE / f"spectral_{name}.png", dpi=115)
        print(f"wrote spectral_{name}.png")
    (HERE / "spectral_fit.json").write_text(json.dumps(fitted, indent=2))
    print("wrote spectral_fit.json")


if __name__ == "__main__":
    main()
