"""The three noise-similarity metrics, in one place.

Identical definitions to the notebook's section 10 — import them here so the notebook and the
tuner cannot drift apart:

    from noise_metrics import stats_marginal, radial_psd, angular_energy, summary_row

  1  marginal   sd (strength) + skew / excess kurtosis (shape, scale-free)
  2  scale      radially averaged power spectrum -- direction averaged out
  3  direction  angular energy per frequency band -- scale separated out

Everything is computed per source on the PIXEL grid. No physical-unit conversion is involved.
"""
import numpy as np
from scipy.stats import skew, kurtosis

BANDS = [(0.02, 0.08), (0.08, 0.20), (0.20, 0.45)]


def _slices(stack):
    a = np.asarray(stack, dtype=np.float64)
    if a.ndim == 2:
        a = a[None]
    return [s - s.mean() for s in a]


def stats_marginal(stack):
    v = np.concatenate([s.ravel() for s in _slices(stack)])
    sd = v.std()
    return dict(sd=sd, skew=float(skew(v)), exkurt=float(kurtosis(v)))


def psd2d(stack, window=True):
    """Mean 2D power spectrum over slices, DC removed, normalised to unit total power."""
    sl = _slices(stack)
    h, w = sl[0].shape
    win = np.outer(np.hanning(h), np.hanning(w)) if window else 1.0
    P = np.zeros((h, w))
    for s in sl:
        P += np.abs(np.fft.fft2(s * win)) ** 2
    P = np.fft.fftshift(P / len(sl))
    P[h // 2, w // 2] = 0.0
    return P / P.sum()


def _kgrid(shape):
    h, w = shape
    ky, kx = np.mgrid[-(h // 2):h - h // 2, -(w // 2):w - w // 2]
    return kx / float(w), ky / float(h)


def radial_psd(stack, nbins=60, kmax=0.5, window=True, P=None):
    P = psd2d(stack, window) if P is None else P
    kx, ky = _kgrid(P.shape)
    r = np.hypot(kx, ky)
    edges = np.linspace(0, kmax, nbins + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    pv = P.ravel()
    out = np.full(nbins, np.nan)
    for b in range(nbins):
        m = idx == b
        if m.any():
            out[b] = pv[m].mean()
    return (edges[:-1] + edges[1:]) / 2, out


def angular_energy(stack, bands=BANDS, nsec=18, window=True, P=None):
    """Power vs direction of k within each band, normalised to mean 1.

    Angle 0 = k along x -> image varies along x -> correlation SHORT along x.
    A peak at 0 deg therefore means the noise is streaked along y.
    """
    P = psd2d(stack, window) if P is None else P
    kx, ky = _kgrid(P.shape)
    r = np.hypot(kx, ky)
    th = np.degrees(np.arctan2(ky, kx)) % 180.0
    edges = np.linspace(0, 180, nsec + 1)
    ang = (edges[:-1] + edges[1:]) / 2
    out = {}
    for lo, hi in bands:
        band = (r >= lo) & (r < hi)
        v = np.array([P[band & (th >= edges[s]) & (th < edges[s + 1])].mean()
                      for s in range(nsec)])
        out[(lo, hi)] = v / (np.nanmean(v) or 1.0)
    return ang, out


def k_half(k, p):
    """Frequency below which half the (radially weighted) power sits. Lower = coarser."""
    good = ~np.isnan(p)
    c = np.cumsum(p[good] * k[good])
    return float(np.interp(0.5, c / c[-1], k[good]))


def aniso(ang, en, band):
    """power along kx / power along ky in that band. >1 streaked along y, <1 along x."""
    v = en[band]
    a = v[(ang < 15) | (ang > 165)].mean()
    b = v[(ang > 75) & (ang < 105)].mean()
    return float(a / b) if b else np.nan


def describe(stack, bands=BANDS):
    """All three metrics in one dict — this is the thing the tuner matches."""
    P = psd2d(stack)
    m = stats_marginal(stack)
    k, p = radial_psd(stack, P=P)
    ang, en = angular_energy(stack, bands, P=P)
    return dict(**m, k=k, rpsd=p, k_half=k_half(k, p), ang=ang, en=en,
                aniso=[aniso(ang, en, b) for b in bands])


def summary_row(name, d, bands=BANDS):
    return (f"{name[:30]:32s} {d['sd']:9.4f} {d['skew']:8.3f} {d['exkurt']:9.3f} "
            f"{d['k_half']:8.4f}  " + "  ".join(f"{a:9.2f}" for a in d["aniso"]))


def summary_header(bands=BANDS):
    return (f"{'':32s} {'sd':>9s} {'skew':>8s} {'ex.kurt':>9s} {'k_half':>8s}  "
            + "  ".join(f"{f'aniso {lo:.2f}-{hi:.2f}':>9s}" for lo, hi in bands))


# ---------------------------------------------------------------------------------------------
# BANDING — the feature the radial PSD and the band-averaged angular energy cannot see.
#
# WHY THIS AND NOT AN ACF RIDGE ESTIMATOR. The feature is "the noise carries a component nearly
# constant along one axis". The column mean IS that component: the constant part survives
# averaging while the independent part falls as 1/Y. So the statistic is one ratio, its null is
# 1.0 by construction rather than by calibration, and it has no dominant-axis search, no annulus
# geometry and no isotropic-blur null family to go wrong. Both axes are always returned, because
# a one-sided version of this metric is how arm A was misread in the first place.
# ---------------------------------------------------------------------------------------------
def _detrend_plane(sl):
    """Remove a fitted plane. The smooth low-frequency background gradient is not noise, and it
    would otherwise dominate the column means -- which is exactly what this metric reads."""
    h, w = sl.shape
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.stack([np.ones(h * w), yy.ravel(), xx.ravel()], 1).astype(np.float64)
    c, *_ = np.linalg.lstsq(A, sl.ravel().astype(np.float64), rcond=None)
    return sl - (A @ c).reshape(h, w)


def col_excess_per_slice(stack, nmax: int = 48):
    """Per-slice (excess_along_y, excess_along_x). 1.0 = independent noise, in both axes.

    Returned per slice rather than averaged so the caller can quote the estimator's OWN scatter.
    Each slice is an independent estimate of the same quantity, so the slice count changes the
    NOISE of the mean and not its expectation -- which is why a real/artificial slice-count
    mismatch is survivable here in a way it was not for the ACF ridge.
    """
    st = np.asarray(stack)
    zs = np.linspace(0, st.shape[0] - 1, min(nmax, st.shape[0])).astype(int)
    ey, ex = [], []
    for z in zs:
        d = _detrend_plane(np.asarray(st[z], np.float64))
        d -= d.mean()
        Y, X = d.shape
        v = d.var()
        if v <= 0:
            continue
        ey.append(d.mean(0).var() / (v / Y))
        ex.append(d.mean(1).var() / (v / X))
    return np.asarray(ey, float), np.asarray(ex, float)


def col_excess(stack, nmax: int = 48):
    """Mean (excess_along_y, excess_along_x)."""
    ey, ex = col_excess_per_slice(stack, nmax)
    if ey.size == 0:
        return float("nan"), float("nan")
    return float(ey.mean()), float(ex.mean())


def col_excess_null(shape, n=12, seed=0, nmax: int = 48):
    """The white-noise floor for THIS frame and THIS slice count, measured not assumed.

    The metric's expectation under independence is 1.0 analytically, but its SCATTER depends on
    the frame and on how many slices are averaged, and several target frames are small. Threshold
    is mean + 3 sd of `n` draws.
    """
    rng = np.random.default_rng(seed)
    ys, xs = [], []
    for _ in range(n):
        y, x = col_excess(rng.standard_normal(shape), nmax)
        ys.append(y)
        xs.append(x)
    ys, xs = np.asarray(ys), np.asarray(xs)
    return {"y_mean": float(ys.mean()), "y_sd": float(ys.std(ddof=1)),
            "x_mean": float(xs.mean()), "x_sd": float(xs.std(ddof=1)),
            "y_thresh": float(ys.mean() + 3 * ys.std(ddof=1)),
            "x_thresh": float(xs.mean() + 3 * xs.std(ddof=1)),
            # ⛔ TWO-SIDED. The metric is a ratio to independent noise, so it departs from 1.0 in
            # BOTH directions: > 1 is banding (the arm-B feature), < 1 is SUPPRESSION (the arm-A
            # feature -- its anisotropic notch at kx~0 kills the row means). A one-sided floor
            # reports arm A's defining property as "nothing here", which is the same mistake the
            # `col_excess` docstring warns about one screen above.
            "y_lo": float(ys.mean() - 3 * ys.std(ddof=1)),
            "x_lo": float(xs.mean() - 3 * xs.std(ddof=1)),
            "n": int(n), "shape": [int(v) for v in shape]}
