"""Missing-wedge geometry and filters for the cryo-ET clean.
Tilt geometry: the beam tilts about the in-plane tilt axis; the central-slice theorem samples, for
tilt theta, the Fourier plane perpendicular to the beam. With the tilt axis along array axis `axis`
(1 = y, 2 = x) the sampled set in the (k_perp, kz) plane is the fan of directions
    phi = atan2(kz, k_perp) in [-theta_max, -theta_min]   (mod 180 deg; sign fixed by `sign`),
and the missing wedge is the complement around the kz axis. `wedge_mask` builds the binary mask on
a volume's FFT grid; `apply_wedge` zeroes the wedge (a Fourier-space approximation; forward/back
projection would be the fuller model). `apply_angular` is the soft wedge: a data-derived angular
weight, optionally times a radial contrast transfer. The orientation (`axis`, `sign`) is measured
on the noise crop's own 3-D spectrum (wedge_check.py).
"""
import numpy as np
from scipy import fft as sfft

def _angles(shape, axis):
    kz = np.fft.fftfreq(shape[0])[:, None, None]
    ky = np.fft.fftfreq(shape[1])[None, :, None]; kx = np.fft.fftfreq(shape[2])[None, None, :]
    kp = ky if axis == 1 else kx                       # in-plane component perpendicular to the tilt axis
    kp = np.broadcast_to(kp, (shape[0], shape[1] if axis == 1 else 1, 1 if axis == 1 else shape[2]))
    return np.broadcast_to(kz, kp.shape), kp

def wedge_mask(shape, axis, tilt_range=(-66.0, 36.0), sign=1):
    """True where Fourier space is sampled. `axis`: array axis of the tilt axis (1 = y, 2 = x).
    tilt_range (deg): (theta_min, theta_max). sign: +1 or -1 flips the asymmetric fan."""
    kz, kp = _angles(shape, axis)
    phi = np.degrees(np.arctan2(sign * kz, kp))        # in (-180, 180]
    phi = (phi + 90.0) % 180.0 - 90.0                   # fold to (-90, 90]: lines through the origin
    lo, hi = -tilt_range[1], -tilt_range[0]             # phi = -theta
    m = (phi >= lo) & (phi <= hi)
    m = m | ((kz == 0) & (kp == 0))                     # the tilt-axis line is always sampled
    full = np.ones(shape, bool)
    if axis == 1:
        full &= m.reshape(shape[0], shape[1], 1)
    else:
        full &= m.reshape(shape[0], 1, shape[2])
    return full

def apply_wedge(vol, axis, tilt_range=(-66.0, 36.0), sign=1, pad=16):
    """Zero the missing wedge of `vol` (mean removed, reflect-padded in z and across the tilt axis so
    the non-periodic volume does not wrap, then cut back). Returns float32 of the same shape."""
    v = np.asarray(vol, np.float64); mu = v.mean()
    pw = [(pad, pad), (0, 0), (0, 0)]
    pw[2 if axis == 1 else 1] = (pad, pad)
    vp = np.pad(v, pw, mode="reflect"); vp -= vp.mean()
    m = wedge_mask(vp.shape, axis, tilt_range, sign)
    out = np.real(sfft.ifftn(sfft.fftn(vp, workers=-1) * m, workers=-1))
    sl = tuple(slice(p0, n - p1) for (p0, p1), n in zip(pw, vp.shape))
    return (out[sl] + mu).astype(np.float32)

def sampled_fraction(shape, axis, tilt_range=(-66.0, 36.0), sign=1):
    return float(wedge_mask(shape, axis, tilt_range, sign).mean())

# ---------------------------------------------------------------------------------------------
# data-derived angular transfer (soft wedge): the crop's angular power profile in the (kz, k_perp)
# plane, normalised to its central plateau, square-rooted (power -> amplitude), clipped to [0, 1].
def angular_weight(angle_centres, profile, plateau_halfwidth=15.0, smooth_deg=0.0):
    """returns (angle centres, weight). smooth_deg > 0: the weight is smoothed over angle by a Gaussian of that sigma
    (periodic over 180 deg). Sharp fan edges make the renderer's hard-edged elements ring; the apodisation removes the
    ringing while keeping the measured transfer."""
    c = np.asarray(angle_centres, float); p = np.asarray(profile, float)
    pl = np.nanmedian(p[np.abs(c) <= plateau_halfwidth])
    w = np.sqrt(np.clip(np.nan_to_num(p / pl, nan=0.0), 0.0, 1.0))
    if smooth_deg and smooth_deg > 0:
        step = float(c[1] - c[0]); h = int(np.ceil(3 * smooth_deg / step)); off = np.arange(-h, h + 1) * step
        k = np.exp(-0.5 * (off / smooth_deg) ** 2); k /= k.sum()
        w = sum(kk * np.roll(w, -i) for i, kk in zip(range(-h, h + 1), k))        # periodic over the 180 deg of bins
    return c, w

def synthetic_weight(fan_lo, fan_hi, roll_deg=12.0, floor=0.05, nb=36):
    """a smooth symmetric-shaped fan for volumes whose crop is too small for a trustworthy measured profile
    (e.g. too few slices): weight 1 inside the fan, a raised-cosine roll-off of width roll_deg centred on each
    edge, `floor` outside (the measured profiles never reach zero)."""
    edges = np.linspace(-90, 90, nb + 1); c = 0.5 * (edges[1:] + edges[:-1])
    def ramp(x):                                                    # 1 well inside, 0 well outside, cosine across the edge
        return np.clip(0.5 * (1 + np.cos(np.pi * np.clip(x / roll_deg + 0.5, 0, 1))), 0, 1)
    f = ramp(fan_lo - c) * ramp(c - fan_hi)
    return c, floor + (1.0 - floor) * f

def pad_widths(shape, axis, pad=16):
    """reflect padding of apply_angular: z and the in-plane axis perpendicular to the tilt axis"""
    pw = [(pad, pad), (0, 0), (0, 0)]; pw[2 if axis == 1 else 1] = (pad, pad); return pw

def angular_grid(shape, axis, angle_centres, weight):
    """the soft-wedge weight on the FFT grid of a (padded) volume of `shape`, broadcastable (n0, n1, 1) or (n0, 1, n2)"""
    kz, kp = _angles(shape, axis)
    phi = (np.degrees(np.arctan2(kz, kp)) + 90.0) % 180.0 - 90.0
    c = np.asarray(angle_centres, float); w = np.asarray(weight, float)
    cc = np.r_[c[-1] - 180.0, c, c[0] + 180.0]; ww = np.r_[w[-1], w, w[0]]
    W = np.interp(phi, cc, ww)
    W[(kz == 0) & (kp == 0)] = 1.0
    return W.reshape(shape[0], shape[1], 1) if axis == 1 else W.reshape(shape[0], 1, shape[2])

def filter_grid(shape, axis, angle_centres, weight, radial=None):
    """the weight apply_angular multiplies into the FFT of the PADDED volume of `shape`: wedge x radial transfer"""
    W = angular_grid(shape, axis, angle_centres, weight)
    return W * radial(shape) if radial is not None else W

def apply_angular(vol, axis, angle_centres, weight, pad=16, radial=None, W=None):
    """Multiply the FFT by weight(phi), phi = angle of (kz, k_perp) from the in-plane axis, folded to
    (-90, 90], interpolated between the profile's bin centres (periodic over 180 deg).
    radial: callable shape -> 3-D weight on the padded FFT grid (e.g. contrast_transfer.radial_weight,
    the contrast transfer as a function of |k|, central-slice theorem: every sampled component came from a projection
    in which its frequency was |k|); multiplied into the same pass. The mean is removed before and restored after,
    so the volume's mean survives a transfer with zero response at k = 0.
    W: the finished weight grid for the padded shape (= filter_grid(...)), when the caller keeps it between calls
    (the tuner preview); otherwise it is built here."""
    v = np.asarray(vol, np.float64); mu = v.mean()
    pw = pad_widths(v.shape, axis, pad)
    vp = np.pad(v, pw, mode="reflect"); vp -= vp.mean(); shape = vp.shape      # demean the PADDED volume (its mean differs
    if W is None:                                                              # from mu; a residual mean would shift the output)
        W = filter_grid(shape, axis, angle_centres, weight, radial)
    out = np.real(sfft.ifftn(sfft.fftn(vp, workers=-1) * W, workers=-1))
    sl = tuple(slice(p0, n - p1) for (p0, p1), n in zip(pw, vp.shape))
    return (out[sl] + mu).astype(np.float32)
