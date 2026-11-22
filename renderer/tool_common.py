"""Shared helpers of the clean-side tools: reading base stacks and the interior and floor classes of a volume."""
import numpy as np, tifffile
from window_metrics import window


def read_base(path, s, ws, full_shape=None):
    """Read a base stack as float32; it is windowed only when it has the full stored volume's shape (chain stacks
    can already be window-sized)."""
    import render_layers as RL
    v = tifffile.imread(path).astype(np.float32)
    full = tuple(full_shape) if full_shape is not None else tuple(RL._read_volume(str(s["labels"])).shape)
    return window(v, ws) if tuple(v.shape) == full else v


def interior_class(vol, s):
    """the interior class of the volume (the class page's declaration; class 0 when none is declared)"""
    return int(s["interior"]) if s.get("interior") is not None else 0

def floor_class(vol, s):
    """where the noise floor is measured: the declared floor class, else the interior class"""
    if s.get("floor_class") is not None:
        return int(s["floor_class"])
    return interior_class(vol, s)

def floor_ratio_bg(real, crop, labels, cl, lo=0.35, hi=0.5, min_frac=0.05):
    """the real-over-crop high-band floor ratio measured on the interior of class `cl` of the window (eroded 3 px per
    slice) instead of the whole window: the whole-window band carries structure where the matrix class is textured,
    and the noise level varies with position. Falls back to the whole-window ratio when
    the class covers less than `min_frac` of the window. Per-slice 2-D PSD of the masked, mean-removed slice,
    normalised by the mask area, averaged over 25 slices; the crop the same with a full mask."""
    import class_spectra as CS
    from scipy import ndimage
    m = np.stack([ndimage.binary_erosion(sl, iterations=3) for sl in labels == cl])
    if m.mean() < min_frac:
        return float(CS.floor_ratio(np.asarray(real, np.float64), crop))
    def power(v, mk):
        Z, Y, X = v.shape; k = np.hypot(np.fft.fftfreq(Y)[:, None], np.fft.fftfreq(X)[None, :]); band = (k >= lo) & (k < hi); acc = 0.0; n = 0
        for z in range(0, Z, max(1, Z // 25)):
            w = mk[z].astype(np.float64)
            if w.mean() < 0.05:
                continue
            x = (np.asarray(v[z], np.float64) - v[z][mk[z]].mean()) * w; acc += (np.abs(np.fft.fft2(x)) ** 2 / w.sum())[band].mean(); n += 1
        return acc / max(n, 1)
    return float(power(real, m) / power(crop, np.ones(crop.shape, bool)))
