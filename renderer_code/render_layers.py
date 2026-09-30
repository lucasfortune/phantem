"""Layer-cached phantom generator. ONE renderer for any dataset.

`tuner_server.py` is a transport over this module and `tuner.html` is a UI over that; the batch
render calls the same functions with the same config dict, so there is no transcription step.

WHAT IS DIFFERENT FROM AN EARLIER RENDERER — the six measured causes of the phantom's
"too dark, too hard-edged, stacked" objects:

  1. The within-class residual was rendered as a variance-matched RANDOM FIELD, which makes signal
     into noise by construction. Here the OBJECTS carry the structure and `L2_smooth` is a
     residual that defaults LOW.
  2. `place_specks` had NO overlap constraint and did `field -= k` per object, so overlaps
     stacked to 2x/3x depth. Here placement enforces a MINIMUM CENTRE DISTANCE (kd-tree, greedy)
     and the splat is nearest-centre, `clip(r - dist + 0.5, 0, 1)`, which cannot stack at all.
     The separation is GLOBAL: every enabled spec of every class goes through ONE combined pass
     (`place_objects_multi`), because a pass per spec makes min_sep an intra-spec constraint only
     and a class may carry more than one object population at once.
  3. The PSF blur ran BEFORE the texture loop, so specks were added perfectly sharp.
     Here:  clean = blur(L0_fill + L1_objects + L2_smooth, psf_sigma);  noisy = clean + noise*gain.
     Blur LAST over structure, noise AFTER blur.
  4. The speck field was rescaled to hit a variance target, so object depth was whatever filled a
     budget and the re-centring left a positive pedestal between objects. Here `contrast` is a
     DECLARED SIGNED OFFSET from the host class in grey units. No rescale, no re-centring.
  5. An earlier mask builder made a catch-all class as the COMPLEMENT of the background, so it
     OVERLAPPED every other sub-class and 12.4 % of voxels received texture twice. Here everything
     is derived from a MUTUALLY EXCLUSIVE label volume: `L0_fill` is `lut_array[label_slice]`, a
     take, and the class membership of a pixel is `cls_of[label_slice]`, one integer per pixel.
  6. `density=0.004` with `r_nm=(10,30)` at 4 nm/px is 4.1x over random close packing -- no
     placement algorithm can satisfy it. The user-facing knob is COVERAGE (occupied fraction of
     the host class); the count is derived, the RCP bound is checked, and `placement` reports
     requested vs placed vs max_feasible on every render.

GEOMETRY IS ABSOLUTE, NOT ROI- OR WINDOW-RELATIVE

  Every generated field is produced at the source's FULL (Y, X) and sliced, and every object is
  placed in FIXED blocks of ABSOLUTE volume z. Nothing a user does to the view -- pan, zoom,
  scrub -- may change what is generated, or the tuner shows something the batch render will not
  reproduce. That applies to `L2_smooth`, to `L3_noise`, and to placement.

PUBLIC API

    load_source_from_files(image, labels, nm_per_px, noise) -> Source   from user files
    load_noise(path)               -> dict    {params, band, sd} from a modeller JSON
    measure_classes(src)           -> dict    {name: {id, frac, mean, sd, sd_core, texture}}
    default_config(src)            -> dict    the §5 schema, from measurement
    place_objects_multi(cls_block, entries, nm_per_px, block_index) -> centres, radii, spec, reps
    place_objects(mask_block, spec, nm_per_px)        single-spec wrapper over the same pass
    Renderer(src).render(z, config, roi=None, want=(...), want_metrics=False, levels=None,
                         level_pct=None) -> dict   (§6.1, plus `warnings`)

    Renderer(src).render_arrays(z, config, roi=None)  -> raw float32 layers, for the batch render
    describe_cached(img, geom)            -> the noise_metrics.describe() dict, ~2.5x faster

    python render_layers.py               # runs the self-test in §SELF-TEST; EXITS NON-ZERO on
                                          # any failed check or any control that failed to fire
"""
from __future__ import annotations

import base64
import csv
import json
import math
import os
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

# Standalone copy: the sibling modules (noise_metrics, spectral_noise) are vendored next to this
# file, so the local copies resolve first.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import noise_metrics as NM                                                      # noqa: E402
from spectral_noise import spectral_noise, _stripe_field                      # noqa: E402

# ---------------------------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------------------------
BLOCK_DEPTH = 32           # F3: placement blocks, in ABSOLUTE volume z. Never window-relative.
MAX_NEIGHBOUR_BLOCKS = 4   # hard cap on the cross-block halo, so a silly min_sep cannot blow up
PHI_RCP = 0.64             # random close packing of equal spheres -- the feasibility ceiling
OVERSAMPLE = 3.0           # candidate pool size relative to the requested count
MAX_CANDIDATES = 200_000
MEASURE_SLICES = 8         # z-planes sampled by measure_classes() for sd_core ONLY -- the
                           # mean/sd/frac pass runs every plane (see its docstring for the
                           # measured miss that forced this)
ZERO_SUM_PLANES = None     # z-planes sampled to compute the ZERO-SUM offsets, PER VOLUME.
                           # ⛔ `None` = EVERY plane, so the offset is the EXACT volume mean and
                           # carries no estimator error at all.
                           # ⚠️ It was a 16-plane SAMPLE first, and the sample was measured and
                           # REJECTED. A criterion of the smallest N in {4,8,16,32} whose SE is
                           # <= 5 % of the source's between-class contrast picked 16 on one probe
                           # and NOTHING QUALIFIED on another (best 0.125 at N=32). Measured
                           # consequence: sampling FIXED the big classes decisively (a bulk class
                           # -1.491 -> ~0 in units of class contrast) while INJECTING noise into
                           # small ones (a 334-px class, +0.087 -> -0.085; another -0.086 ->
                           # -0.275), i.e. it made 8 of 12 and 3 of 6 classes worse.
                           # Rather than weaken the criterion, the estimator was removed. Cost of
                           # every plane instead of 16, measured over four configs: 2.2-18.4 s per
                           # config, 3-62 % of that source's full-stack render, and it is computed
                           # once and cached.
                           # Per VOLUME and not per plane (ratified by Lucas 2026-08-21): a
                           # per-plane correction would force EVERY plane's class mean to
                           # `intensity`, deleting the real z-variation in object density.
PSF_TRUNCATE = 4.0         # F8: scipy gaussian_filter's DEFAULT truncation, in sigma. The halo
                           # and the filter must use the SAME number or the ROI stops matching
                           # the full frame. Passed explicitly to gaussian_filter, not assumed.
NOISE_Z_CACHE = 6          # F1/F2: full-frame noise planes kept, keyed by (params, seed, z)
DELIVERED_MIN_RATIO = 0.8  # F5: warn when delivered coverage < this x requested
DELIVERED_MIN_PX = 200     # F5: ... but only when the host class has enough pixels ON THE SLICE
                           # for the area fraction to mean anything. Reported either way.


# ---------------------------------------------------------------------------------------------
# PNG (stdlib only -- no PIL in the venv, and none is being added)
# ---------------------------------------------------------------------------------------------
def _chunk(tag: bytes, data: bytes) -> bytes:
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def png_bytes(arr: np.ndarray, level: int = 1) -> bytes:
    """uint8 (H,W) grey or (H,W,3) RGB -> PNG bytes. level=1 keeps encode ~5 ms at 512^2."""
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    if a.ndim == 2:
        ctype, ch = 0, 1
    elif a.ndim == 3 and a.shape[2] == 3:
        ctype, ch = 2, 3
    else:
        raise ValueError(f"png_bytes: bad shape {a.shape}")
    h, w = a.shape[:2]
    raw = np.zeros((h, w * ch + 1), np.uint8)
    raw[:, 1:] = a.reshape(h, w * ch)
    return (b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(raw.tobytes(), level))
            + _chunk(b"IEND", b""))


def png_b64(arr: np.ndarray, level: int = 1) -> str:
    return base64.b64encode(png_bytes(arr, level)).decode("ascii")


def to_u8(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(img)), float(np.nanmax(img))
        if hi <= lo:
            hi = lo + 1.0
    v = (np.asarray(img, np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(v, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------
# metrics with cached bin geometry
#
# describe(512^2) is 77 % python loops and 19 % FFT, so np.bincount alone buys almost nothing.
# The win comes from caching the k-grid and the per-bin index sets for a FIXED (H,W).
# The per-bin reduction is done as `g[s:e].mean()` on a stably-sorted gather, which is the SAME
# elements in the SAME order as noise_metrics' `pv[idx == b].mean()` -- so the result is
# bit-identical, not merely close. `python render_layers.py` measures the difference.
# ---------------------------------------------------------------------------------------------
class MetricGeom:
    """Cached k-grid + bin index sets for one (H, W). Invalidate on ROI change."""

    def __init__(self, shape, nbins: int = 60, kmax: float = 0.5, bands=None, nsec: int = 18):
        h, w = shape
        self.shape = (h, w)
        self.nbins, self.kmax, self.nsec = nbins, kmax, nsec
        self.bands = list(NM.BANDS if bands is None else bands)
        self.win = np.outer(np.hanning(h), np.hanning(w))
        kx, ky = NM._kgrid((h, w))
        r = np.hypot(kx, ky).ravel()
        th = (np.degrees(np.arctan2(ky, kx)) % 180.0).ravel()

        redges = np.linspace(0, kmax, nbins + 1)
        self.k = (redges[:-1] + redges[1:]) / 2
        ridx = np.digitize(r, redges) - 1
        self._rad = self._runs(ridx, nbins)

        aedges = np.linspace(0, 180, nsec + 1)
        self.ang = (aedges[:-1] + aedges[1:]) / 2
        sec = np.digitize(th, aedges) - 1
        self._ang = []
        for lo, hi in self.bands:
            b = (r >= lo) & (r < hi)
            key = np.where(b, sec, -1)
            self._ang.append(self._runs(key, nsec))

    @staticmethod
    def _runs(idx: np.ndarray, nbins: int):
        """-> (order, starts). `flat[order][starts[b]:starts[b+1]]` == `flat[idx == b]` exactly."""
        pos = np.flatnonzero((idx >= 0) & (idx < nbins))
        key = idx[pos]
        order = pos[np.argsort(key, kind="stable")]
        counts = np.bincount(key, minlength=nbins)
        return order, np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    def psd2d(self, img: np.ndarray) -> np.ndarray:
        """Same arithmetic as noise_metrics.psd2d for a single 2-D slice."""
        s = np.asarray(img, dtype=np.float64)
        s = s - s.mean()
        P = np.abs(np.fft.fft2(s * self.win)) ** 2
        h, w = self.shape
        P = np.fft.fftshift(P / 1)
        P[h // 2, w // 2] = 0.0
        return P / P.sum()

    def _bin_means(self, flat: np.ndarray, runs, n: int) -> np.ndarray:
        order, starts = runs
        g = flat[order]
        out = np.full(n, np.nan)
        for b in range(n):
            s, e = starts[b], starts[b + 1]
            if e > s:
                out[b] = g[s:e].mean()
        return out

    def describe(self, img: np.ndarray) -> dict:
        P = self.psd2d(img)
        flat = P.ravel()
        p = self._bin_means(flat, self._rad, self.nbins)
        en = {}
        for band, runs in zip(self.bands, self._ang):
            v = self._bin_means(flat, runs, self.nsec)
            # F10: `v / (np.nanmean(v) or 1.0)` does NOT guard -- np.nanmean of an all-NaN band
            # returns NaN and NaN is TRUTHY, so the `or 1.0` branch was unreachable. Explicit
            # isfinite-and-nonzero test instead.
            mu = float(np.nanmean(v)) if np.any(np.isfinite(v)) else float("nan")
            en[band] = v / (mu if (math.isfinite(mu) and mu != 0.0) else 1.0)
        m = NM.stats_marginal(img)
        return dict(**m, k=self.k, rpsd=p, k_half=NM.k_half(self.k, p), ang=self.ang, en=en,
                    aniso=[NM.aniso(self.ang, en, b) for b in self.bands])


_GEOM: dict = {}


def describe_cached(img: np.ndarray, shape=None) -> dict:
    key = tuple(shape or np.asarray(img).shape[-2:])
    g = _GEOM.get(key)
    if g is None:
        if len(_GEOM) > 4:
            _GEOM.pop(next(iter(_GEOM)))
        g = _GEOM[key] = MetricGeom(key)
    return g.describe(img)


# ---------------------------------------------------------------------------------------------
# noise model constants  (the spectrum parameters and the banding defaults the render path reads)
# ---------------------------------------------------------------------------------------------
_PRM_KEYS = ("a", "kc", "b", "B", "theta", "p", "white")

# ⛔ BANDING is NOT in `_PRM_KEYS` and must never be passed to the per-plane `spectral_noise`
# call. `_noise_plane` generates ONE z at a time with a per-z seed, so `spectral_noise`'s own
# `band_lz` smoothing (which acts along the z axis of a single call) would see n = 1 and do
# nothing -- the stripe pattern would be redrawn independently for every slice. That is measurably
# the wrong model: the real per-column profile correlates r = 0.71-0.87 between ADJACENT slices,
# decaying over ~10-20, against shuffled nulls of 0.28-0.64 (2026-08-19). The stripe field is
# therefore generated ONCE at full depth by `_stripe_bank` and indexed by z.
_BAND_KEYS = ("band_amp", "band_ax", "band_lz", "band_axis")
_BAND_DEFAULT = dict(band_amp=0.0, band_ax=-1.0, band_lz=6.0, band_axis="y")

# ⛔ AXIAL CORRELATION (the noise modeller's v2 term) is, like banding, NOT passed to the
# per-plane `spectral_noise` call: a single-plane call has n = 1 in z and the term would do
# nothing. The v1 note above `_noise_plane` claimed "consecutive planes of real noise are
# independent" -- MEASURED FALSE by the modeller's v2 study: adjacent-slice r = 0.15-0.95 across
# all six sample acquisitions, static component removed. The correlated component is therefore
# built per plane as a Gaussian-weighted sum of deterministically seeded neighbour planes
# (`_zc_plane`) -- absolute in z, cache-friendly, and never materialising a full-depth bank
# (a (Z,Y,X) bank is ~250 MB on the largest sample).
_ZC_KEYS = ("zc_amp", "zc_lz", "zc_kc", "zc_m", "zc2_amp", "zc2_lz")
_ZC_DEFAULT = dict(zc_amp=0.0, zc_lz=4.0, zc_kc=0.0, zc_m=4.0, zc2_amp=0.0, zc2_lz=0.75)
class Source:
    """One tunable source. `.labels[z]` and `.image[z]` give 2-D slices; `.names` is id -> class."""

    def __init__(self, sid, arm, label, image, labels, names, nm_per_px):
        self.id, self.arm, self.label = sid, arm, label
        self.image, self.labels, self.names = image, labels, names
        self.nm_per_px = float(nm_per_px)
        self.shape = tuple(labels.shape)
        # mutually-exclusive class table: cls_of[label_id] -> class index, lut index -> name
        self.class_names = sorted(set(names.values()))
        ci = {n: i for i, n in enumerate(self.class_names)}
        cap = max((int(v) for v in names), default=0) + 1
        self.cls_of = np.zeros(max(cap, 256), np.int16)
        for v, n in names.items():
            self.cls_of[int(v)] = ci[n]
        self.ids_of = {}
        for v, n in names.items():
            self.ids_of.setdefault(n, []).append(int(v))
        self._blk = {}
        self._measured = None
        self.crop_box = self.crop_kind = None      # unused for file sources; kept for the API
        self._vrange = None
        self._nsd = None
        self._fp = None
        self.noise = None                          # {params, band, sd, sd_from}, set by the loader
        self.full_shape = self.shape
        self.n_blocks = int(math.ceil(self.shape[0] / float(BLOCK_DEPTH)))

    # -- placement blocks, in ABSOLUTE volume coordinates -------------------------------------
    #
    # F3: the old `window_range(z)` quantised a 96-plane PLACEMENT WINDOW to 32 and seeded the
    # placement per window, so crossing a quantum re-rolled EVERY centre. Measured on the shipped
    # default: z 79 -> 80 shared 0 of 570 centres (0.0 %), and the object-support IoU collapsed
    # from a normal 0.60-0.68 to 0.033 / 0.0016 at the boundaries. A 256-plane stack had 7 such
    # discontinuities and the batch render inherited every one -- against the design contract, which
    # promises "object identity is stable as the slice slider moves".
    #
    # There is no window any more. z is partitioned into FIXED blocks in ABSOLUTE volume
    # coordinates; a block's objects are seeded from (spec seed, spec tag, BLOCK INDEX) and can
    # therefore never depend on which slice asked for them.
    def block_of(self, z):
        return int(z) // BLOCK_DEPTH

    def block_range(self, b):
        z0 = int(b) * BLOCK_DEPTH
        return z0, min(self.shape[0], z0 + BLOCK_DEPTH)

    def cls_block(self, b):
        """(z0, int8/int16 (D,Y,X) CLASS-index block) for absolute block `b`. LRU of 3."""
        z0, z1 = self.block_range(b)
        got = self._blk.get(b)
        if got is None:
            lab = np.stack([np.asarray(self.labels[k]) for k in range(z0, z1)])
            cb = self.cls_of[lab]
            cb = cb.astype(np.int8) if len(self.class_names) < 128 else cb
            if len(self._blk) >= 3:
                self._blk.pop(next(iter(self._blk)))
            got = self._blk[b] = cb
        return z0, got


_SOURCES: dict = {}
_INDEX: list | None = None


class _ArrayReader:
    """`reader[z]` -> 2-D slice of an in-memory volume; `.shape` is the full (Z, Y, X)."""

    def __init__(self, vol):
        self.vol = vol
        self.shape = vol.shape

    def __getitem__(self, z):
        return self.vol[int(z)]


def _read_volume(path):
    """Read a 2-D image or 3-D stack from .tif/.tiff, .mrc/.mrcs/.rec, or .npy into memory.

    A 2-D image is promoted to a single-plane (1, Y, X) stack so every caller sees a stack.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no such file: {p}")
    suf = p.suffix.lower()
    if suf in (".tif", ".tiff"):
        a = tifffile.imread(str(p))
    elif suf == ".npy":
        a = np.load(str(p))
    elif suf in (".mrc", ".mrcs", ".rec", ".map", ".st", ".ali"):
        import mrcfile
        with mrcfile.open(str(p), permissive=True, mode="r") as mrc:
            a = np.array(mrc.data)
    else:
        raise ValueError(f"{p}: unsupported file type {suf!r} (use .tif/.tiff, .mrc, or .npy)")
    a = np.asarray(a)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3:
        raise ValueError(f"{p}: expected a 2-D image or 3-D stack, got shape {tuple(a.shape)}")
    return a


def _noise_entry(d, p):
    """Peel a one-entry container {name: model} down to the model itself.

    The modeller can write several fits keyed by name; a noise FILE for the tuner must name a
    single model, so more than one entry is an error rather than a silent pick.
    """
    if isinstance(d, dict) and "params" not in d and not all(k in d for k in _PRM_KEYS):
        entries = {k: v for k, v in d.items()
                   if isinstance(v, dict) and not str(k).startswith("_")}
        if len(entries) == 1:
            return next(iter(entries.values()))
        if len(entries) > 1:
            raise ValueError(f"{p}: holds {len(entries)} noise models ({list(entries)[:6]}); "
                             f"give a file with a single model, or split it")
    return d


def load_noise(path) -> dict:
    """Load a noise model written by the spectral-noise modeller.

    Returns {params, band, sd, sd_from}. Accepts either the nested shape
    {"params": {...}, "band": {...}, "sd": ...} or a FLAT shape with the spectrum parameters
    (a, kc, b, B, theta, p, white) and sd at the top level; `band_*` keys are optional and default
    to no banding. `sd` is REQUIRED -- it is the noise amplitude in the image's own grey units.
    """
    p = Path(path)
    d = _noise_entry(json.loads(p.read_text()), p)
    if isinstance(d.get("params"), dict):
        raw, band_src = d["params"], (d.get("band") or {})
    elif all(k in d for k in _PRM_KEYS):
        raw, band_src = d, d
    else:
        raise ValueError(f"{p}: not a noise model -- expected the parameters {_PRM_KEYS} at the "
                         f"top level or under 'params'")
    missing = [k for k in _PRM_KEYS if k not in raw]
    if missing:
        raise ValueError(f"{p}: noise model missing parameter(s) {missing}")
    params = {k: float(raw[k]) for k in _PRM_KEYS}
    band = dict(_BAND_DEFAULT)
    for k in _BAND_KEYS:
        if k in band_src:
            band[k] = band_src[k]
    band["band_axis"] = str(band["band_axis"])
    # v2 axial term: nested {"zc": {...}} or flat zc_amp / zc_lz; absent -> 0 (bit-identical v1)
    zc = dict(_ZC_DEFAULT)
    zc_src = d.get("zc") if isinstance(d.get("zc"), dict) else band_src
    for k in _ZC_KEYS:
        if k in zc_src:
            zc[k] = float(zc_src[k])
    if "sd" not in d:
        raise ValueError(f"{p}: noise model has no 'sd' (the noise amplitude in grey units)")
    return dict(params=params, band=band, zc=zc, sd=float(d["sd"]), sd_from=p.name)


_IMAGE_SUFFIXES = (".tif", ".tiff", ".mrc", ".mrcs", ".rec", ".map", ".st", ".ali", ".npy")


def resolve_noise(path) -> dict:
    """The workbench entry point for the noise input: a `.json` loads as a written model; a
    background-crop STACK is fitted server-side (`noise_fit.fit_noise_from_crop`, sidecar-cached
    next to the crop) and returns the same dict shape plus `fit_info` (budget, loss, C1 report).
    """
    p = Path(path)
    if p.suffix.lower() in _IMAGE_SUFFIXES:
        import noise_fit
        r = noise_fit.fit_noise_from_crop(p)
        band = dict(_BAND_DEFAULT)
        band.update(r.get("band") or {})
        band["band_axis"] = str(band["band_axis"])
        zc = dict(_ZC_DEFAULT)
        zc.update(r.get("zc") or {})
        return dict(params={k: float(v) for k, v in r["params"].items()}, band=band, zc=zc,
                    sd=float(r["sd"]), sd_from=f"fitted from {p.name}",
                    fit_info={k: r[k] for k in ("loss", "budget", "fit_seconds", "cached",
                                                "zc_state", "c1", "crop_shape", "fitted_from",
                                                "mode", "lag_D", "plateau_max") if k in r})
    return load_noise(path)


def load_source_from_files(image_path, labels_path, nm_per_px, noise_path, sid=None) -> Source:
    """Build a Source from three user-supplied files: a tomogram, its labels, and a noise model.

    Intensities are read per label from the tomogram; label values are taken as class ids (0 is
    treated as background) and remapped to a compact table, keeping the original value as the
    class name. `nm_per_px` is supplied by the caller -- it is not read from any header.
    """
    img = _read_volume(image_path).astype(np.float32)
    lab = _read_volume(labels_path)
    if img.shape != lab.shape:
        raise ValueError(f"tomogram {tuple(img.shape)} != labels {tuple(lab.shape)}: "
                         f"they must be the same stack shape")
    if not np.issubdtype(lab.dtype, np.integer):
        if np.allclose(lab, np.round(lab)):
            lab = np.round(lab).astype(np.int64)
        else:
            raise ValueError(f"{labels_path}: label volume is not integer-valued")
    uniq = np.unique(lab)
    compact = np.searchsorted(uniq, lab).astype(np.int32)   # values -> 0..N-1, order preserved
    names = {int(i): ("background" if int(v) == 0 else str(int(v))) for i, v in enumerate(uniq)}
    label = Path(image_path).stem
    src = Source(sid or f"file:{label}", "user", label,
                 _ArrayReader(img), _ArrayReader(compact), names, float(nm_per_px))
    src.noise = resolve_noise(noise_path)
    return src


# ---------------------------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------------------------
def measure_classes(src: Source, nslices: int = MEASURE_SLICES) -> dict:
    """{name: {id, frac, mean, sd, sd_core, texture}} -- mean/sd/frac over EVERY plane.

    ⛔ mean, sd and frac are measured on EVERY plane, not a sample, and this was a real bug:
    an 8-plane sample on a 256-deep test volume MISSED one of its 13 classes entirely (0 px on
    the sampled planes), so `default_config` omitted it and the render fell back to the frame
    median -- the F7 warning fired, but the phantom's own claim is intensity fidelity and the
    intensity was never measured. It is also the same estimator `ZERO_SUM_PLANES` already had
    measured and REJECTED sampling for, one screen up: sampling helped the big classes and
    injected error into exactly the small ones. The bincount pass is cheap at full depth; only
    the erosion loop below is not.

    `sd_core` is measured on the class INTERIOR (one 2-D erosion) of `nslices` sampled planes --
    still sampled, deliberately: it seeds the tuner's texture amplitude (a hand-tuned knob, not a
    validated quantity) and the per-class erosion is the only expensive part of this pass.
    The raw sd of a thin class is inflated by partial-volume voxels at its boundary, and using it
    as a texture amplitude is what made membranes speckle in the earlier renders. `texture` is
    sd_core with the arm's noise removed in quadrature -- the budget the objects + smooth field
    are meant to fill.
    """
    if src._measured is not None:
        return src._measured
    Z = src.shape[0]
    zs_core = set(np.unique(np.linspace(0, Z - 1, min(nslices, Z)).round().astype(int)).tolist())
    nc = len(src.class_names)
    npx = np.zeros(nc, np.int64)
    s1 = np.zeros(nc); s2 = np.zeros(nc)
    c1 = np.zeros(nc); c2 = np.zeros(nc); cn = np.zeros(nc, np.int64)
    for z in range(Z):
        lab = np.asarray(src.labels[z])
        img = np.asarray(src.image[z], np.float64)
        cls = src.cls_of[lab]
        npx += np.bincount(cls.ravel(), minlength=nc)
        s1 += np.bincount(cls.ravel(), weights=img.ravel(), minlength=nc)
        s2 += np.bincount(cls.ravel(), weights=(img * img).ravel(), minlength=nc)
        if z not in zs_core:
            continue
        for i in range(nc):
            m = cls == i
            if not m.any():
                continue
            core = binary_erosion(m, iterations=1)
            if core.sum() > 100:
                v = img[core]
                c1[i] += v.sum(); c2[i] += (v * v).sum(); cn[i] += v.size
    sd_noise = float(src.noise["sd"]) if getattr(src, "noise", None) else 0.0
    tot = float(npx.sum())
    out = {}
    for i, name in enumerate(src.class_names):
        if npx[i] == 0:
            continue
        mean = s1[i] / npx[i]
        sd = math.sqrt(max(s2[i] / npx[i] - mean * mean, 0.0))
        if cn[i] > 100:
            cm = c1[i] / cn[i]
            sdc = math.sqrt(max(c2[i] / cn[i] - cm * cm, 0.0))
        else:
            sdc = sd
        out[name] = dict(id=sorted(src.ids_of[name]), frac=float(npx[i] / tot),
                         mean=float(mean), sd=float(sd), sd_core=float(sdc),
                         texture=float(math.sqrt(max(sdc ** 2 - sd_noise ** 2, 0.0))),
                         n_px=int(npx[i]))
    src._measured = out
    return out


# ---------------------------------------------------------------------------------------------
# default config  (§5 schema -- the tuner writes it, the batch renderer reads it)
# ---------------------------------------------------------------------------------------------
def _stable_seed(*parts) -> int:
    return int(zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF)


def _rank(v):
    v = np.asarray(v, float)
    o = np.argsort(v, kind="stable")
    r = np.empty(len(v), float)
    r[o] = np.arange(len(v), dtype=float)
    # average ties, so a class pair with identical means cannot bias the correlation
    u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        s = np.zeros(len(u)); np.add.at(s, inv, r)
        r = (s / cnt)[inv]
    return r


def _spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    d = math.sqrt(float((ra ** 2).sum()) * float((rb ** 2).sum()))
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def _perm_p(a, b, rho, max_exact=8, nperm=20000):
    """One-sided permutation p: P(rho_null >= rho). EXACT for n <= 8 (all n! permutations),
    sampled above. The null permutes the class values across the classes present, per the design notes."""
    import itertools
    a = np.asarray(a, float); b = np.asarray(b, float)
    n = len(a)
    if n < 3 or not np.isfinite(rho):
        return float("nan")
    if n <= max_exact:
        tot = ge = 0
        for perm in itertools.permutations(range(n)):
            tot += 1
            if _spearman(a, b[list(perm)]) >= rho - 1e-12:
                ge += 1
        return ge / tot
    rng = np.random.default_rng(12345)
    ge = 0
    for _ in range(nperm):
        if _spearman(a, rng.permutation(b)) >= rho - 1e-12:
            ge += 1
    return (ge + 1) / (nperm + 1)


def noise_sd_auto(src: Source, nslices: int = 5) -> dict:
    """The noise LEVEL for this source, taken from its loaded noise model.

    The level (sd) is a property of the individual volume's grey scale; it comes straight from the
    noise file the source was opened with, so there is nothing to measure here. The noise SHAPE
    (its spectrum) also comes from that file; only the object/structure layers are tuned.
    """
    if getattr(src, "_nsd", None) is not None:
        return src._nsd
    has = getattr(src, "noise", None) is not None
    src._nsd = dict(sd=float(src.noise["sd"]) if has else 0.0,
                    provenance=src.noise.get("sd_from", "noise file") if has else "none",
                    warning=None)
    return src._nsd


def value_range(src: Source, nslices: int = 5) -> dict:
    """The source's ACTUAL intensity range, for the UI's intensity sliders.

    ⛔ The intensity slider used to be a hardcoded 0..255 for every source. Measured, that is
    wrong across datasets and unusable on some:

        8-bit  data 213..238, display window 219..234  -> 5.9 % of the slider does anything;
               everything below ~219 clips to black, above ~234 to white.
        signed data -39..39                            -> 0 is MID-GREY, not black, and the
               slider CANNOT REACH the negative half of the data at all.
        tiny   data -0.23..0.25                        -> the whole meaningful range is
               smaller than ONE slider step (0.1). Completely untunable.

    Returns robust percentiles (not min/max, which one hot voxel can blow out) plus a padded
    slider range and a sensible step, all derived per source.
    """
    if getattr(src, "_vrange", None) is not None:
        return src._vrange
    Z = src.shape[0]
    zs = np.unique(np.linspace(0, Z - 1, min(nslices, Z)).round().astype(int))
    v = np.concatenate([np.asarray(src.image[z], np.float64).ravel()[::7] for z in zs])
    p = [float(x) for x in np.percentile(v, (0.1, 1.0, 50.0, 99.0, 99.9))]
    lo, hi = p[0], p[4]
    if not (hi > lo):
        hi = lo + 1.0
    pad = 0.25 * (hi - lo)
    smin, smax = lo - pad, hi + pad
    span = smax - smin
    step = span / 500.0
    # a step the UI can show without scientific notation, and enough decimals to resolve it
    dec = max(0, min(6, int(math.ceil(-math.log10(step))) + 1)) if step > 0 else 2
    src._vrange = dict(min=float(smin), max=float(smax), step=float(step), dec=int(dec),
                       p01=p[0], p1=p[1], median=p[2], p99=p[3], p999=p[4])
    return src._vrange


def default_config(src: Source, measure_from=None) -> dict:
    """The §5 schema, populated from measurement.

    Object populations start EMPTY -- the caller hand-tunes them in the UI. Each class's grey
    `intensity` and its smooth-field amplitude are measured on the tomogram itself; `smooth.sd`
    defaults to 15 % of the class's residual texture. The noise block carries the sd loaded from
    the user's noise file. `measure_from` is accepted for backward compatibility and ignored --
    intensities are always read from the source's own tomogram.
    """
    own = measure_classes(src)
    classes, prov, roles = {}, {}, {}
    for name, m in own.items():
        prov[name] = "self"
        roles[name] = "generic"
        tex = float(m.get("texture", 0.0))
        classes[name] = dict(
            intensity=round(float(m["mean"]), 4),
            smooth=dict(enabled=True, sd=round(0.15 * max(tex, 0.0), 4), a=-2.0, kc=0.5, b=2.0,
                        seed=11),
            membrane=dict(enabled=False, thickness_nm=8.0, contrast=-10.0, neighbors=None),
            objects=[])
    sd = float(src.noise["sd"]) if getattr(src, "noise", None) else 0.0
    return dict(source=src.id, measure_on=None, nm_per_px=src.nm_per_px, psf_sigma=0.85,
                # NEW CONFIGS ARE ZERO-SUM; older archived configs without this key render
                # bit-identically (see `_lut`). the zero-sum design note.
                zero_sum=True,
                noise=dict(enabled=True, gain=1.0, sd=sd, params=None, seed=1234),
                classes=classes, provenance=prov, roles=roles)


# ---------------------------------------------------------------------------------------------
# placement -- minimum centre distance, enforced
# ---------------------------------------------------------------------------------------------
def _spec_geom(spec, nm_per_px):
    r_lo, r_hi = (float(v) / nm_per_px for v in spec["r_nm"])
    r_lo, r_hi = max(r_lo, 0.5), max(r_hi, max(r_lo, 0.5))
    gap = float(spec.get("gap_nm", 0.0)) / nm_per_px
    min_sep = float(spec.get("min_sep_nm", 0.0)) / nm_per_px
    # E[r^3] for r ~ U(r_lo, r_hi); mean sphere volume, in voxels
    er3 = ((r_hi ** 4 - r_lo ** 4) / (4.0 * (r_hi - r_lo))) if r_hi > r_lo else r_lo ** 3
    vbar = 4.0 / 3.0 * math.pi * er3
    r_bar = 0.5 * (r_lo + r_hi)
    d_excl = max(min_sep, 2.0 * r_bar + gap)
    v_excl = 4.0 / 3.0 * math.pi * (d_excl / 2.0) ** 3
    return dict(r_lo=r_lo, r_hi=r_hi, gap=gap, min_sep=min_sep, vbar=vbar, v_excl=v_excl,
                r_bar=r_bar, d_excl=d_excl)


# A single spec may never ask for more objects than this, whatever the arithmetic says. It is a
# WORK guard, not a physics one: the count is derived from coverage/radius, so a degenerate radius
# sends it to infinity and the placement pass then grinds for tens of seconds per request.
MAX_OBJECTS_PER_SPEC = 8_000
# Total CANDIDATES generated+scanned in one placement attempt. The accept loop is O(pool).
POOL_CAP_TOTAL = 40_000


def _spec_entry(spec, ci, tag, nm_per_px, host_vox):
    """One row of the combined candidate pool: geometry + derived count + its report skeleton."""
    g = _spec_geom(spec, nm_per_px)
    # ⛔ DEGENERATE GEOMETRY. `r_nm = [0, 0]` is not hypothetical: an <input type="number"> reads
    # EMPTY when it holds an invalid character (a stray backtick), the UI coerced that to 0, and
    # a zero radius sends the derived count to the candidate ceiling. Measured on the live
    # server: HTTP 200 after 18.5 SECONDS per request, which with request coalescing stacks into
    # minutes of apparent hang. Refuse it up front and say why.
    r_hi_nm = max(float(v) for v in spec.get("r_nm", [0, 0])) if spec.get("r_nm") else 0.0
    if not (r_hi_nm > 0.0) or not np.isfinite(r_hi_nm):
        return dict(spec=spec, ci=int(ci), tag=str(tag), g=g, n_req=0,
                    rep=dict(kind=spec.get("kind", "object"), basis="coverage", requested=0,
                             coverage_req=0.0, max_feasible=0, host_vox=int(host_vox),
                             r_px=[0.0, 0.0], min_sep_px=0.0, placed=0, pool=0,
                             infeasible=True, degenerate=True,
                             warning="r_nm must be greater than 0 - nothing placed"))
    if spec.get("coverage") is not None:
        n_req = int(round(float(spec["coverage"]) * host_vox / g["vbar"]))
        basis, cov_req = "coverage", float(spec["coverage"])
    else:
        n_req = int(round(float(spec.get("density", 0.0)) * host_vox))
        basis = "density"
        cov_req = n_req * g["vbar"] / host_vox if host_vox else 0.0
    # RCP-based ESTIMATE of the ceiling. It uses the MEAN radius, so with a wide r_nm range a
    # small/large mix can pack a little denser than n_max -- this is a warning threshold, not a
    # hard limit. `placed` is always the count that was actually placed.
    n_max = int(PHI_RCP * host_vox / g["v_excl"])
    # ⚠️ infeasibility is judged on the ORIGINAL count. Capping first hid it: the capped count
    # could fall below n_max and the request then reported as feasible when it was not.
    n_req_raw = n_req
    infeasible = bool(n_req_raw > n_max)
    capped = False
    if n_req > MAX_OBJECTS_PER_SPEC:
        n_req, capped = MAX_OBJECTS_PER_SPEC, True
    rep = dict(kind=spec.get("kind", "object"), basis=basis, requested=int(n_req),
               coverage_req=round(float(cov_req), 6),
               max_feasible=int(n_max), host_vox=int(host_vox),
               r_px=[round(g["r_lo"], 3), round(g["r_hi"], 3)],
               min_sep_px=round(max(g["min_sep"], 2 * g["r_bar"] + g["gap"]), 3),
               placed=0, pool=0, infeasible=infeasible, requested_raw=int(n_req_raw),
               capped=bool(capped),
               warning=(f"the derived count exceeded the {MAX_OBJECTS_PER_SPEC} per-spec work "
                        f"limit and was capped - the radius is probably far too small for this "
                        f"coverage" if capped else None))
    return dict(spec=spec, ci=int(ci), tag=str(tag), g=g, n_req=int(n_req), rep=rep)


def place_objects_multi(cls_block, entries, nm_per_px, block_index=0, seed_salt=""):
    """Non-overlapping spheres for ALL enabled specs at once, in ONE combined pass.

    `cls_block` is an integer (D,Y,X) CLASS-INDEX block (never a per-class bool mask, and never a
    derived overlapping mask -- see the design contract). `entries` is an ORDERED list of
    {'spec', 'ci', 'tag'}; the caller sorts it by (class name, spec index) so the result cannot
    depend on dict iteration order.

    Returns (centres (n,3) float32 in BLOCK coordinates, radii (n,), spec_index (n,) int32,
    reports list aligned with `entries`).

    ⚠️ F4 -- WHY THIS IS ONE PASS. The previous `place_objects` ran once per spec on that spec's
    OWN candidate pool, so min_sep was an INTRA-SPEC constraint only, while two object populations
    could sit on the same class. Measured with two such populations:
    134 interpenetrating pairs (object#707 at [52,111,114] r=3.36 against object#145 at
    [53,112,114] r=4.17 -- centre distance 1.414 px against r_i+r_j = 7.535), and 7 cross-CLASS
    interpenetrating pairs on the plain default_config with no user edits at all. Every one
    reported warning=None. In pixels that put 26 px under >= 2 spheres and rendered 22 px BELOW
    their geometric coverage, max deficit 1.000 -- a fully covered pixel drawn as bare
    background. That is the exact bug class this rebuild exists to kill, surviving one level up.

    Here the per-spec pools are CONCATENATED, each candidate keeps its own spec (hence its own
    radius range, min_sep and gap), and a SINGLE greedy kd-tree prune runs over the union, so the
    separation is global. Cross-spec pairs are tested at max(min_sep_i, min_sep_j,
    r_i + r_j + max(gap_i, gap_j)) -- symmetric, so the test does not depend on which of the two
    is seen first.

    The processing order is round-robin over the specs (sort by within-spec candidate rank, then
    by spec index), so no spec is systematically starved by being concatenated last.

    The count is DERIVED from `coverage` (§B: the density the old renderer asked for was 4.1x
    over random close packing and no algorithm can satisfy it). `density` is still accepted so an
    old config can be reproduced, and is reported against the same ceiling.
    """
    cb = np.asarray(cls_block)
    D, Y, X = cb.shape
    ncell = float(D) * Y * X
    counts = np.bincount(cb.ravel().astype(np.int64, copy=False),
                         minlength=int(cb.max()) + 1 if cb.size else 1)

    ents = []
    # TOTAL work budget across every spec in this pass. A per-spec cap alone is not enough: a
    # sub-pixel radius on ELEVEN classes multiplies out (measured 6.6 s for r_nm 0.001 with the
    # per-spec cap alone). Specs are trimmed proportionally and each says so.
    _BUDGET = 15_000
    for e in entries:
        ci = int(e["ci"])
        hv = int(counts[ci]) if 0 <= ci < len(counts) else 0
        ents.append(_spec_entry(e["spec"], ci, e["tag"], nm_per_px, hv))
    ns = len(ents)
    empty = (np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32))
    if ns == 0:
        return (*empty, [])

    # apply the TOTAL budget, proportionally, before anything is generated
    _tot = sum(e["n_req"] for e in ents)
    if _tot > _BUDGET:
        _scale = _BUDGET / float(_tot)
        for e in ents:
            if e["n_req"] > 0:
                e["n_req"] = max(1, int(e["n_req"] * _scale))
                e["rep"]["requested"] = int(e["n_req"])
                e["rep"]["capped"] = True
                e["rep"]["warning"] = (f"this pass asked for {_tot} objects across all classes; "
                                       f"trimmed to a {_BUDGET} total work budget "
                                       f"({_scale:.3f}x). The radius is probably far too small "
                                       f"for the requested coverage.")

    for e in ents:
        r = e["rep"]
        if e["n_req"] < 1:
            r["warning"] = "nothing requested"
        elif r["host_vox"] == 0:
            r["warning"] = "host class empty in this block"
        elif r["infeasible"]:
            raw = r.get("requested_raw", e["n_req"])
            r["warning"] = (f"requested {raw} objects but random close packing allows "
                            f"about {r['max_feasible']} at this size and separation "
                            f"({raw / max(r['max_feasible'], 1):.2f}x over) -- reduce "
                            f"coverage, radius or min_sep"
                            + (f"; also capped to {e['n_req']} for work" if r.get("capped")
                               else ""))

    live = [i for i, e in enumerate(ents) if e["n_req"] >= 1 and e["rep"]["host_vox"] > 0]
    if not live:
        return (*empty, [e["rep"] for e in ents])

    # the widest distance any pair can conflict at -- one kd-tree query radius for the union
    rmax_pair = max(max(e["g"]["min_sep"] for e in ents),
                    2.0 * max(e["g"]["r_hi"] for e in ents)
                    + max(e["g"]["gap"] for e in ents))

    def _candidates(e, n_cand):
        """Rejection sampling over the block box == uniform over that spec's host voxels, but
        without materialising flatnonzero() of an 85 Mvox block. Seeded from
        (spec seed, spec tag, BLOCK INDEX) -- absolute, so it never depends on which slice or
        which window asked."""
        frac = e["rep"]["host_vox"] / ncell
        rng = np.random.default_rng(_stable_seed("place", seed_salt, e["tag"],
                                                 int(e["spec"].get("seed", 0)), int(block_index)))
        cz = np.empty(0, np.int64); cy = np.empty(0, np.int64); cx = np.empty(0, np.int64)
        for _ in range(24):
            if cz.size >= n_cand:
                break
            need = n_cand - cz.size
            draw = int(min(4_000_000, max(1024, need / max(frac, 1e-6) * 1.3)))
            z0 = rng.integers(0, D, draw)
            y0 = rng.integers(0, Y, draw)
            x0 = rng.integers(0, X, draw)
            ok = cb[z0, y0, x0] == e["ci"]
            cz = np.concatenate([cz, z0[ok]])
            cy = np.concatenate([cy, y0[ok]])
            cx = np.concatenate([cx, x0[ok]])
        cz, cy, cx = cz[:n_cand], cy[:n_cand], cx[:n_cand]
        # continuous radii: rng.integers(rmin, rmax + 1) silently truncates fractional radii
        rad = rng.uniform(e["g"]["r_lo"], e["g"]["r_hi"], size=cz.size)
        pts = np.stack([cz, cy, cx], 1).astype(np.float64)

        # ---- optional CLUSTERING -------------------------------------------------------------
        # Measured on real example crops with a null-calibrated detector: observed median
        # nearest-neighbour distance / Poisson expectation = 0.806 and 0.958 on two volumes.
        # Below 1.0 means clustered -- real objects can group rather than scatter, and a pure
        # Poisson-disc scatter cannot express that.
        #
        # ⚠️ Implemented as a CANDIDATE-GENERATION change ONLY: a satellite is displaced toward a
        # parent, then goes through the SAME global kd-tree prune as every other candidate. So a
        # satellite that lands too close is rejected like anything else and the non-overlap
        # guarantee (F4) is preserved BY CONSTRUCTION -- clustering can never reintroduce
        # stacking, it can only fail to place. Satellites are capped at min_sep from the parent
        # for the same reason: asking for closer than min_sep would just waste candidates.
        cf = float(e["spec"].get("cluster_frac", 0.0) or 0.0)
        cr = float(e["spec"].get("cluster_r_nm", 0.0) or 0.0) / nm_per_px
        if cf > 0.0 and cr > 0.0 and len(pts) > 1:
            cf = min(max(cf, 0.0), 0.95)
            cr = max(cr, e["g"]["min_sep"])
            n = len(pts)
            is_sat = rng.random(n) < cf
            is_sat[0] = False                      # the first is always a parent
            par_of = rng.integers(0, n, size=n)
            par_of = np.minimum(par_of, np.arange(n))       # parent index < own index
            sat = np.flatnonzero(is_sat)
            if sat.size:
                # isotropic offset, uniform in the shell [min_sep, cluster_r]
                u = rng.normal(size=(sat.size, 3))
                u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
                lo = e["g"]["min_sep"]
                d = (lo ** 3 + (cr ** 3 - lo ** 3) * rng.random(sat.size)) ** (1.0 / 3.0)
                cand = pts[par_of[sat]] + u * d[:, None]
                cand = np.round(cand)
                inb = ((cand[:, 0] >= 0) & (cand[:, 0] < D) & (cand[:, 1] >= 0)
                       & (cand[:, 1] < Y) & (cand[:, 2] >= 0) & (cand[:, 2] < X))
                if inb.any():
                    ii = sat[inb]
                    cc = cand[inb].astype(np.int64)
                    # a satellite must still land in its own host class
                    good = cb[cc[:, 0], cc[:, 1], cc[:, 2]] == e["ci"]
                    if good.any():
                        pts[ii[good]] = cc[good].astype(np.float64)
        return pts, rad

    def _attempt(f):
        pts_l, rad_l, sid_l, rank_l, pools = [], [], [], [], [0] * ns
        # TOTAL candidate budget for this attempt. The per-spec ceiling is derived from
        # `max_feasible`, which is ENORMOUS for tiny objects, so escalation drove the pool to
        # MAX_CANDIDATES even after the object COUNT was capped -- measured 3.0 s per request at
        # r_nm [1,2] on 11 classes. The accept loop is O(pool) in Python, so the pool is what
        # has to be bounded, not just the count.
        want_c = {}
        for i in live:
            e = ents[i]
            feas = e["rep"].get("max_feasible") or e["n_req"]
            ceil_ = int(min(MAX_CANDIDATES, max(int(feas) * 8, 4096), max(e["n_req"], 16) * 64))
            want_c[i] = int(min(ceil_, max(e["n_req"], 16) * f))
        tot_c = sum(want_c.values())
        if tot_c > POOL_CAP_TOTAL:
            sc = POOL_CAP_TOTAL / float(tot_c)
            for i in want_c:
                want_c[i] = max(16, int(want_c[i] * sc))
        for i in live:
            e = ents[i]
            # ⚠️ Cap the pool by what can PHYSICALLY be placed. An impossible request is exactly
            # what drove the pool to MAX_CANDIDATES before -- escalating past the packing limit
            # cannot place a single extra object, it only burns time and memory.
            n_cand = want_c[i]
            pools[i] = n_cand
            pt, rd = _candidates(e, n_cand)
            pts_l.append(pt); rad_l.append(rd)
            sid_l.append(np.full(len(pt), i, np.int32))
            rank_l.append(np.arange(len(pt), dtype=np.int64))
        pts = np.concatenate(pts_l); rad = np.concatenate(rad_l)
        sid = np.concatenate(sid_l); rank = np.concatenate(rank_l)
        N = len(pts)
        if N == 0:
            return None, None, None, pools
        # round-robin: rank first, then spec index -- deterministic and spec-fair
        order = np.lexsort((sid, rank))
        pts, rad, sid = pts[order], rad[order], sid[order]

        need = np.array([ents[i]["n_req"] for i in range(ns)], np.int64)
        msep = np.array([ents[i]["g"]["min_sep"] for i in range(ns)])
        gaps = np.array([ents[i]["g"]["gap"] for i in range(ns)])

        # ---- GREEDY ACCEPT, neighbour search in C, O(N*K) memory --------------------------
        # Three implementations have now been measured here and the history matters:
        #
        #   1. cKDTree.query_pairs(rmax_pair)  -- materialised EVERY pair within the radius,
        #      O(N^2) in the radius. OOM-killed the live server: 442 GB at min_sep 300 nm.
        #   2. a pure-Python uniform grid      -- O(N) memory, but O(N * bucket) in PYTHON.
        #      Profiled at r_nm [1,2] on 11 classes: 7.3 s of 8.6 s in this function, with
        #      11.2 MILLION calls to max(). That is what made small-radius populations feel hung.
        #   3. this: k-nearest via cKDTree.query -- the neighbour search runs in C and is
        #      bounded to N*K, and the greedy loop then only scans a small fixed-width array
        #      per candidate with no dict lookups and no per-pair max().
        #
        # EXACTNESS. A conflict can only involve a point within `rmax_pair`. Taking the K nearest
        # is exact PROVIDED fewer than K candidates lie within that radius. That is checked, not
        # assumed: if any candidate's K-th neighbour is still inside the radius, `truncated` is
        # set and those candidates fall back to an explicit radius query. So the guard can fire,
        # and when it does the result is still exact.
        K = int(min(max(8, 48), N))
        tree = cKDTree(pts)
        dK, iK = tree.query(pts, k=K, distance_upper_bound=rmax_pair, workers=-1)
        if K == 1:
            dK = dK[:, None]; iK = iK[:, None]
        truncated = bool(N > K and np.isfinite(dK[:, -1]).any())
        thr_self = msep[sid]                         # per-candidate min_sep
        gap_self = gaps[sid]
        alive_pt = np.zeros(N, bool)                 # accepted so far
        got = np.zeros(ns, np.int64)
        keep = []
        for a in range(N):
            si = sid[a]
            if got[si] >= need[si]:
                continue
            nb = iK[a]
            valid = nb < N                           # cKDTree pads misses with N
            if valid.any():
                nb = nb[valid]
                acc = alive_pt[nb]
                if acc.any():
                    nb = nb[acc]
                    d = dK[a][valid][acc]
                    thr = np.maximum(np.maximum(thr_self[a], msep[sid[nb]]),
                                     rad[a] + rad[nb] + np.maximum(gap_self[a], gaps[sid[nb]]))
                    if (d < thr).any():
                        continue
            if truncated:                            # exact fallback for the rare dense case
                for b in tree.query_ball_point(pts[a], rmax_pair):
                    if b == a or not alive_pt[b]:
                        continue
                    thr = max(thr_self[a], msep[sid[b]],
                              rad[a] + rad[b] + max(gap_self[a], gaps[sid[b]]))
                    if float(np.linalg.norm(pts[a] - pts[b])) < thr:
                        break
                else:
                    keep.append(a); got[si] += 1; alive_pt[a] = True
                    if bool((got >= need).all()):
                        break
                continue
            keep.append(a)
            got[si] += 1
            alive_pt[a] = True
            if bool((got >= need).all()):
                break
        sel = np.array(keep, np.int64) if keep else np.zeros(0, np.int64)
        return (pts[sel].astype(np.float32), rad[sel].astype(np.float32),
                sid[sel].astype(np.int32), pools)

    # A shortfall must mean the request is PHYSICALLY impossible, not that the candidate pool was
    # too small, so escalate the pool before reporting one. Every attempt re-seeds from the SAME
    # seeds, so the result is a pure function of (specs, block) -- not of how many attempts ran.
    cen = rad = sid = None
    pools = [0] * ns
    for f in (OVERSAMPLE, 4 * OVERSAMPLE, 16 * OVERSAMPLE):
        cen, rad, sid, pools = _attempt(f)
        if cen is None:
            for i in live:
                ents[i]["rep"]["warning"] = "no host voxel found by rejection sampling"
            return (*empty, [e["rep"] for e in ents])
        got = np.bincount(sid, minlength=ns)
        if all(got[i] >= ents[i]["n_req"] for i in live) or max(pools) >= MAX_CANDIDATES:
            break

    got = np.bincount(sid, minlength=ns)
    for i, e in enumerate(ents):
        e["rep"]["placed"] = int(got[i])
        e["rep"]["pool"] = int(pools[i])
        if i in live and got[i] < e["n_req"] and e["rep"]["warning"] is None:
            e["rep"]["warning"] = (f"placed {got[i]} of {e['n_req']} requested -- no more room "
                                   f"at this size and separation (a pool of {pools[i]} "
                                   f"candidates was exhausted)")
    return cen, rad, sid, [e["rep"] for e in ents]


def place_objects(mask_block: np.ndarray, spec: dict, nm_per_px: float,
                  host_vox: int | None = None, block_index: int = 0):
    """Single-spec convenience wrapper over `place_objects_multi` -- SAME code path, one entry.

    `mask_block` is a bool (D,Y,X) window of the host class. Returns (centres, radii, report).
    ⚠️ Prefer `place_objects_multi`: separation is only global when all enabled specs go through
    ONE pass (F4). This wrapper exists for probes and for the self-test.
    """
    cb = np.asarray(mask_block, bool).astype(np.int8)
    cen, rad, sid, reps = place_objects_multi(cb, [dict(spec=spec, ci=1, tag="_solo")],
                                              nm_per_px, block_index)
    if host_vox is not None:
        reps[0]["host_vox_override"] = int(host_vox)
    return cen, rad, reps[0]


# ---------------------------------------------------------------------------------------------
# rasterisation -- antialiased, nearest-centre
# ---------------------------------------------------------------------------------------------
def rasterise_objects(z_plane, centres, radii, spec_id, roi):
    """One EDT for every object of every class.  img = clip(rmap[iy,ix] - dist + 0.5, 0, 1).

    Non-overlap means the nearest centre is the only candidate, so a single
    distance_transform_edt(..., return_indices=True) does the whole slice. The profile is
    ANTIALIASED -- both existing renderers use a hard boolean `dist <= r` kernel, which combined
    with blur-before-texture is why their objects read as hard blobs.

    `z_plane` and `centres[:, 0]` must be in the SAME frame -- the renderer passes ABSOLUTE
    volume z for both, because placement blocks are absolute (F3).

    Returns (cov float32 (h,w), owner spec id int32 (h,w)) in ROI coordinates.
    """
    x0, y0, w, h = roi
    if len(centres) == 0:
        return np.zeros((h, w), np.float32), np.full((h, w), -1, np.int32)
    dz = z_plane - centres[:, 0]
    vis = np.abs(dz) < radii
    if not vis.any():
        return np.zeros((h, w), np.float32), np.full((h, w), -1, np.int32)
    rs = np.sqrt(np.maximum(radii[vis] ** 2 - dz[vis] ** 2, 0.0))
    cy = centres[vis, 1]; cx = centres[vis, 2]; sid = spec_id[vis]
    pad = int(math.ceil(float(rs.max()))) + 1
    inb = ((cx >= x0 - pad) & (cx < x0 + w + pad) & (cy >= y0 - pad) & (cy < y0 + h + pad))
    if not inb.any():
        return np.zeros((h, w), np.float32), np.full((h, w), -1, np.int32)
    rs, cy, cx, sid = rs[inb], cy[inb], cx[inb], sid[inb]
    H, W = h + 2 * pad, w + 2 * pad
    iy = np.clip(np.rint(cy - y0).astype(np.int64) + pad, 0, H - 1)
    ix = np.clip(np.rint(cx - x0).astype(np.int64) + pad, 0, W - 1)
    order = np.argsort(rs)                       # bigger object wins a rounding collision
    seeds = np.zeros((H, W), bool)
    rmap = np.zeros((H, W), np.float32)
    smap = np.full((H, W), -1, np.int32)
    seeds[iy[order], ix[order]] = True
    rmap[iy[order], ix[order]] = rs[order]
    smap[iy[order], ix[order]] = sid[order]
    dist, (jy, jx) = distance_transform_edt(~seeds, return_indices=True)
    cov = np.clip(rmap[jy, jx] - dist + 0.5, 0.0, 1.0).astype(np.float32)
    own = smap[jy, jx]
    sl = (slice(pad, pad + h), slice(pad, pad + w))
    return cov[sl], own[sl]


# ---------------------------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------------------------
class Renderer:
    """Owns the layer caches for one Source. Nothing it caches is keyed on the ROI.

    Layer         content                              invalidated by
    L0_fill       lut_array[label_slice] (a take)      any intensity knob            ~1 ms
    L1_objects    position list -> per-slice raster    that spec's object knobs/seed
    L2_smooth     per-class smooth field               that class's smooth knobs/seed
    L3_noise      full-frame unit-sd plane per z        params/seed/z (gain is a multiply)
    """

    def __init__(self, src: Source):
        self.src = src
        self._place = {}      # (block, geom_key, nmpp)     -> RAW intra-block placement
        self._final = {}      # (block, geom_key, nmpp)     -> after the cross-block veto
        self._raster = {}     # (z, pbox, place_key)        -> (cov, own)
        self._smoothf = {}    # (a, kc, b, seed, z)         -> FULL-FRAME unit-sd field
        self._zsum = {}       # zero-sum key                -> {class index: offset}, PER VOLUME
        self._noise = {}      # (params, seed, z)           -> FULL-FRAME unit-sd plane
        # Halo width in sigma. It MUST equal the truncation gaussian_filter is called with, or
        # the ROI stops matching the full frame. The self-test lowers it to the old 3.0 to prove
        # its ROI-vs-full-frame check can actually fail (F8); nothing else ever touches it.
        self._pad_truncate = PSF_TRUNCATE

    # -- helpers ------------------------------------------------------------------------------
    def _roi(self, roi):
        Z, Y, X = self.src.shape
        if roi is None:
            return (0, 0, X, Y)
        x0, y0, w, h = (int(v) for v in roi)
        x0 = max(0, min(x0, X - 1)); y0 = max(0, min(y0, Y - 1))
        w = max(1, min(w, X - x0)); h = max(1, min(h, Y - y0))
        return (x0, y0, w, h)

    def _lut(self, config, fallback=None):
        """(lut, warnings). A class the config does not name is NOT rendered at grey 0.

        F7: `v = cls.get(name, {}).get("intensity"); if v is None: v = 0.0` painted every
        unnamed class BLACK and said nothing. Measured: dropping one class rendered its 3986 px
        at ~0 grey against a ~229 background with warnings [None, None, None, None]; a foreign
        config (class names from a different volume, 0 shared names) returned 65536/65536 pixels at
        grey 0, HTTP 200, placement [], no warning at all. A black frame must never come back
        silently. The fallback is the class's own MEASURED mean, else the frame median, and
        every substitution is reported in `warnings`.
        """
        lut = np.zeros(256, np.float32)
        cls = config.get("classes", {}) or {}
        warn, meas = [], None
        # ⛔ ZERO SUM. `intensity` is the class mean the config ASKS FOR; the object and smooth
        # layers deposit a signed mean inside the same mask, so the fill is lowered by that mean
        # and the class mean of `struct_` lands on `intensity`. See `_zero_sum_offsets`.
        # ⛔ ABSENT ⇒ OFF, and that is a correctness requirement, not caution: `render_all.cfg_hash`
        # hashes the config and the resolved preset, NOT this file. Flipping the default would
        # leave all 27 archived hashes matching while the code produced something different, and
        # `render_one` would report `_reused` over stale volumes -- the same silent-skip defect
        # `cfg_hash`'s own docstring was written about, one level up. Putting the switch in the
        # config puts it inside that hash, so turning it on FORCES the re-render it implies.
        off = self._zero_sum_offsets(config) if config.get("zero_sum", False) else None
        for name, ids in sorted(self.src.ids_of.items()):
            v = (cls.get(name) or {}).get("intensity")
            try:
                fv = float(v)
                ok = math.isfinite(fv)
            except (TypeError, ValueError):
                fv, ok = 0.0, False
            if not ok:
                if meas is None:
                    meas = measure_classes(self.src)
                m = meas.get(name)
                if m is not None and math.isfinite(float(m["mean"])):
                    fv, why = float(m["mean"]), "its measured class mean"
                elif fallback is not None and math.isfinite(float(fallback)):
                    fv, why = float(fallback), "the frame median"
                else:
                    fv, why = 0.0, "0.0 -- no measurement was available"
                warn.append(f"class {name!r} has no usable 'intensity' in the config; "
                            f"rendered at {fv:.4g} ({why})")
            if off is not None:
                # `- 0.0` is exact in IEEE for every finite fv, so a class with neither objects
                # nor smooth is bit-identical to the uncorrected fill (V3).
                fv = fv - off.get(int(self.src.cls_of[ids[0]]), 0.0)
            for i in ids:
                lut[i] = fv
        if len(warn) == len(self.src.ids_of) and warn:
            warn.append(f"NONE of this source's {len(warn)} classes is named in the config -- "
                        f"is this config for a different source? Nothing you see is configured.")
        return lut, warn

    def _noise_plane(self, config, z, box):
        """Unit-sd noise for `box` = (x0, y0, w, h), CUT OUT OF THE FULL FRAME, for plane `z`.

        ⚠️ Two bugs are fixed here at once and they have to be fixed together.

        F1 -- the old `_noise_bank(config, h, w)` generated at the ROI SIZE and cached on
        (params, seed, h, w). The field was therefore a different realisation for every ROI SIZE
        and, worse, pinned to the ROI CORNER: two same-size ROIs at different positions got the
        bit-identical pattern pasted somewhere else. Measured on one example volume z=20, full
        frame vs roi [64,64,128,128]: clean max|d| 0.0 but noisy max|d| 8.669 (~5.2x the noise
        sd) with corr(full-crop, roi) = -0.0129 -- an entirely unrelated field. That
        breaks the design contract ("same config + same seed -> same array on both paths") silently, on
        the one panel this tool exists to judge. Same treatment as `_smooth_field`: generate at
        the source's full (Y, X) and slice.

        F2 -- `bank[z % 64]` made the noise REPEAT every 64 planes (corr(z, z+64) = 1.0 exactly).
        Harmless for one tuner slice, a real defect for the batch render, which is the thing the
        phantom exists to benchmark noise structure with. There is no bank now: the plane is
        generated on demand with a seed derived from (noise_seed, z) through crc32, and cached
        LRU by z.

        Cost: one spectral_noise at the full frame per (params, seed, z) -- measured 6.1 ms at
        256^2, 25.5 ms at 512^2, 82.8 ms at a 928x960 frame. In exchange EVERY ROI change
        is free (the old code called `self._bank.clear()` and re-ran a 64-deep generation, 132 ms
        to 584 ms, on every zoom).
        """
        Y, X = self.src.shape[1], self.src.shape[2]
        nz = config.get("noise", {}) or {}
        pre = self.src.noise
        prm = dict(pre["params"])
        prm.update({k: float(v) for k, v in (nz.get("params") or {}).items() if k in _PRM_KEYS})
        seed = int(nz.get("seed", 1234))
        band = dict(pre.get("band") or _BAND_DEFAULT)
        band.update({k: v for k, v in (nz.get("params") or {}).items() if k in _BAND_KEYS})
        zc = dict(pre.get("zc") or _ZC_DEFAULT)
        zc.update({k: float(v) for k, v in (nz.get("params") or {}).items() if k in _ZC_KEYS})
        key = (tuple(sorted(prm.items())), tuple(sorted(band.items())),
               tuple(sorted(zc.items())), seed, int(z))
        f = self._noise.get(key)
        if f is None:
            f = spectral_noise((1, Y, X), seed=_stable_seed("noise", seed, int(z)),
                               **prm)[0].astype(np.float32)
            sd0 = float(f.std())
            if sd0 > 0:
                f /= sd0                                          # unit sd per plane
            zamp = float(zc.get("zc_amp", 0.0) or 0.0)
            if zamp > 0:
                # ⛔ separate seed stream ("zc"), so zc_amp=0 leaves the base plane bit-identical
                c = self._zc_plane(prm, seed, int(z), float(zc.get("zc_lz", 4.0)))
                a_ = min(max(zamp, 0.0), 1.0)
                zkc = float(zc.get("zc_kc", 0.0) or 0.0)
                if zkc > 0:
                    # v3: k-dependent weight, mixed in Fourier space -- the axial correlation
                    # of a real tomogram is a LOW-frequency property (measured 0.93 at
                    # k 0.02-0.08 vs 0.14 at 0.2-0.5), which a uniform mix cannot express.
                    ky = np.fft.fftfreq(Y)[:, None]
                    kx = np.fft.fftfreq(X)[None, :]
                    kr = np.hypot(kx, ky)
                    wk = a_ / (1.0 + (kr / zkc) ** float(zc.get("zc_m", 4.0)))
                    wk[0, 0] = 0.0
                    cw = np.sqrt(np.clip(1.0 - wk ** 2, 0.0, 1.0))
                    f = np.real(np.fft.ifft2(cw * np.fft.fft2(f)
                                             + wk * np.fft.fft2(c))).astype(np.float32)
                else:
                    f = (np.sqrt(1.0 - a_ ** 2) * f + a_ * c).astype(np.float32)
            z2amp = float(zc.get("zc2_amp", 0.0) or 0.0)
            if z2amp > 0:
                # v4 SHORT-range axial component: k-uniform weight, own seed stream ("zc2"),
                # mixed SEQUENTIALLY after the v3 term exactly as in spectral_noise, so
                # per band r(d) = (1-a2^2) w(k)^2 g1(d) + a2^2 g2(d). zc2_amp=0 -> this
                # block never runs, bit-identical v3. Motivation: the real axial ACF decays
                # sharply at lag 1 (refit pilot 2026-08), which one Gaussian length cannot do.
                c2 = self._zc_plane(prm, seed, int(z),
                                    float(zc.get("zc2_lz", 0.75)), tag="zc2")
                a2 = min(max(z2amp, 0.0), 1.0)
                f = (np.sqrt(1.0 - a2 ** 2) * f + a2 * c2).astype(np.float32)
            amp = float(band.get("band_amp", 0.0) or 0.0)
            if amp > 0:
                # ⛔ from the FULL-DEPTH bank, not from this plane's `spectral_noise` call --
                # see the note on `_BAND_KEYS`. Mixed to keep total sd at 1.
                s = self._stripe_bank(band, seed)[int(z)]
                s = (s[None, :] * np.ones((Y, 1), np.float32) if band.get("band_axis", "y") == "y"
                     else s[:, None] * np.ones((1, X), np.float32))
                a_ = min(max(amp, 0.0), 1.0)
                f = (np.sqrt(1.0 - a_ ** 2) * f + a_ * s).astype(np.float32)
            if len(self._noise) >= NOISE_Z_CACHE:
                self._noise.pop(next(iter(self._noise)))
            self._noise[key] = f
        sd = nz.get("sd")
        if isinstance(sd, str) and sd.strip().lower() == "auto":
            # Taken from the source's own noise model, not inherited from a fit on a different
            # volume. See noise_sd_auto() for why an absolute fitted sd does not transfer between
            # volumes on different grey scales (one example would get noise 179x its own image sd).
            sd = float(noise_sd_auto(self.src)["sd"])
        sd = float(pre["sd"]) if sd is None else float(sd)
        x0, y0, w, h = box
        return f[y0:y0 + h, x0:x0 + w], sd * float(nz.get("gain", 1.0))

    def _zc_plane(self, prm, seed, z, lz, tag="zc"):
        """The AXIALLY CORRELATED noise component for plane `z`, unit variance in expectation.

        The v2 modeller builds this as a full-depth same-spectrum field smoothed along z with a
        Gaussian of sd `lz`; here the identical statistics come from a Gaussian-weighted sum of
        independently seeded neighbour planes:

            c_z = sum_k w_k * f(z + k),   w_k ~ exp(-k^2 / (2 lz^2)),  sum w_k^2 = 1

        which gives corr(c_z, c_{z+d}) = sum_k w_k w_{k+d} ~ exp(-d^2 / (4 lz^2)) -- the same
        axial ACF as the modeller's term, without ever materialising a (Z, Y, X) bank. Each
        component plane f(j) is seeded from ("zc", seed, j) -- ABSOLUTE volume z, so the result
        is a pure function of (params, seed, z), never of which slice asked first (the F3
        discipline). The kernel is truncated at 4 sigma (the PSF_TRUNCATE convention) and
        clipped to the volume; weights are renormalised over the surviving range, which makes
        the first/last ~4*lz planes slightly less correlated than the interior -- declared here
        rather than hidden (the alternative, wrapping, would correlate the two ENDS of the
        stack, which no real acquisition does).
        """
        Z = int(self.src.shape[0])
        Y, X = int(self.src.shape[1]), int(self.src.shape[2])
        K = max(1, int(math.ceil(PSF_TRUNCATE * max(lz, 1e-6))))
        js = [j for j in range(z - K, z + K + 1) if 0 <= j < Z]
        w = np.array([math.exp(-((j - z) ** 2) / (2.0 * lz * lz)) for j in js])
        w /= math.sqrt(float((w ** 2).sum()))
        cache = getattr(self, "_zc_iid", None)
        if cache is None:
            cache = self._zc_iid = {}
        acc = np.zeros((Y, X), np.float32)
        pkey = tuple(sorted(prm.items()))
        for j, wj in zip(js, w):
            ck = (tag, pkey, int(seed), int(j))
            g = cache.get(ck)
            if g is None:
                g = spectral_noise((1, Y, X), seed=_stable_seed(tag, int(seed), int(j)),
                                   **prm)[0].astype(np.float32)
                sd0 = float(g.std())
                if sd0 > 0:
                    g /= sd0
                # LRU sized to hold one full kernel span plus scrub headroom
                if len(cache) > max(2 * K + 8, 16):
                    cache.pop(next(iter(cache)))
                cache[ck] = g
            acc += np.float32(wj) * g
        return acc

    def _stripe_bank(self, band, seed):
        """The banding field for the WHOLE source depth, generated once and cached.

        ⛔ Why full depth and not per plane. `_noise_plane` deliberately generates one z at a time
        with a per-z seed (see F1/F2 above), which is right for the base field -- consecutive
        planes of real noise are independent. Banding is NOT: the real per-column profile
        correlates r = 0.71-0.87 between adjacent slices and decays over ~10-20 (measured
        on example background crops, against shuffled nulls 0.28-0.64).
        Drawing it per plane would give r = 0, which is the model the measurement rules out.

        Returns (Z, X) for `band_axis="y"` (a value per column, per plane) or (Z, Y) for "x".
        Unit sd over the whole field, so `band_amp` means the same thing at every z.

        what would falsify this? `_selftest_banding_z` renders two adjacent planes and checks the
        profile correlation is high; drawing per plane makes it ~0 and the check fails.
        """
        Z = int(self.src.shape[0])
        Y, X = int(self.src.shape[1]), int(self.src.shape[2])
        axis = band.get("band_axis", "y")
        key = (tuple(sorted(band.items())), int(seed), Z, Y, X)
        got = getattr(self, "_stripes", None)
        if got is None:
            got = self._stripes = {}
        f = got.get(key)
        if f is None:
            m = X if axis == "y" else Y
            f = _stripe_field(Z, 1, m, 1.0, float(band.get("band_ax", -1.0)),
                              float(band.get("band_lz", 6.0)), "y",
                              _stable_seed("band", int(seed), 0))[:, 0, :].astype(np.float32)
            if len(got) > 2:
                got.pop(next(iter(got)))
            got[key] = f
        return f

    def _smooth_field(self, a, kc, b, seed, z, box):
        """Unit-sd smooth field for `box` = (x0, y0, w, h), CUT OUT OF THE FULL FRAME.

        ⚠️ Generated at the source's full (Y, X) and sliced, never at the ROI size. A field
        generated at the ROI size is a different realisation for every ROI, so zooming in would
        reshuffle the texture the user is zooming in to judge -- and the batch render, which
        always runs the full frame, would not reproduce what the tuner showed. Cost: one
        spectral_noise at the full frame per (params, z), then free for every ROI at that z
        (measured: 5.6 ms at 256^2, 21.7 ms at 512^2, 69.4 ms at a 928x960 frame).
        `sd` is a multiply applied later, so dragging it never regenerates anything.
        """
        Y, X = self.src.shape[1], self.src.shape[2]
        key = (round(float(a), 6), round(float(kc), 6), round(float(b), 6), int(seed), int(z))
        f = self._smoothf.get(key)
        if f is None:
            f = spectral_noise((1, Y, X), a=float(a), kc=float(kc), b=float(b), B=0.0, theta=0.0,
                               p=1.0, white=0.0,
                               seed=(int(seed) * 1000003 + int(z)) & 0x7FFFFFFF)[0]
            sd = f.std()
            f = (f / sd if sd > 0 else f).astype(np.float32)
            if len(self._smoothf) > 8:
                self._smoothf.pop(next(iter(self._smoothf)))
            self._smoothf[key] = f
        x0, y0, w, h = box
        return f[y0:y0 + h, x0:x0 + w]

    # ⚠️ EXCLUSION list, deliberately. This was an INCLUSION list
    # ("coverage","density","r_nm","min_sep_nm","gap_nm","seed") and adding `cluster_frac` /
    # `cluster_r_nm` to the spec made them DEAD KNOBS: the placement cache never saw them, so
    # every cluster_frac from 0.00 to 0.60 returned byte-identical placements (n 644,
    # nnd/poisson 1.343, unchanged). Measured, not guessed -- and it is the same
    # knob-that-changes-nothing shape as the `level_pct` and `measure_on` defects.
    # With an exclusion list a NEW spec field invalidates the cache by default; the only way to
    # get a dead knob now is to add it here on purpose.
    _SPEC_NONGEOM_KEYS = ("kind", "enabled", "contrast")

    def _geom_key_fields(self, spec):
        return {k: v for k, v in spec.items() if k not in self._SPEC_NONGEOM_KEYS}

    def _spec_entries(self, config):
        """Every ENABLED object spec, in an order that is a pure function of the CONFIG CONTENT.

        Sorted by (class name, spec index) -- never by dict iteration order, so two configs that
        differ only in key order place identically (F4 requires the combined pass to be
        order-free, and JSON round-trips do not preserve insertion order across tools).
        """
        src, out = self.src, []
        for name, cdef in (config.get("classes") or {}).items():
            if name not in src.ids_of:
                continue
            ci = int(src.cls_of[src.ids_of[name][0]])
            for k, spec in enumerate(cdef.get("objects") or []):
                if not spec.get("enabled", True):
                    continue
                out.append(dict(cls=name, index=int(k), ci=ci, spec=spec, tag=f"{name}#{k}",
                                contrast=float(spec.get("contrast", 0.0))))
        out.sort(key=lambda e: (e["cls"], e["index"]))
        return out

    def _block_raw(self, b, ents, nmpp, gkey):
        """RAW intra-block placement for ABSOLUTE block `b`, z in ABSOLUTE volume coordinates."""
        key = (int(b), gkey, round(nmpp, 6))
        got = self._place.get(key)
        if got is None:
            z0, cb = self.src.cls_block(b)
            cen, rad, sid, reps = place_objects_multi(cb, ents, nmpp, int(b))
            if len(cen):
                cen = cen.copy()
                cen[:, 0] += z0                      # -> ABSOLUTE z. Blocks never move with z.
            got = (cen, rad, sid, reps)
            if len(self._place) > 24:
                self._place.pop(next(iter(self._place)))
            self._place[key] = got
        return got

    def _block_final(self, b, ents, nmpp, gkey, nb, rmax_pair, msep, gaps):
        """`_block_raw(b)` minus every object a LOWER-KEY object in a neighbouring block conflicts
        with. The key is (block_index, object_index) and the rule is "the higher key loses", so it
        is SYMMETRIC and ORDER-FREE: block b is only ever vetoed by blocks BELOW it, against those
        blocks' RAW sets. That terminates at the immediate neighbours -- no unbounded chain of
        "b-1 depends on b-2 depends on ...". It can over-reject (a veto by an object that is
        itself rejected one block down) but it can never under-reject, so the non-overlap
        guarantee holds across block boundaries as well as inside them.
        """
        key = (int(b), gkey, round(nmpp, 6))
        got = self._final.get(key)
        if got is not None:
            return got
        cen, rad, sid, reps = self._block_raw(b, ents, nmpp, gkey)
        keep = np.ones(len(cen), bool)
        if len(cen) and nb > 0:
            lows = [self._block_raw(bb, ents, nmpp, gkey) for bb in range(max(0, b - nb), b)]
            lp = [x for x in lows if len(x[0])]
            if lp:
                P = np.concatenate([x[0] for x in lp]).astype(np.float64)
                R = np.concatenate([x[1] for x in lp])
                S = np.concatenate([x[2] for x in lp])
                nlow = len(P)
                allp = np.concatenate([P, cen.astype(np.float64)])
                allr = np.concatenate([R, rad])
                alls = np.concatenate([S, sid])
                # Grid, not query_pairs: same O(N^2)-in-radius blowup as the intra-block
                # prune had (see the note there). Lower-block points go into the grid; each
                # upper-block point is tested against its 27 neighbouring cells only.
                cell = max(float(rmax_pair), 1e-6)
                gl = {}
                for bi in range(nlow):
                    q = P[bi]
                    gl.setdefault((int(q[0] / cell), int(q[1] / cell), int(q[2] / cell)),
                                  []).append(bi)
                NB = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
                for ui in range(len(cen)):
                    q = allp[nlow + ui]
                    su, ru = alls[nlow + ui], allr[nlow + ui]
                    cq = (int(q[0] / cell), int(q[1] / cell), int(q[2] / cell))
                    hit = False
                    for dz, dy, dx in NB:
                        bucket = gl.get((cq[0] + dz, cq[1] + dy, cq[2] + dx))
                        if not bucket:
                            continue
                        for bi in bucket:
                            thr = max(msep[su], msep[alls[bi]],
                                      ru + allr[bi] + max(gaps[su], gaps[alls[bi]]))
                            pb = allp[bi]
                            if ((q[0] - pb[0]) ** 2 + (q[1] - pb[1]) ** 2
                                    + (q[2] - pb[2]) ** 2) < thr * thr:
                                hit = True
                                break
                        if hit:
                            break
                    if hit:
                        keep[ui] = False
        ns = len(ents)
        finals = (cen[keep], rad[keep], sid[keep])
        cnt = np.bincount(finals[2], minlength=ns) if len(finals[2]) else np.zeros(ns, np.int64)
        raw = np.bincount(sid, minlength=ns) if len(sid) else np.zeros(ns, np.int64)
        out_reps = []
        for i in range(ns):
            r = dict(reps[i])
            r["placed"] = int(cnt[i])
            r["placed_raw"] = int(raw[i])
            r["rejected_cross_block"] = int(raw[i] - cnt[i])
            out_reps.append(r)
        got = (*finals, out_reps)
        if len(self._final) > 24:
            self._final.pop(next(iter(self._final)))
        self._final[key] = got
        return got

    def _placements(self, z, config):
        """Objects visible on ABSOLUTE plane z: the blocks whose halo can reach z, concatenated.

        Returns (centres ABSOLUTE (n,3), radii, spec index, entries, reports, cache key).
        """
        src = self.src
        nmpp = float(config.get("nm_per_px", src.nm_per_px))
        ents = self._spec_entries(config)
        empty = (np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32))
        if not ents:
            return (*empty, ents, [], ("none",))
        gkey = json.dumps([[e["tag"], e["ci"], self._geom_key_fields(e["spec"])] for e in ents],
                          sort_keys=True)
        geoms = [_spec_geom(e["spec"], nmpp) for e in ents]
        msep = np.array([g["min_sep"] for g in geoms])
        gaps = np.array([g["gap"] for g in geoms])
        r_hi_max = max(g["r_hi"] for g in geoms)
        rmax_pair = max(float(msep.max()), 2.0 * r_hi_max + float(gaps.max()))
        nb = min(MAX_NEIGHBOUR_BLOCKS, max(1, int(math.ceil(rmax_pair / BLOCK_DEPTH))))
        rr = int(math.ceil(r_hi_max))
        b_lo = max(0, (int(z) - rr) // BLOCK_DEPTH)
        b_hi = min(src.n_blocks - 1, (int(z) + rr) // BLOCK_DEPTH)
        cs, rs, ss, reps = [], [], [], None
        for b in range(b_lo, b_hi + 1):
            c, r, sd, rp = self._block_final(b, ents, nmpp, gkey, nb, rmax_pair, msep, gaps)
            cs.append(c); rs.append(r); ss.append(sd)
            if reps is None:
                reps = [dict(x) for x in rp]
            else:
                for a, bq in zip(reps, rp):
                    for f in ("requested", "placed", "placed_raw", "host_vox",
                              "rejected_cross_block", "max_feasible"):
                        a[f] = int(a[f]) + int(bq[f])
                    if a["warning"] is None:
                        a["warning"] = bq["warning"]
                    a["infeasible"] = bool(a["infeasible"] or bq["infeasible"])
        for e, r in zip(ents, reps):
            r["class"] = e["cls"]; r["index"] = e["index"]; r["blocks"] = [b_lo, b_hi]
        cen = np.concatenate(cs) if cs else empty[0]
        rad = np.concatenate(rs) if rs else empty[1]
        sid = np.concatenate(ss) if ss else empty[2]
        return cen, rad, sid, ents, reps, (gkey, round(nmpp, 6), b_lo, b_hi)

    # -- the two layers that live INSIDE a class mask ------------------------------------------
    # ⛔ Extracted from `render_arrays` 2026-08-21, unchanged line for line, for ONE reason: the
    # zero-sum offsets must be computed by the SAME code that renders the layers. A second
    # implementation that drifts from this one is how a correction ends up correcting the wrong
    # number, and it is the failure shape this project has recorded repeatedly.
    def _objects(self, z, config, pbox, cls_p, warnings):
        """(L1, reports) -- the object layer on `z` over `pbox`: `contrast * coverage`, host-clipped.

        `reports` is `_placements`'s per-spec delivery record, freshly built on every call, and is
        what `render_arrays` returns as `placement`. It is returned rather than stashed on `self`
        so that the zero-sum pass, which calls this method once per plane of the whole volume,
        cannot overwrite the record belonging to the plane being rendered.
        """
        cent, rad, sid, ents, reports, pkey = self._placements(z, config)
        rkey = (z, pbox, pkey)
        got = self._raster.get(rkey)
        if got is None and len(cent):
            # centres are ABSOLUTE volume coordinates now, so the plane index passed in is z
            # itself -- there is no window origin left to subtract (F3).
            got = rasterise_objects(z, cent, rad, sid, pbox)
            if len(self._raster) > 8:
                self._raster.pop(next(iter(self._raster)))
            self._raster[rkey] = got
        L1 = np.zeros(cls_p.shape, np.float32)
        if got is not None and ents:
            cov, own = got
            contrast = np.array([e["contrast"] for e in ents], np.float32)
            owncls = np.array([e["ci"] for e in ents], np.int32)
            ok = own >= 0
            idx = np.where(ok, own, 0)
            host = ok & (owncls[idx] == cls_p)
            L1 = np.where(host, contrast[idx] * cov, 0.0).astype(np.float32)
            self._report_delivered(reports, ents, cov, own, host, cls_p, warnings)
        return L1, reports

    def _smooth(self, z, config, pbox, cls_p):
        """L2 -- the per-class smooth field on plane `z` over `pbox`."""
        src = self.src
        L2 = np.zeros(cls_p.shape, np.float32)
        for name, cdef in (config.get("classes") or {}).items():
            sm = cdef.get("smooth") or {}
            if name not in src.ids_of or not sm.get("enabled", False):
                continue
            sd = float(sm.get("sd", 0.0))
            if sd <= 0:
                continue
            ci = int(src.cls_of[src.ids_of[name][0]])
            f = self._smooth_field(sm.get("a", -2.0), sm.get("kc", 0.5), sm.get("b", 2.0),
                                   sm.get("seed", 11), z, pbox)
            L2 += np.where(cls_p == ci, f * sd, 0.0).astype(np.float32)
        return L2

    # -- membranes ----------------------------------------------------------------------------
    def _membrane_unit(self, z, ci, t_px, nb_key, nb_cis):
        """UNIT membrane coverage for class index `ci` on plane `z`, FULL FRAME, antialiased.

        The band is the part of the class within `t_px` of its boundary -- of the boundary to
        the classes in `nb_cis`, or to ANY other class when `nb_cis` is None. Distance comes
        from one EDT per (plane, class, geometry), so it is computed at the source's full (Y, X)
        and sliced (⛔ EDT is NON-LOCAL: an ROI-sized computation would violate the F1
        ROI==full-frame contract the same way an ROI-sized smooth field did). Coverage is
        `clip(t - d + 1, 0, 1)` with d the in-plane distance to the nearest triggering
        neighbour voxel: antialiased at the inner edge, 1 at the boundary voxels.
        """
        key = (int(z), int(ci), round(float(t_px), 3), nb_key)
        cache = getattr(self, "_memb", None)
        if cache is None:
            cache = self._memb = {}
        got = cache.get(key)
        if got is not None:
            return got
        cls = self.src.cls_of[np.asarray(self.src.labels[int(z)])]
        own = cls == ci
        if nb_cis is None:
            trig = ~own
        else:
            trig = np.isin(cls, list(nb_cis))
        if not trig.any() or not own.any():
            cov = np.zeros(cls.shape, np.float32)
        else:
            d = distance_transform_edt(~trig)
            cov = np.where(own, np.clip(float(t_px) - d + 1.0, 0.0, 1.0), 0.0).astype(np.float32)
        if len(cache) > 12:
            cache.pop(next(iter(cache)))
        cache[key] = cov
        return cov

    def _membrane_entries(self, config):
        """(ci, t_px, nb_key, nb_cis, contrast) for every enabled membrane, order-stable."""
        src, out = self.src, []
        nmpp = float(config.get("nm_per_px", src.nm_per_px))
        for name in sorted((config.get("classes") or {})):
            cdef = (config.get("classes") or {}).get(name) or {}
            mb = cdef.get("membrane") or {}
            if name not in src.ids_of or not mb.get("enabled", False):
                continue
            t_px = max(float(mb.get("thickness_nm", 8.0)) / nmpp, 0.5)
            nbs = mb.get("neighbors")
            if nbs:
                nb_cis = tuple(sorted(int(src.cls_of[src.ids_of[n][0]])
                                      for n in nbs if n in src.ids_of))
                if not nb_cis:
                    continue
                nb_key = ",".join(map(str, nb_cis))
            else:
                nb_cis, nb_key = None, "any"
            out.append((int(src.cls_of[src.ids_of[name][0]]), t_px, nb_key, nb_cis,
                        float(mb.get("contrast", 0.0))))
        return out

    def _membranes(self, z, config, pbox, cls_p):
        """L_mem -- the membrane border layer on plane `z` over `pbox`: contrast * coverage."""
        ents = self._membrane_entries(config)
        L = np.zeros(cls_p.shape, np.float32)
        if not ents:
            return L
        x0, y0, w, h = pbox
        for ci, t_px, nb_key, nb_cis, contrast in ents:
            if contrast == 0.0:
                continue
            cov = self._membrane_unit(z, ci, t_px, nb_key, nb_cis)[y0:y0 + h, x0:x0 + w]
            L += np.float32(contrast) * cov
        return L

    # -- ZERO SUM -------------------------------------------------------------------------------
    @staticmethod
    def _zero_sum_key(config):
        """Everything the OFFSETS depend on, and deliberately nothing else.

        ⛔ The intensities are NOT in this key, and that is not an optimisation -- it is what the
        offsets mean. An offset is the mean of what `L1 + L2` deposits inside a class mask, and
        neither layer reads `intensity`. Keying on the intensities would also make every drag of an
        intensity slider in the tuner recompute `ZERO_SUM_PLANES` full-frame object rasterisations.
        Asserted by V5 in the zero-sum design note.
        """
        cls = config.get("classes") or {}
        # ⛔ membrane included since the layer exists: this memo key originally listed only
        # objects+smooth, so enabling a membrane on a warm Renderer served the STALE offsets and
        # the band's deposit went uncompensated -- caught by the functional check (offset
        # unchanged, no sweep), not by the self-test, which used a fresh Renderer. A cache key
        # must name every input of what it caches.
        return json.dumps({
            "nm_per_px": config.get("nm_per_px"),
            "classes": {n: {"objects": (c or {}).get("objects") or [],
                            "smooth": (c or {}).get("smooth") or {},
                            "membrane": (c or {}).get("membrane") or {}}
                        for n, c in sorted(cls.items())}}, sort_keys=True, default=float)

    def _zero_sum_offsets(self, config):
        """{class index: mean of `L1 + L2` inside that class, OVER THE VOLUME}.

        ⛔ **Why this exists** (the zero-sum design note). `measure_classes` reads a class mean off the
        REAL tomogram, and that region already contains the unlabelled small objects the object
        layer then simulates -- so painting the class at the measured mean and adding objects on
        top counts their darkening TWICE. Measured on the test corpus, the shift reaches **1.499x
        the source's own between-class contrast** on 65 % of one bulk-class volume, and the eight
        worst rows in the corpus are the object-bearing bulk class of every such volume.

        Subtracting this offset from the fill recovers all three levels exactly, not approximately:
        with matrix M, objects at R = M + c and delivered fraction f, the measurement is
        m = M + f*c, so a fill of `m - f*c` renders the matrix at M, the objects at R, and the
        class mean at m. `render_layers.py:2160` has always CLAIMED this invariant holds;
        the delivery design note recorded that it does not. This makes it true.

        ⛔ **Measured, never derived from the requested coverage.** Spheres clip to their host, so
        delivered/requested runs 0.32-0.66 on thin classes (`_report_delivered`) and the requested
        budget would over-darken exactly the classes already worst served. The offset is read off
        the rasterised layers themselves.

        ⛔ **FULL FRAME, never the ROI.** `Renderer`'s contract is that nothing it caches is keyed
        on the ROI, and `_smooth_field`'s docstring records what an ROI-sized field costs: the
        tuner would stop reproducing the batch render. An ROI-dependent offset is the same defect
        on the intensity axis. Asserted by V6.

        ⚠️ The PSF blur is NOT corrected and must not be: it moves intensity ACROSS class
        boundaries, which a real microscope does. ⚠️ That does NOT mean `blur_pred` is unchanged --
        it is `mean(blur(lut[labels]) | class) - intensity`, this changes `lut`, and neighbouring
        classes shift by different amounts. What must hold is the anti-over-reach property: the
        POST-blur class mean must not land on `intensity`. Checked as V4, which measures that the
        bleed survives on every class of both probes.
        """
        key = self._zero_sum_key(config)
        got = self._zsum.get(key)
        if got is not None:
            return got
        # ⛔ COMPUTED FROM A GEOMETRY-ONLY BASIS, and this was a measured 2.5-SECOND defect:
        # `_zero_sum_key` hashes the full spec dicts, so a CONTRAST or smooth-SD drag -- knobs
        # that never move an object or regenerate a field -- re-ran the whole volume sweep
        # (contrast drag 2492 ms, smooth-sd drag 2526 ms on the 256^3 test volume, against 22 ms
        # for a slice change). But the offset is LINEAR in exactly those knobs:
        #
        #     off[ci] = sum_spec contrast_spec * mean(unit coverage | class)  +  sd_ci * mean(unit
        #               smooth field | class)
        #
        # so the volume sweep only needs the UNIT means (`_zero_sum_basis`, keyed on geometry and
        # smooth SHAPE), and contrast / sd changes are arithmetic on the cached basis --
        # bit-equal by linearity, verified against the invariant check in the self-test.
        b = self._zero_sum_basis(config)
        nc = len(self.src.class_names)
        num = np.zeros(nc, np.float64)
        contrast = {e["tag"]: e["contrast"] for e in self._spec_entries(config)}
        for tag, ci, m1 in zip(b["tags"], b["cis"], b["m1"]):
            num[int(ci)] += float(contrast.get(tag, 0.0)) * float(m1)
        for name, cdef in (config.get("classes") or {}).items():
            sm = cdef.get("smooth") or {}
            if name not in self.src.ids_of or not sm.get("enabled", False):
                continue
            ci = int(self.src.cls_of[self.src.ids_of[name][0]])
            num[ci] += float(sm.get("sd", 0.0)) * float(b["m2"][ci])
        for ci, _t, _nk, _nc, contrast in self._membrane_entries(config):
            num[ci] += float(contrast) * float(b["m4"][ci])
        off = {}
        den = b["den"]
        for ci in range(nc):
            # ⛔ A class with neither objects nor smooth accumulates EXACTLY 0.0, so `fv - 0.0`
            # leaves the fill bit-identical. The 24 inert classes of the delivery report are the
            # population that check runs on (V3).
            # ⚠️ `num` here already IS the per-voxel mean (the basis stores unit MEANS, not raw
            # sums) -- an earlier draft divided by `den` a second time and shrank every offset by
            # the class's voxel count. Caught by the invariant check, which is the reason it runs
            # on both sides of the refactor.
            if den[ci] > 0 and num[ci] != 0.0:
                off[ci] = float(num[ci])
        self._zsum[key] = off
        return off

    @staticmethod
    def _zero_sum_basis_key(config):
        """Geometry + smooth SHAPE only -- everything the UNIT means depend on, and deliberately
        neither `contrast`, nor `smooth.sd`, nor the intensities (they scale the basis, they do
        not move it)."""
        cls = config.get("classes") or {}
        out = {}
        for n, c in sorted(cls.items()):
            objs = []
            for sp in ((c or {}).get("objects") or []):
                if not (sp or {}).get("enabled", True):
                    objs.append({"enabled": False})
                else:
                    objs.append({k: v for k, v in sp.items() if k != "contrast"})
            sm = (c or {}).get("smooth") or {}
            mb = (c or {}).get("membrane") or {}
            out[n] = {"objects": objs,
                      "smooth": {k: sm.get(k) for k in ("enabled", "a", "kc", "b", "seed")},
                      "membrane": {k: mb.get(k) for k in ("enabled", "thickness_nm",
                                                          "neighbors")}}
        return json.dumps({"nm_per_px": config.get("nm_per_px"), "classes": out},
                          sort_keys=True, default=float)

    def _zero_sum_basis(self, config):
        """The volume sweep, once per GEOMETRY: per-spec mean unit coverage inside its host class
        (`m1`, aligned with `tags`/`cis`), per-class mean unit smooth field (`m2`), and the
        per-class voxel counts (`den`). Same full-frame, every-plane discipline as before."""
        key = self._zero_sum_basis_key(config)
        cache = getattr(self, "_zsbasis", None)
        if cache is None:
            cache = self._zsbasis = {}
        got = cache.get(key)
        if got is not None:
            return got
        src = self.src
        Z, Y, X = src.shape
        pbox = (0, 0, X, Y)                      # FULL FRAME. See the docstring.
        zs = (range(Z) if ZERO_SUM_PLANES is None else
              np.unique(np.linspace(0, Z - 1, min(ZERO_SUM_PLANES, Z)).round().astype(int)))
        nc = len(src.class_names)
        den = np.zeros(nc, np.int64)
        m2 = np.zeros(nc, np.float64)
        m4 = np.zeros(nc, np.float64)          # membrane: mean unit coverage per class
        memb_ents = self._membrane_entries(config)
        tags, cis, m1num = [], [], None
        for z in zs:
            cls_p = src.cls_of[np.asarray(src.labels[int(z)])]
            cen, rad, sid, ents, _reps, pkey = self._placements(int(z), config)
            if m1num is None:
                tags = [e["tag"] for e in ents]
                cis = [int(e["ci"]) for e in ents]
                m1num = np.zeros(len(ents), np.float64)
            if len(cen) and ents:
                rkey = (int(z), pbox, pkey)
                got_r = self._raster.get(rkey)
                if got_r is None:
                    got_r = rasterise_objects(int(z), cen, rad, sid, pbox)
                    if len(self._raster) > 8:
                        self._raster.pop(next(iter(self._raster)))
                    self._raster[rkey] = got_r
                cov, own = got_r
                owncls = np.array(cis, np.int32)
                ok = own >= 0
                idx = np.where(ok, own, 0)
                host = ok & (owncls[idx] == cls_p)
                if host.any():
                    np.add.at(m1num, own[host].ravel(),
                              cov[host].astype(np.float64).ravel())
            for name, cdef in (config.get("classes") or {}).items():
                sm = cdef.get("smooth") or {}
                if name not in src.ids_of or not sm.get("enabled", False):
                    continue
                ci = int(src.cls_of[src.ids_of[name][0]])
                f = self._smooth_field(sm.get("a", -2.0), sm.get("kc", 0.5), sm.get("b", 2.0),
                                       sm.get("seed", 11), int(z), pbox)
                m2[ci] += float(f[cls_p == ci].sum())
            for ci, t_px, nb_key, nb_cis, _contrast in memb_ents:
                cov = self._membrane_unit(int(z), ci, t_px, nb_key, nb_cis)
                m4[ci] += float(cov[cls_p == ci].sum())
            den += np.bincount(cls_p.ravel(), minlength=nc)
        m1 = np.zeros(len(tags), np.float64)
        for i, ci in enumerate(cis):
            if den[ci] > 0:
                m1[i] = m1num[i] / den[ci]
        with np.errstate(invalid="ignore"):
            m2 = np.where(den > 0, m2 / np.maximum(den, 1), 0.0)
            m4 = np.where(den > 0, m4 / np.maximum(den, 1), 0.0)
        got = dict(tags=tags, cis=cis, m1=m1, m2=m2, m4=m4, den=den)
        if len(cache) > 4:
            cache.pop(next(iter(cache)))
        cache[key] = got
        return got

    # -- the render ---------------------------------------------------------------------------
    def render_arrays(self, z, config, roi=None):
        """clean = blur(L0 + L1 + L2, psf_sigma);  noisy = clean + L3 * gain.

        Blur LAST over structure, noise AFTER blur -- the noise is detector/reconstruction noise,
        it is not imaged through the PSF. Returns raw float32 arrays plus timing and placement.
        """
        self._last_measure_on = config.get("measure_on")
        self._last_config = config
        src = self.src
        Z, Y, X = src.shape
        z = int(np.clip(int(z), 0, Z - 1))
        x0, y0, w, h = self._roi(roi)
        # HALO. gaussian_filter reflects at the array edge, so blurring a bare ROI puts a
        # ~3-sigma band of edge artefact around every zoom. Render structure on a padded box and
        # cut back: the ROI then equals the same region of the full-frame render exactly
        # (measured: interior max|diff| 19 -> 0 grey8 with the smooth field off).
        ps = float(config.get("psf_sigma", 0.0) or 0.0)
        # F8: scipy's gaussian_filter truncates at `truncate` sigma (DEFAULT 4.0) -- its kernel
        # half-width is int(truncate*sigma + 0.5). A 3-sigma halo is therefore too NARROW for
        # every sigma above ~1.0 and the ROI stopped matching the full frame (measured
        # max|d| 1.95e-3 grey at sigma 3.0). ceil(4*sigma) >= int(4*sigma+0.5) for all sigma,
        # so the halo now covers the whole kernel and the cut region is EXACT.
        pad = int(math.ceil(self._pad_truncate * ps)) if ps > 0 else 0
        X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
        X1, Y1 = min(X, x0 + w + pad), min(Y, y0 + h + pad)
        pbox = (X0, Y0, X1 - X0, Y1 - Y0)
        psl = (slice(Y0, Y1), slice(X0, X1))
        cut = (slice(y0 - Y0, y0 - Y0 + h), slice(x0 - X0, x0 - X0 + w))
        T, t0 = {}, time.perf_counter()

        lab_p = np.asarray(src.labels[z])[psl]
        real = np.asarray(src.image[z], np.float32)[psl][cut]
        cls_p = src.cls_of[lab_p]
        lab = lab_p[cut]
        cls_slice = cls_p[cut]
        lut, warnings = self._lut(config, fallback=float(np.median(real)) if real.size else None)
        L0 = lut[lab_p]                                   # a take, never a loop over masks
        T["fill"] = (time.perf_counter() - t0) * 1e3

        t = time.perf_counter()
        L1, reports = self._objects(z, config, pbox, cls_p, warnings)
        T["objects"] = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        L2 = self._smooth(z, config, pbox, cls_p)
        T["smooth"] = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        Lm = self._membranes(z, config, pbox, cls_p)
        T["membrane"] = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        struct_ = L0 + L1 + L2 + Lm
        clean = (gaussian_filter(struct_, ps, truncate=PSF_TRUNCATE)
                 if ps > 0 else struct_)[cut]
        T["blur"] = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        nz = config.get("noise", {}) or {}
        if nz.get("enabled", True):
            plane, amp = self._noise_plane(config, z, (x0, y0, w, h))
            noise = plane * amp
            noisy = clean + noise
        else:
            noise = np.zeros_like(clean)
            noisy = clean.copy()
        T["noise"] = (time.perf_counter() - t) * 1e3
        T["total_render"] = (time.perf_counter() - t0) * 1e3
        return dict(real=real, labels=lab, clean=clean, noisy=noisy, noise=noise,
                    cls=cls_slice, roi=(x0, y0, w, h), z=z, timing_ms=T, placement=reports,
                    warnings=warnings)

    def render(self, z, config, roi=None, want=("real", "labels", "clean", "noisy"),
               want_metrics=False, levels=None, png_level=1, level_pct=None,
               level_each=False) -> dict:
        """Exactly the §6.1 response. `timing_ms` and `placement` are returned on EVERY call.

        ⚠️ `levels` is computed from the REAL pixels of this ROI and from nothing else, whatever
        `want` holds. The UI drags with want=["noisy"] and keeps the real panel from an earlier
        response; if the mapping were derived from the requested pool it would move under the
        render panel alone and the two panels would no longer be comparable -- which is the one
        thing §6.1 forbids ("Both panels share one roi and one levels"). `levels={"lo","hi"}`
        pins the mapping instead (the UI's lock button), and the pin reaches the PIXELS, not
        just the reported numbers.

        `level_pct=(lo_pct, hi_pct)` picks the AUTO mapping percentiles. It used to be a dead
        control: `tuner_server` validated the field and `render` hardcoded (0.5, 99.5), so
        [20, 80] and [0.5, 99.5] returned BYTE-IDENTICAL PNGs. `levels` still wins over it --
        an explicit pin is an explicit pin.
        """
        t_call = time.perf_counter()
        a = self.render_arrays(z, config, roi)
        T = a["timing_ms"]
        t = time.perf_counter()
        want = tuple(want)
        lo = hi = None
        if isinstance(levels, dict):
            try:
                lo, hi = float(levels["lo"]), float(levels["hi"])
            except (KeyError, TypeError, ValueError):
                lo = hi = None
            if lo is not None and not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                lo = hi = None
        if lo is None:
            plo, phi = 0.5, 99.5
            if level_pct is not None:
                try:
                    p0, p1 = (float(v) for v in level_pct)
                    if math.isfinite(p0) and math.isfinite(p1) and 0.0 <= p0 < p1 <= 100.0:
                        plo, phi = p0, p1
                except (TypeError, ValueError):
                    pass
            lo, hi = (float(x) for x in np.percentile(a["real"], (plo, phi)))
            if not (hi > lo):
                hi = lo + 1.0
        T["levels"] = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        images = {}
        per_levels = {}
        cols = None
        for nmk in want:
            if nmk == "labels":
                images["labels"] = png_b64(_label_rgb(a["labels"], self.src.cls_of), png_level)
                # EVERY class the SOURCE owns, not only those in this slice: a class that has
                # scrolled out of the ROI keeps its swatch, and must not change colour when it
                # comes back into view.
                cols = class_colors(self.src)
            elif nmk in ("real", "clean", "noisy"):
                l0, l1 = lo, hi
                if level_each and nmk != "real":
                    # ⚠️ OPT-IN, off by default, and reported. §6.1 requires ONE shared mapping --
                    # a mismatched mapping between the panels makes the comparison worthless, so
                    # this must never be the default. It exists because a low-contrast clean render
                    # can be nearly blank on the real-derived mapping: class contrast is ~1-2 grey
                    # against a real dynamic range of ~42. That is correct behaviour and a
                    # usability trap at the same time, so it gets a switch, not a silent rescale.
                    l0, l1 = (float(x) for x in np.percentile(a[nmk], (0.5, 99.5)))
                    if not (l1 > l0):
                        l1 = l0 + 1.0
                    per_levels[nmk] = dict(lo=l0, hi=l1)
                images[nmk] = png_b64(to_u8(a[nmk], l0, l1), png_level)
            elif nmk == "noise":
                # the synthesized noise alone (noisy - clean), on its OWN symmetric mapping:
                # a zero-mean field on the real-derived mapping would render as flat grey.
                res = a["noisy"] - a["clean"]
                m = float(np.percentile(np.abs(res), 99.5))
                if not (m > 0):
                    m = 1.0
                per_levels["noise"] = dict(lo=-m, hi=m)
                images["noise"] = png_b64(to_u8(res, -m, m), png_level)
        T["encode"] = (time.perf_counter() - t) * 1e3

        metrics = None
        if want_metrics:
            t = time.perf_counter()
            metrics = self._metrics(a)
            T["metrics"] = (time.perf_counter() - t) * 1e3
        T["total"] = (time.perf_counter() - t_call) * 1e3
        out = dict(images=images, levels=dict(lo=lo, hi=hi), per_levels=per_levels,
                   placement=a["placement"],
                   metrics=metrics, timing_ms={k: round(v, 3) for k, v in T.items()},
                   roi=list(a["roi"]), z=a["z"], warnings=list(a.get("warnings") or []))
        if cols is not None:
            out["label_colors"] = cols
        return out

    @staticmethod
    def _report_delivered(reports, ents, cov, own, host, cls_p, warnings):
        """F5 -- what the objects ACTUALLY put on the picture, not what was asked for.

        `placed` counts accepted CENTRES, but a sphere is clipped to its host class
        (`owncls[idx] == cls_p`), so DELIVERED coverage is far below the request for every thin
        class while the row still reported 100 % success and warning=None. Measured at
        coverage=0.05, across a set of classes: bulk classes delivered ~0.95x the request, while
        thin classes ran 0.63x, 0.66x, 0.62x, 0.32x, 0.33x. The thin classes -- the ones this
        rebuild exists to fix -- got a third of the texture they asked for and were told they got
        all of it. That is the same over-count as an earlier protected-mask approach, one level up.

        Delivered coverage is the RASTERISED object support inside the host class, divided by the
        host class's pixel count, both measured on the region actually rendered. For a stationary
        random set the area fraction of a plane is an unbiased estimator of the volume fraction,
        so it is directly comparable with the requested `coverage`.
        """
        ns = len(ents)
        if ns == 0 or own is None:
            return
        num = np.bincount(own[host], weights=cov[host].astype(np.float64), minlength=ns)
        nc = int(cls_p.max()) + 1 if cls_p.size else 1
        den = np.bincount(np.asarray(cls_p).ravel().astype(np.int64), minlength=nc)
        for i, (e, r) in enumerate(zip(ents, reports)):
            d = int(den[e["ci"]]) if 0 <= e["ci"] < nc else 0
            got = float(num[i]) / d if d else 0.0
            req = float(r.get("coverage_req", 0.0) or 0.0)
            r["delivered_coverage"] = round(got, 6)
            r["requested_coverage"] = round(req, 6)
            r["delivered_ratio"] = round(got / req, 4) if req > 0 else None
            r["host_px_slice"] = d
            if req > 0 and d >= DELIVERED_MIN_PX and got < DELIVERED_MIN_RATIO * req:
                msg = (f"{r['class']}/{r['kind']}: delivered coverage {got:.4f} is "
                       f"{got / req:.2f}x the requested {req:.4f} -- spheres are clipped to the "
                       f"host class, so a thin class receives much less texture than asked")
                r["warning"] = msg if r["warning"] is None else r["warning"] + " | " + msg
                warnings.append(msg)

    # -- metrics ------------------------------------------------------------------------------
    _last_measure_on = None
    _last_config = None

    def _c2_stack(self, config):
        """C2: the ASSIGNED class intensities against the real per-class means over the stack.

        ⛔ RULING (Lucas, 2026-08-18): C2 compares THE INTENSITIES ASSIGNED, not the rendered
        class means. The rendered mean of a thin class is dominated by PSF bleed from its
        neighbours, and that bleed depends on the class's local geometry -- so comparing rendered
        means partly tests blur geometry rather than intensity transfer. Measured on one
        transfer pair: rho +0.900 (p 0.042) on assigned intensities against +0.500 (p 0.225)
        on rendered means, because one thin class was assigned 1.2393 and rendered 1.8369.

        This also makes C2 FREE. The previous version rendered MEASURE_SLICES full planes per
        metrics request to average the rendered means, which timed the request out on a large
        source and left the header stuck on "waiting for metrics".

        Only classes whose intensity actually came from `measure_on` are used: a class that fell
        back to a mapped value carries no information about the A -> B transfer. The skipped ones
        are reported.
        """
        src = self.src
        stack = measure_classes(src)
        cls_cfg = (config or {}).get("classes") or {}
        # ⛔ PROVENANCE IS DERIVED HERE, not read from the config. The UI's measure_on handler
        # copies only `intensity` and leaves `provenance` at whatever the first default_config
        # wrote -- so after changing measure_on in the tuner every class still claimed "self",
        # the transferred-only filter never engaged, and a fallback-valued class dragged rho
        # down (one transfer pair read +0.371 in the UI against +0.900 computed directly).
        # Deriving it from `measure_on` makes the verdict a function of the config's MEANING,
        # not of a bookkeeping field any client has to remember to update.
        mo = (config or {}).get("measure_on")
        # measure_on is retired: intensities always come from this source's own tomogram, so no
        # cross-source transfer is possible and C2 is vacuous by construction (reported below).
        prov = {}
        transferred = False
        rv, sv, used, skipped = [], [], [], []
        for name in sorted(src.ids_of):
            s = stack.get(name)
            c = cls_cfg.get(name)
            if s is None or c is None or c.get("intensity") is None:
                continue
            # ⚠️ Only filter when a transfer actually happened. With `measure_on` UNSET every
            # class has provenance "self", so filtering here skipped ALL of them, c2 came back
            # null, and the header sat on "waiting for metrics" forever. That state is not
            # "no data" -- it is the VACUOUS case, and it must say so.
            if transferred and prov.get(name) != "measure_on":
                skipped.append(name)
                continue
            rv.append(float(s["mean"]))              # REAL, measured over the stack
            sv.append(float(c["intensity"]))         # ASSIGNED, what the transfer produced
            used.append(name)
        self._c2skip = skipped
        self._c2transferred = bool(transferred)
        return rv, sv, used

    def _metrics(self, a):
        """real vs NOISY -- like-for-like. The real image contains noise, so the clean render is
        not its counterpart. ⚠️ These numbers are REPORTED, not authoritative: there is a recorded
        case in this project of the PSD loss improving while the image got visibly worse."""
        h, w = a["real"].shape
        g = _GEOM.get((h, w))
        if g is None:
            if len(_GEOM) > 4:
                _GEOM.pop(next(iter(_GEOM)))
            g = _GEOM[(h, w)] = MetricGeom((h, w))
        out = {}
        for side in ("real", "noisy"):
            d = g.describe(a[side])
            out[side] = dict(sd=_f(d["sd"]), skew=_f(d["skew"]), exkurt=_f(d["exkurt"]),
                             k_half=_f(d["k_half"]), k=_fl(d["k"]), rpsd=_fl(d["rpsd"]),
                             ang=_fl(d["ang"]),
                             en={f"{lo}-{hi}": _fl(v) for (lo, hi), v in d["en"].items()},
                             aniso=_fl(d["aniso"]))
        cls = a["cls"]
        # ⚠️ EVERY class the SOURCE owns, not only those present on this slice. A class that is
        # absent here gets n_px 0 and null slice stats but KEEPS its row and its stack numbers --
        # a class silently vanishing from the table as you scroll makes the list unreadable and
        # hides exactly the classes you are hunting for.
        stack = measure_classes(self.src)
        table = []
        for name, ids in sorted(self.src.ids_of.items()):
            ci = int(self.src.cls_of[ids[0]])
            m = cls == ci
            n = int(m.sum())
            row = dict(name=name, n_px=n, frac=_f(n / cls.size), present=bool(n))
            for side in ("real", "noisy"):
                if n:
                    v = a[side][m]
                    row[side] = dict(mean=_f(v.mean()), sd=_f(v.std()))
                else:
                    row[side] = None
            # the RENDERED level, taken off the CLEAN render: this is the quantity C2
            # correlates. Using `noisy` instead would add the noise's own mean to every class.
            row["clean_mean"] = _f(a["clean"][m].mean()) if n else None
            # stack-level REAL stats: measured over MEASURE_SLICES evenly spaced planes and
            # cached on the Source, so this costs nothing per request. These are the numbers C2
            # actually reads -- a single slice is not what the check is computed on.
            s = stack.get(name)
            row["stack"] = (dict(mean=_f(s["mean"]), sd=_f(s["sd"]), frac=_f(s["frac"]),
                                 texture=_f(s.get("texture", 0.0))) if s else None)
            table.append(row)

        # ---- C2 PREDICTOR ------------------------------------------------------------------
        # C2 (the design notes) = Spearman rho between the RENDERED per-class means and the MEASURED
        # per-class means of the real data, against a null that permutes the class values.
        # Both numbers are already here, so the tuner can say whether the render would pass
        # instead of leaving it to be eyeballed off two columns.
        #
        # ⚠️ The real side uses the STACK mean, not this slice's: C2 is computed on the stack,
        # and a single slice's class mean is noisy for a small class.
        # ⚠️ rho is driven by the `measure_on` choice, NOT by texture -- objects and the smooth
        # field are zero-mean within a class, so tuning them moves rho almost not at all.
        # ⛔ THAT SENTENCE WAS FALSE UNTIL 2026-08-21 and is true only under `zero_sum`.
        # the delivery design note recorded it: the object layer is a DECLARED SIGNED OFFSET
        # (`:1879`) whose class mean is not zero, and the smooth field is DC-free over the FULL
        # FRAME but unconstrained inside one class mask. Measured on the shipped corpus, the shift
        # reaches 1.499x the source's own class contrast. `Renderer._zero_sum_offsets` makes the
        # invariant hold; with `zero_sum` absent or false it still does NOT hold, and for those
        # configs this sentence should be read as the description of a target, not of the render.
        # ⛔ OVER THE STACK, not this slice. C2 is a property of the RENDER, not of whichever
        # plane happens to be on screen: a slice where half the classes are absent drops n and
        # changes rho, so the banner disagreed with the real check (measured: one transfer pair
        # read p 0.3750 on one slice against 0.0417 over the stack). Both sides are now measured
        # on the SAME sampled planes measure_classes() uses.
        rv, sv, used = self._c2_stack(self._last_config)
        c2 = dict(rho=None, p=None, n=len(rv), classes=used,
                  skipped=list(getattr(self, "_c2skip", [])),
                  measure_on=self._last_measure_on, vacuous=False,
                  note=(f"C2 needs at least 3 comparable classes; this render has {len(rv)}. "
                        f"Skipped (intensity not transferred from measure_on): "
                        f"{', '.join(getattr(self, '_c2skip', [])) or 'none'}"))
        if len(rv) >= 3:
            rho = _spearman(np.array(rv), np.array(sv))
            # ⛔ VACUOUS GUARD. If the intensities were measured on the crop being rendered,
            # C2 is rho ~ 1 BY CONSTRUCTION -- on any data, including garbage. the design notes S2 calls
            # this out explicitly and it is the single easiest way to fool this check, so the
            # tuner must SAY SO rather than report a high rho that means nothing.
            mo = self._last_measure_on
            # ⛔ VACUOUS also when NOTHING WAS TRANSFERRED. measure_on being set is not enough:
            # if the referenced source shares NO class names with this one, every class falls
            # back to its OWN measured value, so the assigned intensity IS the real mean and
            # rho is 1.000 by construction. Measured: one cross-volume pair that
            # shares 0 of 9 class names reported rho +1.000, p 0.0001, PASS -- a perfect
            # score that could not have come out any other way. That is the exact
            # check-that-cannot-fail shape this project keeps hitting, in its worst form: a
            # false PASS rather than a false alarm.
            same_img = False
            vac = ((mo is None) or (mo == self.src.id) or same_img
                   or not getattr(self, "_c2transferred", False))
            c2 = dict(rho=_f(rho), n=len(rv), classes=used, p=_f(_perm_p(rv, sv, rho)),
                      skipped=list(getattr(self, "_c2skip", [])),
                      measure_on=mo, vacuous=bool(vac),
                      transferred=bool(getattr(self, "_c2transferred", False)),
                      same_image=bool(same_img),
                      note=(("VACUOUS: measure_on has the SAME raw image as this source "
                             "(byte-identical raw image, different annotation only), so this is "
                             "not a transfer between volumes -- the class means come from the "
                             "same pixels." if same_img else
                             "VACUOUS: no class intensity was transferred from measure_on "
                             f"({mo!r} shares no class names with this source), so every class "
                             "kept its OWN measured value and rho is 1.000 by construction."
                             if (mo and mo != self.src.id) else
                             "VACUOUS: intensities are measured on the crop being rendered, so "
                             "rho is ~1 by construction and means nothing. Set `measure on` to "
                             "a DIFFERENT crop.") if vac else
                            "assigned class intensities vs the real per-class means over the "
                            "stack; only classes transferred from measure_on are used."))
        out["classes"] = table
        out["c2"] = c2
        return out


def _f(x):
    x = float(x)
    return None if not math.isfinite(x) else x


def _fl(v):
    return [_f(x) for x in np.asarray(v, float).ravel()]


_PALETTE = None


def _palette():
    global _PALETTE
    if _PALETTE is None:
        rng = np.random.default_rng(7)
        p = rng.integers(40, 235, size=(256, 3)).astype(np.uint8)
        p[0] = (25, 25, 30)
        _PALETTE = p
    return _PALETTE


def _label_rgb(lab, cls_of=None):
    """Overlay RGB. Coloured by CLASS, not by label id, when `cls_of` is given.

    ⛔ It used to be `_palette()[lab]` -- one colour per LABEL ID. A class can own MORE THAN ONE id
    (paired sub-labels, or one class spanning several), so a class was painted in two
    different colours while the sidebar swatch showed only the first id's colour. The overlay and
    the class list disagreed for every multi-id class, which made it hard to tell which area was
    which -- exactly the symptom reported. One class == one colour now.
    """
    if cls_of is None:
        return _palette()[lab]
    return _palette()[cls_of[lab] + 1]           # +1: keep index 0 for a neutral background


def class_colors(src) -> dict:
    """{class_name: [r,g,b]} -- the SAME colour the overlay paints that class."""
    p = _palette()
    return {n: [int(c) for c in p[i + 1]] for i, n in enumerate(src.class_names)}


def label_colors(lab) -> dict:
    """{label_id: [r,g,b]}. Kept for callers that key on ids; the UI uses class_colors()."""
    p = _palette()
    return {str(int(v)): [int(c) for c in p[int(v)]] for v in np.unique(np.asarray(lab))}

# =============================================================================================
# §SELF-TEST
#
# Reconstructed 2026-08-22: the original self-test was lost in the standalone extraction while
# the module docstring and `_stripe_bank` kept promising it. Every check below tests a documented
# contract (the F/V notes above), and the CONTROLS section proves the load-bearing checks can
# fail -- a check that cannot fail verifies nothing.
# =============================================================================================
def _mk_synth_source(Z=80, Y=128, X=128, seed=5):                    # pragma: no cover
    """A small synthetic source: background + a bulk box class + a 3-px thin stripe class."""
    rng = np.random.default_rng(seed)
    lab = np.zeros((Z, Y, X), np.int32)
    lab[:, 32:96, 24:88] = 1                       # bulk box, 25 % of the frame
    lab[:, :, 100:103] = 2                         # thin vertical stripe
    means = np.array([100.0, 80.0, 130.0], np.float32)
    img = means[lab] + rng.normal(0, 2.0, lab.shape).astype(np.float32)
    names = {0: "background", 1: "1", 2: "2"}
    src = Source("selftest", "test", "synth", _ArrayReader(img), _ArrayReader(lab), names, 4.0)
    src.noise = dict(params=dict(a=-1.6, kc=0.4, b=2.0, B=1.0, theta=0.0, p=1.0, white=0.1),
                     band=dict(_BAND_DEFAULT), sd=2.0, sd_from="synthetic")
    return src


def _pairs_ok(cen, rad, sid, geoms):                                 # pragma: no cover
    """Every accepted pair respects max(min_sep_i, min_sep_j, r_i+r_j+max(gap_i,gap_j)).

    Returns the number of VIOLATING pairs -- the F4 checker, and the thing the control feeds a
    known-bad pair to.
    """
    if len(cen) < 2:
        return 0
    msep = np.array([g["min_sep"] for g in geoms])
    gaps = np.array([g["gap"] for g in geoms])
    rmax = max(float(msep.max()), 2.0 * float(rad.max()) + float(gaps.max())) + 1e-6
    tree = cKDTree(cen)
    bad = 0
    for a, b in tree.query_pairs(rmax):
        thr = max(msep[sid[a]], msep[sid[b]],
                  rad[a] + rad[b] + max(gaps[sid[a]], gaps[sid[b]]))
        if float(np.linalg.norm(cen[a] - cen[b])) < thr - 1e-6:
            bad += 1
    return bad


def _selftest_banding_z(src):                                        # pragma: no cover
    """The banding profile must persist between adjacent planes (the `_stripe_bank` contract).

    Drawing the stripes per plane would make the correlation ~0 -- that is the failure this
    check exists to catch, and the base-field control proves ~0 is what independence looks like.
    """
    # ⚠️ Averaged over several adjacent pairs, deliberately: the base field is spatially
    # correlated along x, so one pair's 128 column means are far fewer than 128 effective
    # samples -- a single-pair control read +0.197 by chance and failed on independence that
    # was real. The mean over pairs shrinks that scatter to where the thresholds mean something.
    r = Renderer(src)
    Y, X = src.shape[1], src.shape[2]

    def _mean_adj_corr(cfg, zs):
        cs = []
        for z in zs:
            p0, _ = r._noise_plane(cfg, z, (0, 0, X, Y))
            p1, _ = r._noise_plane(cfg, z + 1, (0, 0, X, Y))
            cs.append(float(np.corrcoef(p0.mean(axis=0), p1.mean(axis=0))[0, 1]))
        return float(np.mean(cs))

    cfg = dict(noise=dict(enabled=True, gain=1.0, sd=2.0, seed=9,
                          params=dict(band_amp=0.5)))
    cfg0 = dict(noise=dict(enabled=True, gain=1.0, sd=2.0, seed=9))
    zs = (10, 20, 30, 40, 50, 60)
    return _mean_adj_corr(cfg, zs), _mean_adj_corr(cfg0, zs)


def _selftest():                                                     # pragma: no cover
    import copy
    failed = []

    def check(name, ok, detail=""):
        if not ok:
            failed.append(name)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:56s} {detail}")

    src = _mk_synth_source()
    OBJ = dict(kind="object", enabled=True, coverage=0.02, r_nm=[8, 16], contrast=-6.0, seed=3)

    print("[1] METRIC PARITY -- MetricGeom.describe vs noise_metrics.describe, bit-identical")
    rng = np.random.default_rng(1)
    img = rng.normal(size=(128, 128))
    dA = describe_cached(img)
    dB = NM.describe(img)
    same = (np.array_equal(dA["rpsd"], dB["rpsd"], equal_nan=True)
            and all(np.array_equal(dA["en"][b], dB["en"][b], equal_nan=True) for b in NM.BANDS)
            and dA["sd"] == dB["sd"] and dA["k_half"] == dB["k_half"])
    check("cached describe == reference describe", same)

    print("[2] F1/F8 -- an interior ROI equals the same crop of the full frame, exactly")
    cfg = default_config(src)
    cfg["classes"]["1"]["objects"] = [dict(OBJ)]
    r = Renderer(src)
    full = r.render_arrays(40, cfg)
    roi = (32, 32, 64, 64)
    part = r.render_arrays(40, cfg, roi=roi)
    sl = (slice(32, 96), slice(32, 96))
    d_clean = float(np.abs(full["clean"][sl] - part["clean"]).max())
    d_noisy = float(np.abs(full["noisy"][sl] - part["noisy"]).max())
    check("clean ROI == full-frame crop", d_clean == 0.0, f"max|d| {d_clean:g}")
    check("noisy ROI == full-frame crop", d_noisy == 0.0, f"max|d| {d_noisy:g}")

    print("[3] F2 -- noise planes: deterministic per (seed, z), unrelated across z")
    Y, X = src.shape[1], src.shape[2]
    ncfg = dict(noise=cfg["noise"])
    pa, _ = r._noise_plane(ncfg, 5, (0, 0, X, Y))
    pb, _ = Renderer(src)._noise_plane(ncfg, 5, (0, 0, X, Y))
    check("same (params, seed, z) -> identical plane", np.array_equal(pa, pb))
    pc, _ = r._noise_plane(ncfg, 69, (0, 0, X, Y))
    cz = float(np.corrcoef(pa.ravel(), pc.ravel())[0, 1])
    check("plane z vs z+64 uncorrelated (no F2 repeat)", abs(cz) < 0.05, f"corr {cz:+.4f}")

    print("[4] BANDING -- the stripe profile persists in z (base field does not)")
    c_band, c_base = _selftest_banding_z(src)
    check("adjacent-plane profile corr HIGH with banding", c_band > 0.4, f"{c_band:+.3f}")
    check("... and ~0 without (the control)", abs(c_base) < 0.15, f"{c_base:+.3f}")

    print("[5] F3 -- placement is a pure function of (config, block), not of query order")
    rA, rB = Renderer(src), Renderer(src)
    a = rA._placements(40, cfg)
    rB._placements(41, cfg)                       # query a DIFFERENT plane first
    b = rB._placements(40, cfg)
    check("query order cannot move objects",
          np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]),
          f"{len(a[0])} centres")

    print("[6] F4 -- global non-overlap across specs, classes and blocks")
    cfg6 = default_config(src)
    cfg6["classes"]["1"]["objects"] = [dict(OBJ),
                                       dict(OBJ, coverage=0.015, r_nm=[12, 24],
                                            min_sep_nm=20.0, seed=4)]
    cfg6["classes"]["background"]["objects"] = [dict(OBJ, coverage=0.01, r_nm=[8, 20], seed=7)]
    r6 = Renderer(src)
    seen, rows = set(), []
    for z in (16, 48, 72):
        cen, rad, sid, ents, _, _ = r6._placements(z, cfg6)
        for c, rr, s in zip(cen, rad, sid):
            k = (round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3))
            if k not in seen:
                seen.add(k)
                rows.append((c, rr, s))
    cen = np.array([x[0] for x in rows]); rad = np.array([x[1] for x in rows])
    sid = np.array([x[2] for x in rows], np.int64)
    geoms = [_spec_geom(e["spec"], 4.0) for e in ents]
    bad = _pairs_ok(cen, rad, sid, geoms)
    check("0 interpenetrating pairs over the whole volume", bad == 0,
          f"{len(cen)} objects, {bad} violations")
    fake_cen = np.array([[10.0, 10.0, 10.0], [10.0, 10.0, 11.0]])
    fake = _pairs_ok(fake_cen, np.array([3.0, 3.0]), np.zeros(2, np.int64), [geoms[0]])
    check("... and the checker catches a planted violation (control)", fake > 0)

    print("[7] F5 -- delivered coverage is reported and clipping on a thin class warns")
    cfg7 = default_config(src)
    cfg7["classes"]["2"]["objects"] = [dict(OBJ, coverage=0.05, r_nm=[12, 24], seed=2)]
    a7 = Renderer(src).render_arrays(40, cfg7)
    rep = [p for p in a7["placement"] if p["class"] == "2"][0]
    ok_fields = all(k in rep for k in ("delivered_coverage", "requested_coverage",
                                      "delivered_ratio", "host_px_slice"))
    check("delivery fields present on the report", ok_fields)
    check("thin class under-delivery is warned about",
          rep["delivered_ratio"] is not None and rep["delivered_ratio"] < DELIVERED_MIN_RATIO
          and rep["warning"] is not None and "delivered" in str(rep["warning"]),
          f"ratio {rep['delivered_ratio']}")

    print("[8] F7 -- a class the config does not name is never silently black")
    cfg8 = copy.deepcopy(cfg)
    del cfg8["classes"]["1"]
    lut, warn = Renderer(src)._lut(cfg8, fallback=100.0)
    m1 = measure_classes(src)["1"]["mean"]
    check("dropped class renders at its MEASURED mean, with a warning",
          abs(float(lut[1]) - m1) < 0.75 and any("no usable" in w for w in warn),
          f"lut {float(lut[1]):.2f} vs measured {m1:.2f}")
    foreign = dict(cfg, classes={"zzz": dict(intensity=1.0)})
    _, warn2 = Renderer(src)._lut(foreign, fallback=100.0)
    check("a foreign config triggers the NONE-of-your-classes warning",
          any("NONE" in w for w in warn2))

    print("[9] ZERO SUM -- the volume class mean lands on `intensity`; inert classes untouched")
    cfg9 = default_config(src)
    cfg9["classes"]["1"]["objects"] = [dict(OBJ)]
    cfg9["psf_sigma"] = 0.0
    cfg9["noise"]["enabled"] = False
    for c in cfg9["classes"].values():
        c["smooth"]["enabled"] = False
    r9 = Renderer(src)
    tgt = float(cfg9["classes"]["1"]["intensity"])
    num = den = 0.0
    for z in range(src.shape[0]):
        a9 = r9.render_arrays(z, cfg9)
        m = a9["cls"] == int(src.cls_of[1])
        num += float(a9["clean"][m].sum()); den += float(m.sum())
    got = num / den
    check("object-bearing class: volume mean == intensity", abs(got - tgt) < 0.02,
          f"{got:.4f} vs {tgt:.4f}")
    # the basis decomposition must stay EXACT when contrast changes (the 2.5 s drag fix): same
    # geometry, new contrast, invariant still holds -- and the offsets call is now arithmetic
    cfg9x = copy.deepcopy(cfg9)
    cfg9x["classes"]["1"]["objects"][0]["contrast"] = -9.0
    t_off = time.perf_counter()
    r9._zero_sum_offsets(cfg9x)
    t_off = (time.perf_counter() - t_off) * 1e3
    num = den = 0.0
    for z in range(src.shape[0]):
        a9 = r9.render_arrays(z, cfg9x)
        m = a9["cls"] == int(src.cls_of[1])
        num += float(a9["clean"][m].sum()); den += float(m.sum())
    got2 = num / den
    check("invariant survives a contrast change through the cached basis",
          abs(got2 - tgt) < 0.02, f"{got2:.4f} vs {tgt:.4f}; offsets call {t_off:.1f} ms")
    cfg9b = copy.deepcopy(cfg9); cfg9b["zero_sum"] = False
    aA = r9.render_arrays(40, cfg9)
    aB = Renderer(src).render_arrays(40, cfg9b)
    m2 = aA["cls"] == int(src.cls_of[2])
    check("inert class is bit-identical with zero_sum on/off (V3)",
          np.array_equal(aA["clean"][m2], aB["clean"][m2]))
    cfg9c = copy.deepcopy(cfg9); cfg9c["psf_sigma"] = 2.0
    aC = Renderer(src).render_arrays(40, cfg9c)
    mC = aC["cls"] == int(src.cls_of[1])
    bleed = abs(float(aC["clean"][mC].mean()) - tgt)
    check("PSF bleed survives zero-sum (V4: post-blur mean != intensity)", bleed > 0.05,
          f"|post-blur mean - intensity| = {bleed:.3f}")

    print("[10] GUARDS -- degenerate and infeasible requests refuse loudly")
    g1 = place_objects(np.ones((8, 64, 64), bool), dict(OBJ, r_nm=[0, 0]), 4.0)[2]
    check("r_nm=[0,0] is refused as degenerate", g1.get("degenerate") is True and
          g1["placed"] == 0)
    g2 = place_objects(np.ones((8, 64, 64), bool),
                       dict(OBJ, coverage=0.5, r_nm=[8, 9], min_sep_nm=60.0), 4.0)[2]
    check("an over-packed request names the packing limit",
          g2["infeasible"] and "close packing" in str(g2["warning"]))

    print("[11] I/O -- noise file shapes agree; multi-model files are rejected")
    with tempfile.TemporaryDirectory() as td:
        prm = dict(a=-0.5, kc=0.34, b=2.8, B=0.35, theta=15.3, p=1.04, white=1.18)
        flat = Path(td) / "flat.json"
        flat.write_text(json.dumps(dict(prm, sd=1.5)))
        nest = Path(td) / "nest.json"
        nest.write_text(json.dumps(dict(params=prm, sd=1.5)))
        multi = Path(td) / "multi.json"
        multi.write_text(json.dumps(dict(one=dict(prm, sd=1.0), two=dict(prm, sd=2.0))))
        nf, nn = load_noise(flat), load_noise(nest)
        check("flat and nested noise files load identically",
              nf["params"] == nn["params"] and nf["sd"] == nn["sd"])
        try:
            load_noise(multi)
            check("a multi-model noise file is rejected", False)
        except ValueError as e:
            check("a multi-model noise file is rejected", "single model" in str(e))

    print("[12] AXIAL (zc) -- the v2 term: correlates planes, deterministic, inert at 0")
    rz = Renderer(src)
    Yz, Xz = src.shape[1], src.shape[2]
    czc = dict(noise=dict(enabled=True, gain=1.0, sd=2.0, seed=9,
                          params=dict(zc_amp=0.8, zc_lz=3.0)))
    c00 = dict(noise=dict(enabled=True, gain=1.0, sd=2.0, seed=9,
                          params=dict(zc_amp=0.0, zc_lz=3.0)))
    cno = dict(noise=dict(enabled=True, gain=1.0, sd=2.0, seed=9))
    p_a = rz._noise_plane(cno, 30, (0, 0, Xz, Yz))[0]
    p_b = rz._noise_plane(c00, 30, (0, 0, Xz, Yz))[0]
    check("zc_amp=0 is bit-identical to no zc at all", np.array_equal(p_a, p_b))
    cs = []
    for z0 in (20, 30, 40, 50):
        q0 = rz._noise_plane(czc, z0, (0, 0, Xz, Yz))[0]
        q1 = rz._noise_plane(czc, z0 + 1, (0, 0, Xz, Yz))[0]
        cs.append(float(np.corrcoef(q0.ravel(), q1.ravel())[0, 1]))
    r1 = float(np.mean(cs))
    want = 0.8 ** 2 * math.exp(-1.0 / (4.0 * 9.0))
    check("adjacent-plane r matches zc_amp^2*exp(-1/(4 lz^2))", abs(r1 - want) < 0.12,
          f"measured {r1:.3f} vs predicted {want:.3f}")
    q_again = Renderer(src)._noise_plane(czc, 30, (0, 0, Xz, Yz))[0]
    check("zc plane is a pure function of (params, seed, z)",
          np.array_equal(rz._noise_plane(czc, 30, (0, 0, Xz, Yz))[0], q_again))

    print("[12b] AXIAL v4 (zc2) -- short-range component: sharp lag-1, inert at 0")
    c40 = dict(noise=dict(enabled=True, gain=1.0, sd=2.0, seed=9,
                          params=dict(zc_amp=0.8, zc_lz=3.0, zc2_amp=0.0)))
    check("zc2_amp=0 is bit-identical to the v3 plane",
          np.array_equal(rz._noise_plane(czc, 30, (0, 0, Xz, Yz))[0],
                         rz._noise_plane(c40, 30, (0, 0, Xz, Yz))[0]))
    c41 = dict(noise=dict(enabled=True, gain=1.0, sd=2.0, seed=9,
                          params=dict(zc_amp=0.0, zc2_amp=0.6, zc2_lz=0.75)))
    r_at = {}
    for d in (1, 3):
        cs4 = []
        for z0 in (20, 30, 40):
            u0 = rz._noise_plane(c41, z0, (0, 0, Xz, Yz))[0]
            u1 = rz._noise_plane(c41, z0 + d, (0, 0, Xz, Yz))[0]
            cs4.append(float(np.corrcoef(u0.ravel(), u1.ravel())[0, 1]))
        r_at[d] = float(np.mean(cs4))
    want1 = 0.6 ** 2 * math.exp(-1.0 / (4.0 * 0.75 ** 2))
    check("zc2 adjacent-plane r matches a2^2*exp(-1/(4 lz2^2))",
          abs(r_at[1] - want1) < 0.10, f"measured {r_at[1]:.3f} vs predicted {want1:.3f}")
    check("zc2 correlation is SHORT-range (r(3) ~ 0)", abs(r_at[3]) < 0.06,
          f"r(3) {r_at[3]:+.3f}")

    print("[12c] AXIAL KERNEL -- rendered lag-1 r equals the fit's kernel ACF at SHORT lengths")
    # ⛔ The 12b tolerance (0.10 at lz2 = 0.75) could not see the 2026-09 bug: below lz ~0.75
    # the sampled kernel's r(1) falls far under exp(-1/(4 lz^2)) (0.128 vs 0.254 at 0.427), and
    # the fits used the continuous form. The fitters now use `axial_kernel_acf`; this asserts the
    # renderer realises exactly that function where the two forms differ most.
    from spectral_noise import axial_kernel_acf
    for lz2 in (0.43, 0.6, 1.0):
        c42 = dict(noise=dict(enabled=True, gain=1.0, sd=2.0, seed=11,
                              params=dict(zc_amp=0.0, zc2_amp=0.9, zc2_lz=lz2)))
        cs5 = []
        for z0 in range(12, 60, 4):
            u0 = rz._noise_plane(c42, z0, (0, 0, Xz, Yz))[0]
            u1 = rz._noise_plane(c42, z0 + 1, (0, 0, Xz, Yz))[0]
            cs5.append(float(np.corrcoef(u0.ravel(), u1.ravel())[0, 1]))
        want_k = 0.81 * float(axial_kernel_acf(1, lz2))
        check(f"lz2 {lz2}: rendered r(1) matches the kernel ACF",
              abs(float(np.mean(cs5)) - want_k) < 0.03,
              f"measured {np.mean(cs5):.3f} vs kernel {want_k:.3f} "
              f"(continuous form {0.81 * math.exp(-1 / (4 * lz2 * lz2)):.3f})")

    print("[13] CONTROL -- the F8 halo check can actually fail (narrow halo -> ROI mismatch)")
    cfgC = copy.deepcopy(cfg)
    cfgC["psf_sigma"] = 3.0
    rC = Renderer(src)
    rC._pad_truncate = 3.0                        # the too-narrow halo F8 documents
    fullC = rC.render_arrays(40, cfgC)
    partC = rC.render_arrays(40, cfgC, roi=roi)
    dC = float(np.abs(fullC["clean"][sl] - partC["clean"]).max())
    check("a 3-sigma halo breaks ROI equality (so [2] verifies something)", dC > 0.0,
          f"max|d| {dC:g}")

    print("[14] MEMBRANE -- border band where a class touches its neighbours")
    cfgM = default_config(src)
    cfgM["psf_sigma"] = 0.0
    cfgM["noise"]["enabled"] = False
    cfgM["zero_sum"] = False
    for c in cfgM["classes"].values():
        c["smooth"]["enabled"] = False
    base_pl = Renderer(src).render_arrays(40, cfgM)["clean"]
    cfgM2 = copy.deepcopy(cfgM)
    cfgM2["classes"]["1"]["membrane"] = dict(enabled=True, thickness_nm=8.0, contrast=-5.0,
                                             neighbors=None)   # 8 nm @ 4 nm/px = 2 px band
    memb_pl = Renderer(src).render_arrays(40, cfgM2)["clean"]
    inten = float(cfgM["classes"]["1"]["intensity"])
    # the box class occupies [32:96, 24:88]; its edge row y=32 borders background
    edge = memb_pl[32, 40:70]
    interior = memb_pl[64, 40:70]
    check("band voxels darkened by the declared contrast",
          abs(float(edge.mean()) - (inten - 5.0)) < 0.3,
          f"edge mean {float(edge.mean()):.2f} vs intensity{inten:.2f}-5")
    check("class interior untouched", abs(float(interior.mean()) - inten) < 0.05,
          f"interior mean {float(interior.mean()):.2f}")
    check("disabled membrane is bit-identical",
          np.array_equal(base_pl, Renderer(src).render_arrays(40, cfgM)["clean"]))
    cfgM3 = copy.deepcopy(cfgM)
    cfgM3["classes"]["1"]["membrane"] = dict(enabled=True, thickness_nm=8.0, contrast=-5.0,
                                             neighbors=["2"])   # stripe is 12 px away -> no band
    far_pl = Renderer(src).render_arrays(40, cfgM3)["clean"]
    check("neighbour restriction: no band when the neighbour is out of reach",
          np.array_equal(far_pl, base_pl))
    cfgM4 = copy.deepcopy(cfgM2)
    cfgM4["zero_sum"] = True
    r14 = Renderer(src)
    num = den = 0.0
    for z in range(src.shape[0]):
        a14 = r14.render_arrays(z, cfgM4)
        m = a14["cls"] == int(src.cls_of[1])
        num += float(a14["clean"][m].sum()); den += float(m.sum())
    check("zero-sum invariant holds with a membrane (volume mean == intensity)",
          abs(num / den - inten) < 0.02, f"{num / den:.4f} vs {inten:.4f}")

    print("\n" + ("SELF-TEST PASSED" if not failed else f"⛔ FAILED: {failed}"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
