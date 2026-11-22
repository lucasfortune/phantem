"""Noise arms: synthetic noise fields added to the clean volumes to make noisy stacks.
    python noise_arms.py <volume> [...]
Every arm is matched to the crop's high-band floor (0.35-0.5 cyc/px) and then scaled to the real window's floor
(real_floor_scale). cryo-ET:
  emp        empirical noise: crop 3-D spectrum on Gaussian white noise (phase-randomised);
  transplant the crop's own voxels (mean removed) tiled onto the window; the lower z-half of the
             window takes crop z < half, the upper the rest (train/test halves share no voxel);
  iaaft      skew-preserving synthesis: a field with the crop's spectrum as the start, then IAAFT
             (Schreiber & Schmitz 1996): rank-map the field onto the crop's sorted voxel values (mean
             removed, resampled to the window's voxel count), re-impose the crop's 3-D amplitude
             spectrum keeping the phases, repeat; ends on the rank map (exact histogram, the spectrum
             to the reported band error), then the floor match.
FIB-SEM: emp and transplant (crop tiled). Clean volumes: data/results/stacks/<vol>/<tag>_clean.tif for the tags
BUILD, BUILD_nowedge, BUILD_binary, FINAL (those present).
Outputs results/stacks/<vol>/<clean>__<noise>_noisy.tif, results/noise_<vol>.json.
    --arms a,b  --cleans X,Y   restrict the fields and the clean volumes written (the JSON is merged).
    --seed 0,1,2   one run per seed; seeds other than 0 name their stacks <clean>__<noise>_s<seed>_noisy.tif.
"""
import json, sys
from pathlib import Path
import numpy as np, tifffile, mrcfile
from scipy import fft as sfft
from scipy.signal.windows import tukey
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL, empirical_noise as EMP                 # noqa: E402
from window_metrics import window                                                # noqa: E402
import class_spectra as CS, noise_discriminator as ND, build_clean as B   # noqa: E402
OUT = PATHS.RESULTS; STK = OUT / "stacks"

def hist_shape(x):
    """histogram shape of a noise field: sd, skewness, excess kurtosis, mode offset in sd (300-bin
    histogram smoothed over 9 bins), 1st and 99th percentile in sd"""
    from scipy import stats
    x = np.asarray(x, np.float64).ravel(); sd = x.std(); h, e = np.histogram(x, 300); m = 0.5 * (e[1:] + e[:-1]); hm = np.convolve(h, np.ones(9) / 9, "same")
    return dict(sd=float(sd), skew=float(stats.skew(x)), kurtosis=float(stats.kurtosis(x)), mode_sd=float((m[hm.argmax()] - x.mean()) / sd), p1_sd=float(np.percentile(x, 1) / sd), p99_sd=float(np.percentile(x, 99) / sd))

def _amp(psd, axes, shape):
    """target amplitude |F| on the fft grid of `shape` from a 3-D PSD: EMP.synthesize's log-linear interpolation"""
    from scipy.interpolate import RegularGridInterpolator
    logp = np.log(np.maximum(psd, psd[psd > 0].min())); pad_axes, pl = [], logp
    for ax, a in enumerate(axes):
        step = a[1] - a[0]; pl = np.concatenate([np.take(pl, [-1], axis=ax), pl, np.take(pl, [0], axis=ax)], axis=ax); pad_axes.append(np.r_[a[0] - step, a, a[-1] + step])
    itp = RegularGridInterpolator(pad_axes, pl, bounds_error=False, fill_value=None)
    KZ, KY, KX = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")
    amp = np.exp(0.5 * itp(np.stack([KZ, KY, KX], -1).reshape(-1, 3))).reshape(shape); amp[0, 0, 0] = 0.0; return amp.astype(np.float32)

def iaaft_field(crop, shape, seed, iters=40, log=print):
    """skew-preserving noise: the crop's histogram and the crop's 3-D spectrum by IAAFT"""
    pc, axc = EMP.psd3(crop); amp = _amp(pc, axc, shape); N = int(np.prod(shape))
    vals = np.sort((crop - crop.mean()).astype(np.float32).ravel()); target = np.interp(np.linspace(0, 1, N), np.linspace(0, 1, vals.size), vals).astype(np.float32); del vals
    k = np.sqrt(np.add.outer(np.add.outer(np.fft.fftfreq(shape[0]) ** 2, np.fft.fftfreq(shape[1]) ** 2), np.fft.fftfreq(shape[2]) ** 2)).astype(np.float32)
    bands = {"low": (0.0, 0.05), "mid": (0.05, 0.15), "high": (0.15, 0.35), "floor": (0.35, 0.5)}; bidx = {b: (k >= lo) & (k < hi) for b, (lo, hi) in bands.items()}; Pt = {b: float((amp[bidx[b]].astype(np.float64) ** 2).sum()) for b in bands}
    rng = np.random.default_rng(seed); x = np.real(sfft.ifftn(sfft.fftn(rng.standard_normal(shape, dtype=np.float32), workers=-1) * amp, workers=-1)).astype(np.float32)
    y = None; hist = []
    for it in range(iters):
        order = np.argsort(x, axis=None); y = np.empty(N, np.float32); y[order] = target; y = y.reshape(shape); del order   # rank map: the crop's histogram with x's ranks
        Y = sfft.fftn(y, workers=-1); Py = {b: float((np.abs(Y[bidx[b]]) ** 2).sum()) for b in bands}; err = {b: float(np.log(Py[b] / sum(Py.values())) - np.log(Pt[b] / sum(Pt.values()))) for b in bands}; hist.append(err)   # band share of the power, field vs target
        if it % 5 == 0 or it == iters - 1:
            log(f"    iaaft iteration {it}: log band-power error of the histogram-exact field low / mid / high / floor " + " / ".join(f"{err[b]:+.4f}" for b in bands))
        if it < iters - 1:
            x = np.real(sfft.ifftn(amp * np.exp(1j * np.angle(Y)), workers=-1)).astype(np.float32); del Y   # the crop's spectrum with y's phases
    return y, hist

def real_floor_scale(vol, s):
    """the factor that scales a crop-floor-matched field to the REAL window's high-band floor: the crops can be on
    their own intensity scale. sqrt of the real/crop floor ratio, measured on the floor class (tool_common.floor_ratio_bg)."""
    from tool_common import floor_ratio_bg, floor_class
    ws = VR.window_spec(s); real = window(RL._read_volume(str(s["tomogram"])).astype(np.float64), ws); labels = window(RL._read_volume(str(s["labels"])), ws)
    return float(np.sqrt(floor_ratio_bg(real, CS.load_crop(s), labels, floor_class(vol, s))))

def fields(vol, s, shape, seed=0, arms=None, log=print):
    crop = CS.load_crop(s); out = {}; meta = {}; want = lambda a: arms is None or a in arms; fs = real_floor_scale(vol, s); meta["real_floor_scale"] = fs
    log(f"  arms scaled to the real window's floor: x{fs:.3f}")
    if want("emp"):
        f = (B.emp_field(crop, shape, seed + 11) * fs).astype(np.float32); out["emp"] = f; meta["emp"] = dict(sd=float(f.std()), hist=hist_shape(f))
    if want("transplant"):
        t = (ND.tile_split((crop - crop.mean()).astype(np.float32), shape) * fs).astype(np.float32); out["transplant"] = t
        meta["transplant"] = dict(sd=float(t.std()), crop_shape=list(crop.shape), tiled=[int(np.ceil(shape[i] / crop.shape[i])) for i in range(3)], hist=hist_shape(t))
    if s["modality"] != "cryoet":
        return out, meta
    if want("iaaft"):
        g, hist = iaaft_field(crop, shape, seed + 31, log=log); g *= np.sqrt(B.floor_power(crop) / B.floor_power(g)) * fs; out["iaaft"] = g
        meta["iaaft"] = dict(sd=float(g.std()), iterations=len(hist), band_error_log=hist[-1], hist=hist_shape(g), crop_hist=hist_shape(crop - crop.mean()))
        log(f"  iaaft: sd {g.std():.3f}; histogram skew {meta['iaaft']['hist']['skew']:+.3f} kurtosis {meta['iaaft']['hist']['kurtosis']:+.3f} mode {meta['iaaft']['hist']['mode_sd']:+.3f} sd (crop {meta['iaaft']['crop_hist']['skew']:+.3f} / {meta['iaaft']['crop_hist']['kurtosis']:+.3f} / {meta['iaaft']['crop_hist']['mode_sd']:+.3f})")
    return out, meta

def run(vol, seed=0, arms=None, only_cleans=None):
    s = VR.spec(vol); ws = VR.window_spec(s); d = STK / vol
    tags = only_cleans if only_cleans else ("BUILD", "BUILD_nowedge", "BUILD_binary", "FINAL")   # --cleans accepts any tag with a <tag>_clean.tif
    cleans = {t: tifffile.imread(d / f"{t}_clean.tif").astype(np.float32) for t in tags if (d / f"{t}_clean.tif").exists()}
    assert cleans, f"no clean stacks for {vol} among {tags}"
    c0 = next(iter(cleans.values())); shape = window(c0, ws).shape if tuple(c0.shape) == tuple(RL._read_volume(str(s["labels"])).shape) else c0.shape
    nf, meta = fields(vol, s, shape, seed, arms); res = dict(volume=vol, display_name=VR.NAME[vol], seed=seed, noise=meta, stacks=[])
    jp = OUT / f"noise_{vol}.json"
    if (arms or only_cleans or seed) and jp.exists():                        # restricted run: merge into the existing record
        old = json.load(open(jp)); res["noise"] = {**old.get("noise", {}), **meta}; res["stacks"] = old.get("stacks", [])
    full_shape = tuple(RL._read_volume(str(s["labels"])).shape)
    for ct, c in cleans.items():
        cw = window(c, ws) if tuple(c.shape) == full_shape else c          # recipe stacks are window-sized
        for nt, f in nf.items():
            nm = f"{ct}__{nt}" + (f"_s{seed}" if seed else ""); tifffile.imwrite(d / f"{nm}_noisy.tif", (cw + f).astype(np.float32)); res["stacks"] = sorted(set(res["stacks"]) | {nm})
    json.dump(res, open(jp, "w"), indent=1)
    print(vol, json.dumps(meta, indent=None)[:600]); print(" stacks:", res["stacks"])

if __name__ == "__main__":
    a = sys.argv[1:]; arms = a[a.index("--arms") + 1].split(",") if "--arms" in a else None; oc = a[a.index("--cleans") + 1].split(",") if "--cleans" in a else None
    seeds = [int(x) for x in a[a.index("--seed") + 1].split(",")] if "--seed" in a else [0]
    vols = [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] not in ("--arms", "--cleans", "--seed")]
    for v in vols:
        for sd in seeds:
            run(v, seed=sd, arms=arms, only_cleans=oc)
