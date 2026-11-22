"""Measure the missing wedge of a cryo-ET volume from the data itself; the spectrum helpers are used by the build.
    python wedge_check.py <volume>
Reconstruction noise and ghosts both live in the sampled region of Fourier space, so the crop's own
3-D power spectrum shows the wedge: the (k_perp, kz) plane through the origin perpendicular to the
tilt axis shows a fan, the (k_par, kz) plane does not. Reported: angular power profile in both
candidate planes (radius 0.08 to 0.40 cyc/px in the plane), the fan edges at half the plateau,
the sampled fraction.
Output: data/results/wedge_check_<vol>.json, results/panels/wedge_check_<vol>.png
"""
import json, sys
from pathlib import Path
import numpy as np, mrcfile
from scipy import fft as sfft
from scipy.signal.windows import tukey
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, class_spectra as CS                               # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]

def spec3(a, b=None):
    """3-D (cross-)power spectrum, per-slice mean removed, Tukey z / Hann in-plane, fftshifted."""
    def prep(v):
        v = np.asarray(v, np.float64); v = v - v.mean(axis=(1, 2), keepdims=True); Z, Y, X = v.shape
        w = tukey(Z, 0.1)[:, None, None] * np.hanning(Y)[None, :, None] * np.hanning(X)[None, None, :]
        return sfft.fftn(v * w, workers=-1), (w ** 2).sum()
    Fa, n = prep(a); Fb = Fa if b is None else prep(b)[0]
    p = np.real(Fa * np.conj(Fb)) / n
    return np.fft.fftshift(p), [np.fft.fftshift(np.fft.fftfreq(s)) for s in a.shape]

def plane(p, axes, perp_axis, halfwidth=0.03):
    """average over |k_par| < halfwidth: returns 2-D (kz, k_perp) array and its axes."""
    par_axis = 1 if perp_axis == 2 else 2
    sel = np.abs(axes[par_axis]) < halfwidth
    q = p.take(np.where(sel)[0], axis=par_axis).mean(axis=par_axis)
    return q, axes[0], axes[perp_axis]

def angular(q, kz, kp, rmin=0.08, rmax=0.40, nb=36):
    KZ, KP = np.meshgrid(kz, kp, indexing="ij"); r = np.hypot(KZ, KP)
    phi = (np.degrees(np.arctan2(KZ, KP)) + 90) % 180 - 90
    edges = np.linspace(-90, 90, nb + 1); prof = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= rmin) & (r < rmax) & (phi >= lo) & (phi < hi)
        prof.append(float(q[m].mean()) if m.any() else np.nan)
    return 0.5 * (edges[1:] + edges[:-1]), np.array(prof)

def fan(cent, prof):
    """edges of the sampled fan at half the plateau (plateau = median of the top third)."""
    ok = np.isfinite(prof); pl = np.median(np.sort(prof[ok])[-max(3, ok.sum() // 3):])
    above = ok & (prof > 0.5 * pl)
    return dict(plateau=float(pl), lo=float(cent[above].min()), hi=float(cent[above].max()),
                sampled_fraction=float(above.mean()), contrast=float(np.nanmin(prof) / pl))

def run(vol):
    s = VR.spec(vol); crop = CS.load_crop(s); res = dict(volume=vol, display_name=VR.NAME[vol], crop_shape=list(crop.shape))
    sets = {"noise crop": spec3(crop)}
    fig, ax = plt.subplots(len(sets), 3, figsize=(13, 4 * len(sets)), squeeze=False)
    for i, (name, (p, axes)) in enumerate(sets.items()):
        res[name] = {}
        for j, perp in enumerate((2, 1)):
            q, kz, kp = plane(p, axes, perp); cent, prof = angular(q, kz, kp)
            lab = "x" if perp == 2 else "y"
            res[name][f"plane_kz_k{lab}"] = dict(fan=fan(cent, prof), profile=prof.tolist(), angle_centres=cent.tolist())
            im = ax[i, j].imshow(np.log10(np.maximum(q, q[q > 0].min())), extent=[kp[0], kp[-1], kz[-1], kz[0]], aspect="auto", cmap="magma")
            ax[i, j].set_xlabel(f"k{lab} (cyc/px)"); ax[i, j].set_ylabel("kz"); ax[i, j].set_title(f"{name[:40]}\n(kz, k{lab}) plane, |k_other|<0.03", fontsize=8)
            ax[i, 2].plot(cent, prof / np.nanmax(prof), label=f"(kz, k{lab}) plane")
        ax[i, 2].set_xlabel("angle from in-plane axis (deg)"); ax[i, 2].set_ylabel("power / max (0.08-0.40 cyc/px)"); ax[i, 2].legend(fontsize=8)
    fig.suptitle(f"{res['display_name']}: missing wedge in the data", fontsize=10); fig.tight_layout()
    fig.savefig((OUT / "panels") / f"wedge_check_{vol}.png", dpi=100); plt.close(fig)
    for name in sets:
        for pl, r in res[name].items():
            print(f"{name[:45]:45s} {pl}: fan {r['fan']['lo']:+.0f}..{r['fan']['hi']:+.0f} deg, sampled {r['fan']['sampled_fraction']:.2f}, min/plateau {r['fan']['contrast']:.3f}")
    json.dump(res, open(OUT / f"wedge_check_{vol}.json", "w"), indent=1)

if __name__ == "__main__":
    run(sys.argv[1])
