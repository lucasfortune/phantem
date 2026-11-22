"""Planted-defect renders (structure arms with known defects) and the per-class remainder texture layer.
    python planted_defects.py <volume> [...]
Reads the real volume, labels and noise crop, the volume's renderer config, the
render data/renders/stacks/<vol>/pair_s0_{clean,noisy}.tif and the class_spectra output
data/measurements/class_spectra_<vol>.json.
Arms (clean volumes, written to data/measurements/stacks/<vol>/<arm>_clean.tif; an arm whose
file exists is read, not re-rendered):
  cur       the stored render (data/renders/stacks/<vol>/pair_s0_clean.tif)
  notex     smooth field disabled in every class (discrete elements kept)
  noelem    objects and membranes disabled (smooth field kept)   [arms.py 'nofeat']
  flat      everything disabled: per-class means only            [arms.py 'flat']
  wrongmem  enabled membranes at twice the thickness and twice the contrast
  cur+rem   cur plus the per-class remainder texture
  flat+rem  flat plus the per-class remainder texture
Remainder texture (post-PSF domain; written to stacks/<vol>/remainder_texture.tif): per class with a
class_spectra spectrum, target slice PSD T(k) = clip(real signal - base render signal, 0) on the
class_spectra radial bins; a 3-D Gaussian field is generated with a radial 3-D spectrum tuned in
three fixed-point iterations so that its slice-patch PSD (the class_spectra estimator) matches T; the
field is masked to the class and added. Classes without a class_spectra spectrum get no texture.
Metric: per class, band SNR of the clean render against the floor-matched crop noise and the
render/real signal ratio per band. Panel: one 200 px region, real and every arm at the same contrast,
clean row and noisy row (the pair's own noise realisation added to every arm).
Writes data/measurements/planted_defects_<vol>.json and .png.
"""
import copy, json, sys
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL, arms as ARMS                  # noqa: E402
from window_metrics import window                                             # noqa: E402
import class_spectra as CS                                            # noqa: E402
OUT = PATHS.MEASURED; STK = OUT / "stacks"; BANDS = CS.BANDS

def modified_cfg(cfg, arm):
    c = copy.deepcopy(cfg)
    for e in c["classes"].values():
        if arm == "notex" and e.get("smooth"):
            e["smooth"]["enabled"] = False
        if arm == "wrongmem" and e.get("membrane", {}).get("enabled"):
            e["membrane"]["thickness_nm"] *= 2; e["membrane"]["contrast"] *= 2
    if arm == "noelem":
        c = ARMS.strip_structure(cfg, texture=True)
    if arm == "flat":
        c = ARMS.strip_structure(cfg, texture=False)
    return c

def render_clean(vol, arm):
    p = STK / vol / f"{arm}_clean.tif"
    if p.exists():
        return tifffile.imread(p).astype(np.float32)
    src, cfg, _ = ARMS.load(vol)
    clean, _ = ARMS.render(src, modified_cfg(cfg, arm))
    p.parent.mkdir(parents=True, exist_ok=True); tifffile.imwrite(p, clean.astype(np.float32)); return clean

def radial_target(step1, cl):
    e = step1["classes"][str(cl)]; ps = e["patch_px"]
    kb = np.array(step1["k_edges"][str(ps)]); kc = 0.5 * (kb[1:] + kb[:-1])
    T = np.clip(np.array(e["real"]["signal_radial"]) - np.array(e["render"]["signal_radial"]), 0, None)
    return kc, T, ps

def gaussian_field(shape, kc, T, ps, seed, iters=3):
    """3-D Gaussian field whose ps px slice-patch PSD (class_spectra estimator) matches T(kc)."""
    rng = np.random.default_rng(seed)
    kz = np.fft.fftfreq(shape[0])[:, None, None]; ky = np.fft.fftfreq(shape[1])[None, :, None]; kx = np.fft.fftfreq(shape[2])[None, None, :]
    k3 = np.sqrt(kz ** 2 + ky ** 2 + kx ** 2).astype(np.float32)
    white = np.fft.fftn(rng.standard_normal(shape, dtype=np.float32))
    S = np.interp(k3, kc, T, left=T[0], right=0.0).astype(np.float32)       # start: slice spectrum as 3-D spectrum
    for _ in range(iters):
        f = np.real(np.fft.ifftn(white * np.sqrt(S))).astype(np.float32)
        Pm, _ = CS.patch_psd(f.astype(np.float64), np.ones(shape, bool), max(1, shape[0] // 25), ps=ps)
        meas = np.array(CS.radial(Pm, ps)); ratio = np.where(meas > 0, T / np.maximum(meas, 1e-12), 0.0)
        S = S * np.interp(k3, kc, ratio, left=ratio[0], right=0.0).astype(np.float32)
    return np.real(np.fft.ifftn(white * np.sqrt(S))).astype(np.float32)

def remainder_texture(vol, labels, step1, seed=0):
    tex = np.zeros(labels.shape, np.float32); info = {}
    for cl in step1["classes"]:
        kc, T, ps = radial_target(step1, cl)
        if T.sum() <= 0:
            info[cl] = dict(added=False); continue
        f = gaussian_field(labels.shape, kc, T, ps, seed + int(cl)); m = labels == int(cl)
        tex[m] = f[m]; info[cl] = dict(added=True, sd=float(f.std()), target_total=float(T.sum()))
    return tex, info

def metric(vol, s, ws, labels, real_est, Pn_ps, clean):
    """per-class and whole-window band SNR and render/real signal ratio for one clean volume."""
    out = {}
    for cl, e in real_est.items():
        ps = e["patch_px"]; k = CS.AS._kgrid(ps); Pn = Pn_ps[ps]
        m = np.stack([ndimage.binary_erosion(sl, iterations=CS.ERODE) for sl in labels == int(cl)])
        Pc, n = CS.patch_psd(clean, m, 2, ps=ps)
        bc, bn, br = CS.bands(Pc, k), CS.bands(Pn, k), e["bands_real"]
        out[cl] = dict(snr={b: bc[b] / bn[b] for b in BANDS}, signal_ratio={b: bc[b] / br[b] if br[b] > 0 else None for b in BANDS}, n=n)
    return out

def run(vol):
    s = VR.spec(vol); ws = VR.window_spec(s)
    step1 = json.load(open(OUT / f"class_spectra_{vol}.json"))
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float64), ws)
    labels_full = RL._read_volume(str(s["labels"])); labels = window(labels_full, ws)
    crop = CS.load_crop(s); f = CS.floor_ratio(real, crop)
    Pn_ps = {ps: CS.patch_psd(crop, np.ones(crop.shape, bool), 1, ps=ps)[0] * f for ps in (32, 16)}
    # real signal band powers per class (same estimator as class_spectra)
    real_est = {}
    for cl, e in step1["classes"].items():
        ps = e["patch_px"]; k = CS.AS._kgrid(ps)
        m = np.stack([ndimage.binary_erosion(sl, iterations=CS.ERODE) for sl in labels == int(cl)])
        Pr, _ = CS.patch_psd(real, m, 2, ps=ps); Ps = np.clip(Pr - Pn_ps[ps], 0, None)
        real_est[cl] = dict(patch_px=ps, bands_real=CS.bands(Ps, k), snr_real={b: CS.bands(Ps, k)[b] / CS.bands(Pn_ps[ps], k)[b] for b in BANDS})
    cur_full = tifffile.imread(PATHS.RENDERS / "stacks" / vol / "pair_s0_clean.tif").astype(np.float32)
    noise_full = tifffile.imread(PATHS.RENDERS / "stacks" / vol / "pair_s0_noisy.tif").astype(np.float32) - cur_full
    arms = {"cur": cur_full}
    for a in ("notex", "noelem", "flat", "wrongmem"):
        arms[a] = render_clean(vol, a)
    tex, tinfo = remainder_texture(vol, labels_full, step1)
    (STK / vol).mkdir(parents=True, exist_ok=True); tifffile.imwrite(STK / vol / "remainder_texture.tif", tex)
    arms["cur+rem"] = cur_full + tex; arms["flat+rem"] = arms["flat"] + tex
    for a in ("cur+rem", "flat+rem"):
        tifffile.imwrite(STK / vol / f"{a}_clean.tif", arms[a].astype(np.float32))
    res = dict(volume=vol, display_name=VR.NAME[vol], floor_ratio=f, texture_info=tinfo, real=real_est, arms={})
    for a, v in arms.items():
        res["arms"][a] = metric(vol, s, ws, labels, real_est, Pn_ps, window(v.astype(np.float64), ws))
    json.dump(res, open(OUT / f"planted_defects_{vol}.json", "w"), indent=1)
    names = step1.get("label_names", {})
    print(f"{res['display_name']}: texture added to classes {[c for c, i in tinfo.items() if i['added']]}")
    for cl in real_est:
        print(f"  class {cl} {names.get(cl, '')}: real SNR " + " ".join(f"{real_est[cl]['snr_real'][b]:.2f}" for b in BANDS))
        for a in arms:
            r = res["arms"][a][cl]
            print(f"     {a:9s} SNR " + " ".join(f"{r['snr'][b]:.2f}" for b in BANDS) + " | signal render/real " + " ".join(f"{(r['signal_ratio'][b] if r['signal_ratio'][b] is not None else float('nan')):.2f}" for b in BANDS))
    # panel
    realw = real; z = realw.shape[0] // 2; y0 = x0 = max(0, realw.shape[1] // 2 - 100); sl = (z, slice(y0, y0 + 200), slice(x0, x0 + 200))
    v = np.percentile(realw[z], [1, 99]); cols = ["real"] + list(arms)
    fig, ax = plt.subplots(2, len(cols), figsize=(2.6 * len(cols), 5.6))
    for j, name in enumerate(cols):
        c = realw if name == "real" else window(arms[name].astype(np.float64), ws)
        nz = realw if name == "real" else c + window(noise_full.astype(np.float64), ws)
        for i, im in enumerate((c, nz)):
            ax[i, j].imshow(im[sl], cmap="gray", vmin=v[0], vmax=v[1], interpolation="nearest"); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        ax[0, j].set_title(name, fontsize=9)
    ax[0, 0].set_ylabel("clean (first column: real)"); ax[1, 0].set_ylabel("plus the pair's noise")
    fig.suptitle(f"{res['display_name']} planted defects, z={z}, 200 px, same contrast", fontsize=10); fig.tight_layout()
    fig.savefig(OUT / f"planted_defects_{vol}.png", dpi=100); plt.close(fig)

if __name__ == "__main__":
    for v in sys.argv[1:]:
        run(v)
