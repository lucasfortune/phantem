"""Per-class signal spectra of the real window against a render; also the shared spectral helpers
(patch PSD, floor ratio, bands, crop loading) used by the recipe tools.
    python class_spectra.py <volume> [...]        (default: all stored volumes)
Reads the real volume, its labels and noise crop and the render
data/renders/stacks/<vol>/pair_s0_{clean,noisy}.tif; if that render does not exist, the volume's renderer
config is rendered with seed 0.
Per label class: 32 px Hann patches fully inside the class interior (eroded by 2 px per slice, so
neighbouring classes and their boundary voxels are excluded with a margin), every second slice.
  real signal PSD   = PSD(real patches) - f * PSD(crop patches)      (clipped at 0 per 2-D bin)
  f                 = whole-window floor ratio in 0.35-0.5 cyc/px (the noise crop can be stored on
                      another intensity scale than the window)
  render signal PSD = PSD(clean render patches), render noise = PSD(noisy - clean patches)
Thin classes (fewer than 20 patches of 32 px) fall back to 16 px patches (low band then unresolved).
Per class and band (low 0.005-0.08, mid 0.08-0.2, high 0.2-0.5): signal fraction, band SNR
(signal / noise), and the ratio render/real of the signal power. Radial spectra on 0.02 cyc/px
bins.
Writes data/measurements/class_spectra_<vol>.json and .png (spectra per class plus example
patches, same contrast: real, render clean, render noisy).
"""
import json, sys
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paths as PATHS                                                     # noqa: E402
import volumes as VR                                                      # noqa: E402
from window_metrics import window                                              # noqa: E402
import render_layers as RL                                                # noqa: E402
import structure_spectra as AS                                           # noqa: E402  (_patches, cross_and_power, P=32, KB)
STACKS = PATHS.RENDERS / "stacks"; OUT = PATHS.MEASURED
BANDS = AS.BANDS; KB = AS.KB; PS = AS.P; ERODE = 2; MIN_PATCHES = 20

def radial(spec2d, ps):
    """radial mean on bins matched to the patch grid: 0.02 cyc/px for 32 px (structure_spectra.KB), 1/16 for 16 px."""
    kb = KB if ps == PS else np.linspace(0, 0.5, ps // 2 + 1)
    k = AS._kgrid(ps); idx = np.digitize(k.ravel(), kb) - 1
    sm = np.bincount(idx, spec2d.ravel(), len(kb))[:len(kb) - 1]; c = np.bincount(idx, minlength=len(kb))[:len(kb) - 1]
    return (sm / np.maximum(c, 1)).tolist()

def kcentres(ps):
    kb = KB if ps == PS else np.linspace(0, 0.5, ps // 2 + 1); return 0.5 * (kb[1:] + kb[:-1])

def patch_psd(vol, mask, step, ps=PS):
    """mean per-voxel 2-D PSD over ps x ps Hann patches inside mask; (psd, n)."""
    AS.P = ps
    try:
        _, s, n = AS.cross_and_power(vol, vol, vol, mask=mask, step=step)
    finally:
        AS.P = PS
    w = np.outer(np.hanning(ps), np.hanning(ps))
    return (s / n / (w ** 2).sum() if n else None), n

def n_patches(mask, step, ps):
    AS.P = ps
    try:
        return sum(len(AS._patches(mask[z])) for z in range(0, mask.shape[0], step))
    finally:
        AS.P = PS

def whole_psd(vol, step=2):
    ny, nx = vol.shape[1:]; w = np.outer(np.hanning(ny), np.hanning(nx)); acc = 0.0
    zs = range(0, vol.shape[0], step)
    for z in zs:
        s = (vol[z] - vol[z].mean()) * w; acc = acc + np.abs(np.fft.fft2(s)) ** 2
    return acc / len(zs) / (w ** 2).sum(), np.hypot(np.fft.fftfreq(ny)[:, None], np.fft.fftfreq(nx)[None, :])

def floor_ratio(real, crop):
    Pr, k = whole_psd(real); Pc, kc = whole_psd(crop, step=1)
    return float(Pr[(k >= 0.35) & (k < 0.5)].mean() / Pc[(kc >= 0.35) & (kc < 0.5)].mean())

def bands(Pm, k):
    return {b: float(Pm[(k >= lo) & (k < hi)].sum()) for b, (lo, hi) in BANDS.items()}

def frac(bd):
    t = sum(bd.values()); return {b: v / t for b, v in bd.items()}

def load_crop(s):
    c = str(s["crop"]); return (RL._read_volume(c) if c.endswith(".tif") else np.load(c)).astype(np.float64)

def example_patches(vol, mask, ps, n=4, seed=0):
    rng = np.random.default_rng(seed); out = []; AS.P = ps
    try:
        for z in rng.permutation(range(0, vol.shape[0], 2)):
            for y, x in AS._patches(mask[z]):
                out.append(vol[z, y:y + ps, x:x + ps])
                if len(out) >= n:
                    return out
    finally:
        AS.P = PS
    return out

def run(vol):
    s = VR.spec(vol); ws = VR.window_spec(s)
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float64), ws)
    labels = window(RL._read_volume(str(s["labels"])), ws)
    crop = load_crop(s)
    if (STACKS / vol / "pair_s0_clean.tif").exists():
        clean = window(tifffile.imread(STACKS / vol / "pair_s0_clean.tif").astype(np.float64), ws)
        noisy = window(tifffile.imread(STACKS / vol / "pair_s0_noisy.tif").astype(np.float64), ws)
    else:                                                    # no stored render: render the volume's config now (seed 0)
        import arms as ARMS
        src, cfg, sd = ARMS.load(vol, fit_noise=False); c, n = ARMS.render(src, cfg, sd=sd, seed=0)
        clean = window(c.astype(np.float64), ws); noisy = window(n.astype(np.float64), ws)
        print(f"  {vol}: no stored render; rendered the volume's config (clean sd {clean.std():.2f}, noisy sd {noisy.std():.2f})", flush=True)
    f = floor_ratio(real, crop)
    Pn_ps = {ps: patch_psd(crop, np.ones(crop.shape, bool), step=1, ps=ps)[0] * f for ps in (PS, PS // 2)}
    names = s.get("class_names") or {}
    res = dict(volume=vol, display_name=VR.NAME[vol], modality=s["modality"], floor_ratio_real_over_crop=f,
               k_edges={PS: KB.tolist(), PS // 2: np.linspace(0, 0.5, PS // 4 + 1).tolist()}, noise_radial_crop={ps: radial(Pn_ps[ps], ps) for ps in Pn_ps}, classes={},
               label_names=names)
    panels = {}
    for cl in np.unique(labels):
        m = np.stack([ndimage.binary_erosion(sl, iterations=ERODE) for sl in labels == cl])
        ps = PS if n_patches(m, 2, PS) >= MIN_PATCHES else PS // 2       # thin classes: 16 px patches (low band unresolved)
        k = AS._kgrid(ps); Pn = Pn_ps[ps]; bn = bands(Pn, k)
        Pr, n = patch_psd(real, m, step=2, ps=ps)
        if n < MIN_PATCHES:
            continue
        Pc, _ = patch_psd(clean, m, step=2, ps=ps); Pa, _ = patch_psd(noisy - clean, m, step=2, ps=ps)
        Ps = np.clip(Pr - Pn, 0, None)
        br, bc, ba = bands(Ps, k), bands(Pc, k), bands(Pa, k)
        e = dict(n_patches=n, patch_px=ps, voxel_fraction=float((labels == cl).mean()),
                 real=dict(signal_radial=radial(Ps, ps), total_radial=radial(Pr, ps),
                           signal_fraction=frac(br), snr={b: br[b] / bn[b] for b in BANDS},
                           signal_over_noise_total=float(sum(br.values()) / sum(bn.values()))),
                 render=dict(signal_radial=radial(Pc, ps), noise_radial=radial(Pa, ps),
                             signal_fraction=frac(bc), snr={b: (bc[b] / ba[b] if ba[b] > 0 else None) for b in BANDS},
                             signal_over_noise_total=(float(sum(bc.values()) / sum(ba.values())) if sum(ba.values()) > 0 else None)),
                 signal_ratio_render_over_real={b: bc[b] / br[b] if br[b] > 0 else None for b in BANDS},
                 noise_ratio_render_over_crop={b: ba[b] / bn[b] for b in BANDS})
        res["classes"][int(cl)] = e
        panels[int(cl)] = dict(real=example_patches(real, m, ps), clean=example_patches(clean, m, ps), noisy=example_patches(noisy, m, ps))
    OUT.mkdir(exist_ok=True)
    json.dump(res, open(OUT / f"class_spectra_{vol}.json", "w"), indent=1)
    # --- print
    print(f"{res['display_name']:20s} floor r/c {f:.3g}  classes {list(res['classes'])}")
    for cl, e in res["classes"].items():
        r, g, q = e["real"], e["render"], e["signal_ratio_render_over_real"]
        line = (f"  class {cl:3d} {names.get(str(cl), ''):14s} n {e['n_patches']:5d}@{e['patch_px']} | real frac " + " ".join(f"{r['signal_fraction'][b]:.2f}" for b in BANDS)
                + " SNR " + " ".join(f"{r['snr'][b]:.2f}" for b in BANDS)
                + " | render frac " + " ".join(f"{g['signal_fraction'][b]:.2f}" for b in BANDS)
                + " SNR " + " ".join((f"{g['snr'][b]:.2f}" if g['snr'][b] is not None else "na") for b in BANDS)
                + " | signal render/real " + " ".join(f"{(q[b] if q[b] is not None else float('nan')):.2f}" for b in BANDS))
        print(line)
    # --- panel
    cls = sorted(res["classes"], key=lambda c: -res["classes"][c]["n_patches"])
    ncol = max(len(cls), 1)
    fig = plt.figure(figsize=(3.2 * ncol + 1, 9.5))
    gs = fig.add_gridspec(4, ncol, height_ratios=[2.2, 1, 1, 1])
    for j, cl in enumerate(cls):
        e = res["classes"][cl]; ax = fig.add_subplot(gs[0, j]); kc = kcentres(e["patch_px"])
        ax.semilogy(kc, e["real"]["total_radial"], color="0.6", label="real total")
        ax.semilogy(kc, np.maximum(e["real"]["signal_radial"], 1e-12), "k", label="real signal est.")
        ax.semilogy(kc, res["noise_radial_crop"][e["patch_px"]], "k:", label="noise (crop)")
        ax.semilogy(kc, np.maximum(e["render"]["signal_radial"], 1e-12), "r", label="render clean")
        ax.semilogy(kc, e["render"]["noise_radial"], "r:", label="render noise")
        for b, (lo, hi) in BANDS.items():
            ax.axvline(lo, color="0.85", lw=0.5)
        ax.set_title(f"class {cl} {names.get(str(cl), '')} (n={e['n_patches']}@{e['patch_px']})", fontsize=9); ax.set_xlabel("cyc/px", fontsize=8); ax.tick_params(labelsize=7)
        if j == 0:
            ax.legend(fontsize=6, loc="lower left"); ax.set_ylabel("PSD (per-voxel, 2-D)", fontsize=8)
        vmin, vmax = np.percentile(real, [1, 99])
        for i, key in enumerate(["real", "clean", "noisy"]):
            pl = panels[cl][key]
            if not pl:
                continue
            im = np.concatenate(pl[:4], axis=1); axi = fig.add_subplot(gs[i + 1, j])
            axi.imshow(im, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest"); axi.set_xticks([]); axi.set_yticks([])
            if j == 0:
                axi.set_ylabel(key, fontsize=9)
    fig.suptitle(f"{res['display_name']}: per-class spectra (patches {PS} px, erode {ERODE}), floor ratio {f:.3g}", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / f"class_spectra_{vol}.png", dpi=110); plt.close(fig)

if __name__ == "__main__":
    for v in (sys.argv[1:] or list(VR.ALL)):
        run(v)
