"""FIB-SEM recipe step: measure the slow (long-scale) intensity variation of a class on the real volume
and impose it on a phantom. The slow variation is treated as a property of each class; slow shading
shared across classes is not reproduced.
    python slow_tool.py <base_clean.tif> <out_tag> --class 35 [--kmax 0.05] [--scale 1.0] [volume]
--scale S: the fitted field is multiplied by S before it is added (S < 1 gives a weaker slow
variation; the recipe passes its SLOW_SCALE).
Reads the real volume and its labels (the window of the volume) and the base phantom.
Measurement: the radial 3-D power spectrum of the class's deep interior (3-D distance > 4 px, the
interior mask as a float weight, mean removed, one whole-window FFT), on the real and on the phantom +
empirical noise, for spatial frequencies below `kmax` cycles per pixel (default 0.05, i.e. scales of
20 px and longer; the speckle field of the texture tool covers 16 px and below). Target = real minus
phantom, clipped at zero. Render: a 3-D Gaussian field with that radial spectrum, corrected twice
against the same measurement, zero mean, added over the whole class. Nothing else changes. Check: the
blurred-sd ladder (6 / 12 / 24 / 48 / 96 px) of the deep interior with noise, real | base | after.
Writes data/results/stacks/<vol>/<out_tag>_clean.tif, data/results/slow_tool_<out_tag>_<vol>.json,
data/results/logs/slow_tool_<out_tag>_<vol>.log, data/results/zooms/zoom_<out_tag>_<vol>.png
"""
import json, sys, time
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL                                  # noqa: E402
from window_metrics import window                                               # noqa: E402
from tool_common import read_base                                            # noqa: E402
import noise_arms as PN                                                      # noqa: E402
from membrane_tool import zoom                                          # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]; STK = OUT / "stacks"; BLURS = (6, 12, 24, 48, 96)

class LowKGen:
    """3-D Gaussian field whose radial spectrum below kmax matches a target measured by the same functional."""
    def __init__(self, shape, mask_meas, kmax, seed):
        self.shape = shape; self.w = mask_meas.astype(np.float32); self.kmax = kmax; self.seed = seed
        kz = np.fft.fftfreq(shape[0])[:, None, None]; ky = np.fft.fftfreq(shape[1])[None, :, None]; kx = np.fft.fftfreq(shape[2])[None, None, :]
        self.k3 = np.sqrt(kz ** 2 + ky ** 2 + kx ** 2).astype(np.float32); self.edges = np.arange(0, kmax + 1e-9, 1.0 / max(shape[1:])); self.kc = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.bin = np.digitize(self.k3, self.edges) - 1; self.inside = (self.bin >= 0) & (self.bin < len(self.kc)); self.A2 = None
    def measure(self, v):
        x = (v - float(v[self.w > 0].mean())) * self.w; p = np.abs(np.fft.fftn(x)) ** 2 / self.w.sum()
        return np.bincount(self.bin[self.inside], p[self.inside], len(self.kc)) / np.maximum(np.bincount(self.bin[self.inside], minlength=len(self.kc)), 1)
    def field(self):
        a = np.zeros(len(self.kc) + 1, np.float32); a[:-1] = np.sqrt(np.clip(self.A2, 0, None)); amp = np.where(self.inside, a[np.clip(self.bin, 0, len(self.kc))], 0).astype(np.float32)
        return np.real(np.fft.ifftn(np.fft.fftn(np.random.default_rng(self.seed).standard_normal(self.shape, dtype=np.float32)) * amp)).astype(np.float32)
    def fit(self, T, mask_apply, rounds=2):
        self.A2 = T.copy()
        for _ in range(rounds):
            g = np.where(mask_apply, self.field(), 0).astype(np.float32); m = self.measure(g); self.A2 = self.A2 * np.where(m > 0, T / np.maximum(m, 1e-9), 1.0)
        return np.where(mask_apply, self.field(), 0).astype(np.float32)

def ladder(v, core):
    return [float(ndimage.gaussian_filter(np.asarray(v, np.float64), sg)[core].std()) for sg in BLURS]

def run(base_path, tag, cl, kmax, vol=None, scale=1.0):
    t0 = time.time(); s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]; lines = []
    def say(*a):
        t = " ".join(str(x) for x in a); lines.append(t); print(t, flush=True)
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); labels = window(RL._read_volume(str(s["labels"])), ws); base = read_base(base_path, s, ws); emp = PN.fields(vol, s, real.shape, 0)[0]["emp"]
    m = labels == cl; deep = ndimage.distance_transform_edt(m) > 4; gen = LowKGen(real.shape, deep, kmax, 1900 + cl); Tr = gen.measure(real); Tp = gen.measure(base + emp); T = np.clip(Tr - Tp, 0, None)
    say(f"{name}: slow variation of class {cl}, scales {1 / kmax:.0f} px and longer; radial power real vs phantom (base + noise) in {len(gen.kc)} frequency bins, sqrt of the summed power: real {np.sqrt(Tr.sum()):.1f}, phantom {np.sqrt(Tp.sum()):.1f}, target {np.sqrt(T.sum()):.1f} grey")
    fld = gen.fit(T, m); fld -= float(fld[m].mean()) * m; fld = (scale * fld).astype(np.float32); ph = base + fld; Ta = gen.measure(ph + emp)
    if scale != 1.0:
        say(f"  field scaled by {scale:.2f} (a deliberately weaker slow variation)")
    say(f"  field added: sd in class {fld[m].std():.2f} grey, mean 0; after: sqrt of the summed power {np.sqrt(Ta.sum()):.1f} (real {np.sqrt(Tr.sum()):.1f})")
    say("  per-bin power ratio after / real: " + " ".join(f"{a / r:.2f}" if r > 0 else "nan" for a, r in zip(Ta, Tr)))
    lr, lb, la = ladder(real, deep), ladder(base + emp, deep), ladder(ph + emp, deep)
    say("  blurred sd of the deep interior with noise at 6 / 12 / 24 / 48 / 96 px: real " + " ".join(f"{x:.2f}" for x in lr) + " | base " + " ".join(f"{x:.2f}" for x in lb) + " | after " + " ".join(f"{x:.2f}" for x in la))
    tifffile.imwrite(STK / vol / f"{tag}_clean.tif", ph.astype(np.float32)); json.dump(dict(cl=cl, kmax=kmax, kc=gen.kc.tolist(), real=Tr.tolist(), phantom=Tp.tolist(), after=Ta.tolist(), field_sd=float(fld[m].std()), ladder=dict(real=lr, base=lb, after=la)), open(OUT / f"slow_tool_{tag}_{vol}.json", "w"), indent=1)
    open((OUT / "logs") / f"slow_tool_{tag}_{vol}.log", "w").write("\n".join(lines) + "\n"); zoom(real, base, ph, labels, [cl], tag, vol, name, s); say(f"[{time.time() - t0:.0f}s] done")

if __name__ == "__main__":
    a = sys.argv[1:]; cl = int(a[a.index("--class") + 1]) if "--class" in a else 35; kmax = float(a[a.index("--kmax") + 1]) if "--kmax" in a else 0.05
    scale = float(a[a.index("--scale") + 1]) if "--scale" in a else 1.0
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] not in ("--class", "--kmax", "--scale")]; run(pos[0], pos[1], cl, kmax, pos[2], scale=scale)
