"""Separates what a CNN discriminator sees in the noise synthesis from what it sees in the structure.
    python noise_discriminator.py <volume> [--seeds N] [--noise-only]      (--noise-only: part (A) alone)
Reads the noise crop, real volume and labels, the fitted noise model sidecar,
data/renders/stacks/<vol>/pair_s0_{clean,noisy}.tif and the planted_defects stack
data/measurements/stacks/<vol>/cur+rem_clean.tif.
(A) Noise only, inside the noise crop: crop left half versus right half (ceiling), crop versus its
    phase-randomised 3-D copy (empirical noise), crop versus the fitted parametric model,
    crop versus white noise of the same sd. z-split protocol as discriminator.
(B) Structure: real window, class-interior patches (class 0 for cryo-ET, class 35 for FIB-SEM),
    versus the remainder phantom (planted_defects cur+rem) with three noise fields: the pair's noise
    (fitted model), empirical noise, and the real crop's own voxels tiled onto the window (train
    z-half of the window takes crop z < half, test z-half takes crop z >= half, so no noise voxel is
    shared); also cur plus the crop voxels.
    Patch 16 and 32 px. Writes data/measurements/noise_discriminator_<vol>.json
"""
import json, sys
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL, arms as ARMS, empirical_noise as EMP, spectral_noise as SN   # noqa: E402
from window_metrics import window                                                                     # noqa: E402
import class_spectra as CS, discriminator as D                                             # noqa: E402
OUT = PATHS.MEASURED; STK = OUT / "stacks"

def tile_split(crop, shape):
    """crop voxels tiled onto `shape`; the lower z-half of the output uses crop z < half, the upper the rest."""
    out = np.zeros(shape, np.float32); zc = crop.shape[0] // 2; Z = shape[0]
    for (z0, z1), src in (((0, Z // 2), crop[:zc]), ((Z // 2, Z), crop[zc:])):
        reps = [int(np.ceil((z1 - z0) / src.shape[0])), int(np.ceil(shape[1] / src.shape[1])), int(np.ceil(shape[2] / src.shape[2]))]
        out[z0:z1] = np.tile(src, reps)[:z1 - z0, :shape[1], :shape[2]]
    return out

def run(vol, seeds=3, noise_only=False):
    s = VR.spec(vol); ws = VR.window_spec(s); res = dict(volume=vol, display_name=VR.NAME[vol], noise={}, structure={})
    crop = CS.load_crop(s).astype(np.float32); cz = (crop - crop.mean()) / crop.std()
    X = crop.shape[2]; left = np.zeros(crop.shape, bool); left[:, :, :X // 2] = True
    emp = EMP.emp_noise(crop.astype(np.float64), crop.shape, seed=1).astype(np.float32); emp = emp / emp.std()
    kw = ARMS.model_kw(ARMS.sidecar(vol)); par = SN.spectral_noise(crop.shape, seed=2, **kw).astype(np.float32); par = par / par.std()
    white = np.random.default_rng(3).standard_normal(crop.shape, dtype=np.float32)
    for patch in (16, 32):
        D.PS = patch; r = {}
        Z = crop.shape[0]; ztr, zte = np.arange(0, Z // 2), np.arange(Z // 2, Z); c = dict(cnn=[], spectral=[])
        for sd_ in range(seeds):
            rng = np.random.default_rng(sd_)
            a_tr, b_tr = D.patches(cz, ztr, rng, 8000, left), D.patches(cz, ztr, rng, 8000, ~left); a_te, b_te = D.patches(cz, zte, rng, 3000, left), D.patches(cz, zte, rng, 3000, ~left)
            c["cnn"].append(D.train_test(a_tr, b_tr, a_te, b_te, sd_)); c["spectral"].append(D.logreg_auc(a_tr, b_tr, a_te, b_te, sd_))
        r["crop_left_vs_right (ceiling)"] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v))) for k, v in c.items()}
        for name, f in (("empirical (phase-randomised)", emp), ("parametric model", par), ("white", white)):
            r[f"crop_vs_{name}"] = D.compare(cz, f, seeds, n=8000)
        res["noise"][f"patch{patch}"] = r
        for k, v in r.items():
            print(f"{vol} noise patch {patch}: {k:36s} cnn {v['cnn']['mean']:.3f} spectral {v['spectral']['mean']:.3f}", flush=True)
    if noise_only:
        json.dump(res, open(OUT / f"noise_discriminator_{vol}.json", "w"), indent=1); return
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); mu, sdv = real.mean(), real.std(); rn = (real - mu) / sdv
    labels = window(RL._read_volume(str(s["labels"])), ws); icl = 0 if s["modality"] == "cryoet" else 35
    imask = np.stack([ndimage.binary_erosion(sl, iterations=2) for sl in labels == icl])
    cur = tifffile.imread(PATHS.RENDERS / "stacks" / vol / "pair_s0_clean.tif").astype(np.float32); pair_noise = tifffile.imread(PATHS.RENDERS / "stacks" / vol / "pair_s0_noisy.tif").astype(np.float32) - cur
    rem = tifffile.imread(STK / vol / "cur+rem_clean.tif").astype(np.float32)
    sd_noise = pair_noise.std()
    empw = EMP.emp_noise(crop.astype(np.float64), rem.shape, seed=7).astype(np.float32); empw = empw / empw.std() * sd_noise
    realn = tile_split(crop - crop.mean(), rem.shape); realn = realn / realn.std() * sd_noise
    fields = {"pair noise (fitted model)": pair_noise, "empirical noise": empw, "real crop voxels": realn}
    for patch in (16, 32):
        D.PS = patch; r = {}
        for name, f in fields.items():
            r[f"cur+rem + {name}"] = D.compare(rn, (window(rem + f, ws) - mu) / sdv, seeds, mask=imask)
            print(f"{vol} structure patch {patch} interior {icl}: cur+rem + {name:26s} cnn {r[f'cur+rem + {name}']['cnn']['mean']:.3f} spectral {r[f'cur+rem + {name}']['spectral']['mean']:.3f}", flush=True)
        r["cur + real crop voxels"] = D.compare(rn, (window(cur + realn, ws) - mu) / sdv, seeds, mask=imask)
        print(f"{vol} structure patch {patch} interior {icl}: cur + real crop voxels          cnn {r['cur + real crop voxels']['cnn']['mean']:.3f} spectral {r['cur + real crop voxels']['spectral']['mean']:.3f}", flush=True)
        res["structure"][f"patch{patch}"] = r
    json.dump(res, open(OUT / f"noise_discriminator_{vol}.json", "w"), indent=1)

if __name__ == "__main__":
    seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 3
    run([a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] != "--seeds"][0], seeds, noise_only="--noise-only" in sys.argv)
