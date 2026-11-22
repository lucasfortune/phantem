"""Score the noisy stacks of a volume against the real window with the realism criteria.
    python score_criteria.py <volume> [--seeds N] [--only SUBSTR]   (--seeds: discriminator seeds, default 3;
                                                                    --only: evaluate matching stacks, merge into the JSON)
Per stack (data/results/stacks/<vol>/<clean>__<noise>_noisy.tif), real window versus stack:
  32 px CNN + spectral logistic regression (whole window, and inside the interior class),
  16 px CNN + spectral inside the texture class interior (interior_class: class 0 cryo-ET, 35 FIB-SEM, or the table),
  detector response (LoG maxima counts above k sd of the crop's LoG response) as the ratio stack/real,
  slice-to-slice correlation per band of the interior class (zcorr) and the histogram shape
  of the interior-class voxels (hist), real and stack; stacks may be full-volume or window-sized.
z protocol and seeds as in discriminator; ceilings read from the discriminator records
(data/measurements/discriminator_<vol>*.json). Output: data/results/eval_<vol>.json and a printed table.
"""
import json, sys, time
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL                                   # noqa: E402
from window_metrics import window                                                # noqa: E402
import class_spectra as CS, discriminator as D                        # noqa: E402
from tool_common import read_base                                            # noqa: E402
from noise_arms import hist_shape                                             # noqa: E402
OUT = PATHS.RESULTS; STK = OUT / "stacks"; MOUT = PATHS.MEASURED
from tool_common import floor_ratio_bg, interior_class, floor_class   # noqa: E402

def zcorr(v, m, lags=(1, 2, 4, 8)):
    """correlation of the interior-class texture between slice z and z + lag, per in-plane
    band (low < 0.05, mid 0.05 to 0.15, high > 0.15 cyc/px), mask m = class interior eroded 4 px per slice."""
    Z, Y, X = v.shape; kr = np.hypot(np.fft.fftfreq(Y)[:, None], np.fft.fftfreq(X)[None, :]); x = v - float(v[m].mean()); out = {}
    for bname, bm in (("low", kr < 0.05), ("mid", (kr >= 0.05) & (kr < 0.15)), ("high", kr >= 0.15)):
        f = np.stack([np.real(np.fft.ifft2(np.fft.fft2(sl) * bm)) for sl in x]).astype(np.float32); rs = []
        for L in lags:
            mm = m[:-L] & m[L:]; rs.append(float(np.corrcoef(f[:-L][mm], f[L:][mm])[0, 1]) if mm.sum() > 100 else None)
        out[bname] = dict(sd=float(f[m].std()), r=rs)
    return out

def run(vol, seeds=3, only=None):
    t0 = time.time(); s = VR.spec(vol); ws = VR.window_spec(s); icl = interior_class(vol, s)
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); mu, sd = real.mean(), real.std(); rn = (real - mu) / sd
    labels = window(RL._read_volume(str(s["labels"])), ws); imask = np.stack([ndimage.binary_erosion(sl, iterations=2) for sl in labels == icl])
    crop = CS.load_crop(s); crop = (crop * np.sqrt(floor_ratio_bg(real.astype(np.float64), crop, labels, floor_class(vol, s)))).astype(np.float32); sig = (2, 4) if s["modality"] == "cryoet" else (1.5, 2.5)   # crop on the real's scale (floor measured on the floor class)
    res = dict(volume=vol, display_name=VR.NAME[vol], seeds=seeds, interior_class=icl, ceilings={}, arms={})
    for tag, f in (("p32", f"discriminator_{vol}.json"), ("p16_interior", f"discriminator_{vol}_int{icl}_p16.json"), ("p32_interior", f"discriminator_{vol}_int{icl}_p32.json")):
        p = MOUT / f
        if not p.exists():
            p = MOUT / f.replace(".json", "_ceiling.json")          # ceilings computed alone (discriminator --ceiling-only)
        if p.exists():
            j = json.load(open(p)); res["ceilings"][tag] = {k: {m: v[m]["mean"] for m in ("cnn", "spectral")} for k, v in j["ceilings"].items()}
    det_real = D.detector_response(real, crop, sig); res["detector_real"] = det_real
    m4 = np.stack([ndimage.binary_erosion(sl, iterations=4) for sl in labels == icl]); res["zcorr_real"] = zcorr(real, m4); res["hist_real"] = hist_shape(real[imask])
    full_shape = tuple(RL._read_volume(str(s["labels"])).shape)
    stacks = sorted(p.name[:-10] for p in (STK / vol).glob("*__*_noisy.tif"))
    jp = OUT / f"eval_{vol}.json"
    if only:
        stacks = [n for n in stacks if only in n]
        if jp.exists():
            res["arms"] = json.load(open(jp))["arms"]
    for name in stacks:
        v = read_base(STK / vol / f"{name}_noisy.tif", s, ws, full_shape); vn = (v - mu) / sd; r = {}
        r["zcorr"] = zcorr(v, m4); r["hist"] = hist_shape(v[imask])
        D.PS = 32; r["p32"] = D.compare(rn, vn, seeds); r["p32_interior"] = D.compare(rn, vn, seeds, mask=imask)
        D.PS = 16; r["p16_interior"] = D.compare(rn, vn, seeds, mask=imask)
        det = D.detector_response(v, crop, sig)
        r["detector_ratio"] = {k: {kk: (det[k][kk] / det_real[k][kk] if det_real[k][kk] else None) for kk in det[k]} for k in det if k.startswith("log")}
        res["arms"][name] = r
        print(f"[{time.time() - t0:4.0f}s] {name:24s} cnn32 {r['p32']['cnn']['mean']:.3f} spec32 {r['p32']['spectral']['mean']:.3f} | int32 cnn {r['p32_interior']['cnn']['mean']:.3f} | int16 cnn {r['p16_interior']['cnn']['mean']:.3f} spec {r['p16_interior']['spectral']['mean']:.3f} | LoG ratio "
              + " ".join(f"{k[9:]}:{r['detector_ratio'][k]['k4']:.2f}" if r['detector_ratio'][k]['k4'] is not None else "" for k in r["detector_ratio"])
              + f" | zcorr low lag1/4 {r['zcorr']['low']['r'][0]:+.2f}/{r['zcorr']['low']['r'][2]:+.2f} (real {res['zcorr_real']['low']['r'][0]:+.2f}/{res['zcorr_real']['low']['r'][2]:+.2f})"
              + f" | hist skew {r['hist']['skew']:+.2f} mode {r['hist']['mode_sd']:+.2f} (real {res['hist_real']['skew']:+.2f}/{res['hist_real']['mode_sd']:+.2f})", flush=True)
    json.dump(res, open(jp, "w"), indent=1)
    print("ceilings", json.dumps(res["ceilings"]))

if __name__ == "__main__":
    seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 3
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    run([a for a in sys.argv[1:] if not a.startswith("--") and a not in (str(seeds), only)][0], seeds, only)
