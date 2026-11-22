"""FIB-SEM recipe step: measure the class level on the eroded label interior of the real volume and
impose it on a phantom.
    python level_tool.py <base_clean.tif> <out_tag> --classes 9,11,19,36 [--erode 2] [volume]
Reads the real volume and its labels (the window of the volume) and the base phantom.
Measurement: the mean intensity of the real and of the phantom on the class INTERIOR (label eroded
per slice by `erode` px; if that leaves fewer than 500 voxels the erosion is reduced), so that the
membrane pixels bleeding into a narrow label do not pull the level down. Render: the difference real
- phantom is added as one constant over the whole label of that class. Nothing else changes (the
membrane skirts from the membrane tool are relative to the surroundings and keep their shape).
Writes data/results/stacks/<vol>/<out_tag>_clean.tif, data/results/level_tool_<out_tag>_<vol>.json,
data/results/logs/level_tool_<out_tag>_<vol>.log, data/results/zooms/zoom_<out_tag>_<vol>.png (per class: slice with its largest piece, 120 px crop, real | base |
<out_tag>, clean and + empirical noise).
"""
import json, sys, time
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL                                  # noqa: E402
from window_metrics import window                                               # noqa: E402
from tool_common import read_base                                            # noqa: E402
import noise_arms as PN                                                      # noqa: E402
from membrane_tool import zoom                                          # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]; STK = OUT / "stacks"

def interior(m, erode):
    for e in range(erode, 0, -1):
        core = np.stack([ndimage.binary_erosion(sl, iterations=e) for sl in m])
        if core.sum() >= 500:
            return core, e
    return m, 0

def run(base_path, tag, classes, erode, vol=None):
    t0 = time.time(); s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]; d = STK / vol
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); labels = window(RL._read_volume(str(s["labels"])), ws)
    base = read_base(base_path, s, ws); ph = base.copy(); info = {}
    lines = [f"{name}: class level from the eroded interior, classes {classes}, base {Path(base_path).name}", f"{'class':5s} {'erode':>5s} {'n_int':>8s} {'real int':>9s} {'base int':>9s} {'shift':>7s} | whole label: {'real':>6s} {'base':>6s} {'after':>6s}"]
    for cl in classes:
        m = labels == cl; core, e = interior(m, erode); r = float(real[core].mean()); b = float(ph[core].mean()); shift = r - b; ph[m] += shift
        info[str(cl)] = dict(erode=e, n_interior=int(core.sum()), real_interior=r, base_interior=b, shift=shift, real_label=float(real[m].mean()), base_label=float(base[m].mean()), after_label=float(ph[m].mean()))
        lines.append(f"{cl:<5d} {e:5d} {int(core.sum()):8d} {r:9.1f} {b:9.1f} {shift:+7.1f} |              {info[str(cl)]['real_label']:6.1f} {info[str(cl)]['base_label']:6.1f} {info[str(cl)]['after_label']:6.1f}")
    tifffile.imwrite(d / f"{tag}_clean.tif", ph.astype(np.float32)); print("\n".join(lines)); open((OUT / "logs") / f"level_tool_{tag}_{vol}.log", "w").write("\n".join(lines) + "\n"); json.dump(info, open(OUT / f"level_tool_{tag}_{vol}.json", "w"), indent=1)
    zoom(real, base, ph, labels, classes, tag, vol, name, s); print(f"[{time.time() - t0:.0f}s] done")

if __name__ == "__main__":
    a = sys.argv[1:]; classes = [int(x) for x in a[a.index("--classes") + 1].split(",")]; erode = int(a[a.index("--erode") + 1]) if "--erode" in a else 2
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] not in ("--classes", "--erode")]
    run(pos[0], pos[1], classes, erode, pos[2])
