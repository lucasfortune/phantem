"""Review panel of a clean stack: per slice, real | phantom clean | phantom clean + empirical noise | classes
colour coded (flat colour map, legend: class id = label value, one colour per class over the whole panel),
evenly spaced slices of the window (default 4), full window field at 1:1, contrast from the real slice (1 to 99 %).
    python review_panel.py <clean.tif> <tag> <volume> [--slices 4]
The noise is the empirical field of noise_arms (seed 0).
Output: data/results/panels/review_<tag>_<vol>.png
"""
import sys
from pathlib import Path
import numpy as np, tifffile
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import ndimage
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL                                  # noqa: E402
from window_metrics import window                                               # noqa: E402
from tool_common import read_base                                            # noqa: E402
import noise_arms as PN                                                      # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]

def run(clean_path, tag, vol=None, nsl=4):
    s = VR.spec(vol); ws = VR.window_spec(s); name = VR.NAME[vol]
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); clean = read_base(clean_path, s, ws); labels = window(RL._read_volume(str(s["labels"])), ws)
    emp = PN.fields(vol, s, real.shape, 0)[0]["emp"]; noisy = clean + emp
    Z, Y, X = real.shape; zs = [int(round((i + 1) * Z / (nsl + 1))) for i in range(nsl)]
    ids = sorted(int(c) for c in np.unique(np.concatenate([np.unique(labels[z]) for z in zs]))); cmap = plt.get_cmap("tab20"); colour = {cl: cmap(i % 20) for i, cl in enumerate(ids)}
    fig, ax = plt.subplots(nsl, 4, figsize=(4 * X / 100 + 2.6, nsl * Y / 100 + 0.8))
    for i, z in enumerate(zs):
        v = np.percentile(real[z], [1, 99]); lab = labels[z]; rgb = np.zeros(lab.shape + (3,))
        for cl in ids:
            rgb[lab == cl] = colour[cl][:3]
        for j, (t, im) in enumerate((("real", real), (f"{tag} clean", clean), (f"{tag} + empirical noise", noisy), ("classes", None))):
            ax[i, j].imshow(rgb if im is None else im[z], cmap="gray", vmin=v[0], vmax=v[1], interpolation="nearest"); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            ax[i, j].set_title(t if i == 0 else "", fontsize=9)
        for cl in ids:
            m = lab == cl
            if m.sum() < 400:
                continue
            cc, nn = ndimage.label(m); big = np.argmax(ndimage.sum(m, cc, range(1, nn + 1))) + 1; yy, xx = ndimage.center_of_mass(cc == big)
            ax[i, 3].text(xx, yy, str(cl), color="white", fontsize=8, ha="center", va="center", bbox=dict(facecolor="black", alpha=0.6, pad=1))
        ax[i, 0].set_ylabel(f"z = {z}")
    fig.legend(handles=[Patch(color=colour[cl], label=f"{cl}: {int((labels == cl).sum()):,} voxels") for cl in ids], loc="center right", fontsize=9, frameon=False, title="class id (label value)")
    fig.suptitle(f"{name}: {tag}; full window, contrast = real slice 1 to 99 %", fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.86, 1)); out = (OUT / "panels") / f"review_{tag}_{vol}.png"; fig.savefig(out, dpi=100); plt.close(fig); print("written", out, "slices", zs)

if __name__ == "__main__":
    a = sys.argv[1:]; nsl = int(a[a.index("--slices") + 1]) if "--slices" in a else 4; pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] != "--slices")]
    run(pos[0], pos[1], pos[2], nsl)
