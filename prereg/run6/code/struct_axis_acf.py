"""In-plane 2-D autocorrelation of each volume's background (noise-fit) crop, for choosing the
structN2V mask axis by eye (structN2V: mask along the direction in which the noise is correlated).

    python struct_axis_acf.py [--out DIR]

Per crop: per-slice mean removed, 2-D power spectrum averaged over all slices, inverse FFT ->
ACF normalised to 1 at zero lag, shown for lags -R..R. The zero-lag pixel is blanked so the
neighbour structure is visible. Profiles: ACF along x (horizontal, row) and y (vertical, column).
Display convention: x to the right, y downwards, as in napari / tifffile slice views.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "workstation_package" / "renderer_code"))  # identical copy (build checks)
sys.path.insert(0, str(HERE.parent / "renderer_code")); sys.path.insert(0, str(HERE))
import render_layers as RL                                                # noqa: E402
import volumes as VR                                                      # noqa: E402

R = 8


def acf2(crop):
    f = np.asarray(crop, np.float64)
    f = f - f.mean(axis=(1, 2), keepdims=True)
    P = np.mean(np.abs(np.fft.fft2(f)) ** 2, axis=0)
    a = np.real(np.fft.ifft2(P))
    a = np.fft.fftshift(a / a[0, 0])
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    return a[cy - R:cy + R + 1, cx - R:cx + R + 1]


def main(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vols = VR.ALL
    res = {}
    fig, ax = plt.subplots(4, len(vols) // 2 + len(vols) % 2, figsize=(3.1 * 5, 12.4))
    ax = ax.reshape(2, 2, -1)
    for i, v in enumerate(vols):
        s = VR.spec(v)
        a = acf2(RL._read_volume(str(s["crop"])))
        res[v] = a
        r, c = divmod(i, ax.shape[2])
        m = a.copy(); m[R, R] = np.nan
        lim = np.nanmax(np.abs(m))
        h = ax[r, 0, c]
        h.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=(-R - .5, R + .5, R + .5, -R - .5))
        h.axhline(0, color="k", lw=.3); h.axvline(0, color="k", lw=.3)
        h.set_title(f"{v} ({s['kind']}, {s['modality']})", fontsize=9)
        h.set_xlabel("x lag (horizontal)", fontsize=7); h.set_ylabel("y lag (vertical)", fontsize=7)
        h.tick_params(labelsize=6)
        p = ax[r, 1, c]
        lags = np.arange(1, R + 1)
        p.plot(lags, a[R, R + 1:], "o-", ms=3, label="along x (horizontal)")
        p.plot(lags, a[R + 1:, R], "s-", ms=3, label="along y (vertical)")
        p.plot(lags, [a[R + k, R + k] for k in lags], ":", lw=1, color="gray", label="diagonal")
        p.axhline(0, color="k", lw=.3)
        p.set_xlabel("lag (px)", fontsize=7); p.set_ylabel("ACF", fontsize=7); p.tick_params(labelsize=6)
        p.set_title(f"lag 1: x {a[R, R + 1]:.2f}  y {a[R + 1, R]:.2f}", fontsize=8)
        if i == 0:
            p.legend(fontsize=6)
    for j in range(len(vols), ax.shape[2] * 2):
        r, c = divmod(j, ax.shape[2]); ax[r, 0, c].axis("off"); ax[r, 1, c].axis("off")
    fig.suptitle("Background-crop 2-D ACF (zero lag blanked; red = positive correlation)", fontsize=11)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "struct_axis_acf.png", dpi=130)
    np.savez(out / "struct_axis_acf.npz", **{k.replace(".", "_").replace("-", "_"): a for k, a in res.items()})
    print("wrote", out / "struct_axis_acf.png")
    for v, a in res.items():
        print(f"  {v:12s} lag1 x {a[R, R + 1]:+.3f}  y {a[R + 1, R]:+.3f}   lag2 x {a[R, R + 2]:+.3f}  y {a[R + 2, R]:+.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "struct_axis"))
    main(Path(ap.parse_args().out))
