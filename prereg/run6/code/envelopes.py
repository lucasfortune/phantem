"""Reference ranges ("envelopes") for run 6 (RUN6_PLAN §4).

    python envelopes.py            # self-test

E_split  primary: the real evaluation window split in two halves along the axis whose halves have
         the most similar label composition (L1 distance of class-fraction vectors; ties z, y, x).
         Chosen from labels only. Envelope = gaps() between the two halves' residual statistics.
E_bg     secondary, noise-only: gaps() between two clean background crops of the same volume
         (the fit crop + the lowest-numbered other crop that is clean under the ORIGINAL C1 labels,
         excluding the three crops relabelled after the fact, RUN6_PLAN label N4).
E_orig   the original definition (fit crop vs full real window), for continuity.
CI       tile bootstrap of E_split: each half cut into 4 x 4 in-plane tiles, tiles resampled with
         replacement (1000 draws), statistics re-aggregated from per-tile sums. The CI is reported;
         verdicts use the point estimate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "workstation_package"))
from ws_common import describe_residual, gaps                             # noqa: E402

BANDS = ((0.005, 0.08), (0.08, 0.2), (0.2, 0.5))
BG_CROPS = {  # volume: (fit crop, second clean crop) -- noise_samples/sampleN/input_stacks/
    "Brno": ("sample1_input1", "sample1_input2"), "C.eleg": ("sample2_input2", "sample2_input1"),
    "Enco": ("sample3_input3", "sample3_input2"), "jurkat1": ("sample4_input2", "sample4_input3"),
    "macrophage2": ("sample5_input1", "sample5_input3"), "S.pombe": ("sample6_input4", "sample6_input2"),
}


def split_axis(labels):
    """Axis (0=z, 1=y, 2=x) whose two halves have the most similar class composition."""
    lab = np.asarray(labels)
    classes = np.unique(lab)
    best = None
    for ax in (0, 1, 2):
        n = lab.shape[ax] // 2
        h1, h2 = np.take(lab, range(n), axis=ax), np.take(lab, range(n, 2 * n), axis=ax)
        f1 = np.array([(h1 == c).mean() for c in classes])
        f2 = np.array([(h2 == c).mean() for c in classes])
        d = float(np.abs(f1 - f2).sum())
        if best is None or d < best[1] - 1e-12:
            best = (ax, d)
    return best


def halves(vol, ax):
    n = vol.shape[ax] // 2
    return np.take(vol, range(n), axis=ax), np.take(vol, range(n, 2 * n), axis=ax)


def e_split(real_window, labels_window, denoise):
    ax, dist = split_axis(labels_window)
    a, b = halves(real_window, ax)
    return dict(axis="zyx"[ax], label_l1=dist,
                env=gaps(describe_residual(a, denoise(a)), describe_residual(b, denoise(b))),
                halves=(a, b))


# ---------------------------------------------------------------- tile bootstrap
def _tile_sums(inp, out, n=4):
    """Per-tile additive sums from which describe_residual's statistics re-aggregate."""
    res = np.asarray(inp, np.float32) - np.asarray(out, np.float32)
    Z, Y, X = res.shape
    ty, tx = Y // n, X // n
    ky = np.fft.fftfreq(ty)[:, None]; kx = np.fft.fftfreq(tx)[None, :]
    kr = np.hypot(kx, ky)
    ms = [(kr >= lo) & (kr < hi) for lo, hi in BANDS]
    rows = []
    for i in range(n):
        for j in range(n):
            t = res[:, i * ty:(i + 1) * ty, j * tx:(j + 1) * tx].astype(np.float64)
            s1, s2, cnt = t.sum(), (t ** 2).sum(), t.size
            bp = np.zeros(3); tot = 0.0
            for s in t[::4]:
                p = np.abs(np.fft.fft2(s - s.mean())) ** 2
                tot += p.sum()
                for k, m in enumerate(ms):
                    bp[k] += p[m].sum()
            c = t - t.mean(axis=(1, 2), keepdims=True)
            zc = [np.corrcoef(c[k].ravel(), c[k + 1].ravel())[0, 1] for k in range(0, len(c) - 1, 4)]
            rows.append(np.r_[s1, s2, cnt, bp, tot, np.mean(zc)])
    return np.array(rows)


def _agg(rows):
    s1, s2, cnt = rows[:, 0].sum(), rows[:, 1].sum(), rows[:, 2].sum()
    tot = rows[:, 6].sum()
    return dict(sd=float(np.sqrt(max(s2 / cnt - (s1 / cnt) ** 2, 0))),
                low=float(rows[:, 3].sum() / tot), mid=float(rows[:, 4].sum() / tot),
                high=float(rows[:, 5].sum() / tot), zr1=float(rows[:, 7].mean()))


def split_ci(a, b, denoise, n_boot=1000, seed=0):
    ra, rb = _tile_sums(a, denoise(a)), _tile_sums(b, denoise(b))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        ia = rng.integers(0, len(ra), len(ra)); ib = rng.integers(0, len(rb), len(rb))
        draws.append(gaps(_agg(ra[ia]), _agg(rb[ib])))
    return {k: [float(np.percentile([d[k] for d in draws], q)) for q in (2.5, 97.5)] for k in draws[0]}


# =============================================================================================
def _selftest():                                                          # pragma: no cover
    from scipy import ndimage
    sys.path.insert(0, str(HERE.parent / "renderer_code"))
    import spectral_noise as SN
    ok = True
    den = lambda v: np.stack([ndimage.gaussian_filter(s, 1.0) for s in v])
    print("[1] split axis follows label composition")
    lab = np.zeros((32, 64, 64), np.uint8); lab[:, :, :32] = 1          # x-halves differ, z/y equal
    ax, d = split_axis(lab)
    good = ax in (0, 1) and d < 1e-9
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] axis {'zyx'[ax]} (L1 {d:.3f})")
    print("[2] a stationary field has a small E_split whose CI covers 0-ish values")
    v = SN.spectral_noise((32, 256, 256), seed=3, a=-1.0, B=0.5)
    r = e_split(v, np.zeros(v.shape, np.uint8), den)
    ci = split_ci(*r["halves"], den, n_boot=200)
    good = all(r["env"][k] < 0.1 for k in ("sd", "low", "mid", "high")) and r["env"]["axial"] < 0.05
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] E_split {dict((k, round(x, 3)) for k, x in r['env'].items())}")
    print(f"         95% CI {dict((k, [round(x, 3) for x in c]) for k, c in ci.items())}")
    print("[3] a field whose halves differ in amplitude by 1.5x is detected")
    w = v.copy(); w[16:] *= 1.5
    r2 = e_split(w, np.zeros(w.shape, np.uint8), den)      # zero labels -> ties -> z split
    good = abs(r2["env"]["sd"] - np.log2(1.5)) < 0.05
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] sd gap {r2['env']['sd']:.3f} vs log2(1.5) {np.log2(1.5):.3f}")
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":                                                # pragma: no cover
    raise SystemExit(_selftest())
