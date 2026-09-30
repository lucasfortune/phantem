"""Run-6 held-out part C (RUN6_PLAN §5.4): quality-ranking transfer, real halves vs half-dose arms.

    python partc.py <volume> --arms pair white v1 swap_in swap_x emp [--seeds 0 1 2]
                    [--stacks DIR] [--denoisers median3 gauss1 nlm bm3d] [--n-boot 1000] --out FILE
    python partc.py --selftest     # 10456, pair + white at the frozen seed == run5_partC_results.json

Real side:  each denoiser applied to half A; quality = PSNR(denoised A, B) and FSC-AUC(denoised A, B)
            (Noise2Noise argument, as run 5).
Synth side: the same denoisers applied to each half-dose arm (`arms.py <vol> ... --half-dose`);
            quality = PSNR and FSC-AUC against that arm's exact clean render.
PSNR and FSC-AUC are run5_partC_rank's functions, unchanged (PSNR range = the reference volume's).
Uncertainty: tile bootstrap, 4 x 4 in-plane tiles (np.array_split, every voxel used), 1000
resamples, seed 0. One index matrix per side, shared by all denoisers, so pairwise PSNR differences
are paired; the reference range stays fixed at the full-volume value. Arms with several seeds:
per-seed scores are stored, and the arm's score is the seed-mean (CI = bootstrap of the seed-mean,
same tile indices for every seed). FSC-AUC is reported as before, without a CI.
Ranking statistics (tau with the tie rule, exact permutation p, pooled test) are in stats.py
(`python stats.py tau <this output> ...`).

`score_denoised()` is importable so the workstation ML part scores its networks identically;
its per-seed scores (with bootstrap draws, `score_to_json`) are merged with `--ml FILE ...`, so
classical and ML denoisers share one ranking and one set of paired differences.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "workstation_package")); sys.path.insert(0, str(ROOT / "renderer_code"))
sys.path.insert(0, str(ROOT / "held_out_stack")); sys.path.insert(0, str(HERE))
import ws_t1                                                              # noqa: E402
from run5_partC_rank import psnr, fsc_auc                                 # noqa: E402
import volumes as VR                                                      # noqa: E402
from arms import expand                                                   # noqa: E402

DEN = dict(ws_t1.DEN)
if ws_t1.HAVE_BM3D:
    DEN["bm3d"] = ws_t1.den_bm3d
NT = 4


def load_halves(spec):
    """Real half A / half B on the frozen window. Run-5 layout: margin-padded MRC windows +
    windows_meta.json + the frozen origin; otherwise files already cut to the window."""
    h = spec["halves"]
    if h is None:
        raise SystemExit("no real halves registered for this volume yet (part B)")
    shape = spec["shape"]
    if "meta" in h:
        import mrcfile
        meta = json.load(open(h["meta"]))
        (z0, _), (y0, _), (x0, _) = meta["work_win"]
        oz, oy, ox = (o - s for o, s in zip(h["frozen_origin"], (z0, y0, x0)))
        def rd(p):
            with mrcfile.open(str(p), permissive=True) as m:
                v = np.asarray(m.data, np.float32)
            return v[oz:oz + shape[0], oy:oy + shape[1], ox:ox + shape[2]]
    else:
        def rd(p):
            return tifffile.imread(p).astype(np.float32)
    a, b = rd(h["a"]), rd(h["b"])
    assert a.shape == b.shape == tuple(shape), (a.shape, b.shape, shape)
    return a, b


def tile_sse(ref, x):
    """Per-tile (sum of squared error, voxel count), 4 x 4 in-plane tiles over the full depth."""
    se = (np.asarray(ref, np.float64) - np.asarray(x, np.float64)) ** 2
    out = []
    for ys in np.array_split(np.arange(se.shape[1]), NT):
        for xs in np.array_split(np.arange(se.shape[2]), NT):
            t = se[:, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
            out.append((t.sum(), t.size))
    return np.array(out)


def boot_index(n_boot, seed=0):
    return np.random.default_rng(seed).integers(0, NT * NT, (n_boot, NT * NT))


def psnr_from_tiles(tiles, rng_ref, idx):
    """PSNR per bootstrap draw (idx: n_boot x 16) with the reference range held fixed."""
    s = tiles[idx]
    mse = s[..., 0].sum(-1) / s[..., 1].sum(-1)
    return 10 * np.log10(rng_ref * rng_ref / np.maximum(mse, 1e-12))


def score_denoised(ref, denoised, idx):
    """PSNR (point + bootstrap draws) and FSC-AUC of one denoised volume against its reference."""
    rng_ref = float(ref.max() - ref.min())
    draws = psnr_from_tiles(tile_sse(ref, denoised), rng_ref, idx)
    return dict(psnr=dict(point=float(psnr(ref, denoised))), fsc_auc=dict(point=float(fsc_auc(denoised, ref))),
                _draws=draws)


def score_to_json(sc):
    return dict(psnr=sc["psnr"], fsc_auc=sc["fsc_auc"], draws=[float(x) for x in sc["_draws"]])


def score_from_json(d):
    return dict(psnr=d["psnr"], fsc_auc=d["fsc_auc"], _draws=np.asarray(d["draws"], float))


def _ci(d):
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def finalize(side_scores):
    """side_scores: {dn: [score_denoised(...) per seed]} -> {dn: {psnr: {point, ci, seeds}, ...}}
    plus paired pairwise PSNR differences."""
    out, draws = {}, {}
    for dn, runs in side_scores.items():
        d = np.mean([r["_draws"] for r in runs], axis=0)
        draws[dn] = d
        out[dn] = dict(psnr=dict(point=float(np.mean([r["psnr"]["point"] for r in runs])), ci=_ci(d),
                                 seeds=[r["psnr"]["point"] for r in runs]),
                       fsc_auc=dict(point=float(np.mean([r["fsc_auc"]["point"] for r in runs])),
                                    seeds=[r["fsc_auc"]["point"] for r in runs]))
    diffs = {}
    for a, b in itertools.combinations(sorted(side_scores), 2):
        diffs[f"{a}-{b}"] = dict(point=out[a]["psnr"]["point"] - out[b]["psnr"]["point"],
                                 ci=_ci(draws[a] - draws[b]))
    return out, diffs


def run(vol, arms, seeds, stacks, denoisers, n_boot=1000, halves=None, ml=()):
    """ml: paths of workstation ML score files {"volume", "n_boot", "real": {dn: [score...]},
    "synth": {arm: {dn: [score...]}}} (scores as score_to_json, same n_boot and tile indices)."""
    spec = VR.spec(vol)
    half_a, half_b = halves if halves is not None else load_halves(spec)
    idx = boot_index(n_boot)
    arms = expand(vol, arms)
    res = dict(volume=vol, denoisers=list(denoisers), arms=arms, seeds=seeds, n_boot=n_boot, tiles=f"{NT}x{NT}",
               half_dose_sd=spec["half_dose_sd"], real=None, real_diffs=None, synth={}, synth_diffs={})
    real = {}
    for dn in denoisers:
        t0 = time.time()
        real[dn] = [score_denoised(half_b, DEN[dn](half_a), idx)]
        print(f"{vol} real {dn} ({time.time() - t0:.0f}s)", flush=True)
    mls = [json.load(open(p)) for p in ml]
    for m in mls:
        assert m["volume"] == vol and m["n_boot"] == n_boot, (m["volume"], m["n_boot"])
        for dn, runs in m["real"].items():
            real[dn] = [score_from_json(r) for r in runs]
    res["denoisers"] = list(real)
    res["real"], res["real_diffs"] = finalize(real)
    d = Path(stacks) / f"{vol}_hd"
    for arm in arms:
        side = {dn: [] for dn in denoisers}
        for sd in seeds:
            tag = arm if sd is None else f"{arm}_s{sd}"
            noisy = tifffile.imread(d / f"{tag}_noisy.tif").astype(np.float32)
            clean = tifffile.imread(d / f"{tag}_clean.tif").astype(np.float32)
            for dn in denoisers:
                side[dn].append(score_denoised(clean, DEN[dn](noisy), idx))
        for m in mls:
            for dn, runs in m["synth"].get(arm, {}).items():
                side[dn] = [score_from_json(r) for r in runs]
        res["synth"][arm], res["synth_diffs"][arm] = finalize(side)
        print(f"{vol} {arm}: {len(seeds)} seed(s) scored", flush=True)
    return res


# =============================================================================================
def _selftest(stacks):                                                    # pragma: no cover
    """Run 5 reproduction: arms.py 10456 pair white --half-dose (seed = frozen) must already be in
    `stacks`. Scores must equal run5_partC_results.json; the CI must bracket the point."""
    ref = json.load(open(ROOT / "held_out_stack" / "run5_partC_results.json"))["scores"]
    dns = [d for d in ("median3", "gauss1", "nlm", "bm3d") if d in DEN]
    r = run("10456", ["pair", "white"], [None], stacks, dns, n_boot=200)
    ok = True
    for dn in dns:
        tol = 2e-3 if dn in ("nlm", "bm3d") else 1e-9   # library nondeterminism, as run 6a
        for side, got in (("real", r["real"][dn]), ("pair", r["synth"]["pair"][dn]),
                          ("white", r["synth"]["white"][dn])):
            for m in ("psnr", "fsc_auc"):
                g, w = got[m]["point"], ref[dn][side][m]
                good = abs(g - w) <= tol * (1 if m == "psnr" else 0.01)
                ok &= good
                if not good:
                    print(f"  [FAIL] {dn} {side} {m}: {g} vs run 5 {w}")
            lo, hi = got["psnr"]["ci"]
            good = lo <= got["psnr"]["point"] <= hi
            ok &= good
            if not good:
                print(f"  [FAIL] {dn} {side} CI {lo, hi} does not bracket {got['psnr']['point']}")
    print(f"  [{'PASS' if ok else 'FAIL'}] {len(dns)} denoisers x 3 sides x 2 measures reproduce run 5; "
          f"CIs bracket the points")
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("volume", nargs="?")
    ap.add_argument("--arms", nargs="+", default=["pair", "white", "v1", "swap_in", "swap_x", "emp"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[])
    ap.add_argument("--stacks", default=str(HERE / "stacks"))
    ap.add_argument("--denoisers", nargs="+", default=list(DEN))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out")
    ap.add_argument("--ml", nargs="*", default=[], help="workstation ML score files to merge")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(_selftest(a.stacks))
    res = run(a.volume, a.arms, a.seeds or [None], a.stacks, a.denoisers, a.n_boot, ml=a.ml)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("wrote", a.out)
