"""Run-6 statistics (RUN6_PLAN §5.1, §5.3, §5.4).

    python stats.py                        # self-test (reproduces the earlier re-analysis of the run-2 / run-5 statistics)
    python stats.py t3   <t1 JSONs ...> --arm pair --controls white v1 swap_in emp [--out F]
    python stats.py t1   <t1 JSONs ...> [--out F]
    python stats.py tau  <partc JSONs ...> [--out F]

T3, ranking transfer on the development volumes (§5.3)
  A "ranking" is one (volume, residual statistic): the denoiser panel ordered by that statistic on
  the real stack and on an arm. 6 volumes x 5 statistics = 30 rankings.
  - per-ranking Kendall tau-b (scipy) and concordant / discordant / tied pair counts; a pair
    counts as concordant only if both sides order it strictly the same way (ties are not
    concordant, as in analysis_ranking.py);
  - Wilcoxon signed-rank, arm vs each control, one-sided (arm > control), paired over rankings on
    the per-ranking concordant count (zero differences dropped, scipy default);
  - sign test over the same rankings (one-sided, ties dropped);
  - volume-level exact sign test: per volume, total concordant pairs arm vs control (n = 6,
    one-sided, ties dropped);
  - bootstrap over volumes (10 000 resamples, seed 0): pooled concordance rate of arm, control and
    their difference, 95 % percentile CI.
  Seeds: an arm's statistic per denoiser is the mean over the seeds given (`--seeds`; default
  0 1 2, the seeds every arm has; PAIR's seeds 3-5 are T1-only), so every compared side averages
  the same number of realisations.

T1 summary (§5.1), per arm and envelope
  - full passes: per cell (volume x denoiser) the fraction of seeds that pass, and the number of
    cells passing in at least half of the seeds;
  - per-criterion pass counts (amp, low, mid, high, axial) and in-plane-only passes, same rule;
  - no-power flags: a (cell, criterion) is flagged when the seed-median WHITE gap lies inside that
    criterion's threshold; pass rates are recomputed with flagged criteria treated as passed
    (i.e. excluded from the decision).

Held-out tau (§5.4)
  - tau with the pre-registered tie rule (|delta| < tie on either side = tie, excluded), exactly
    as run5_partC_rank.concordance;
  - exact permutation p: the synthetic-side scores are permuted over denoisers (all n!
    orderings), one-sided P(tau_perm >= tau_obs);
  - pooled stratified permutation over held-out volumes: statistic S = sum over volumes of
    (agree - disagree); its exact null is the convolution of the per-volume permutation nulls
    (permutations independent within volumes). Pooled tau = S / sum(agree + disagree) is reported
    alongside, descriptively.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats as SS

HERE = Path(__file__).resolve().parent
STATS = ("sd", "low", "mid", "high", "zr1")
CRIT = ("sd", "low", "mid", "high", "axial")
TIE_PSNR, TIE_FSC = 0.1, 0.005


def split_tag(tag):
    """'abl_short_s2' -> ('abl_short', 2); 'pair' -> ('pair', None)."""
    m = re.match(r"^(.*)_s(\d+)$", tag)
    return (m.group(1), int(m.group(2))) if m else (tag, None)


# ============================================================ T3 (development volumes)
def pair_counts(x, y):
    c = d = t = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        p = (x[i] - x[j]) * (y[i] - y[j])
        c += p > 0; d += p < 0; t += p == 0
    return int(c), int(d), int(t)


def _ml_as_t1(r):
    """ws6_ml.py output -> t1_run6 layout: one denoiser per variant; its statistics are the mean
    over training seeds (real side and each arm's seed-0 render)."""
    out = dict(volume=r["volume"], denoisers={})
    by = {}
    for key, c in r["cells"].items():
        by.setdefault(split_tag(key)[0], []).append(c["t1"])
    for variant, rows in by.items():
        arms = {}
        for tag in rows[0]["arms"]:
            arms[tag] = dict(stats={k: float(np.mean([x["arms"][tag]["stats"][k] for x in rows])) for k in STATS})
        out["denoisers"][variant] = dict(real={k: float(np.mean([x["real"][k] for x in rows])) for k in STATS},
                                         arms=arms)
    return out


def table_from_t1(paths, arms, seeds=None):
    """{vol: {dn: {side: stats}}} from t1_run6 JSONs; side 'real' plus each arm (seed-mean).
    Several JSONs per volume (e.g. classical laptop + ML workstation) merge by denoiser; ws6_ml.py
    outputs are recognised and adapted (`_ml_as_t1`)."""
    tab = {}
    for p in paths:
        r = json.load(open(p))
        if "cells" in r:
            r = _ml_as_t1(r)
        vt = tab.setdefault(r["volume"], {})
        for dn, row in r["denoisers"].items():
            e = vt.setdefault(dn, {"real": row["real"]})
            for arm in arms:
                tags = [t for t in row["arms"] if split_tag(t)[0] == arm
                        and (seeds is None or split_tag(t)[1] is None or split_tag(t)[1] in seeds)]
                if tags:
                    e[arm] = {k: float(np.mean([row["arms"][t]["stats"][k] for t in tags]))
                              for k in STATS}
    return tab


def rankings(tab, side):
    """[(vol, stat, real_vector, side_vector)] over the denoisers present on both sides."""
    out = []
    for v, vt in tab.items():
        dns = [dn for dn in vt if side in vt[dn]]
        for st in STATS:
            out.append((v, st, [vt[dn]["real"][st] for dn in dns], [vt[dn][side][st] for dn in dns]))
    return out


def t3(tab, arm, control, n_boot=10000, seed=0):
    ra, rc = rankings(tab, arm), rankings(tab, control)
    assert [r[:2] for r in ra] == [r[:2] for r in rc], "arm and control must cover the same rankings"
    per = []
    for (v, st, x, ya), (_, _, _, yc) in zip(ra, rc):
        ca, da, ta = pair_counts(x, ya)
        cc, dc, tc = pair_counts(x, yc)
        per.append(dict(volume=v, stat=st, n_den=len(x),
                        tau_arm=float(SS.kendalltau(x, ya).statistic),
                        tau_ctrl=float(SS.kendalltau(x, yc).statistic),
                        conc_arm=ca, disc_arm=da, tied_arm=ta, conc_ctrl=cc, disc_ctrl=dc, tied_ctrl=tc))
    a = np.array([p["conc_arm"] for p in per]); c = np.array([p["conc_ctrl"] for p in per])
    diff = a - c
    wil = (SS.wilcoxon(a, c, alternative="greater").pvalue if np.any(diff) else 1.0)
    npos, nneg = int((diff > 0).sum()), int((diff < 0).sum())
    sign_p = SS.binomtest(npos, npos + nneg, alternative="greater").pvalue if npos + nneg else 1.0
    vols = list(dict.fromkeys(p["volume"] for p in per))
    tot = {v: [sum(p[k] for p in per if p["volume"] == v) for k in ("conc_arm", "conc_ctrl")]
           + [sum(p["conc_arm"] + p["disc_arm"] + p["tied_arm"] for p in per if p["volume"] == v)]
           for v in vols}
    vpos = sum(t[0] > t[1] for t in tot.values()); vneg = sum(t[0] < t[1] for t in tot.values())
    vol_p = SS.binomtest(vpos, vpos + vneg, alternative="greater").pvalue if vpos + vneg else 1.0
    rng = np.random.default_rng(seed)
    T = np.array([tot[v] for v in vols], float)
    draws = []
    for _ in range(n_boot):
        s = T[rng.integers(0, len(vols), len(vols))].sum(0)
        draws.append((s[0] / s[2], s[1] / s[2], (s[0] - s[1]) / s[2]))
    ci = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    n_pairs = int(T[:, 2].sum())
    return dict(arm=arm, control=control, n_rankings=len(per), volumes=vols, per_ranking=per,
                mean_tau_arm=float(np.nanmean([p["tau_arm"] for p in per])),
                mean_tau_ctrl=float(np.nanmean([p["tau_ctrl"] for p in per])),
                concordant_arm=int(a.sum()), concordant_ctrl=int(c.sum()), n_pairs=n_pairs,
                wilcoxon_p=float(wil), sign_test=dict(pos=npos, neg=nneg, ties=int(len(diff) - npos - nneg),
                                                      p=float(sign_p)),
                volume_sign_test=dict(favour_arm=int(vpos), favour_ctrl=int(vneg), p=float(vol_p),
                                      per_volume={v: t[:2] for v, t in tot.items()}),
                bootstrap=dict(n=n_boot, rate_arm=ci[:, 0].tolist(), rate_ctrl=ci[:, 1].tolist(),
                               diff=ci[:, 2].tolist()))


# ============================================================ T1 summary
def _crit_ok(g, env):
    return dict(sd=g["sd"] <= 0.2, low=g["low"] <= max(2 * env["low"], 0.2),
                mid=g["mid"] <= max(2 * env["mid"], 0.2), high=g["high"] <= max(2 * env["high"], 0.2),
                axial=g["axial"] <= max(0.05, env["axial"]))


def _t1_cells(paths):
    """{(vol, dn): {arm: [(gaps, envs), ...]}}, one entry per realisation, merged across files.
    A cell's arms may come from several files (the laptop driver writes PAIR and the other arms
    separately), so the WHITE reference is looked up per cell, not per file. ws6_ml.py outputs
    contribute one realisation per training seed, each with its own real-trained model's envelopes."""
    cells = {}
    for p in paths:
        r = json.load(open(p))
        if "cells" in r:
            rows = [(split_tag(k)[0], c["t1"]) for k, c in r["cells"].items()]
        else:
            rows = list(r["denoisers"].items())
        for dn, row in rows:
            c = cells.setdefault((r["volume"], dn), {})
            for tag, a in row["arms"].items():
                c.setdefault(split_tag(tag)[0], []).append((a["gaps"], row["env"]))
    return cells


def t1_summary(paths, white="white"):
    """Per arm x envelope counts over all (volume, denoiser) cells in the given t1 JSONs.
    Where a cell's realisations carry different envelopes (ML training seeds), the no-power flag
    compares the seed-median WHITE gap with the seed-median envelope."""
    out = {}
    for (vol, dn), by_arm in _t1_cells(paths).items():
        envks = next(iter(by_arm.values()))[0][1].keys()
        for envk in envks:
            wflags = {}
            if white in by_arm:
                wg = {k: float(np.median([g[k] for g, _ in by_arm[white]])) for k in CRIT}
                we = {k: float(np.median([e[envk][k] for _, e in by_arm[white]])) for k in CRIT}
                wflags = {k: bool(v) for k, v in _crit_ok(wg, we).items()}
            for arm, runs in by_arm.items():
                o = out.setdefault(arm, {}).setdefault(envk, dict(
                    cells=0, full_majority=0, full_frac_sum=0.0, inplane_majority=0,
                    crit_majority=Counter(), nopower_flags=Counter(), full_majority_excl_nopower=0,
                    failing_cells=[]))
                oks = [_crit_ok(g, e[envk]) for g, e in runs]
                full = [all(x.values()) for x in oks]
                inpl = [all(x[k] for k in ("sd", "low", "mid", "high")) for x in oks]
                excl = [all(x[k] or wflags.get(k, False) for k in CRIT) for x in oks]
                maj = lambda xs: sum(xs) >= len(xs) / 2
                o["cells"] += 1
                o["full_frac_sum"] += float(np.mean(full))
                o["full_majority"] += maj(full)
                o["inplane_majority"] += maj(inpl)
                o["full_majority_excl_nopower"] += maj(excl)
                for k in CRIT:
                    o["crit_majority"][k] += maj([x[k] for x in oks])
                    o["nopower_flags"][k] += wflags.get(k, False)
                if not maj(full):
                    o["failing_cells"].append(f"{vol}/{dn}")
    for arm in out.values():
        for o in arm.values():
            o["crit_majority"] = dict(o["crit_majority"]); o["nopower_flags"] = dict(o["nopower_flags"])
    return out


# ============================================================ held-out tau (quality ranking)
def tie_counts(sr, ss, tie):
    """run5_partC_rank.concordance, verbatim logic; sr, ss: equal-length score vectors."""
    agree = disagree = ties = 0
    for i, j in itertools.combinations(range(len(sr)), 2):
        dr, ds = sr[i] - sr[j], ss[i] - ss[j]
        if abs(dr) < tie or abs(ds) < tie:
            ties += 1
        elif (dr > 0) == (ds > 0):
            agree += 1
        else:
            disagree += 1
    return agree, disagree, ties


def tie_tau(sr, ss, tie):
    a, d, t = tie_counts(sr, ss, tie)
    return dict(agree=a, disagree=d, ties_excluded=t, kendall_tau=(a - d) / (a + d) if a + d else 0.0)


def perm_null(sr, ss, tie):
    """All n! orderings of the synthetic scores: list of (agree - disagree, agree + disagree)."""
    ss = list(ss)
    return [(a - d, a + d) for a, d, _ in
            (tie_counts(sr, [ss[i] for i in perm], tie) for perm in itertools.permutations(range(len(ss))))]


def exact_perm_p(sr, ss, tie):
    obs = tie_tau(sr, ss, tie)["kendall_tau"]
    taus = np.array([s / n if n else 0.0 for s, n in perm_null(sr, ss, tie)])
    return float(np.mean(taus >= obs - 1e-12)), len(taus)


def pooled_perm_p(items, tie):
    """items: [(real_scores, synth_scores)] per held-out volume. Exact stratified null of
    S = sum(agree - disagree) by convolution of the per-volume nulls."""
    dist = Counter({0: 1.0})
    s_obs = n_obs = 0
    for sr, ss in items:
        a, d, _ = tie_counts(sr, ss, tie)
        s_obs += a - d; n_obs += a + d
        nv = Counter(s for s, _ in perm_null(sr, ss, tie))
        tot = sum(nv.values())
        new = Counter()
        for s1, p1 in dist.items():
            for s2, c2 in nv.items():
                new[s1 + s2] += p1 * c2 / tot
        dist = new
    p = sum(pv for s, pv in dist.items() if s >= s_obs)
    return dict(S=int(s_obs), pooled_tau=s_obs / n_obs if n_obs else 0.0, p=float(p), n_volumes=len(items))


PANEL = ("median3", "gauss1", "nlm", "bm3d", "n2v", "struct_n2v")   # addendum §4.2, as run 5


def heldout_tau(partc_paths, measures=(("psnr", TIE_PSNR), ("fsc_auc", TIE_FSC)), panel=PANEL):
    """partc.py outputs -> per volume x arm x measure: tie-rule tau + exact p; pooled over volumes.
    Only denoisers in `panel` that were scored on both sides of an arm enter its ranking (e.g.
    SWAP-x has no ML scores, so its ranking is the classical 4); `n_den` is reported."""
    res = dict(panel=list(panel), per_volume={}, pooled={})
    runs = [json.load(open(p)) for p in partc_paths]
    arms = sorted(set.intersection(*[set(r["arms"]) for r in runs])) if runs else []

    def dns_of(r, arm):
        return [d for d in panel if d in r["real"] and d in r["synth"][arm]]

    for r in runs:
        pv = res["per_volume"].setdefault(r["volume"], {})
        for m, tie in measures:
            for arm in r["arms"]:
                dns = dns_of(r, arm)
                sr = [r["real"][dn][m]["point"] for dn in dns]
                ss = [r["synth"][arm][dn][m]["point"] for dn in dns]
                t = tie_tau(sr, ss, tie)
                t["p_exact"], t["n_perm"] = exact_perm_p(sr, ss, tie)
                t["n_den"] = len(dns)
                pv.setdefault(arm, {})[m] = t
    for m, tie in measures:
        for arm in arms:
            items = [([r["real"][dn][m]["point"] for dn in dns_of(r, arm)],
                      [r["synth"][arm][dn][m]["point"] for dn in dns_of(r, arm)]) for r in runs]
            res["pooled"].setdefault(arm, {})[m] = pooled_perm_p(items, tie)
    # SWAP-in with several donors: reported individually and as the median (plan §3, X10 / D6)
    for m, _ in measures:
        for vol, pv in res["per_volume"].items():
            t = [pv[a][m]["kendall_tau"] for a in pv if a.startswith("swap_in-")]
            if t:
                pv.setdefault("swap_in_median", {})[m] = dict(kendall_tau=float(np.median(t)), n_donors=len(t))
        t = [res["pooled"][a][m]["pooled_tau"] for a in res["pooled"] if a.startswith("swap_in-")]
        if t:
            res["pooled"].setdefault("swap_in_median", {})[m] = dict(pooled_tau=float(np.median(t)), n_donors=len(t))
    return res


# ============================================================ self-test
def _selftest():                                                          # pragma: no cover
    ok = True

    def chk(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}: {got:.4g} (reference {want:.4g})")

    cache = json.load(open(HERE.parent / "analysis_ranking_stats.json"))
    tab = {v: {dn: {("pair" if s == "noisy" else s): st for s, st in sides.items()}
               for dn, sides in vt.items()} for v, vt in cache.items()}
    print("[1] development T3 on the run-2 ranking cache vs the earlier re-analysis")
    w = t3(tab, "pair", "white")
    chk("pair concordant /180", w["concordant_arm"], 158, 0)
    chk("white concordant /180", w["concordant_ctrl"], 114, 0)
    chk("mean tau pair", w["mean_tau_arm"], 0.756, 0.0005)
    chk("mean tau white", w["mean_tau_ctrl"], 0.267, 0.0005)
    chk("Wilcoxon pair > white", w["wilcoxon_p"], 2.3e-5, 0.05e-5)
    chk("sign test pair > white", w["sign_test"]["p"], 2.9e-6, 0.05e-6)
    chk("sign test + / - / ties", w["sign_test"]["pos"] * 100 + w["sign_test"]["neg"] * 10
        + w["sign_test"]["ties"], 22 * 100 + 1 * 10 + 7, 0)
    chk("volume sign test (6/6)", w["volume_sign_test"]["p"], 1 / 64, 1e-9)
    chk("bootstrap pair rate lo", w["bootstrap"]["rate_arm"][0], 0.84, 0.006)
    chk("bootstrap pair rate hi", w["bootstrap"]["rate_arm"][1], 0.92, 0.006)
    v1 = t3(tab, "pair", "v1ctrl")
    chk("Wilcoxon pair > v1", v1["wilcoxon_p"], 0.097, 0.0005)
    print("[2] held-out tau on run5_partC_results.json vs the earlier re-analysis")
    r5 = json.load(open(HERE.parent / "held_out_stack" / "run5_partC_results.json"))
    dns = list(r5["scores"])
    sr = [r5["scores"][d]["real"]["psnr"] for d in dns]
    for side, tau_ref, p_ref in (("pair", 2 / 3, 0.083), ("white", -0.714, 0.042)):
        ss = [r5["scores"][d][side]["psnr"] for d in dns]
        t = tie_tau(sr, ss, TIE_PSNR)
        ref = r5[f"psnr_real_vs_{side}"]
        chk(f"{side} tau = run 5 file", t["kendall_tau"], ref["kendall_tau"], 1e-12)
        chk(f"{side} tau", t["kendall_tau"], tau_ref, 0.001)
        p, n = exact_perm_p(sr, ss, TIE_PSNR)
        if side == "pair":
            chk("pair exact one-sided p", p, p_ref, 0.0005)
        else:  # white: the reference is the lower tail
            taus = np.array([s / m if m else 0.0 for s, m in perm_null(sr, ss, TIE_PSNR)])
            chk("white exact lower-tail p", float(np.mean(taus <= t["kendall_tau"] + 1e-12)), p_ref, 0.0005)
        chk("permutations", n, 720, 0)
    print("[3] pooled stratified permutation: one volume = the single-volume null; two copies tighter")
    ss = [r5["scores"][d]["pair"]["psnr"] for d in dns]
    one = pooled_perm_p([(sr, ss)], TIE_PSNR)
    p1, _ = exact_perm_p(sr, ss, TIE_PSNR)
    s_null = perm_null(sr, ss, TIE_PSNR)
    p1_S = float(np.mean([s >= one["S"] for s, _ in s_null]))
    chk("pooled(1 vol) p = exact P(S >= S_obs)", one["p"], p1_S, 1e-12)
    two = pooled_perm_p([(sr, ss), (sr, ss)], TIE_PSNR)
    good = two["p"] < one["p"] and abs(two["pooled_tau"] - one["pooled_tau"]) < 1e-12
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] two identical volumes: p {two['p']:.4f} < {one['p']:.4f}, "
          f"pooled tau unchanged {two['pooled_tau']:.3f} (tau-based p for one volume {p1:.4f})")
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":                                                # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["t3", "t1", "tau"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--arm", default="pair")
    ap.add_argument("--controls", nargs="+", default=["white", "v1", "swap_in", "emp"])
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mode is None:
        raise SystemExit(_selftest())
    if a.mode == "t3":
        seeds = a.seeds if a.seeds else [0, 1, 2]
        tab = table_from_t1(a.files, [a.arm] + a.controls, seeds)
        res = {c: t3(tab, a.arm, c) for c in a.controls}
    elif a.mode == "t1":
        res = t1_summary(a.files)
    else:
        res = heldout_tau(a.files)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=float)
        print("wrote", a.out)
