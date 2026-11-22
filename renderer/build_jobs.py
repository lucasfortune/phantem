"""The tuner's BUILD and SCORE buttons as background jobs that call the same command lines as the terminal, with the step list
the status row shows (prepare_jobs.Job).
    python build_jobs.py <volume> --tag TAG --config PATH        build: clean, three empirical seeds, review panel
    python build_jobs.py <volume> --tag TAG --score              score: the criteria on that build (score_criteria --only TAG)
BUILD: (1) the clean. cryo-ET: `build_clean.py <vol> --calib none --no-texture --tag TAG --config CFG` (the tuned config through the
wedge and the transfer the config carries, PSF 0). FIB-SEM: `compose_fibsem.py <vol> --tuner-config CFG --tag TAG` (the chain's
base stack + the config's structure, what the preview shows). (2) the noise: `noise_arms.py <vol> --cleans TAG --arms emp --seed 0,1,2`
(the floor-matched empirical field, three seeds). (3) the panel: `review_panel.py <clean> TAG <vol>`.
SCORE: `score_criteria.py <vol> --only TAG`, then the record's numbers for the tag (CNN / spectral AUC at 32 px, CNN 32 and 16 px in the
interior class, spectral 16 px, LoG ratios, z-correlation, histogram skew) next to the volume's ceilings.
Outputs (under data/results): stacks/<vol>/TAG_clean.tif, TAG__emp[_s1,_s2]_noisy.tif, panels/review_TAG_<vol>.png,
eval_<vol>.json (the tag's arms), job_build_<vol>.json / job_score_<vol>.json (the step lists).
"""
import json, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR                                                      # noqa: E402
from prepare_jobs import Job                                                # noqa: E402
OUT = PATHS.RESULTS; STK = OUT / "stacks"; PY = sys.executable
JOBS = {}; _LOCK = threading.Lock()
TAG_OK = __import__("re").compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")


def _run(st, args, cwd, keep=12, done_marker=None):
    """run a command line, keep its last lines on the step, fail on a non-zero exit"""
    st["lines"] = []; st["cmd"] = " ".join(str(a) for a in args[1:])
    proc = subprocess.Popen([str(a) for a in args], cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            st["lines"] = (st["lines"] + [line])[-keep:]
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"exit {proc.returncode}: " + (st["lines"][-1] if st["lines"] else "no output"))
    return st["lines"]


def build_plan(tag, config):
    def plan(job):
        vol, s = job.vol, job.s; cryo = job.modality == "cryoet"; out = STK / vol / f"{tag}_clean.tif"
        st_c = job.step("clean", "clean volume", ("the configuration rendered and passed through the wedge filter and the transfer" if cryo else
                                               "the output of the chain plus the declared structures of the configuration (object populations, membranes, texture fields)"),
                        "calib none, no renderer texture" if cryo else "halo 2 px")
        st_n = job.step("noise", "three noise realizations", "the noise field added to the clean volume, three realizations", "seeds 0, 1, 2")
        st_p = job.step("panel", "review panel", "four slices of the window, each as real, clean, noisy and classes", "4 slices")

        def f_clean(st):
            if cryo:
                _run(st, [PY, HERE / "build_clean.py", vol, "--calib", "none", "--no-texture", "--tag", tag, "--config", config], HERE)
            else:
                _run(st, [PY, HERE / "compose_fibsem.py", vol, "--tuner-config", config, "--tag", tag], HERE)
            if not out.exists():
                raise RuntimeError(f"{out.name} not written")
            st["source"] = "built"; return f"{out.name} written ({out.stat().st_size / 1e6:.0f} MB)"
        job.do(st_c, f_clean)

        def f_noise(st):
            _run(st, [PY, HERE / "noise_arms.py", vol, "--cleans", tag, "--arms", "emp", "--seed", "0,1,2"], HERE)
            got = [p.name for p in sorted((STK / vol).glob(f"{tag}__emp*_noisy.tif"))]
            if len(got) < 3:
                raise RuntimeError(f"expected three noisy stacks, found {got}")
            st["source"] = "built"; return ", ".join(got)
        job.do(st_n, f_noise)

        def f_panel(st):
            _run(st, [PY, HERE / "review_panel.py", out, tag, vol], HERE)
            png = OUT / "panels" / f"review_{tag}_{vol}.png"
            if not png.exists():
                raise RuntimeError("panel not written")
            st["source"] = "built"; st["data"] = str(png); return png.name
        job.do(st_p, f_panel)
        job.result = dict(kind="build", tag=tag, config=str(config), clean=str(out), noisy=[str(p) for p in sorted((STK / vol).glob(f"{tag}__emp*_noisy.tif"))], panel=st_p["data"])
    return plan


def criteria_of(vol, tag):
    """the tag's criteria from results/eval_<vol>.json: the emp arms pooled over seeds, next to the ceilings"""
    f = OUT / f"eval_{vol}.json"
    if not f.exists():
        return None
    d = json.load(open(f)); arms = d.get("arms") or {}
    rows = [v for k, v in arms.items() if k == f"{tag}__emp" or k.startswith(f"{tag}__emp_s")]
    if not rows:
        return None
    import numpy as np
    def g(p, m):
        v = [r[p][m]["mean"] for r in rows if r.get(p) and r[p].get(m)]
        return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (None, None, 0)
    def det(key):
        v = [r["detector_ratio"][key]["k4"] for r in rows if r.get("detector_ratio") and r["detector_ratio"].get(key)]
        return float(np.mean(v)) if v else None
    def zc(i):
        v = [r["zcorr"]["low"]["r"][i] for r in rows if r.get("zcorr") and r["zcorr"].get("low")]
        return float(np.mean(v)) if v else None
    sk = [r["hist"]["skew"] for r in rows if r.get("hist")]
    ce = d.get("ceilings") or {}; zr = d.get("zcorr_real") or {}; hr = d.get("hist_real") or {}
    cols = [("CNN, whole window, 32 px", g("p32", "cnn"), (ce.get("p32") or {}).get("real_left_vs_right", {}).get("cnn")),
            ("spectrum-only, whole window, 32 px", g("p32", "spectral"), (ce.get("p32") or {}).get("real_left_vs_right", {}).get("spectral")),
            ("CNN, interior class, 32 px", g("p32_interior", "cnn"), (ce.get("p32_interior") or {}).get("real_left_vs_right", {}).get("cnn")),
            ("CNN, interior class, 16 px", g("p16_interior", "cnn"), (ce.get("p16_interior") or {}).get("real_left_vs_right", {}).get("cnn")),
            ("spectrum-only, interior class, 16 px", g("p16_interior", "spectral"), (ce.get("p16_interior") or {}).get("real_left_vs_right", {}).get("spectral"))]
    zlow = zr.get("low", {}).get("r") if isinstance(zr.get("low"), dict) else None
    return dict(tag=tag, n=len(rows), interior_class=d.get("interior_class"),
                criteria=[dict(name=n, mean=v[0], sd=v[1], n=v[2], ceiling=c) for n, v, c in cols],
                log_ratio=dict(small=det("log_sigma2"), large=det("log_sigma4")), zcorr=dict(lag1=zc(0), lag4=zc(3), real_lag1=(zlow[0] if zlow else None), real_lag4=(zlow[3] if zlow and len(zlow) > 3 else None)),
                hist=dict(skew=(float(np.mean(sk)) if sk else None), real_skew=hr.get("skew")))


def score_plan(tag):
    def plan(job):
        vol = job.vol
        st = job.step("eval", "discriminators", "the CNN and the spectrum-only discriminator, real window against synthetic volume, over the window at 32 px and in the interior class at 32 and 16 px, three training runs each; the spot counts; the texture statistics; next to the ceiling (left half of the real window against the right half). An AUC of 0.5 means the two cannot be told apart", "3 training runs; 5 to 15 minutes")
        def f(st):
            if not (STK / vol / f"{tag}__emp_noisy.tif").exists():
                raise RuntimeError(f"no noisy stacks for {tag}: build first")
            _run(st, [PY, HERE / "score_criteria.py", vol, "--only", tag], HERE, keep=6)
            c = criteria_of(vol, tag)
            if c is None:
                raise RuntimeError("no criteria recorded for the tag")
            st["source"] = "scored"; st["data"] = c
            return "; ".join(f"{x['name']} {x['mean']:.3f}" + (f" (ceiling {x['ceiling']:.3f})" if x.get("ceiling") is not None else "") for x in c["criteria"] if x["mean"] is not None)
        job.do(st, f)
        job.result = dict(kind="score", tag=tag, criteria=st["data"])
    return plan


def start(vol, kind, tag, config=None):
    assert kind in ("build", "score"), kind
    if not TAG_OK.match(tag or ""):
        raise ValueError("tag must match [A-Za-z0-9][A-Za-z0-9._-]{0,31}")
    with _LOCK:
        j = JOBS.get((vol, kind))
        if j is not None and j.state in ("queued", "running"):
            return j
        j = Job(vol, plan=(build_plan(tag, config) if kind == "build" else score_plan(tag)), kind=kind)
        JOBS[(vol, kind)] = j
    return j.start()


def snapshot(vol, kind):
    with _LOCK:
        j = JOBS.get((vol, kind))
    if j is not None:
        return j.snapshot()
    rec = OUT / f"job_{kind}_{vol}.json"
    if rec.exists():
        d = json.load(open(rec)); d["from_record"] = True; return d
    return None


def builds_of(vol):
    """the tags built for a volume: clean, noisy seeds, panel, scored or not, and the scores (`criteria_of`) of a scored tag"""
    out = []
    ev = OUT / f"eval_{vol}.json"; arms = (json.load(open(ev)).get("arms") or {}) if ev.exists() else {}
    for p in sorted((STK / vol).glob("*_clean.tif"), key=lambda q: q.stat().st_mtime, reverse=True):
        tag = p.name[:-len("_clean.tif")]
        if tag.endswith(("_binary", "_discrete", "_nowedge")) or tag in ("discrete", "flat") or tag.startswith(("r0", "r1", "s0", "s1", "s17", "r17")):
            continue
        noisy = len(list((STK / vol).glob(f"{tag}__emp*_noisy.tif")))
        out.append(dict(tag=tag, clean=str(p), noisy_seeds=noisy, panel=(str(OUT / "panels" / f"review_{tag}_{vol}.png") if (OUT / "panels" / f"review_{tag}_{vol}.png").exists() else None),
                        scored=any(k == f"{tag}__emp" or k.startswith(f"{tag}__emp_s") for k in arms), criteria=criteria_of(vol, tag), config=(str(STK / vol / f"{tag}_config.json") if (STK / vol / f"{tag}_config.json").exists() else None),
                        modified=time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]; vol = [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] not in ("--tag", "--config")][0]
    tag = a[a.index("--tag") + 1]
    j = Job(vol, plan=(score_plan(tag) if "--score" in a else build_plan(tag, a[a.index("--config") + 1])), kind=("score" if "--score" in a else "build")); j.run()
    for st in j.steps:
        print(f"  {st['status']:7s} {st['name']:24s} [{st['seconds']}s] {st['result']}")
    print(j.state, j.error or "", f"[{j.snapshot()['seconds']}s]")
