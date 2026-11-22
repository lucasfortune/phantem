"""The branch measurements of a volume as a step list, run in a background thread and polled by the tuner's processing
overlay (tuner_server: POST /api/prepare, GET /api/job).
    python prepare_jobs.py <volume> [--force]        the same steps from the command line (prints each step's result)
Every step carries its name, a one-line explanation, its declared defaults, and the measured result once it completes. A
result that already exists on disk is reused and labelled so (an earlier run); --force / force=True measures again. The steps call the same functions as the command line.
Cryo-ET: tilt axis (typed, or detected from the noise stack), wedge profile + floor scale + empirical field
(pipeline_preview.geometry), class spectra (class_spectra), transfer fit (contrast_transfer.fit), the transfer rule (ON when
the fit explains >= 0.2 of the wedge-only residual), the pre-transfer class levels solved against the
real (pipeline_preview.solve_levels on the central slab, whole plane).
FIB-SEM: the flat base (levels through the PSF), class spectra, the recipe config from the roles (recipe_fibsem.write_config),
the chain (recipe_fibsem.py as a subprocess, its output tailed for progress), the calibrated object populations
the chain wrote into the recipe config (ribosomes, small dots) for the tuner's class controls.
Outputs: the session's session.json (tilt, transfer, transfer_decision, base_stack_out) and config.json (levels, transfer,
populations) updated; data/results/job_prepare_<vol>.json = the step list with results.
"""
import json, subprocess, sys, threading, time, traceback
from pathlib import Path
import numpy as np, tifffile
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL, arms as ARMS                   # noqa: E402
import build_clean as B, class_spectra as CS, pipeline_preview as PP, recipe_fibsem as R, session_registry as SREG   # noqa: E402
OUT = PATHS.RESULTS; STK = OUT / "stacks"; PY = sys.executable
THRESH = 0.2                     # the transfer rule: fraction of the wedge-only residual the transfer explains, ON at >= 0.2
JOBS = {}; _LOCK = threading.Lock()


def _f(x, d=3):
    return "n/a" if x is None else f"{float(x):.{d}f}"


class Job:
    """one preparation run of one volume: the step list, its state, the final result; snapshot() is what the page polls"""
    def __init__(self, vol, force=False, only=None, plan=None, kind="prepare", record=True):
        self.vol, self.force, self.only, self.plan, self.kind, self.record = vol, bool(force), only, plan, kind, record
        self.s = VR.spec(vol); self.modality = self.s["modality"]; self.name = VR.NAME.get(vol, vol)
        self.steps = []; self.state = "queued"; self.error = None; self.result = {}; self.t0 = None; self.t1 = None; self.thread = None

    def step(self, key, name, explain, defaults=""):
        d = dict(key=key, name=name, explain=explain, defaults=defaults, status="pending", result=None, lines=[], seconds=None, progress=None, source=None)
        self.steps.append(d); return d

    def snapshot(self):
        return dict(volume=self.vol, display_name=self.name, modality=self.modality, kind=self.kind, state=self.state, error=self.error, result=self.result,
                    seconds=(None if self.t0 is None else round((self.t1 or time.time()) - self.t0, 1)),
                    steps=[{k: v for k, v in st.items() if k != "fn"} for st in self.steps])

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True); self.thread.start(); return self

    def run(self):
        self.t0 = time.time(); self.state = "running"
        try:
            (self.plan or (prepare_cryoet if self.modality == "cryoet" else prepare_fibsem))(self)
            self.state = "done"
        except BaseException as e:                       # SystemExit from a tool must not kill the thread silently
            self.state = "failed"; self.error = f"{type(e).__name__}: {e}"; print(traceback.format_exc(), flush=True)
        self.t1 = time.time()
        if self.record:
            try:
                json.dump(self.snapshot(), open(OUT / f"job_{self.kind}_{self.vol}.json", "w"), indent=1)
            except Exception as e:
                print(f"job_{self.kind}: record not written: {e!r}", flush=True)

    def do(self, st, fn):
        """run one step; a failure marks the step and stops the job"""
        st["status"] = "running"; t = time.time()
        try:
            st["result"] = fn(st); st["status"] = "done"
        except BaseException as e:
            st["status"] = "failed"; st["result"] = f"{type(e).__name__}: {e}"; raise
        finally:
            st["seconds"] = round(time.time() - t, 1)
        return st["result"]


def _session_json(vol):
    p = VR.SESSION_DIR / vol / "session.json"
    return (p, json.load(open(p))) if p.exists() else (None, None)


def _save_session(vol, d):
    p = VR.SESSION_DIR / vol / "session.json"; json.dump(d, open(p, "w"), indent=1); VR.register_session(p)


def _own_renderer(s, vol):
    src = RL.load_source_from_files(str(s["tomogram"]), str(s["labels"]), float(s["nmpp"]), str(s["crop"]), sid=vol, fit_noise=False)
    r = RL.Renderer(src); r._basis_cache_dir = str(PP.CACHE / "zsum"); return r


# ------------------------------------------------------------------------------------------------------------------------------
# shared steps
# ------------------------------------------------------------------------------------------------------------------------------
def step_class_spectra(job, st):
    rec = CS.OUT / f"class_spectra_{job.vol}.json"
    if rec.exists() and not job.force:
        st["source"] = "found"; return f"found ({rec.name})"
    r = subprocess.run([PY, str(HERE / "class_spectra.py"), job.vol], capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()
    st["lines"] = tail[-6:]
    if r.returncode != 0:
        raise RuntimeError("class_spectra failed: " + (tail[-1] if tail else "no output"))
    st["source"] = "measured"
    return f"measured ({rec.name})"


# ------------------------------------------------------------------------------------------------------------------------------
# cryo-ET branch
# ------------------------------------------------------------------------------------------------------------------------------
def transfer_rule(r2, r2_baseline, thresh=THRESH):
    """the transfer rule: fraction of the wedge-only residual explained by the transfer; ON at >= thresh"""
    frac = None if r2 is None or r2_baseline is None or r2_baseline >= 1 else (float(r2) - float(r2_baseline)) / (1.0 - float(r2_baseline))
    on = bool(frac is not None and frac >= thresh)
    reason = ("fit not available" if frac is None else
              f"explained fraction f = {frac:.2f} ({'>=' if frac >= thresh else '<'} {thresh}): {'applied' if frac >= thresh else 'not applied'}")
    return dict(on=on, fraction=frac, r2=r2, r2_baseline=r2_baseline, threshold=thresh, reason=reason)


def prepare_cryoet(job):
    vol, s = job.vol, job.s
    st_tilt = job.step("tilt", "missing wedge: tilt axis and range", "the tilt axis and the tilt range of the missing wedge: as declared, or measured from the 3-D spectrum of the noise-only crop (the plane that shows the fan identifies the axis)", "apodization 6 deg")
    st_geo = job.step("wedge", "wedge filter and noise field", "the measured angular profile of the wedge (the wedge filter), the noise level of the real window relative to the noise-only crop, measured on the matrix class, and the noise field rescaled to it", "noise band 0.35 to 0.5 cyc/px; seed 0")
    st_spec = job.step("spectra", "class spectra", "the power spectra of patches of every class, in the raw volume and in the render", "patches of 16 and 32 px")
    st_fit = job.step("transfer", "contrast transfer", "the band-pass of the tomogram, fitted at the boundaries of the labeled classes: A (transmission at zero frequency), knee (high-pass) and cutoff (low-pass, read from the power spectrum); the weighted R^2 with the transfer and with the wedge filter alone", "boundary profiles beyond 8 px; cutoff where the power above the noise falls to 0.25 of the noise power")
    st_rule = job.step("rule", "transfer rule", "the transfer is applied when the explained fraction f = 1 - (1 - R^2 with the transfer) / (1 - R^2 with the wedge filter alone) is at least the threshold; the decision can be overridden in the transfer section", f"threshold {THRESH}")
    st_lv = job.step("levels", "class levels", "the class levels solved so that the clean volume reproduces the class means of the raw volume after the wedge filter and the transfer (the measured levels alone come out too flat)", "the central 33 slices, whole plane; regularization 1e-3")
    crop = CS.load_crop(s)

    def f_tilt(st):
        p, d = _session_json(vol)
        if d and d.get("tilt") and (d["tilt"].get("source") != "detected" or not job.force):
            t = d["tilt"]; st["source"] = t.get("source", "session")
            rng = f", range {t['tilt_range'][0]:+.0f} to {t['tilt_range'][1]:+.0f} deg" if t.get("tilt_range") else ""
            rng += " (fan of the declared range in place of the measured profile)" if t.get("source") == "typed" and t.get("tilt_range") else ""
            return f"axis {t['axis']}{rng} ({dict(typed='declared', detected='measured').get(st['source'], st['source'])})"
        t = B.detect_tilt(crop); st["source"] = "detected"
        if d is not None:
            d["tilt"] = t; _save_session(vol, d); job.s = VR.spec(vol)
        fc = t.get("fan_contrast") or {}
        return f"axis {t['axis']} measured (contrast of the fan in plane 1 {_f(fc.get('1'), 2)}, in plane 2 {_f(fc.get('2'), 2)}), range {t['tilt_range'][0]:+.0f} to {t['tilt_range'][1]:+.0f} deg"
    job.do(st_tilt, f_tilt)

    def f_geo(st):
        g = PP.geometry(vol); w = g["wedge"]; st["source"] = "measured"
        return (f"wedge filter: {'fan of the declared range' if w['profile'] == 'synthetic' else 'measured profile'}, axis {w['axis']}, apodization {w['smooth_deg']:.0f} deg; noise amplitude: crop x {g['floor_scale']:.3f}; sd of the noise field {g['emp_sd']:.2f}"
                + (" (cached)" if g["prep_ms"].get("emp_field", 1e9) < 500 else ""))
    job.do(st_geo, f_geo)
    job.do(st_spec, lambda st: step_class_spectra(job, st))

    def f_fit(st):
        rec = OUT / f"transfer_{vol}.json"
        if rec.exists() and not job.force:
            d = json.load(open(rec)); st["source"] = "found"
        else:
            import contrast_transfer as CT
            d = CT.fit(vol); st["source"] = "measured"
        t = d["transfer"]
        st["data"] = dict(A=t["A"], kh_A=t["kh_A"], kc_A=t["kc_A"], nyq_A=t.get("nyq_A"), r2=d["r2"], r2_baseline=d["r2_baseline"], seconds=d.get("seconds"))
        return (f"A {t['A']:.2f}, knee {1 / t['kh_A']:.0f} A, cutoff {1 / t['kc_A']:.0f} A; weighted R^2 {d['r2']:.3f} with the transfer, {d['r2_baseline']:.3f} with the wedge filter alone"
                + (" (found on disk)" if st["source"] == "found" else ""))
    job.do(st_fit, f_fit)

    def f_rule(st):
        fd = st_fit["data"]; rule = transfer_rule(fd["r2"], fd["r2_baseline"])
        params = {k: fd[k] for k in ("A", "kh_A", "kc_A", "nyq_A") if fd.get(k) is not None}
        rule["decided_by"] = "rule"; txt = rule["reason"]
        rule["transfer"] = params; st["data"] = rule; st["source"] = rule["decided_by"]
        p, d = _session_json(vol)
        if d is not None:
            d["transfer"] = params; d["transfer_decision"] = {k: v for k, v in rule.items() if k != "transfer"}; _save_session(vol, d); job.s = VR.spec(vol)
            cfgp = Path(d["config"]); cfg = json.load(open(cfgp)); cfg["transfer"] = dict(params) if rule["on"] else {"off": True}; json.dump(cfg, open(cfgp, "w"), indent=1)
        return txt
    job.do(st_rule, f_rule)

    def f_levels(st):
        rule = st_rule["data"]; cfgp = Path(s["config"]); cfg = json.load(open(cfgp))
        cfg["transfer"] = dict(rule["transfer"]) if rule["on"] else {"off": True}
        r = _own_renderer(s, vol); z = int(r.src.shape[0] // 2)
        out = PP.solve_levels(vol, r, cfg, z, None)
        st["data"] = dict(intensities=out["intensities"], means_target=out["means_target"], means_before=out["means_before"], means_after=out["means_after"], slab=out["slab"], unfitted=out.get("unfitted", {}))
        for k, v in out["intensities"].items():
            if k in cfg["classes"]:
                cfg["classes"][k]["intensity"] = float(v)
        json.dump(cfg, open(cfgp, "w"), indent=1)
        worst = max((abs(out["means_after"][k] - out["means_target"][k]) for k in out["means_target"]), default=0.0); st["source"] = "solved"
        unf = out.get("unfitted") or {}
        return f"{len(out['classes'])} classes solved on slices {out['slab'][0]} to {out['slab'][1]}; class means reproduced within {worst:.2f} grey units, " + ", ".join(f"{k} {v:.1f}" for k, v in list(out["intensities"].items())[:8]) + ("…" if len(out["intensities"]) > 8 else "") + (f"; not solved (no voxels in the inner slices, level = mean of the slices): {', '.join(f'{k} {v:.1f}' for k, v in unf.items())}" if unf else "")
    job.do(st_lv, f_levels)
    job.result = dict(modality="cryoet", tilt=st_tilt["result"], transfer=st_rule["data"], intensities=st_lv["data"]["intensities"], levels=st_lv["data"])


# ------------------------------------------------------------------------------------------------------------------------------
# FIB-SEM branch
# ------------------------------------------------------------------------------------------------------------------------------
def base_stack_out(vol, s=None):
    """the chain's output stack for the preview and the build: BASE_clean.tif of this volume"""
    p = STK / vol / "BASE_clean.tif"
    return p if p.exists() else None


def recipe_config_path(vol):
    return STK / vol / "chain_config.json"


SUMMARY_BANDS = ("low", "mid", "high")


def step_summary(vol, step, tool, classes=None):
    """one line from a tool's record: what the step measured and did (the recipe section and the processing overlay)"""
    f = OUT / f"{ {'texture': 'texture_tool', 'membrane': 'membrane_tool', 'level': 'level_tool', 'ribosome': 'ribosome_tool', 'smalldots': 'smalldots_tool', 'slow': 'slow_tool', 'double': 'double_membrane_tool'}.get(tool, tool + '_tool') }_{step}_{vol}.json"
    if not f.exists():
        return None
    try:
        d = json.load(open(f))
    except Exception:
        return "record unreadable"
    try:
        if tool == "texture":
            if d.get("skipped"):
                return "skipped: no object-free patches (donor rule)"
            if "donor" in d:
                return f"donor {d['donor']} (shape), interior sd real {d['sd_real']:.2f} -> after {d['sd_after']:.2f}"
            re_, af = d["real"], d["after"]
            return "band power after / real " + " / ".join((f"{af[b] / re_[b]:.2f}" if re_[b] > 0.05 else "n/a") for b in SUMMARY_BANDS) + f" (low / mid / high), field sd {d['field_sd']:.2f}"
        if tool == "slow":
            return f"slow field sd {d['field_sd']:.2f} below k {d['kmax']}"
        if tool == "level":
            parts = [f"{c}: {v['shift']:+.1f}" for c, v in d.items() if isinstance(v, dict) and "shift" in v]
            return "level shift (eroded interior mean) " + ", ".join(parts[:10]) + ("…" if len(parts) > 10 else "")
        if tool == "membrane":
            ncls = len(d); npairs = sum(len(v) for v in d.values() if isinstance(v, dict))
            return f"cross-section per thickness bin fitted on {ncls} classes, {npairs} neighbour pairs"
        if tool == "ribosome":
            r, a = d.get("real", {}), d.get("after", {}); best = d.get("best", {}); spec = (d.get("renderer") or {}).get("spec") or {}
            return (f"detections per 1000 voxels real {d.get('per_1000', {}).get('real', 0):.3f} -> after {d.get('per_1000', {}).get('after', 0):.3f}; clusters mu {best.get('mu')} spread {best.get('spread')}; "
                    f"population coverage {spec.get('coverage', 0):.4f}, r {spec.get('r_nm', ['?'])[0]} nm, contrast {spec.get('contrast', 0):.1f}" + (f", cluster frac {spec['cluster_frac']}" if spec.get("cluster_frac") else ""))
        if tool == "smalldots":
            fin = (d.get("renderer") or {}).get("final") or {}; lv = d.get("level") or {}
            return (f"excess ratio after / real A {fin.get('A_ratio', float('nan')):.2f}, B {fin.get('B_ratio', float('nan')):.2f}" + (f"; level by mode shift {lv['shift']:+.1f}" if lv else "")
                    + f"; {len((d.get('renderer') or {}).get('specs') or [])} populations -> config")
        if tool == "double":
            return f"double stretches real {d['fraction']:.2f} -> after {d['after']['fraction']:.2f}, amplitude {d['amplitude']:.2f} -> {d['after']['amplitude']:.2f}, layer sd {d['layer_sd']:.2f}"
    except Exception as e:
        return f"record present ({type(e).__name__})"
    return "done"


def recipe_view(vol):
    """the recipe section's content: every step of the recipe config with its switch, explanation, args, record summary"""
    cp = recipe_config_path(vol)
    if not cp.exists():
        return None
    cfg = json.load(open(cp)); rows = []
    recf = OUT / f"recipe_{vol}_BASE.json"; rec = json.load(open(recf)) if recf.exists() else None
    done = {r["step"]: r for r in (rec or {}).get("steps", [])}
    for r in cfg["recipe"]:
        rows.append(dict(step=r["step"], tool=r["tool"], classes=r.get("classes", []), args=r.get("args", []), enabled=bool(r.get("enabled", True)), explain=r.get("explain", ""),
                         summary=step_summary(vol, r["step"], r["tool"]), ran=(r["step"] in done and not done[r["step"]].get("skipped")), skipped=(done.get(r["step"]) or {}).get("skipped")))
    donors = [dict(step=r["step"], tool="texture", classes=r.get("classes", []), args=r.get("extra", []), enabled=True, explain=f"donor rule: spectrum shape of class {r.get('donor')}, own amplitude", summary=step_summary(vol, r["step"], "texture"), ran=True, donor=True)
              for r in (rec or {}).get("steps", []) if "donor" in r]
    pops = {cl: e.get("objects", []) for cl, e in (cfg.get("classes") or {}).items() if e.get("objects")}
    b = base_stack_out(vol)
    return dict(volume=vol, config=str(cp), base_stack=(str(b) if b else None), roles=cfg.get("roles"), double_membrane=cfg.get("double_membrane", []), steps=rows + donors, populations=pops,
                record=(str(recf) if recf.exists() else None), min_voxels_dots=cfg.get("min_voxels_dots"))


def set_recipe_enabled(vol, enabled):
    """the recipe section's switches: {step: bool} written into the recipe config"""
    cp = recipe_config_path(vol); cfg = json.load(open(cp)); n = 0
    for r in cfg["recipe"]:
        if r["step"] in enabled:
            r["enabled"] = bool(enabled[r["step"]]); n += 1
    json.dump(cfg, open(cp, "w"), indent=1); return n


def prepare_fibsem(job, chain_only=False):
    vol, s = job.vol, job.s
    st_flat = job.step("flat", "base", "the render of the measured class levels alone, blurred with a Gaussian: the chain starts from it", "blur as in the configuration")
    st_spec = job.step("spectra", "class spectra", "the power spectra of patches of every class, in the raw volume and in the render", "patches of 16 and 32 px")
    st_cfg = job.step("recipe", "steps of the chain", "the steps of the chain by class role: membranes, levels, double membranes, cytosol (ribosomes, small dots, texture, slow field), lumen classes (small dots when large enough, texture, slow field), extracellular space, nucleoplasm and other (texture); every step has a switch", f"small dots and slow field from {R.MIN_VOXELS_DOTS} voxels; texture rounds {R.TEXTURE_ROUNDS}")
    st_chain = job.step("chain", "the chain", "every step is measured on the raw volume against the current clean volume with the noise field added, and applied to the clean volume; the ribosome and small-dot populations are calibrated and written into the configuration; a class too small for spectrum patches takes the spectrum shape of a larger class (donor rule)", "")
    st_pop = job.step("populations", "object populations", "the calibrated ribosome and small-dot populations (count or coverage, radius, contrast, clustering), entered into the class controls of the judgement page", "")

    def f_flat(st):
        p = STK / vol / "flat_clean.tif"
        if p.exists() and not job.force:
            st["source"] = "found"; return f"found ({p.name})"
        src = RL.load_source_from_files(s["tomogram"], s["labels"], float(s["nmpp"]), s["crop"], sid=vol, fit_noise=False); cfg = json.load(open(s["config"]))
        flat, _ = ARMS.render(src, ARMS.strip_structure(cfg, texture=False)); p.parent.mkdir(parents=True, exist_ok=True); tifffile.imwrite(p, flat.astype(np.float32))
        st["source"] = "rendered"; return f"rendered ({p.name}, sd {float(flat.std()):.2f})"
    job.do(st_flat, f_flat)
    job.do(st_spec, lambda st: step_class_spectra(job, st))

    def f_cfg(st):
        cp = recipe_config_path(vol); roles_now = {str(c): r for c, r in (s.get("roles") or {}).items()}
        if cp.exists():
            cfg = json.load(open(cp)); same = cfg.get("roles") == {k: roles_now.get(k, "other") for k in cfg.get("roles", {})} and sorted(cfg.get("double_membrane", [])) == sorted(int(c) for c in (s.get("double_membrane") or []))
            if same and not job.force:
                st["source"] = "found"
                return f"found ({cp.name}): {sum(1 for r in cfg['recipe'] if r.get('enabled', True))} of {len(cfg['recipe'])} steps enabled" + (f", populations on {len([c for c, e in cfg['classes'].items() if e.get('objects')])} classes" if cfg.get("classes") else "")
            keep = {r["step"]: r.get("enabled", True) for r in cfg["recipe"]}
        else:
            keep = {}
        R.write_config(vol, cp); cfg = json.load(open(cp))
        for r in cfg["recipe"]:
            if r["step"] in keep:
                r["enabled"] = keep[r["step"]]
        json.dump(cfg, open(cp, "w"), indent=1); st["source"] = "written"
        return f"{len(cfg['recipe'])} steps for the roles " + ", ".join(f"{k} {v}" for k, v in sorted(cfg["roles"].items(), key=lambda kv: int(kv[0])))
    job.do(st_cfg, f_cfg)

    def f_chain(st):
        cp = recipe_config_path(vol); out = STK / vol / "BASE_clean.tif"; recf = OUT / f"recipe_{vol}_BASE.json"
        if not job.force and not chain_only:
            if out.exists() and recf.exists():
                st["source"] = "found"; rec = json.load(open(recf))
                return f"found ({out.name}, {sum(1 for r in rec['steps'] if not r.get('skipped'))} steps ran)"
        cfg = json.load(open(cp)); total = sum(1 for r in cfg["recipe"] if r.get("enabled", True) and r.get("classes"))
        log = OUT / "logs" / f"recipe_{vol}_BASE.log"
        proc = subprocess.Popen([PY, str(HERE / "recipe_fibsem.py"), vol, "--config", str(cp), "--final", "BASE"], cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        st["source"] = "running"; n = 0; st["progress"] = [0, total]; lines = []
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            if "] " in line and line.strip().endswith(" done") and line.strip().startswith("["):
                n += 1; st["progress"] = [n, total]; lines.append(line.strip())
            elif line.startswith("$ ") or "skipped" in line or "disabled" in line or "donor step" in line or line.startswith("["):
                lines.append(line.strip())
            st["lines"] = lines[-8:]
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"the chain failed (exit {proc.returncode}); see {log}")
        st["source"] = "measured"; return f"{n} steps ran ({out.name})"
    job.do(st_chain, f_chain)

    def f_pop(st):
        cfg = json.load(open(recipe_config_path(vol))); pops = {cl: e.get("objects", []) for cl, e in (cfg.get("classes") or {}).items() if e.get("objects")}
        st["data"] = pops; st["source"] = "from the recipe config"
        b = base_stack_out(vol)
        p, d = _session_json(vol)
        if d is not None:
            d["base_stack_out"] = str(b) if b else None; _save_session(vol, d)
            cfgp = Path(d["config"]); tcfg = json.load(open(cfgp))
            for cl, specs in pops.items():
                if cl in tcfg["classes"]:
                    tcfg["classes"][cl]["objects"] = json.loads(json.dumps(specs))
            if b is not None:                      # the chain's textures are in the base stack: no smooth field on top by default
                for e in tcfg["classes"].values():
                    if e.get("smooth"):
                        e["smooth"]["enabled"] = False
            json.dump(tcfg, open(cfgp, "w"), indent=1)
        parts = [f"class {cl}: " + "; ".join(f"{o.get('kind', 'object')} coverage {o.get('coverage', 0):.4f}, r {o.get('r_nm', ['?'])[0]} nm, contrast {o.get('contrast', 0):.1f}" for o in specs) for cl, specs in pops.items()]
        return (" | ".join(parts) if parts else "no populations (no cytosol or large lumen class in the window)")
    job.do(st_pop, f_pop)
    job.result = dict(modality="fibsem", base_stack=(str(base_stack_out(vol)) if base_stack_out(vol) else None), recipe_config=str(recipe_config_path(vol)), populations=st_pop["data"], recipe=recipe_view(vol))


def start(vol, force=False, chain_only=False):
    """start (or return the running) preparation job of a volume"""
    with _LOCK:
        j = JOBS.get(vol)
        if j is not None and j.state in ("queued", "running"):
            return j
        j = Job(vol, force=force, plan=((lambda jb: prepare_fibsem(jb, chain_only=True)) if chain_only else None))
        JOBS[vol] = j
    return j.start()


def snapshot(vol):
    with _LOCK:
        j = JOBS.get(vol)
    if j is not None:
        return j.snapshot()
    rec = OUT / f"job_prepare_{vol}.json"
    if rec.exists():
        d = json.load(open(rec)); d["from_record"] = True; return d
    return None


if __name__ == "__main__":
    a = sys.argv[1:]; vol = [x for x in a if not x.startswith("--")][0]
    j = Job(vol, force="--force" in a); j.run()
    for st in j.steps:
        print(f"  {st['status']:7s} {st['name']:38s} [{st['seconds']}s] {st.get('source') or ''}: {st['result']}")
    print(j.state, j.error or "", f"[{j.snapshot()['seconds']}s]")
