"""Sessions: a volume declared on the first page of the application, stored so that every tool, the preview, the build,
the noise fields and the scores run on it.
    python session_registry.py create <id> --image P --labels P --noise P --nmpp X --modality fibsem|cryoet [--name N]
                         [--roles JSON] [--double C,C] [--interior C] [--floor-class C]
                         [--tilt-axis 1|2] [--tilt-range LO HI] [--transfer JSON]
    python session_registry.py roles <id> --roles JSON [--double C,C] [--interior C] [--floor-class C]
    python session_registry.py list
The window is the whole stack (the user supplies a suitable crop). `create` writes
data/results/sessions/<id>/session.json, the renderer's default config from the measured class levels
(render_layers.default_config), the flat base render (levels only through the PSF: the base of the FIB-SEM chain) to
data/results/stacks/<id>/flat_clean.tif, the class spectra (class_spectra <id>, needed by every build) and, for
cryo-ET, the tilt axis detected from the noise stack's spectrum (build_clean.detect_tilt; a typed --tilt-axis /
--tilt-range overrides). `roles` updates the class roles (and the interior / floor class derived from them: cytosol
or matrix) after the class page.
--transfer JSON: a measured contrast transfer {A, kh_A, kc_A, nyq_A} for a cryo-ET session.
Roles JSON: {"5": "cytosol", "2": "membrane", ...}; cryo-ET roles: matrix, interior, other (interior = the class of
the interior scores; matrix = the floor class). --double: membrane classes that are double membranes labelled as one
band.
`create` = register + prepare. `register` is the first page's confirm (session.json + config.json), `prepare` is the
branch's first measurements (the flat base for FIB-SEM, the tilt detection for cryo-ET, the class spectra).
`roles_for(vol, ids)` pre-fills the class page with the session's own roles; `ROLE_OPTIONS` per modality.
"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, tifffile
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL, arms as ARMS                   # noqa: E402
OUT = PATHS.RESULTS; STK = OUT / "stacks"; SESSIONS = VR.SESSION_DIR; PY = sys.executable
ROLE_OPTIONS = dict(fibsem=["membrane", "lumen", "cytosol", "extracellular", "nucleoplasm", "other"], cryoet=["matrix", "interior", "other"])
ROLE_HELP = dict(membrane="a membrane class: the membrane tool; flagged double (a double membrane labeled as one band): processed separately, with the double-membrane tool and the texture tool at half strength",
                 lumen="the interior of an organelle: level tool; small dots and slow field when the class is large enough; texture",
                 cytosol="the cytosol: ribosomes, small dots, texture and slow field; the noise level is measured on it, and it is the interior class",
                 extracellular="extracellular space: level tool, texture, slow field when large enough", nucleoplasm="nucleoplasm: level tool, texture, slow field when large enough",
                 other="any other class: level tool, texture, slow field when large enough",
                 matrix="the class on which the noise level of the real window is measured: a large class with as little structure as possible, such as the ice around a cell",
                 interior="the cell interior: the interior variants of the discriminators and the texture statistics are computed inside it (the matrix class when no class has this role)")

def roles_for(vol, ids=None):
    """the class page's pre-fill: {roles, double_membrane, interior, floor_class, names, source} of a session;
    `ids` = the label ids present (ints); roles keyed by the label id as a string ('0' is the renderer's 'background' class)"""
    s = VR.spec(vol); ids = [int(i) for i in (ids or [])]
    dbl = s.get("double_membrane")
    if dbl is None and (s.get("mitochondrial") or {}).get("membrane") is not None:
        dbl = [s["mitochondrial"]["membrane"]]
    out = dict(roles={str(int(k)): v for k, v in (s.get("roles") or {}).items()}, double_membrane=[int(c) for c in (dbl or [])],
               interior=s.get("interior"), floor_class=s.get("floor_class"), names=dict(s.get("class_names") or {}), source="session", modality=s["modality"])
    for i in ids:
        out["roles"].setdefault(str(i), "other")
    return out


def cfg_roles(cfg, roles):
    """the config's roles block keyed by the renderer's class names ('background' for label 0) from session roles keyed by label id"""
    roles = roles or {}
    return {k: roles.get("0" if k == "background" else k, "generic") for k in cfg["classes"]}


def _derived(d):
    """interior / floor class from the roles unless declared"""
    roles = d.get("roles") or {}
    if d.get("interior") is None:
        want = "cytosol" if d["modality"] == "fibsem" else "interior"
        c = [int(k) for k, r in roles.items() if r == want]
        if not c and d["modality"] == "cryoet":
            c = [int(k) for k, r in roles.items() if r == "matrix"]
        if c:
            d["interior"] = c[0]
    if d.get("floor_class") is None:
        c = [int(k) for k, r in roles.items() if r == "matrix"]
        if c:
            d["floor_class"] = c[0]
    return d


def register(vid, image, labels, noise, nmpp, modality, name=None, roles=None, double=None, interior=None, floor_class=None,
             tilt_axis=None, tilt_range=None, transfer=None, cfg=None, names=None, shape=None):
    """the start page's confirm: session.json + the renderer's default config (`cfg` from the tuner server's open, else measured
    here). An existing session with the SAME three files and voxel size is RESUMED (its roles, tilt, names kept; modality and
    the typed cryo-ET fields updated); the same id on other files is refused. Returns (session dict, 'created' | 'resumed')."""
    t0 = time.time(); assert modality in ("fibsem", "cryoet"), modality
    sdir = SESSIONS / vid; files = [str(Path(x).resolve()) for x in (image, labels, noise)]
    if (sdir / "session.json").exists():
        d = json.load(open(sdir / "session.json"))
        if [d["tomogram"], d["labels"], d["crop"]] != files or abs(float(d["nmpp"]) - float(nmpp)) > 1e-9:
            raise ValueError(f"session id {vid!r} is taken by other inputs ({d['tomogram']}); choose another id")
        d["modality"] = modality
        if name:
            d["name"] = name
        if tilt_axis is not None:
            d["tilt"] = dict(axis=int(tilt_axis), tilt_range=list(tilt_range) if tilt_range else None, sign=1, smooth_deg=6.0, source="typed")
        json.dump(d, open(sdir / "session.json", "w"), indent=1); VR.register_session(sdir / "session.json")
        print(f"{d['name']}: session {vid} resumed ({modality}, {d['shape']}) [{time.time() - t0:.1f}s]", flush=True)
        return d, "resumed"
    sdir.mkdir(parents=True, exist_ok=True); (STK / vid).mkdir(parents=True, exist_ok=True)
    cfg_path = sdir / "config.json"
    if cfg is None:
        src = RL.load_source_from_files(str(image), str(labels), float(nmpp), str(noise), sid=vid, fit_noise=False); cfg = RL.default_config(src)
        shape = tuple(int(x) for x in src.shape)
    elif shape is None:
        shape = tuple(int(x) for x in RL._read_volume(str(labels)).shape)
    shape = tuple(int(x) for x in shape)
    d = dict(id=vid, name=name or vid, modality=modality, tomogram=files[0], labels=files[1], crop=files[2], config=str(cfg_path), nmpp=float(nmpp),
             shape=list(shape), z=[0, shape[0]], ywin=None, xwin=None, roles=roles or {}, double_membrane=[int(c) for c in (double or [])], interior=interior,
             floor_class=floor_class, class_names=names or {}, transfer=transfer,
             created=time.strftime("%Y-%m-%d %H:%M"))
    if tilt_axis is not None:
        d["tilt"] = dict(axis=int(tilt_axis), tilt_range=list(tilt_range) if tilt_range else None, sign=1, smooth_deg=6.0, source="typed")
    d = _derived(d)
    cfg = json.loads(json.dumps(cfg)); cfg["roles"] = cfg_roles(cfg, roles)
    cfg.setdefault("provenance", {})["session"] = vid
    json.dump(cfg, open(cfg_path, "w"), indent=1)
    json.dump(d, open(sdir / "session.json", "w"), indent=1); VR.register_session(sdir / "session.json")
    print(f"{d['name']}: session {vid} registered ({modality}, {shape}, {nmpp} nm/px, {len(cfg['classes'])} classes); config {cfg_path} [{time.time() - t0:.1f}s]", flush=True)
    return d, "created"


def prepare(vid):
    """the branch's first measurements: cryo-ET the tilt axis detected from the noise stack's spectrum unless typed;
    FIB-SEM the flat base render (the clean base of the chain); both the class spectra (class_spectra)."""
    t0 = time.time(); sdir = SESSIONS / vid; d = json.load(open(sdir / "session.json")); modality = d["modality"]
    if modality == "cryoet":
        import build_clean as B, class_spectra as CS
        if not d.get("tilt"):
            s = VR.spec(vid); crop = CS.load_crop(s); d["tilt"] = B.detect_tilt(crop)
            json.dump(d, open(sdir / "session.json", "w"), indent=1); VR.register_session(sdir / "session.json")
        print(f"  tilt: {json.dumps({k: v for k, v in d['tilt'].items() if k != 'profiles'})}", flush=True)
    else:
        src = RL.load_source_from_files(d["tomogram"], d["labels"], float(d["nmpp"]), d["crop"], sid=vid, fit_noise=False); cfg = json.load(open(d["config"]))
        flat, _ = ARMS.render(src, ARMS.strip_structure(cfg, texture=False)); (STK / vid).mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(STK / vid / "flat_clean.tif", flat.astype(np.float32))
        print(f"  flat base rendered -> {STK / vid / 'flat_clean.tif'} (sd {float(flat.std()):.2f})", flush=True)
    r = subprocess.run([PY, str(HERE / "class_spectra.py"), vid], capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
    print(f"  class spectra (class_spectra {vid}): exit {r.returncode}; {tail[0][:160]}", flush=True)
    assert r.returncode == 0, "class spectra failed"
    print(f"[{time.time() - t0:.0f}s] session {vid} ready", flush=True)
    return d


def create(vid, image, labels, noise, nmpp, modality, name=None, roles=None, double=None, interior=None, floor_class=None,
           tilt_axis=None, tilt_range=None, transfer=None):
    """register + prepare (the command line's one-shot session)"""
    register(vid, image, labels, noise, nmpp, modality, name, roles, double, interior, floor_class, tilt_axis, tilt_range, transfer)
    return prepare(vid)


def set_roles(vid, roles, double=None, interior=None, floor_class=None, names=None):
    """the class page's confirm: roles (keyed by label id), the double-membrane classes, optional display names; interior / floor derived"""
    sdir = SESSIONS / vid; d = json.load(open(sdir / "session.json")); d["roles"] = roles
    d["double_membrane"] = [int(c) for c in (double or [])]; d.pop("mitochondrial", None)
    d["interior"] = interior; d["floor_class"] = floor_class; d = _derived(d)
    if names is not None:
        d["class_names"] = dict(names)
    cfg = json.load(open(d["config"])); cfg["roles"] = cfg_roles(cfg, roles); json.dump(cfg, open(d["config"], "w"), indent=1)
    json.dump(d, open(sdir / "session.json", "w"), indent=1); VR.register_session(sdir / "session.json")
    print(f"{d['name']}: roles {roles}; interior {d.get('interior')}, floor class {d.get('floor_class')}")
    return d


if __name__ == "__main__":
    a = sys.argv[1:]; opt = lambda k, default=None: a[a.index(k) + 1] if k in a else default
    if a and a[0] == "list":
        for v, s in VR.SESSIONS.items():
            print(v, VR.NAME.get(v), s["modality"], s["shape"], s["tomogram"])
    elif a and a[0] == "create":
        roles = json.loads(opt("--roles", "{}")); dbl = [int(x) for x in opt("--double", "").split(",") if x.strip()]
        tr = [float(a[a.index("--tilt-range") + 1]), float(a[a.index("--tilt-range") + 2])] if "--tilt-range" in a else None
        create(a[1], opt("--image"), opt("--labels"), opt("--noise"), float(opt("--nmpp")), opt("--modality"), name=opt("--name"), roles=roles, double=dbl,
               interior=(int(opt("--interior")) if opt("--interior") else None), floor_class=(int(opt("--floor-class")) if opt("--floor-class") else None),
               tilt_axis=(int(opt("--tilt-axis")) if opt("--tilt-axis") else None), tilt_range=tr,
               transfer=(json.loads(opt("--transfer")) if opt("--transfer") else None))
    elif a and a[0] == "roles":
        dbl = [int(x) for x in opt("--double", "").split(",") if x.strip()]
        set_roles(a[1], json.loads(opt("--roles", "{}")), dbl, (int(opt("--interior")) if opt("--interior") else None), (int(opt("--floor-class")) if opt("--floor-class") else None))
    else:
        print(__doc__)
