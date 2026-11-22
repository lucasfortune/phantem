"""Pipeline preview for the tuner: what a slice of a config looks like after the build pipeline, i.e. after the
soft wedge and contrast transfer (cryo-ET) and with the floor-matched empirical noise of the volume, so that the
class intensities are tuned against the real on the pipeline's output and not on the bare render.

    geometry(vol)                      per-volume constants, cached: volume spec, wedge weight (tilt entry + apodisation
                                       or synthetic fan, as build_clean), contrast transfer, floor scale, empirical
                                       field for the stored volume (data/results/pipeline_cache/<vol>_emp_s<seed>.npy,
                                       floor-matched)
    volume_for_paths(image, labels)    id of the stored volume whose tomogram/labels are these files, else None
    preview(vol, renderer, cfg, z, roi, half=16)
                                       renders the 2*half+1 slice slab around z through the renderer (clean arrays,
                                       same ROI logic as the tuner), applies the wedge to the slab, returns the centre
                                       slice: dict(real, labels, clean, noisy, noise, info) float32 arrays in the ROI.
    preview_fibsem(...)                FIB-SEM preview from the chain's base stack plus the config's object delta.
    solve_levels(...)                  pre-transfer class levels that reproduce target class means after the pipeline.
Slab preview: the wedge filter is 3-D; a 33-slice slab reproduces the full-volume result to well below the noise
except within a few slices of the slab ends, which the centre slice never is.
FIB-SEM volumes: no wedge, the preview is the render plus the empirical noise at the real's floor.
Cryo-ET volumes with a contrast transfer (build_clean.transfer_of, or the config's override) get it in the wedge
pass and PSF 0, as build_clean; info["transfer"] reports it; no_transfer=True shows the slab without it.
"""
import sys, threading, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL                                   # noqa: E402
import class_spectra as CS, build_clean as B, wedge_check as WC, wedge as WG   # noqa: E402
import noise_arms as PN                                                       # noqa: E402
CACHE = PATHS.RESULTS / "pipeline_cache"; _GEOM = {}; _LOCK = threading.Lock(); _GRID = {}

def volume_for_paths(image, labels=None):
    """the id of the stored volume whose tomogram (and labels) are these files; None if there is none"""
    ip = Path(image).resolve()
    for v in VR.ALL:
        s = VR.spec(v)
        if Path(s["tomogram"]).resolve() == ip and (labels is None or Path(s["labels"]).resolve() == Path(labels).resolve()):
            return v
    return None

def geometry(vol, seed=0):
    with _LOCK:
        g = _GEOM.get(vol)
    if g is not None:
        return g
    T = {}; t = time.perf_counter()
    s = VR.spec(vol); ws = VR.window_spec(s); cryo = s["modality"] == "cryoet"; crop = CS.load_crop(s)
    shape = tuple(RL._read_volume(str(s["labels"])).shape); T["read_crop_labels"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    g = dict(vol=vol, display_name=VR.NAME[vol], modality=s["modality"], window=dict(z=list(s["z"]), ywin=s["ywin"], xwin=s["xwin"]), stored_shape=list(shape), wedge=None)
    if cryo:
        tl = B.tilt_of(vol, s, crop)                                       # table, session entry, or detected from the crop
        p3, axes = WC.spec3(crop); q, kz, kp = WC.plane(p3, axes, 2 if tl["axis"] == 1 else 1); cent, prof = WC.angular(q, kz, kp)
        sm = float(tl.get("smooth_deg", B.APODISE_DEG))
        ac, aw = WG.synthetic_weight(*tl["fan"]) if tl.get("profile") == "synthetic" else WG.angular_weight(cent, prof, smooth_deg=sm)
        g["wedge"] = dict(axis=int(tl["axis"]), ac=ac, aw=aw, profile=tl.get("profile", "measured"), smooth_deg=sm)
    T["wedge_profile"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    g["transfer"] = B.transfer_of(vol, s) if cryo else None  # contrast transfer (contrast_transfer.py), applied with the wedge, PSF 0
    fs = PN.real_floor_scale(vol, s); g["floor_scale"] = fs; T["floor_scale"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    CACHE.mkdir(parents=True, exist_ok=True); fe = CACHE / f"{vol}_emp_s{seed}.npy"
    if fe.exists():
        emp = np.load(fe, mmap_mode="r")
        if tuple(emp.shape) != shape:
            emp = None
    else:
        emp = None
    if emp is None:
        emp = (B.emp_field(crop, shape, seed + 11) * fs).astype(np.float32); np.save(fe, emp); emp = np.load(fe, mmap_mode="r")
    g["emp"] = emp; g["emp_sd"] = float(np.asarray(emp[::max(1, shape[0] // 8)]).std()); T["emp_field"] = (time.perf_counter() - t) * 1e3
    g["prep_ms"] = {k: round(v, 1) for k, v in T.items()}
    print(f"[pipeline_preview] geometry({vol}) prepared: " + " ".join(f"{k} {v:.0f} ms" for k, v in T.items()), flush=True)
    with _LOCK:
        _GEOM[vol] = g
    return g

def resolve_transfer(vol, cfg, default):
    """the transfer to apply: cfg["transfer"] (the tuner's override: dict(A, kh_A, kc_A[, w][, off])) over the measured transfer;
    {"off": true} = none; an override with only w takes the table entry with that width; nyq_A filled from the volume so the
    unit-peak normalisation is the build's"""
    t = cfg.get("transfer") if isinstance(cfg, dict) else None
    if isinstance(t, dict):
        if t.get("off"):
            return None
        tr = {k: float(t[k]) for k in ("A", "kh_A", "kc_A", "w") if k in t and t[k] is not None}
        if len([k for k in tr if k != "w"]) < 3:         # incomplete override: the table entry (an override may carry only w)
            tr = dict(default, **({"w": tr["w"]} if "w" in tr else {})) if default is not None else None
    elif default is not None:
        tr = dict(default)
    else:
        tr = None
    if tr is None:
        return None
    tr.setdefault("nyq_A", 1.0 / (2.0 * float(VR.spec(vol)["nmpp"]) * 10.0))
    return tr

def preview(vol, renderer, cfg, z, roi=None, half=16, no_transfer=False):
    """centre slice of the pipeline-filtered slab; roi = [x0, y0, w, h] in stored-volume pixels (None = full)"""
    T = {}; t = time.perf_counter(); g = geometry(vol); T["geometry"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    Z = renderer.src.shape[0]; z = int(np.clip(z, 0, Z - 1))
    n = 2 * half + 1                                                                        # keep the slab's rasters and membrane bands between requests
    renderer._raster_max = max(getattr(renderer, "_raster_max", 8), 2 * n); renderer._memb_max = max(getattr(renderer, "_memb_max", 12), 4 * n)
    if getattr(renderer, "_basis_cache_dir", None) is None:
        renderer._basis_cache_dir = str(CACHE / "zsum")                                     # zero-sum basis on disk per volume + geometry
    z0, z1 = max(0, z - half), min(Z, z + half + 1); zs = list(range(z0, z1))
    # _slab_cfg: transfer resolved (PSF 0 when it applies, as build_clean); the renderer's own noise off (the pipeline
    # adds the empirical field instead); every smooth field off (build_clean renders the discrete layer without it)
    tr, cfg = _slab_cfg(vol, cfg, g, no_transfer)
    arrays = [renderer.render_arrays(zz, cfg, roi) for zz in zs]
    T["slab_render"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    for a in arrays:                                              # the renderer's own stage times summed over the slab
        for k, v in a["timing_ms"].items():
            T["slab_" + k] = T.get("slab_" + k, 0.0) + float(v)
    clean = np.stack([a["clean"] for a in arrays]).astype(np.float32); mid = zs.index(z)
    real = np.asarray(arrays[mid]["real"], np.float32); labels = np.asarray(arrays[mid]["labels"])
    x0, y0, w, h = renderer._roi(roi)
    if g["wedge"] is not None:
        wd = g["wedge"]; radial = None
        if tr is not None and not no_transfer:
            import contrast_transfer as CT
            radial = CT.radial_weight(float(VR.spec(vol)["nmpp"]), tr)
        pshape = tuple(n + sum(p) for n, p in zip(clean.shape, WG.pad_widths(clean.shape, wd["axis"], 16)))
        W = _grid(vol, wd, pshape, tr, radial)               # the wedge x transfer grid per (volume, padded shape, transfer), built once
        clean_w = WG.apply_angular(clean, wd["axis"], wd["ac"], wd["aw"], radial=radial, W=W)[mid]
        clean_w = clean_w + (float(real.mean()) - float(clean_w.mean()))   # the clean's level is the real's, with or without a transfer (as build_clean)
    else:
        clean_w = clean[mid]
    T["wedge_transfer"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    noise = np.asarray(g["emp"][z, y0:y0 + h, x0:x0 + w], np.float32); T["emp_read"] = (time.perf_counter() - t) * 1e3
    return dict(real=real, labels=labels, clean=clean_w.astype(np.float32), noisy=(clean_w + noise).astype(np.float32), noise=noise,
                placement=arrays[mid].get("placement") or [],   # requested and placed counts of the shown slice's populations
                info=dict(volume=vol, display_name=g["display_name"], slab=[z0, z1], wedge=(None if g["wedge"] is None else dict(profile=g["wedge"]["profile"], smooth_deg=g["wedge"]["smooth_deg"])), floor_scale=g["floor_scale"], emp_sd=g["emp_sd"],
                          transfer=(None if (tr is None or no_transfer) else tr), timing_ms={k: round(v, 2) for k, v in T.items()}))

_BASE = {}


def base_stack(path):
    """the chain's output stack (window coordinates), read once and kept"""
    key = str(path)
    with _LOCK:
        b = _BASE.get(key)
    if b is None:
        import tifffile
        b = tifffile.imread(key).astype(np.float32)
        with _LOCK:
            if len(_BASE) > 2:
                _BASE.pop(next(iter(_BASE)))
            _BASE[key] = b
    return b


def preview_fibsem(vol, renderer, cfg, z, roi=None, base_path=None, halo=2):
    """The slice of the FIB-SEM preview = the chain's BASE STACK + the object delta of
    the config (render with the config's populations, membranes and smooth fields minus the levels-only render, masked to the host
    classes + halo: the compose_fibsem pattern, per slice) + the floor-matched empirical noise. What the user sees is what the
    build composes. The base stack is in window coordinates; the renderer's z / roi are stored-volume coordinates (identical for a
    session: the whole stack is the window). Outside the window the levels render stands in."""
    T = {}; t = time.perf_counter(); g = geometry(vol); s = VR.spec(vol); ws = VR.window_spec(s); T["geometry"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    bp = Path(base_path) if base_path else None
    if bp is None or not bp.exists():
        raise FileNotFoundError(f"{VR.NAME.get(vol, vol)}: no base stack (the chain has not run)")
    base = base_stack(bp); T["base_read"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    Z = renderer.src.shape[0]; z = int(np.clip(z, 0, Z - 1))
    import arms as ARMS
    cfg_pop = dict(cfg, noise=dict(cfg.get("noise") or {}, enabled=False)); cfg_pop.pop("transfer", None)
    cfg_lv = ARMS.strip_structure(cfg_pop, texture=False)
    a1 = renderer.render_arrays(z, cfg_pop, roi); a0 = renderer.render_arrays(z, cfg_lv, roi)
    T["render_pair"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    real = np.asarray(a1["real"], np.float32); labels = np.asarray(a1["labels"]); lv = np.asarray(a0["clean"], np.float32)
    delta = np.asarray(a1["clean"], np.float32) - lv
    hosts = [n for n, c in (cfg.get("classes") or {}).items() if (c.get("objects") and any(o.get("enabled", True) for o in c["objects"])) or (c.get("membrane") or {}).get("enabled") or (c.get("smooth") or {}).get("enabled")]
    if hosts:
        from scipy import ndimage
        cls = renderer.src.cls_of[labels]; idx = {n: i for i, n in enumerate(renderer.src.class_names)}
        mask = np.zeros(labels.shape, bool)
        for n in hosts:
            if n in idx:
                mask |= cls == idx[n]
        mask = ndimage.binary_dilation(mask, iterations=halo); delta = np.where(mask, delta, 0.0).astype(np.float32)
    else:
        delta = np.zeros_like(lv)
    x0, y0, w, h = renderer._roi(roi)
    z0 = int(ws["z"][0]) if base.shape[0] < Z else 0; yo = int(ws["ywin"][0]) if ws.get("ywin") else 0; xo = int(ws["xwin"][0]) if ws.get("xwin") else 0
    bz = z - z0; clean = lv.copy(); covered = False
    if 0 <= bz < base.shape[0]:
        ya, yb = max(y0 - yo, 0), min(y0 - yo + h, base.shape[1]); xa, xb = max(x0 - xo, 0), min(x0 - xo + w, base.shape[2])
        if yb > ya and xb > xa:
            clean[ya - (y0 - yo):yb - (y0 - yo), xa - (x0 - xo):xb - (x0 - xo)] = base[bz, ya:yb, xa:xb]; covered = True
    clean = (clean + delta).astype(np.float32); T["compose"] = (time.perf_counter() - t) * 1e3; t = time.perf_counter()
    noise = np.asarray(g["emp"][z, y0:y0 + h, x0:x0 + w], np.float32); T["emp_read"] = (time.perf_counter() - t) * 1e3
    return dict(real=real, labels=labels, clean=clean, noisy=(clean + noise).astype(np.float32), noise=noise,
                placement=a1.get("placement") or [],
                info=dict(volume=vol, display_name=g["display_name"], mode="fibsem", base=bp.name, base_covers_view=covered, hosts=hosts, slab=[z, z + 1], wedge=None,
                          floor_scale=g["floor_scale"], emp_sd=g["emp_sd"], transfer=None, timing_ms={k: round(v, 2) for k, v in T.items()}))


def _slab_cfg(vol, cfg, g, no_transfer=False):
    """the config the slab is rendered with (shared by preview and solve_levels): transfer resolved and stripped, PSF 0
    when a transfer applies, renderer noise off, every smooth field off (as build_clean)"""
    tr = resolve_transfer(vol, cfg, g.get("transfer")); cfg = {k: v for k, v in cfg.items() if k != "transfer"}
    if tr is not None and not no_transfer:
        cfg = dict(cfg, psf_sigma=0.0)
    cfg = dict(cfg, noise=dict(cfg.get("noise") or {}, enabled=False))
    cfg = dict(cfg, classes={n: dict(c, smooth=dict((c or {}).get("smooth") or {}, enabled=False)) for n, c in (cfg.get("classes") or {}).items()})
    return tr, cfg

def _grid(vol, wd, pshape, tr, radial):
    gkey = (vol, pshape, None if radial is None else tuple(sorted((k, round(float(v), 9)) for k, v in tr.items())))
    W = _GRID.get(gkey)
    if W is None:
        W = WG.filter_grid(pshape, wd["axis"], wd["ac"], wd["aw"], radial)
        if len(_GRID) > 6:
            _GRID.pop(next(iter(_GRID)))
        _GRID[gkey] = W
    return W

def solve_levels(vol, renderer, cfg, z, roi=None, half=16, ridge=1e-3, target="real", prev_cfg=None):
    """Pre-transfer class levels that reproduce the REAL's class means after the pipeline (A and the knee change every
    class's contrast, so the levels have to follow the transfer; this is the measurement step of contrast_transfer.fit
    done live on the current slab and ROI, with the elements the config already places).
    Model: output = F(sum_c I_c mask_c + E') + (real.mean - mean), F = wedge x transfer (linear). Per class c the output
    mean is m_c(I) = sum_c' I_c' K_cc' + e_c + shift(I), K_cc' = mean over class c of F(mask_c'), e = means of F(E'),
    E' = clean - I[labels] (objects + membranes, zero-sum offsets included). The constant direction is in the null space
    (the shift to the real's mean), so the system is solved for the change from the CURRENT levels with a small ridge:
    the new levels stay as close to the tuned ones as the targets allow. Pixel-weighted least squares over the slab's
    interior slices in the ROI. target "real": the real's class means; "keep": the class means the PREVIOUS config
    (prev_cfg, the look before a transfer edit) produced on the same slab, so a transfer edit changes the halo and the
    lines and nothing else. Returns dict(intensities={name: level}, means_before, means_after, means_target, classes)."""
    g = geometry(vol); Z = renderer.src.shape[0]; z = int(np.clip(z, 0, Z - 1)); src = renderer.src
    n = 2 * half + 1; renderer._raster_max = max(getattr(renderer, "_raster_max", 8), 2 * n); renderer._memb_max = max(getattr(renderer, "_memb_max", 12), 4 * n)
    z0, z1 = max(0, z - half), min(Z, z + half + 1); zs = list(range(z0, z1))
    tr, scfg = _slab_cfg(vol, cfg, g)
    arrays = [renderer.render_arrays(zz, scfg, roi) for zz in zs]
    clean = np.stack([a["clean"] for a in arrays]).astype(np.float32); real = np.stack([a["real"] for a in arrays]).astype(np.float32)
    lab = np.stack([a["labels"] for a in arrays]); cls = src.cls_of[lab]
    names = list(src.class_names); nc = len(names)
    I = np.zeros(nc, np.float64); present = np.zeros(nc, bool)
    for i, nm in enumerate(names):
        v = ((cfg.get("classes") or {}).get(nm) or {}).get("intensity")
        I[i] = float(v) if v is not None else float(np.nan)
    counts = np.bincount(cls.ravel(), minlength=nc); present = counts > 0
    if np.isnan(I[present]).any():                 # a present class without a level: start from its slab-real mean
        for i in np.flatnonzero(present & np.isnan(I)):
            I[i] = float(real[cls == i].mean())
    I = np.nan_to_num(I)
    E = clean - I[cls].astype(np.float32)          # elements + zero-sum offsets, independent of the levels
    if g["wedge"] is None:
        F = lambda v: v
    else:
        wd = g["wedge"]; radial = CT_radial(vol, tr) if tr is not None else None
        pw = WG.pad_widths(clean.shape, wd["axis"], 16); pshape = tuple(nn + sum(p) for nn, p in zip(clean.shape, pw))
        W = _grid(vol, wd, pshape, tr, radial)
        F = lambda v: WG.apply_angular(v, wd["axis"], wd["ac"], wd["aw"], radial=radial, W=W)
    inner = slice(max(0, zs.index(z) - half // 2), min(len(zs), zs.index(z) + half // 2 + 1))    # the slab's interior slices
    cls_in = cls[inner]; real_in = real[inner]
    if target == "keep" and prev_cfg is not None:        # the previous look's class means, computed the same way on the same slab
        trp, pcfg = _slab_cfg(vol, prev_cfg, g)
        parr = [renderer.render_arrays(zz, pcfg, roi) for zz in zs]
        pclean = np.stack([a["clean"] for a in parr]).astype(np.float32)
        if g["wedge"] is not None:
            wd = g["wedge"]; pr = CT_radial(vol, trp) if trp is not None else None
            pw = WG.pad_widths(pclean.shape, wd["axis"], 16); pshape = tuple(nn + sum(p) for nn, p in zip(pclean.shape, pw))
            pclean = WG.apply_angular(pclean, wd["axis"], wd["ac"], wd["aw"], radial=pr, W=_grid(vol, wd, pshape, trp, pr))
            pclean = pclean + (float(real.mean()) - float(pclean.mean()))
        real_in = pclean[inner]                            # "real" below = the targets
    # a class with voxels in the slab but none in its inner slices has no target mean (one NaN row would make the whole
    # solve NaN): it is left out of the fit and keeps its current level (the slab-real mean when it had none); it is
    # reported in `unfitted`.
    inner_counts = np.bincount(cls_in.ravel(), minlength=nc); fit = present & (inner_counts > 0)
    unfitted = {names[i]: float(I[i]) for i in np.flatnonzero(present & ~fit)}
    idx = np.flatnonzero(fit); k = len(idx)
    K = np.zeros((k, k)); e = np.zeros(k); m_real = np.zeros(k); w = np.zeros(k)
    FE = F(E)[inner]
    for a_, ci in enumerate(idx):
        sel = cls_in == ci; w[a_] = sel.sum(); m_real[a_] = real_in[sel].mean(); e[a_] = FE[sel].mean()
    for b_, cj in enumerate(idx):
        Fm = F((cls == cj).astype(np.float32))[inner]
        for a_, ci in enumerate(idx):
            K[a_, b_] = Fm[cls_in == ci].mean()
    kbar = (w[:, None] * K).sum(0) / w.sum(); ebar = (w * e).sum() / w.sum(); mu_real = (w * m_real).sum() / w.sum()
    Kc = K - kbar[None, :]; ec = e - ebar                 # with the shift to the real's mean: m_c = Kc I + ec + mu_real
    I0 = I[idx]; target = m_real - (Kc @ I0 + ec + mu_real)   # residual of the current levels
    sw = np.sqrt(w / w.sum()); Aw = Kc * sw[:, None]; bw = target * sw
    lam = ridge * float((Aw ** 2).sum()) / max(k, 1)
    dI = np.linalg.solve(Aw.T @ Aw + lam * np.eye(k), Aw.T @ bw)
    I1 = I0 + dI
    m0 = Kc @ I0 + ec + mu_real; m1 = Kc @ I1 + ec + mu_real
    out = {names[ci]: float(I1[a_]) for a_, ci in enumerate(idx)}; out.update(unfitted)
    return dict(intensities=out, classes=[names[ci] for ci in idx], unfitted=unfitted, target=target, means_target={names[ci]: float(m_real[a_]) for a_, ci in enumerate(idx)},
                means_before={names[ci]: float(m0[a_]) for a_, ci in enumerate(idx)}, means_after={names[ci]: float(m1[a_]) for a_, ci in enumerate(idx)},
                transfer=tr, slab=[z0, z1], roi=list(renderer._roi(roi)))

def CT_radial(vol, tr):
    import contrast_transfer as CT
    return CT.radial_weight(float(VR.spec(vol)["nmpp"]), tr)

def stored_volumes():
    """the volumes the tuner can open by id: paths, nm/px, window, modality"""
    out = []
    for v in VR.ALL:
        s = VR.spec(v)
        out.append(dict(id=v, display_name=VR.NAME.get(v, v), modality=s["modality"], image=str(s["tomogram"]), labels=str(s["labels"]), noise=str(s["crop"]), nm_per_px=float(s["nmpp"]),
                        window=dict(z=list(s["z"]), ywin=s["ywin"], xwin=s["xwin"]), kind=s.get("kind"), config=str(s["config"]), exists=bool(Path(s["tomogram"]).exists() and Path(s["labels"]).exists() and Path(s["crop"]).exists())))
    return out
