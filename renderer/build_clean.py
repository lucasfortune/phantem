"""Build the clean side of a phantom (discrete layer, wedge and contrast transfer, texture), one volume at a time.
    python build_clean.py <volume> [...] [--calib geometric|organelles|all|none] [--no-texture] [--no-transfer] [--tag T] [--config PATH]
--config PATH builds from a config tuned in the tuner's pipeline preview; such configs are built with --calib none.
--no-transfer: cryo-ET volumes with a contrast transfer are built without it.
With a transfer, it is applied in the same Fourier pass as the soft wedge and the renderer's PSF is 0
(the transfer's low-pass sets the resolution).
Reads: the volume (tomogram, labels, noise crop, config) and the per-class spectra of class_spectra.
Order of operations:
 1. per class: mean (renderer measure) and the noise-subtracted signal spectrum (class_spectra);
 2. discrete layer: the config with every smooth field disabled (objects, membranes, zero-sum
    means), rendered through the PSF;
    FIB-SEM: the cytosol small-object population is calibrated against the detected dot statistics
    of the real volume (LoG sigma 2 px maxima above 4 sd of the resin crop's LoG response, inside
    the cytosol): count per 1000 cytosol voxels and mean depth in sd, measured on the render with
    empirical noise, two correction rounds (coverage by the count ratio, contrast by the depth ratio);
 3. cryo-ET: the missing wedge on the clean volume. The class means of the config were
    measured on the real (already wedged) volume, so after the wedge the phantom's class means are
    re-measured and, for the classes the per-class spectrum estimator can measure (organelle lumina), the
    intensity contrast to the background is scaled by target/got (one round applied, one round
    reported). Thin and small classes, objects and membranes keep their configured contrasts. The tilt
    geometry comes from the volume's tilt entry, or is detected from the crop's 3-D spectrum
    (wedge_check). Two filters: 'soft' = the crop's own angular power profile, square-rooted and
    normalised to its central plateau (the data's angular transfer, default); 'binary' = the
    nominal tilt range zeroed (control);
 4. texture: per class with a measured spectrum, target T(k) = clip(real signal - wedged discrete
    layer, 0); a 3-D Gaussian field whose slice-patch PSD matches T (three fixed-point rounds),
    masked to the class, wedged, re-measured and corrected once more (one round after the wedge);
    zero where reality has no excess. Classes without a measured spectrum get none.
 5. FIB-SEM: after the texture is in, the detector is run once more on the full clean plus noise;
    if the dot count overshoots the real count by more than 15 % the coverage is scaled down once
    and the texture recomputed.
Outputs (data/results/stacks/<vol>/): discrete_clean.tif, BUILD_texture.tif, BUILD_clean.tif (wedged, cryo-ET)
or BUILD_clean.tif (FIB-SEM), BUILD_nowedge_clean.tif and BUILD_binary_clean.tif (cryo-ET controls),
BUILD_config.json (calibrated config); data/results/build_<vol>.json (metric: per-class band SNR and
render/real signal ratio for every clean volume), data/results/panels/build_<vol>.png.
"""
import copy, json, sys, time
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL, arms as ARMS, empirical_noise as EMP          # noqa: E402
from window_metrics import window                                                       # noqa: E402
import class_spectra as CS, planted_defects as P0D, wedge_check as WC, wedge as WG   # noqa: E402
OUT = PATHS.RESULTS; [(OUT / _d).mkdir(parents=True, exist_ok=True) for _d in ("panels", "zooms", "logs")]; STK = OUT / "stacks"; MOUT = CS.OUT; BANDS = CS.BANDS
APODISE_DEG = 6.0                             # default Gaussian sigma (deg) smoothing the measured angular weight
DOT = dict(sigma=2.0, k=4.0)                  # FIB-SEM dot detector: LoG sigma (px) and threshold (sd of the crop's LoG response)


# ---- the declarations of a volume ----
def cytosol_of(vol, s):
    """the cytosol class name: the class with the role 'cytosol'"""
    c = [k for k, r in (s.get("roles") or {}).items() if r == "cytosol"]
    return str(c[0]) if c else None

def transfer_of(vol, s):
    """the measured contrast transfer of the volume (contrast_transfer), else none"""
    return s.get("transfer")

def detect_tilt(crop):
    """Detect the tilt axis from the noise crop's 3-D spectrum. The angular power profile is
    measured in both candidate planes through the origin (wedge_check.plane / angular); the plane perpendicular to
    the tilt axis shows the fan (the deeper minimum relative to the plateau, fan['contrast']); axis 1 <-> plane 2 and
    axis 2 <-> plane 1 (the convention of WC.plane). The nominal range = the fan edges at half the plateau,
    sign 1, apodisation APODISE_DEG. Returns the tilt entry with the two planes' numbers for the record."""
    p3, axes = WC.spec3(crop); planes = {}
    for perp in (1, 2):
        q, kz, kp = WC.plane(p3, axes, perp); cent, prof = WC.angular(q, kz, kp); f = WC.fan(np.asarray(cent), np.asarray(prof, float))
        planes[perp] = dict(f, cent=[float(x) for x in cent], prof=[float(x) for x in prof])
    perp = min(planes, key=lambda k: planes[k]["contrast"]); axis = 1 if perp == 2 else 2; f = planes[perp]
    return dict(axis=axis, tilt_range=(float(f["lo"]), float(f["hi"])), sign=1, smooth_deg=APODISE_DEG, source="detected",
                fan_contrast={str(k): planes[k]["contrast"] for k in planes}, sampled_fraction=f["sampled_fraction"],
                profiles={str(k): dict(cent=planes[k]["cent"], prof=planes[k]["prof"]) for k in planes})

def tilt_of(vol, s, crop=None):
    """the tilt entry: the volume's typed / detected entry, else detected now from the crop.
    A typed range makes the wedge filter a fan of that range (wedge.synthetic_weight) in place of the measured profile."""
    t = s.get("tilt")
    if t:
        if t.get("source") == "typed" and t.get("tilt_range"):
            rng = (float(t["tilt_range"][0]), float(t["tilt_range"][1]))
            return dict(axis=int(t["axis"]), tilt_range=rng, sign=int(t.get("sign", 1)), smooth_deg=float(t.get("smooth_deg", APODISE_DEG)), profile="synthetic", fan=rng)
        return dict(axis=int(t["axis"]), tilt_range=(tuple(t["tilt_range"]) if t.get("tilt_range") else None), sign=int(t.get("sign", 1)), smooth_deg=float(t.get("smooth_deg", APODISE_DEG)))
    if crop is None:
        raise KeyError(f"{VR.NAME.get(vol, vol)}: no tilt entry; pass the crop to detect it")
    return detect_tilt(crop)

def floor_power(vol, lo=0.35, hi=0.5):
    p, k = CS.whole_psd(np.asarray(vol, np.float64)); return float(p[(k >= lo) & (k < hi)].mean())

def emp_field(crop, shape, seed):
    """empirical noise scaled to the crop's high-band floor (0.35-0.5 cyc/px)."""
    f = EMP.emp_noise(crop, shape, seed=seed).astype(np.float32)
    return f * np.sqrt(floor_power(crop) / floor_power(f))

def dot_stats(vol, mask, crop, floor_ratio=1.0):
    sg, k = DOT["sigma"], DOT["k"]
    L = ndimage.gaussian_laplace(np.asarray(vol, np.float64), sg) * sg ** 2
    sd = (ndimage.gaussian_laplace(np.asarray(crop, np.float64), sg) * sg ** 2).std() * np.sqrt(floor_ratio)
    mx = (L == ndimage.maximum_filter(L, size=5)) & mask & (L >= k * sd)
    pts = np.argwhere(mx); R = 5; v = np.asarray(vol, np.float64)
    ok = [(z, y, x) for z, y, x in pts if R <= z < v.shape[0] - R and R <= y < v.shape[1] - R and R <= x < v.shape[2] - R]
    depth = float(np.mean([v[z, y, x] - v[z - R:z + R + 1, y - R:y + R + 1, x - R:x + R + 1].mean() for z, y, x in ok])) if ok else 0.0
    return dict(n=int(len(pts)), per_1000=float(len(pts) / max(mask.sum(), 1) * 1e3), depth=depth, depth_over_sd=depth / float(v[mask].std()))

class TexGen:
    """3-D Gaussian field with a radial 3-D spectrum tuned so a measurement functional of the
    (masked, filtered) field matches a target slice-patch PSD T(kc)."""
    def __init__(self, shape, kc, T, seed):
        rng = np.random.default_rng(seed)
        kz = np.fft.fftfreq(shape[0])[:, None, None]; ky = np.fft.fftfreq(shape[1])[None, :, None]; kx = np.fft.fftfreq(shape[2])[None, None, :]
        self.k3 = np.sqrt(kz ** 2 + ky ** 2 + kx ** 2).astype(np.float32); self.kc, self.T = kc, T
        self.white = np.fft.fftn(rng.standard_normal(shape, dtype=np.float32))
        self.S = np.interp(self.k3, kc, T, left=T[0], right=0.0).astype(np.float32)
    def field(self):
        return np.real(np.fft.ifftn(self.white * np.sqrt(self.S))).astype(np.float32)
    def correct(self, measured_radial, floor=0.0):
        meas = np.asarray(measured_radial); ratio = np.where(meas > 0, self.T / np.maximum(meas, 1e-12), 0.0)
        ratio = np.clip(ratio, 0.0, 10.0)
        self.S = self.S * np.interp(self.k3, self.kc, ratio, left=ratio[0], right=0.0).astype(np.float32)

def class_radial(vol, mask, ps):
    Pm, n = CS.patch_psd(np.asarray(vol, np.float64), mask, 2, ps=ps)
    return (np.array(CS.radial(Pm, ps)) if n else None), n

def real_estimates(vol, s, ws, labels, real, crop, noise_vol=None):
    """real signal band powers and SNR per class (class_spectra estimator), plus Pn per patch size.
    noise_vol: a noise field on the real's scale used as the reference instead of the crop."""
    step1 = json.load(open(MOUT / f"class_spectra_{vol}.json")); f = CS.floor_ratio(real, crop)
    if noise_vol is not None:
        Pn_ps = {ps: CS.patch_psd(np.asarray(noise_vol, np.float64), np.ones(noise_vol.shape, bool), 2, ps=ps)[0] for ps in (32, 16)}
    else:
        Pn_ps = {ps: CS.patch_psd(crop, np.ones(crop.shape, bool), 1, ps=ps)[0] * f for ps in (32, 16)}
    est = {}
    for cl, e in step1["classes"].items():
        ps = e["patch_px"]; k = CS.AS._kgrid(ps)
        m = np.stack([ndimage.binary_erosion(sl, iterations=CS.ERODE) for sl in labels == int(cl)])
        Pr, _ = CS.patch_psd(real, m, 2, ps=ps); Ps = np.clip(Pr - Pn_ps[ps], 0, None)
        est[cl] = dict(patch_px=ps, bands_real=CS.bands(Ps, k), snr_real={b: CS.bands(Ps, k)[b] / CS.bands(Pn_ps[ps], k)[b] for b in BANDS},
                       real_signal_radial=CS.radial(Ps, ps), mask=m)
    return step1, f, Pn_ps, est

def calibrate_means(src, cfg0, filt, labels_full, rounds=2, calib_ids=None, scale_elements=False):
    """scale the intensity contrast (class minus background) of the THICK classes so their class means
    AFTER the wedge equal the config's measured means (rounds: render and measure; the factors are
    applied in round 0 only). Thin or small classes (membranes, ribosome balls, microtubules) and the
    objects/membranes keep the configured contrasts: their label-region means are diluted by the label geometry and
    matching them inflates the ghost power in the background far beyond reality.
    calib_ids: the class ids to calibrate (None = all); scale_elements: also scale objects and
    membranes by the median factor of the calibrated classes."""
    cfg = copy.deepcopy(cfg0); names = list(cfg0["classes"]); fr = RL.measure_classes(src)
    bg = max(names, key=lambda n: fr.get(n, {}).get("frac", 0)); Ib = cfg0["classes"][bg]["intensity"]; log = []
    masks = {n: (labels_full == (0 if n == 'background' else int(n))) for n in names}
    # calibrated = the classes in calib_ids, i.e. the classes the per-class spectrum estimator can measure
    # (>= 20 patches of 16 px in their eroded interior: organelle lumina); the label-region means of
    # small elements are not a contrast target.
    thick = {n: bool(masks[n].any()) and (calib_ids is None or any(int(i) in calib_ids for i in src.ids_of[n])) for n in names}
    for rnd in range(rounds):
        clean, _ = ARMS.render(src, cfg); w = filt(clean.astype(np.float32)); got = {n: (float(w[masks[n]].mean()) if masks[n].any() else None) for n in names}
        gb = got[bg]; fac = {}
        for n in names:
            if n == bg or got[n] is None:
                continue
            tgt = cfg0["classes"][n]["intensity"] - Ib; g = got[n] - gb
            fac[n] = float(np.clip(tgt / g, 0.5, 4.0)) if abs(g) > 1e-9 * abs(tgt) + 1e-12 else 1.0
            if thick[n] and rnd == 0:
                cfg["classes"][n]["intensity"] = float(Ib + (cfg["classes"][n]["intensity"] - Ib) * fac[n])
        if scale_elements and rnd == 0:
            gm = float(np.median([v for n, v in fac.items() if thick[n]])) if fac else 1.0
            for n in names:
                e = cfg["classes"][n]
                for o in e.get("objects", []):
                    o["contrast"] = float(o["contrast"] * gm)
                if e.get("membrane", {}).get("enabled"):
                    e["membrane"]["contrast"] = float(e["membrane"]["contrast"] * gm)
            log.append(dict(element_factor=gm))
        log.append(dict(round=rnd, background=bg, thick=thick, got=got, target={n: cfg0["classes"][n]["intensity"] for n in names},
                        factors=fac, applied={n: cfg["classes"][n]["intensity"] for n in names}))
    return cfg, log

def calibrate_geometric(src, cfg0, filt, labels_full, nmpp):
    """Contrast BEFORE the wedge = measured real contrast / geometric attenuation of the class shape.
    The wedge is linear, so the drop of an object's in-region mean depends on its shape only: the label
    mask of each class (1 inside, 0 outside) is wedged on its own and its mean inside the mask read.
    Nothing is measured on the composite image (no cross-talk between classes, no post-wedge label
    misalignment). Objects: a sphere of the spec's mean radius, wedged in a small cube; membrane layers
    (thin rims): the attenuation of the thinnest label class. The background intensity is kept; the
    wedged composite is re-centred afterwards so the background class mean equals its measured value
    (a global offset only)."""
    cfg = copy.deepcopy(cfg0); names = list(cfg0["classes"]); fr = RL.measure_classes(src)
    bg = max(names, key=lambda n: fr.get(n, {}).get("frac", 0)); Ib = cfg0["classes"][bg]["intensity"]; att = {}
    for n in names:
        if n == bg:
            continue
        m = (labels_full == (0 if n == 'background' else int(n)))
        if not m.any():
            continue
        att[n] = float(filt(m.astype(np.float32))[m].mean())
        cfg["classes"][n]["intensity"] = float(Ib + (cfg0["classes"][n]["intensity"] - Ib) / max(att[n], 0.05))
    def ball_att(r_px):
        n = int(max(32, 8 * r_px)); zz, yy, xx = np.mgrid[:n, :n, :n] - n // 2
        b = (zz ** 2 + yy ** 2 + xx ** 2 <= r_px ** 2).astype(np.float32); return float(filt(b)[b > 0].mean())
    obj = {}; mem_att = min(att.values()) if att else 1.0
    for n in names:
        e = cfg["classes"][n]
        for o in e.get("objects", []):
            r = max(0.5, float(np.mean(o["r_nm"])) / nmpp); a = ball_att(r); obj[f"{n}/{o.get('kind', 'object')} r={r:.1f}px"] = a
            o["contrast"] = float(o["contrast"] / max(a, 0.05))
        if e.get("membrane", {}).get("enabled"):
            e["membrane"]["contrast"] = float(e["membrane"]["contrast"] / max(mem_att, 0.05))
    log = [dict(mode="geometric", background=bg, attenuation=att, factors={n: 1 / max(a, 0.05) for n, a in att.items()}, object_attenuation=obj,
                membrane_layer_attenuation=mem_att, target={n: cfg0["classes"][n]["intensity"] for n in names}, applied={n: cfg["classes"][n]["intensity"] for n in names})]
    return cfg, log

def build(vol, seed=0, noise_ref=None, calib="organelles", texture=True, tag="", config_path=None, use_transfer=True):
    """calib: 'geometric' (calibrate_geometric), 'organelles' (classes with a measured spectrum), 'all' (every class, objects and membranes
    by the median factor; one round applied, one reported), 'none'. texture=False: elements only.
    tag: output name prefix instead of BUILD (stacks and JSON), e.g. 'E' -> E_clean.tif, build_<vol>_E.json."""
    t0 = time.time(); s = VR.spec(vol); ws = VR.window_spec(s); cryo = s["modality"] == "cryoet"
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float64), ws)
    labels_full = RL._read_volume(str(s["labels"])); labels = window(labels_full, ws); crop = CS.load_crop(s)
    noise_vol = None; sfx = ""
    step1, f, Pn_ps, est = real_estimates(vol, s, ws, labels, real, crop, noise_vol)
    src, cfg0, _ = ARMS.load(vol, fit_noise=False)
    if config_path:                                        # a config tuned in the tuner's pipeline preview (build it with --calib none)
        cfg0 = json.load(open(config_path))
    cfg = P0D.modified_cfg(cfg0, "notex"); d = STK / vol; d.mkdir(parents=True, exist_ok=True)
    transfer = None
    if cryo and use_transfer:                              # the config's own transfer over the measured one
        import pipeline_preview as PP
        transfer = PP.resolve_transfer(vol, cfg0, transfer_of(vol, s))
    cfg.pop("transfer", None)
    if transfer is not None:                               # the transfer's low-pass sets the resolution: no renderer PSF on top
        cfg["psf_sigma"] = 0.0
    res = dict(volume=vol, display_name=VR.NAME[vol], modality=s["modality"], floor_ratio=f, seed=seed, steps={}, config=str(config_path or s["config"]))
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s] {vol}:", *a, flush=True)
    # ---- 2. discrete layer (+ FIB-SEM dot calibration) --------------------------------------------
    cyt_cl = cytosol_of(vol, s) if not cryo else None
    if not cryo and cyt_cl in cfg["classes"]:
        cl = cyt_cl; cyt = labels == int(cl); noise = emp_field(crop, real.shape, seed + 100)
        target = dot_stats(real, cyt, crop, f); cal = dict(target=target, rounds=[])
        for rnd in range(2):
            clean, _ = ARMS.render(src, cfg); got = dot_stats(window(clean.astype(np.float64), ws) + noise, cyt, crop, f)
            rc = float(np.clip(target["per_1000"] / max(got["per_1000"], 1e-9), 0.5, 2.0)); rd = float(np.clip(target["depth"] / (got["depth"] if got["depth"] else 1e-9), 0.5, 2.0))
            cal["rounds"].append(dict(got=got, coverage_factor=rc, contrast_factor=rd))
            log(f"dots round {rnd}: real {target['per_1000']:.2f}/1000 depth {target['depth']:.1f}; render {got['per_1000']:.2f}/1000 depth {got['depth']:.1f} -> coverage x{rc:.2f} contrast x{rd:.2f}")
            for o in cfg["classes"][cl]["objects"]:
                o["coverage"] = float(o["coverage"] * rc); o["contrast"] = float(o["contrast"] * rd)
        res["steps"]["dots"] = cal
    discrete, _ = ARMS.render(src, cfg); discrete = discrete.astype(np.float32); tifffile.imwrite(d / "discrete_clean.tif", discrete)
    log("discrete layer rendered", discrete.shape)
    # ---- 3. wedge ---------------------------------------------------------------------------------
    filters = {"none": lambda v: np.asarray(v, np.float32)}
    if cryo:
        tl = tilt_of(vol, s, crop); p3, axes = WC.spec3(crop); q, kz, kp = WC.plane(p3, axes, 2 if tl["axis"] == 1 else 1); cent, prof = WC.angular(q, kz, kp)
        sm = float(tl.get("smooth_deg", APODISE_DEG))
        if tl.get("profile") == "synthetic":
            ac, aw = WG.synthetic_weight(*tl["fan"]); log(f"angular weight: synthetic fan {tl['fan']} (measured profile not trusted)")
        else:
            ac, aw = WG.angular_weight(cent, prof, smooth_deg=sm); log(f"angular weight: measured profile, apodised with sigma {sm:.0f} deg")
        radial = None
        if transfer is not None:
            import contrast_transfer as CT
            radial = CT.radial_weight(float(s["nmpp"]), transfer); res["steps"]["transfer"] = dict(transfer, psf_sigma=0.0)
            log(f"contrast transfer: {CT.describe(transfer)} (PSF 0)")
        filters["soft"] = lambda v: WG.apply_angular(v, tl["axis"], ac, aw, radial=radial)
        if tl.get("tilt_range"):
            filters["binary"] = lambda v: WG.apply_wedge(v, tl["axis"], tl["tilt_range"], tl["sign"])
        res["steps"]["wedge"] = dict(axis=tl["axis"], tilt_range=tl["tilt_range"], sign=tl["sign"], smooth_deg=sm, profile=tl.get("profile", "measured"), angle_centres=ac.tolist(), weight=aw.tolist(),
                                     binary_sampled_fraction=(WG.sampled_fraction(real.shape, tl["axis"], tl["tilt_range"], tl["sign"]) if tl.get("tilt_range") else None))
        log("angular weight (deg: w):", " ".join(f"{c:+.0f}:{w:.2f}" for c, w in zip(ac[::3], aw[::3])))
    main = "soft" if cryo else "none"
    if sfx:
        filters = {main: filters[main]}
    # ---- 4. texture (per filter: the remainder depends on what the wedge did to the discrete layer) --
    def textures(discrete, filters=filters, cleans=None, texinfo=None):
        cleans = {"discrete": discrete} if cleans is None else cleans; texinfo = {} if texinfo is None else texinfo
        for fname, filt in filters.items():
            base = filt(discrete); basew = window(base, ws); tex = np.zeros(labels_full.shape, np.float32); info = {}
            for cl, e in est.items():
                ps = e["patch_px"]; kc = CS.kcentres(ps); br, _ = class_radial(basew, e["mask"], ps)
                T = np.clip(np.array(e["real_signal_radial"]) - br, 0, None)
                if not texture:
                    info[cl] = dict(added=False, reason="texture disabled", discrete_radial=br.tolist(), target_radial=T.tolist()); continue
                if T.sum() <= 0 or e["bands_real"]["mid"] <= 0:
                    info[cl] = dict(added=False, reason="no excess over the discrete layer"); continue
                g = TexGen(labels_full.shape, kc, T, seed + 7 * int(cl)); m_full = labels_full == int(cl)
                for it in range(3):                                   # raw field: slice-patch PSD -> T
                    fld = g.field(); mr, _ = class_radial(window(fld, ws), e["mask"], ps); g.correct(mr)
                fld = g.field(); masked = np.where(m_full, fld, 0).astype(np.float32)
                mr, _ = class_radial(window(filt(masked), ws), e["mask"], ps); g.correct(mr)   # one round after mask + wedge
                fld = g.field(); masked = np.where(m_full, fld, 0).astype(np.float32); mr2, _ = class_radial(window(filt(masked), ws), e["mask"], ps)
                tex += masked
                info[cl] = dict(added=True, target_total=float(T.sum()), achieved_total=float(mr2.sum()), sd=float(fld.std()),
                                target_radial=T.tolist(), achieved_radial=mr2.tolist(), discrete_radial=br.tolist())
            texinfo[fname] = info
            clean = filt(discrete + tex)
            if cryo and calib == "geometric" and fname != "none":
                off = float(Ib_bg - clean[bg_mask].mean()); clean = clean + off; recentre[fname] = off
            elif cryo and fname == "soft":                      # the clean's level is the real's: its window mean is set to the real window's mean,
                off = float(real.mean() - window(clean, ws).mean()); clean = clean + off   # with or without a transfer (the level solve leaves the constant free)
                res["steps"]["transfer" if transfer is not None else "wedge"]["mean_shift"] = off; log(f"clean level set to the real's window mean ({real.mean():.2f}; shift {off:+.2f})")
            base_tag = tag or "BUILD"
            tag_ = {"soft": base_tag, "none": f"{base_tag}_nowedge" if cryo else base_tag, "binary": f"{base_tag}_binary"}[fname] + sfx
            cleans[tag_] = clean.astype(np.float32); tifffile.imwrite(d / f"{tag_}_clean.tif", cleans[tag_])
            if fname == main:
                tifffile.imwrite(d / f"{base_tag}{sfx}_texture.tif", tex); texinfo["_tex"] = tex; cleans["discrete_wedged"] = base.astype(np.float32) if cryo else None
            log(f"filter {fname}: texture in classes {[c for c, i in info.items() if i['added']]}")
        return {k: v for k, v in cleans.items() if v is not None}, texinfo
    if cryo:
        cleans, texinfo = {"discrete": discrete}, {}; res["steps"]["mean_calibration"] = {}; cfg_base = copy.deepcopy(cfg); recentre = {}
        frm = RL.measure_classes(src); bg_name = max(cfg["classes"], key=lambda n: frm.get(n, {}).get("frac", 0))
        Ib_bg = cfg["classes"][bg_name]["intensity"]; bg_mask = (labels_full == (0 if bg_name == 'background' else int(bg_name)))
        for fname, filt in filters.items():
            if fname == "none" or calib == "none":
                cfg_f, clog = cfg_base, []
            elif calib == "geometric":
                cfg_f, clog = calibrate_geometric(src, cfg_base, filt, labels_full, s["nmpp"])
            else:
                cfg_f, clog = calibrate_means(src, cfg_base, filt, labels_full, calib_ids=None if calib == "all" else {int(c) for c in est}, scale_elements=(calib == "all"))
            disc_f, _ = ARMS.render(src, cfg_f); disc_f = disc_f.astype(np.float32); res["steps"]["mean_calibration"][fname] = clog
            if fname == main:
                tifffile.imwrite(d / f"{(tag + '_') if tag else ''}discrete{sfx}_clean.tif", disc_f); cleans["discrete"] = disc_f; cfg = cfg_f
            textures(disc_f, {fname: filt}, cleans, texinfo)
            if clog and clog[0].get("mode") == "geometric":
                c = clog[0]; log(f"filter {fname}: geometric attenuation " + " ".join(f"{n}:{a:.2f}" for n, a in c["attenuation"].items()) + " | objects " + " ".join(f"{k}:{a:.2f}" for k, a in c["object_attenuation"].items()) + f" | membrane layers {c['membrane_layer_attenuation']:.2f} | recentre {recentre.get(fname, 0):+.4f}")
                res["steps"].setdefault("recentre", {})[fname] = recentre.get(fname, 0.0)
            elif clog:
                fr = [c for c in clog if "factors" in c]; ef = [c["element_factor"] for c in clog if "element_factor" in c]
                log(f"filter {fname}: post-wedge contrast factors round 0 " + " ".join(f"{n}:{v:.2f}{'*' if fr[0]['thick'][n] else ''}" for n, v in fr[0]["factors"].items()) + " | check round " + " ".join(f"{n}:{v:.2f}" for n, v in fr[-1]["factors"].items()) + " (* = applied)" + (f" | objects, membranes x{ef[0]:.2f}" if ef else ""))
    else:
        cleans, texinfo = textures(discrete)
    # ---- 5. FIB-SEM: detector on the full clean, one coverage correction if it overshoots ---------
    if not cryo and "dots" in res["steps"]:
        cl = cyt_cl; cyt = labels == int(cl); noise = emp_field(crop, real.shape, seed + 100); cal = res["steps"]["dots"]
        got = dot_stats(window(cleans[(tag or "BUILD") + sfx].astype(np.float64), ws) + noise, cyt, crop, f); cal["after_texture"] = got
        log(f"dots after texture: {got['per_1000']:.2f}/1000 (real {cal['target']['per_1000']:.2f})")
        if got["per_1000"] > 1.15 * cal["target"]["per_1000"]:
            rc = cal["target"]["per_1000"] / got["per_1000"]; cal["coverage_factor_after_texture"] = rc; keep = (copy.deepcopy(cfg), discrete, cleans, texinfo)
            for o in cfg["classes"][cl]["objects"]:
                o["coverage"] = float(o["coverage"] * rc)
            discrete, _ = ARMS.render(src, cfg); discrete = discrete.astype(np.float32); cleans, texinfo = textures(discrete)
            got2 = dot_stats(window(cleans["BUILD"].astype(np.float64), ws) + noise, cyt, crop, f); cal["after_correction"] = got2
            log(f"coverage x{rc:.2f}, texture recomputed: dots {got2['per_1000']:.2f}/1000")
            if got2["per_1000"] > 0.95 * got["per_1000"]:               # the texture, not the dots, sets the count: keep the calibrated population
                cal["correction_kept"] = False; cfg, discrete, cleans, texinfo = keep
                for tag in ("discrete", "BUILD"):
                    tifffile.imwrite(d / f"{tag}_clean.tif", cleans[tag])
                tifffile.imwrite(d / "BUILD_texture.tif", texinfo["_tex"])
                log("correction reverted (count unchanged: the texture sets the detector count)")
            else:
                cal["correction_kept"] = True; tifffile.imwrite(d / "discrete_clean.tif", discrete)
    saved = dict(cfg, transfer=cfg0["transfer"]) if isinstance(cfg0.get("transfer"), dict) else cfg   # keep the input config's transfer override
    json.dump(saved, open(d / f"{tag or 'BUILD'}{sfx}_config.json", "w"), indent=1)
    res["noise_reference"] = noise_ref or "crop"; res["calibration"] = calib; res["texture_enabled"] = texture; res["tag"] = tag or "BUILD"; res["transfer"] = transfer
    # ---- metric and panel -------------------------------------------------------------------------
    rest = {cl: {k: v for k, v in e.items() if k != "mask" and k != "real_signal_radial"} for cl, e in est.items()}
    texinfo.pop("_tex", None); res["real"] = rest; res["texture"] = texinfo; res["arms"] = {}
    if (PATHS.RENDERS / "stacks" / vol / "pair_s0_clean.tif").exists():                       # optional comparison render (absent for session volumes)
        cur = tifffile.imread(PATHS.RENDERS / "stacks" / vol / "pair_s0_clean.tif").astype(np.float32); cleans["stored render"] = cur
    p0rem = PATHS.MEASURED / "stacks" / vol / "cur+rem_clean.tif"
    if p0rem.exists():
        cleans["stored render + remainder"] = tifffile.imread(p0rem).astype(np.float32)
    for a, v in cleans.items():
        res["arms"][a] = P0D.metric(vol, s, ws, labels, {cl: dict(patch_px=e["patch_px"], bands_real=e["bands_real"]) for cl, e in est.items()}, Pn_ps, window(v.astype(np.float64), ws))
    names = step1.get("label_names", {})
    for cl in est:
        print(f"  class {cl} {names.get(cl, '')}: real SNR " + " ".join(f"{est[cl]['snr_real'][b]:.2f}" for b in BANDS))
        for a in cleans:
            r = res["arms"][a][cl]
            print(f"     {a:18s} SNR " + " ".join(f"{r['snr'][b]:.2f}" for b in BANDS) + " | render/real " + " ".join(f"{(r['signal_ratio'][b] if r['signal_ratio'][b] is not None else float('nan')):.2f}" for b in BANDS))
    json.dump(res, open(OUT / f"build_{vol}{'_' + noise_ref if noise_ref else ''}{'_' + tag if tag else ''}.json", "w"), indent=1)
    noise = noise_vol if noise_vol is not None else emp_field(crop, real.shape, seed + 100); z = real.shape[0] // 2; y0 = x0 = max(0, real.shape[1] // 2 - 100); sl = (z, slice(y0, y0 + 200), slice(x0, x0 + 200))
    v = np.percentile(real[z], [1, 99]); cols = ["real"] + [c for c in cleans if c != "stored render"] + (["stored render"] if "stored render" in cleans else [])
    fig, ax = plt.subplots(2, len(cols), figsize=(2.6 * len(cols), 5.6))
    for j, name in enumerate(cols):
        c = real if name == "real" else window(cleans[name].astype(np.float64), ws); nz = real if name == "real" else c + noise
        for i, im in enumerate((c, nz)):
            ax[i, j].imshow(im[sl], cmap="gray", vmin=v[0], vmax=v[1], interpolation="nearest"); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        ax[0, j].set_title(name, fontsize=8)
    ax[0, 0].set_ylabel("clean (first column: real)"); ax[1, 0].set_ylabel("plus empirical noise")
    fig.suptitle(f"{res['display_name']} clean side, z={z}, 200 px, same contrast", fontsize=10); fig.tight_layout(); fig.savefig((OUT / "panels") / f"build_{vol}{'_' + noise_ref if noise_ref else ''}{'_' + tag if tag else ''}.png", dpi=100); plt.close(fig)
    log("done")

if __name__ == "__main__":
    arg = lambda k, dflt=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else dflt
    cfgp = arg("--config")
    nr, calib, tag = arg("--noise"), arg("--calib", "organelles"), arg("--tag", "")
    vols = [a for a in sys.argv[1:] if not a.startswith("--") and a not in (nr, calib, tag, cfgp)]
    for v in vols:
        build(v, noise_ref=nr, calib=calib, texture="--no-texture" not in sys.argv, tag=tag, config_path=cfgp, use_transfer="--no-transfer" not in sys.argv)
