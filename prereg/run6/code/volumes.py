"""Run-6 volume registry: the six development volumes plus the held-out volumes (RUN6_PLAN §5.4, §7.3).

    python volumes.py            # self-test: every registered input exists and has the declared shape

`spec(vol)` returns one dict per volume with absolute paths, so `arms.py`, `t1_run6.py` and
`partc.py` do not need to know where a volume lives:

  tomogram, labels, crop     real stack, label volume, background (noise-fit) crop; the crop's
                             sidecar is `<crop>.noisefit.json`
  config                     the frozen structure config (development: `configs_final/<vol>.json`)
  nmpp                       nm per pixel, as rendered
  z, ywin, xwin              evaluation window (`ws_common.window` semantics)
  bg_crops                   E_bg crop pair (development only; None = E_bg not defined)
  modality                   'fibsem' | 'cryoet'
  swap_in, swap_x            SWAP donors (a list for held-out volumes: each is its own arm)
  donor                      DONOR-arm label donor (development only)
  half_dose_sd               frozen half-dose amplitude for part C (None = not yet measured)
  halves                     real even/odd half windows for part C (None = not yet reconstructed)
  struct_axis                structN2V mask axis (CAREamics value; 'vertical' blanks neighbours along y)

The development entries are ws_common.VOLUMES unchanged, pointed at the same files the run-2
package uses. Held-out windows are the whole stored volume ("held-out = whole working volume").
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT / "workstation_package"
sys.path.insert(0, str(PKG))
from ws_common import VOLUMES as DEV                                     # noqa: E402
sys.path.insert(0, str(HERE))
from envelopes import BG_CROPS as DEV_CROPS_BG                           # noqa: E402

MODALITY = {"macrophage2": "fibsem", "jurkat1": "fibsem", "Brno": "cryoet", "C.eleg": "cryoet",
            "Enco": "cryoet", "S.pombe": "cryoet"}
SWAP_IN = {"macrophage2": "jurkat1", "jurkat1": "macrophage2", "Brno": "S.pombe",
           "S.pombe": "Brno", "C.eleg": "Enco", "Enco": "C.eleg"}
SWAP_X = {"macrophage2": "Brno", "jurkat1": "S.pombe", "Brno": "macrophage2",
          "S.pombe": "jurkat1", "C.eleg": "macrophage2", "Enco": "jurkat1"}
DONOR = SWAP_IN
DEV_CRYO = ["Brno", "C.eleg", "Enco", "S.pombe"]
DEV_FIB = ["macrophage2", "jurkat1"]
R5 = ROOT / "workstation_run5_deliverables" / "deliverables_run5b_v2" / "windows"


def _dev(vol):
    s = DEV[vol]
    smp = PKG / "renderer_code" / "samples" / vol
    return dict(kind="dev", tomogram=smp / "tomogram.tif", labels=smp / "labels.tif",
                crop=PKG / "noise_crops" / s["crop"], config=PKG / "configs_final" / f"{vol}.json",
                nmpp=s["nmpp"], z=s["z"], ywin=s["ywin"], xwin=s["xwin"],
                bg_crops=[ROOT / "noise_samples" / c.split("_")[0] / "input_stacks" / f"{c}.npy"
                          for c in DEV_CROPS_BG[vol]],
                modality=MODALITY[vol], swap_in=SWAP_IN[vol], swap_x=SWAP_X[vol], donor=DONOR[vol],
                half_dose_sd=None, halves=None,
                struct_axis=RUN6_STRUCT_AXIS.get(vol, s["struct_axis"]))


def _held(folder, tomogram, labels, config, nmpp, shape, modality, half_dose_sd=None, halves=None):
    d = ROOT / folder
    return dict(kind="held_out", tomogram=d / tomogram, labels=d / labels, crop=d / "noise_crop.tif",
                config=d / config, nmpp=nmpp, z=(0, shape[0]), ywin=None, xwin=None, shape=shape,
                bg_crops=None, modality=modality,
                # §3: cryo-ET held-out SWAP-in = each development cryo-ET model, SWAP-x = macrophage2.
                # FIB-SEM (hela-2) mirrors it: SWAP-in = each development FIB-SEM model,
                # SWAP-x = the first development cryo-ET model. To be confirmed in the addendum.
                swap_in=DEV_CRYO if modality == "cryoet" else DEV_FIB,
                swap_x="macrophage2" if modality == "cryoet" else "Brno",
                donor=None, half_dose_sd=half_dose_sd, halves=halves, struct_axis=None)


HELD = {
    # run 5 held-out (CZ portal run 10456); part C inputs as run 5 (frozen half-dose sd 0.6661)
    "10456": _held("held_out_stack", "real_crop.tif", "labels_crop.tif", "25jul29a_config_frozen.json",
                   1.4985, (100, 399, 399), "cryoet", half_dose_sd=0.6661220202523661,
                   halves=dict(a=R5 / "EVN_work.mrc", b=R5 / "ODD_work.mrc", meta=R5 / "windows_meta.json",
                               frozen_origin=(125, 84, 18))),
    # FIB-SEM held-out: no quality reference (no frame split), part C does not apply
    "hela-2": _held("held_out_fibsem", "tomogram.tif", "labels.tif", "hela2_config_frozen.json",
                    4.0, (250, 400, 400), "fibsem"),
    # cryo-ET held-out, dataset 10513; halves + half-dose sd come from part B (workstation)
    "36185": _held("held_out_cz/36185", "tomogram.tif", "labels.tif", "config_frozen.json",
                   2.0579, (100, 400, 400), "cryoet"),
    "36176": _held("held_out_cz/36176", "tomogram.tif", "labels.tif", "config_frozen.json",
                   2.0579, (100, 400, 400), "cryoet"),
}
# structN2V mask axis for run 6 (decided by Lucas 2026-09-30, RUN6_PLAN label N12). Rule: mask along the
# direction of the stronger lag-1 correlation in the background crop's 2-D ACF
# (struct_axis_acf.py, struct_axis/struct_axis_acf.png). CAREamics 'horizontal' blanks along x,
# 'vertical' along y. ws_common.VOLUMES had C.eleg / Enco / S.pombe = 'horizontal' (never used in a
# scored ML run; crosses the correlation) and run 5 part D used 'horizontal' for 10456; all four are
# overridden here. macrophage2 / Brno / jurkat1 keep their (already aligned) 'vertical'.
RUN6_STRUCT_AXIS = {"C.eleg": "vertical", "Enco": "vertical", "S.pombe": "vertical",
                    "10456": "vertical", "hela-2": "vertical", "36185": "vertical", "36176": "vertical"}
for _v, _a in RUN6_STRUCT_AXIS.items():
    if _v in HELD:
        HELD[_v]["struct_axis"] = _a

# Part B deliverables for the DRG runs (workstation, partb/verify_drg.py): when present, the real
# halves (cut to the frozen window) and the half-dose amplitude are registered from them.
PARTB = ROOT / "workstation_run6_deliverables" / "partb"
for _v in ("36185", "36176"):
    _j = PARTB / _v / f"partb_{_v}.json"
    if _j.exists():
        import json as _json
        _r = _json.load(open(_j))
        if _r.get("gates_passed"):
            HELD[_v]["half_dose_sd"] = float(_r["half_dose_sd"])
            HELD[_v]["halves"] = dict(a=PARTB / _v / "half_A_work.tif", b=PARTB / _v / "half_B_work.tif")

ALL = list(DEV) + list(HELD)

# Names used in the paper (decided by Lucas 2026-09-30). Display only: code identifiers, paths and
# result keys keep the IDs above. COSEM = OpenOrganelle names; CZ = organism, or cell line / cell type
# for cultured mammalian cells.
PAPER_NAME = {"macrophage2": "COSEM-macrophage-2", "jurkat1": "COSEM-jurkat-1", "hela-2": "COSEM-hela-2",
              "Brno": "CZ-C.rein", "C.eleg": "CZ-C.eleg", "Enco": "CZ-E.hellem", "S.pombe": "CZ-S.pombe",
              "10456": "CZ-HEK293T", "36185": "CZ-DRG-1", "36176": "CZ-DRG-2"}


def spec(vol):
    if vol in DEV:
        return _dev(vol)
    if vol in HELD:
        return dict(HELD[vol])
    raise SystemExit(f"unknown volume {vol}; known: {ALL}")


def window_spec(s):
    """The subset `ws_common.window` reads."""
    return dict(z=s["z"], ywin=s["ywin"], xwin=s["xwin"])


def swap_donors(s, arm):
    d = s["swap_in"] if arm == "swap_in" else s["swap_x"]
    return list(d) if isinstance(d, (list, tuple)) else [d]


# =============================================================================================
def _selftest():                                                          # pragma: no cover
    import tifffile
    ok = True
    for v in ALL:
        s = spec(v)
        paths = [s["tomogram"], s["labels"], s["crop"], Path(str(s["crop"]) + ".noisefit.json"),
                 s["config"]] + list(s["bg_crops"] or [])
        if s["halves"]:
            paths += [s["halves"]["a"], s["halves"]["b"], s["halves"]["meta"]]
        miss = [str(p) for p in paths if not Path(p).exists()]
        good = not miss
        if good and s["kind"] == "held_out":
            shp = tuple(tifffile.TiffFile(s["tomogram"]).series[0].shape)
            lshp = tuple(tifffile.TiffFile(s["labels"]).series[0].shape)
            good = shp == s["shape"] == lshp
            miss = [f"shape {shp} / labels {lshp} vs {s['shape']}"] if not good else []
        good &= s["struct_axis"] in ("horizontal", "vertical") and v in PAPER_NAME
        for d in (swap_donors(s, "swap_in") + swap_donors(s, "swap_x")):
            good &= d in DEV and d != v
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {v:12s} {PAPER_NAME.get(v, '?'):19s} {s['kind']:8s} {s['modality']:6s} "
              f"swap_in {swap_donors(s, 'swap_in')} swap_x {swap_donors(s, 'swap_x')} axis {s['struct_axis']} {miss or ''}")
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":                                                # pragma: no cover
    raise SystemExit(_selftest())
