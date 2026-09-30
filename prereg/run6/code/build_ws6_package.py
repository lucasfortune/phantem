"""Assemble the run-6 workstation package (laptop).

    python build_ws6_package.py [--out ../workstation_run6_package] [--tar]

The package mirrors the laptop's phantem/ layout, so every script resolves its inputs through
`run6/volumes.py` exactly as on the laptop. Sidecars and renderer are the kernel-fixed laptop copies
(the workstation's older copies must not be used: their fitted angles differ, RUN6_PLAN Decisions
2026-09-30). The build refuses to run if the packaged renderer differs from the canonical one.
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WP = "workstation_package"
FILES = [
    f"{WP}/ws_common.py", f"{WP}/ws_t1.py", f"{WP}/ws_render_stacks.py", f"{WP}/ws_t2_careamics.py",
    f"{WP}/requirements.txt", f"{WP}/run5/ws_run5_verify.py",
    "held_out_fibsem/tomogram.tif", "held_out_fibsem/labels.tif", "held_out_fibsem/noise_crop.tif",
    "held_out_fibsem/noise_crop.tif.noisefit.json", "held_out_fibsem/hela2_config_frozen.json",
    "held_out_fibsem/crop_provenance.json",
    "held_out_stack/real_crop.tif", "held_out_stack/labels_crop.tif", "held_out_stack/noise_crop.tif",
    "held_out_stack/noise_crop.tif.noisefit.json", "held_out_stack/25jul29a_config_frozen.json",
    "held_out_stack/run5_partC_rank.py", "held_out_stack/run5_partC_results.json",
    "workstation_run5_deliverables/deliverables_run5b_v2/windows/EVN_work.mrc",
    "workstation_run5_deliverables/deliverables_run5b_v2/windows/ODD_work.mrc",
    "workstation_run5_deliverables/deliverables_run5b_v2/windows/windows_meta.json",
    "workstation_run5_deliverables/deliverables_run5b_v2/run5_verify_report.json",
    "analysis_ranking_stats.json",
    "write_up/feedback/RUN6_PLAN.md", "write_up/feedback/ADDENDUM_heldout_run6.md",
]
DIRS = [f"{WP}/renderer_code", f"{WP}/configs_final", "held_out_cz/36185", "held_out_cz/36176",
        "run6/partb", "run6/selftest_logs", "run6/struct_axis"]
RUN6 = ["volumes.py", "arms.py", "envelopes.py", "emp_noise.py", "t1_run6.py", "stats.py", "partc.py",
        "ml6.py", "ws6_ml.py", "ws6a.py", "ws6_partc_ml.py", "ws6_a8_a12.py", "struct_axis_acf.py",
        "build_ws6_package.py", "WORKSTATION_BRIEF_RUN6.md"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "raw", "recon", "*.part")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "workstation_run6_package"))
    ap.add_argument("--tar", action="store_true")
    a = ap.parse_args()
    for f in ("render_layers.py", "spectral_noise.py", "noise_fit.py", "fit_axial.py", "fit_banding.py",
              "input_checks.py", "noise_metrics.py"):
        if not filecmp.cmp(ROOT / "renderer_code" / f, ROOT / WP / "renderer_code" / f, shallow=False):
            raise SystemExit(f"{WP}/renderer_code/{f} differs from renderer_code/{f}: sync first")
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    for f in FILES:
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, out / f)
    for d in DIRS:
        shutil.copytree(ROOT / d, out / d, ignore=SKIP)
    nc = out / WP / "noise_crops"; nc.mkdir(parents=True)
    import volumes as VR
    for v in VR.DEV:
        c = VR.spec(v)["crop"]
        shutil.copy2(c, nc / c.name); shutil.copy2(str(c) + ".noisefit.json", nc / (c.name + ".noisefit.json"))
        for b in VR.spec(v)["bg_crops"]:
            dst = out / b.relative_to(ROOT); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(b, dst)
    for f in RUN6:
        shutil.copy2(HERE / f, out / "run6" / f)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"package: {out} ({size / 1e9:.2f} GB)")
    if a.tar:
        t = out.with_suffix(".tar.gz")
        with tarfile.open(t, "w:gz") as tf:
            tf.add(out, arcname=out.name)
        print("tar:", t, f"{t.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(HERE))
    main()
