# PhantEM

Realism-validated synthetic benchmark pairs for denoising volumetric electron
microscopy (FIB-SEM and cryo-ET).

PhantEM generates benchmark pairs (a clean ground-truth volume plus a realistic noisy
sibling) in which both halves are anchored to a real acquisition: structure is a phantom
rendered from a real tomogram's own segmentation, and noise is a parametric spectral
model fitted to background crops of the same stack. The realism of the pairs is not
asserted but validated, by a three-claim protocol with negative controls, measured
real-versus-real reference envelopes, and pre-frozen acceptance criteria.

- Paper: [preprint link, TBD]
- Validated benchmark pairs (six volumes, plus all validation scores):
  Zenodo, DOI [10.5281/zenodo.22084921](https://doi.org/10.5281/zenodo.22084921)
- Licence: BSD-3-Clause (code); the Zenodo deposit is CC-BY-4.0.

## Repository layout

```
renderer_code/          the generator
  render_layers.py        phantom renderer (layered zero-sum rendering, membranes,
                          debris, PSF; deterministic and ROI-exact; self-test included)
  spectral_noise.py       the noise model: in-plane P(k,theta) + banding + two axial
                          correlation terms (v4), all zero-default
  noise_fit.py            noise-model fitting from background crops via the
                          difference-spectrum estimator (contamination-tolerant;
                          plateau and parameter-at-bound guards; self-test included)
  fit_axial.py, fit_banding.py, noise_metrics.py    fitting components
  input_checks.py         input-integrity checks (alignment with sub-voxel refinement,
                          distributional texture match, per-class offsets)
  tuner.html, tuner_server.py    the interactive tuning workbench

validation/             the validation protocol
  ws_common.py            volume registry, evaluation windows, metrics, and the FROZEN
                          acceptance criterion (single source of truth)
  ws_render_stacks.py     step 1: render full-depth pairs + negative controls
  ws_t1.py                step 2: residual-behavior tier (median/Gaussian/NLM/BM3D)
  ws_t2_careamics.py      step 3: ML tier (Noise2Void, structN2V via CAREamics),
                          training-transfer (T2) and residual behavior (T1)
  ws_refit.py             production-budget noise refits with axial diagnostics
  tune_check.py           per-volume scorecard for tuning iterations (minutes, not runs)
  phantom_qc.py           the structural corruption suite (claim C2)

figures_src/            scripts that regenerate every results figure from score files
requirements.txt        dependencies (torch + CUDA note inside)
```

## Installation

```bash
pip install -r requirements.txt
```

Python >= 3.9. The classical tiers need only numpy/scipy/scikit-image/tifffile.
BM3D needs `bm3d`; the ML tier needs `careamics` (install torch first with the CUDA
build matching your GPU). The versions used for the published results are recorded in
the Zenodo deposit (`scores/installed_versions.txt`).

## Data setup

The repository ships code only. To reproduce the published pairs and scores:

1. Download the Zenodo deposit (DOI above). Per volume it contains the labels, both
   render configurations, the background noise crop with its fitted model, the
   evaluation window, and the rendered pairs themselves.
2. The source tomograms are not redistributed here; obtain them from their archives
   (accessions in the paper's availability section and the deposit README): the four
   cryo-ET volumes from the CZ CryoET Data Portal (datasets 10301, 10477, 10438,
   10000), the two FIB-SEM volumes from OpenOrganelle (jrc_macrophage-2, jrc_jurkat-1).
3. Place per volume: `renderer_code/samples/<name>/tomogram.tif` and `labels.tif`,
   crops under `noise_crops/`, configs under `configs_final/` (and `configs_v2/`),
   matching the registry in `validation/ws_common.py`.

## Quickstart

The intended entry point is the interactive workbench:

```bash
python renderer_code/tuner_server.py     # then open tuner.html in a browser
```

Load a tomogram, its label volume, and a background crop. The workbench fits the noise
model from the crop automatically (cached as a `.noisefit.json` sidecar next to the
crop), renders live, and shows the input-integrity checks (noise purity, label
alignment, texture match) as pass/fail badges while you tune. Save the configuration
when the checks are green.

Everything the workbench does is also scriptable, for batch or headless use:

```bash
python renderer_code/noise_fit.py path/to/crop.npy       # fit a noise model directly
python validation/tune_check.py macrophage2 my_cfg.json  # scorecard for one config
python validation/ws_render_stacks.py                    # full pairs + negative controls
python validation/ws_t1.py                               # classical + BM3D tier
python validation/ws_t2_careamics.py                     # ML tier (GPU)
```

Self-tests (a good first run; they cover the renderer's invariants, the noise model's
zero-default contracts, and the fit's contamination recovery):

```bash
python renderer_code/render_layers.py --selftest
python renderer_code/noise_fit.py                        # no args = self-test
```

## Using PhantEM on your own data

You need a segmented volume (labels) and a background crop (a region without cellular
structure of interest; it does not need to be perfectly clean, the fit cancels static
content). Fit the noise, tune a configuration in the workbench until the built-in
integrity checks pass, then render and, if you want the realism certificate, run the
validation tiers against your real volume. The paper's protocol section describes what
each test certifies and what it deliberately does not.

## Citation

If you use PhantEM, please cite the paper [citation TBD on preprint publication] and
the data deposit (DOI 10.5281/zenodo.22084921).
