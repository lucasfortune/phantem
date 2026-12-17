# PhantEM

PhantEM builds synthetic benchmark pairs for denoising volumetric electron microscopy (FIB-SEM and
cryo-ET). A pair is a clean volume and a noisy volume of the same content. The clean volume is
rendered from the segmentation labels of a real volume, and the noise is taken from a noise-only
crop of the same acquisition.

This repository holds the browser application that is described in the paper, with the render,
noise, build and scoring code behind it. It holds no image data.

- Paper: [bioRxiv preprint, doi:10.64898/2026.12.15.774264](https://doi.org/10.64898/2026.12.15.774264)
- Benchmark pairs of the paper: [Zenodo, doi:10.5281/zenodo.22084921](https://doi.org/10.5281/zenodo.22084921)
- Licence: BSD-3-Clause

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 or newer (tested with 3.14). PyTorch is needed only for the scores of a build.

## Start

```bash
python renderer/tuner_server.py --port 8765
```

Then open `http://127.0.0.1:8765` in a browser. The server runs on your machine and reads the
files from its file system, so the paths you enter on the first page are paths on that machine.

## What you need

| Input | Format |
| --- | --- |
| Raw volume | TIFF, MRC or NPY stack (Z, Y, X) |
| Label volume | integer labels, same shape as the raw volume |
| Noise-only crop | a stack from the same acquisition that shows no structure, for example resin or ice |
| Voxel size | nm per pixel |
| Modality | FIB-SEM or cryo-ET. For cryo-ET also the tilt axis and the tilt range, which the application can detect from the crop. |

The application uses the whole raw volume as the window, so crop the volume and its labels to the
region you want before you start.

## The four pages

1. **Declarations.** Enter the files, the voxel size and the modality.
2. **Classes.** Give every label class a name and a role (for example membrane, lumen, cytosol).
3. **Measured nodes.** The application measures what the build needs from the real volume. For
   FIB-SEM this is a chain of steps that add texture and objects class by class. For cryo-ET it is
   the missing wedge and the contrast transfer.
4. **Judgement.** Compare a real slice with the preview, adjust the controls, save the
   configuration, build the full volumes and score a build.

## Where the results go

Everything the application writes goes to `data/` in this repository. Set the environment variable
`PHANTEM_DATA` to use another folder.

| Folder | Content |
| --- | --- |
| `data/results/sessions/<id>/` | your declarations and the configuration of each volume |
| `data/results/stacks/<id>/` | the built volumes: `<tag>_clean.tif`, `<tag>__emp_noisy.tif` and further noise seeds |
| `data/results/tuner_configs/` | configurations saved from the judgement page |
| `data/results/panels/`, `logs/` | review panels and logs of the jobs |
| `data/measurements/` | class spectra and discriminator records |

## Volumes you declared earlier

Every volume you start is stored under `data/results/sessions/<id>/` with its declarations. The list at
the top of the first page shows these volumes, so you can continue with one of them without typing
the paths again. The files themselves stay where they are, and the stored paths point to them.

## Code

All modules are in `renderer/` and import each other by name. `renderer/paths.py` defines the
folders.

| Part | Modules |
| --- | --- |
| Application | `tuner_server.py`, `tuner.html`, `input_checks.py` |
| Renderer | `render_layers.py` |
| Sessions and jobs | `session_registry.py`, `prepare_jobs.py`, `build_jobs.py`, `pipeline_preview.py` |
| Clean volume, cryo-ET | `build_clean.py`, `wedge.py`, `wedge_check.py`, `contrast_transfer.py` |
| Clean volume, FIB-SEM | `recipe_fibsem.py`, `compose_fibsem.py`, `dot_populations.py`, the `*_tool.py` modules, `tool_common.py`, `review_panel.py` |
| Noise | `noise_arms.py`, `empirical_noise.py`, `spectral_noise.py`, `noise_fit.py`, `fit_axial.py`, `fit_banding.py`, `noise_metrics.py`, `arms.py` |
| Scores | `score_criteria.py`, `class_spectra.py`, `structure_spectra.py`, `discriminator.py`, `noise_discriminator.py`, `planted_defects.py` |
| Volumes and folders | `volumes.py`, `window_metrics.py`, `paths.py` |

## Citation

If you use PhantEM, please cite the paper:

> Fortune, L. and Kollmannsberger, P. (2026). PhantEM: benchmark pairs for denoising volumetric
> electron microscopy. bioRxiv. https://doi.org/10.64898/2026.12.15.774264

```bibtex
@article{Fortune2026PhantEM,
  author  = {Fortune, Lucas and Kollmannsberger, Philip},
  title   = {{PhantEM}: benchmark pairs for denoising volumetric electron microscopy},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.15.774264}
}
```
