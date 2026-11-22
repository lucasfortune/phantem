"""Folders the code reads and writes.

All data lives under one folder, DATA. It is `data/` next to this folder, or the folder named by
the environment variable PHANTEM_DATA.

  RESULTS   data/results/          the declared volumes (sessions/<id>/), built stacks (stacks/<volume>/), records, panels, logs, saved configs
  MEASURED  data/measurements/     class spectra and discriminator records, with their stacks
  RENDERS   data/renders/          renders of the stored configs (stacks/<volume>/) and their analyses
"""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PHANTEM_DATA") or CODE.parent / "data").expanduser().resolve()
RESULTS = DATA / "results"
MEASURED = DATA / "measurements"
RENDERS = DATA / "renders"
