#!/usr/bin/env bash
# Part B for CZ-DRG-1 [36185] / CZ-DRG-2 [36176], step 2: full + even/odd reconstructions from ONE
# shared alignment (AreTomo3 -SplitSum 1, as run 5).
#
#   bash reconstruct_drg.sh 36185        (then 36176)
#
# What must come out (do not change): a full, an _EVN and an _ODD reconstruction, one alignment,
# CTF-corrected WBP at 20.579 A voxel (= 4 x 5.145 A raw), ~250 slices thick.
# Each tilt has 5 gain-corrected fractions, so one half gets 3 fractions and the other 2.
# verify_drg.py identifies the 3-fraction half from the noise floors and calls it half A.
#
# Geometry notes for the operator:
#  - The deposition was reconstructed with IMOD (fiducial alignment); no alignment files were
#    deposited, so the alignment is fresh here. Tilt angles are the raw -51..+51 (portal tilt
#    offset 0), so tilt-offset correction stays OFF (-TiltCor 0). The run-5 failure mode (a
#    tilt offset rotating the volume about the tilt axis) is caught by verify_drg.py's drift gate.
#  - No gain file (frames are gain-corrected). Frame dose 0.21 e/A^2 per fraction (mdoc).
#  - Adjust flag spellings to the installed AreTomo3 (check --help); keep the outputs as above.
set -euo pipefail
cd "$(dirname "$0")"
RUN=${1:?run id (36185 or 36176)}
ARETOMO=${ARETOMO:-AreTomo3}
RAW=raw/$RUN/frames
OUT=recon/$RUN
mkdir -p "$OUT"
MDOC=$(ls "$RAW"/*.mdoc | head -1)

"$ARETOMO" \
  -InMdoc   "$MDOC" \
  -InSuffix .mdoc \
  -OutDir   "$OUT" \
  -PixSize  5.145 \
  -FmDose   0.21 \
  -Kv       200 \
  -Cs       2.7 \
  -TiltAxis -89.29 \
  -TiltCor  0 \
  -SplitSum 1 \
  -AtBin    4 \
  -VolZ     1000 \
  -Wbp      1 \
  -CorrCTF  1

echo "expect in $OUT: full, _EVN.mrc, _ODD.mrc + the .aln; next: python verify_drg.py $RUN"
