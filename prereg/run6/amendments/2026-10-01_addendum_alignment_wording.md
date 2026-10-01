# 2026-10-01: wording correction in the held-out addendum (part B alignment)

Written before any part B number of the DRG runs exists. No procedure changes.

The addendum (§4.1) says that the full, half A and half B reconstructions are made "with the
deposited alignment". No alignment files were deposited for CryoET Data Portal runs 36185 and
36176 (the deposited tomograms were reconstructed with IMOD after fiducial alignment; only the
tomograms, raw frames and annotations are published). One alignment is therefore computed from
the full tilt series and shared by all three reconstructions, as the frozen reconstruction script
(`code/partb/reconstruct_drg.sh`) already states, and as the part B path of
`2026-10-01_drg_partb_reconstruction_path.md` does. The requirement the sentence expresses, one
alignment for all three reconstructions so that only the electrons differ, is unchanged.
