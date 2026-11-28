# micro_splatting

A pure-PyTorch implementation of 3D Gaussian Splatting (Kerbl et al. 2023) with the
Street Gaussians street-scene recipe (Yan et al. 2024), built to train on Apple Silicon
via MPS — no CUDA anywhere.

What lives here:

- **`gaussians/`** — the parameter sets (3D and a 2D demo variant) and the densification
  surgery: split, clone, prune, opacity reset, with Adam's moment buffers resized in
  lockstep. The split draws from its own checkpointable RNG.
- **`render/`** — the tiled rasterizer: EWA projection, per-column rolling-shutter camera
  poses, SH colour, per-pixel early termination. Tile and chunk sizes are scheduling
  knobs; tests pin that they cannot change the render.
- **`training/`** — the trainer (paper-conform schedule, adaptive density control in the
  reference's clone → split → prune order, before the Adam step), the losses (L1 +
  D-SSIM, trimmed-L1 LiDAR depth, masked variants as normalized convolutions), and
  checkpoint/resume that reproduces the interrupted run bit-for-bit.
- **`data/`** — the Waymo scene loader (rectified rolling-shutter cameras only), LiDAR
  depth targets and initialization, model save/load with full provenance.

`docs/paper_mapping.md` at the repository root maps every step of the papers' algorithms
to its implementation site, including the places where the printed pseudocode and the
authors' code disagree.

Part of this repository; not published to PyPI. Install with `uv sync` from the
repository root.
