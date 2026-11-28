# thesis-3dgs — 3D Gaussian Splatting for street scenes

A pure-PyTorch implementation of 3D Gaussian Splatting (Kerbl et al. 2023) with the
static-background recipe of Street Gaussians (LiDAR initialization and LiDAR depth
supervision), trained on Waymo Open Dataset street segments on Apple Silicon (MPS), with a
rolling-shutter camera model. Two local Python packages live under `libs/` —
`micro_splatting` (the training and rendering library) and `waymo_scene` (the dataset
contract shared between the Docker extractor and the training code) — while the notebooks
in `notebooks/` demonstrate data loading, rendering, training, evaluation and interactive
scene navigation.

## Results

The main runs use segment `14869732972903148657_2420_000_2440_000`: a San Francisco
residential street, FRONT camera, 199 frames with every 4th held out (149 train / 50
test). Training is at 480×320 with at most 200,000 Gaussians, for 7,000 iterations, seed 0.

| test views, n = 50 | with LiDAR depth loss | without |
|---|---|---|
| PSNR, static pixels | 26.96 dB | 26.66 dB |
| SSIM | 0.874 | 0.876 |
| PSNR, LiDAR pixels | 31.10 dB | 31.69 dB |
| median depth error against the frame's own LiDAR sweep | 0.095 m | 0.893 m |

Without the depth loss the images stay within a few tenths of a dB, but the geometry is
about 9× worse on every test frame: the surfaces drift toward the camera, most near the
direction of travel, where parallax constrains depth least. The run reports are under
`models/`; [`docs/experiments.md`](docs/experiments.md) has the full log.

The runs were made on a Mac Studio (M2 Max, 64 GB); one run takes about 16 hours. Long
MPS runs need the GPU-watchdog guard described in
[`docs/performance_mps.md`](docs/performance_mps.md) §7: macOS can abort a training step's
GPU work and leave finite garbage behind.

## Prerequisites

- Python managed through [uv](https://docs.astral.sh/uv/)
- Docker
- A Waymo Open Dataset `.tfrecord` segment

The Waymo extraction step is executed inside Docker because the Waymo Open Dataset tooling is Linux-oriented and is not reliable on macOS directly.

## 1. Set Up The Python Environment

Install the project dependencies with uv:

```bash
uv sync
```

This creates a local `.venv` and installs the workspace package `micro-splatting` in editable mode.

The development tooling (currently `pytest` for the test suite) lives in the
`dev` dependency group, which `uv sync` installs by default. To install it
explicitly:

```bash
uv sync --group dev
```

To run Python commands inside the environment, use:

```bash
uv run python
```

For notebooks, select the interpreter from the `.venv` created by uv, or start Jupyter through uv:

```bash
uv run jupyter notebook
```

## 2. Add A Waymo TFRecord File

Copy one Waymo `.tfrecord` file into the raw data folder:

```bash
cp /path/to/segment.tfrecord data/waymo/raw/
```

The extractor takes the first `.tfrecord` in **sorted** order (`os.listdir` is not deterministic; sorting is). Pass `--segment /path/to/x.tfrecord` to choose explicitly.

By default only the **FRONT** camera is extracted — that is what the training notebooks use, and the selected cameras are also the only ones the LiDAR points are coloured from. `make extract CAMERAS=front3` or `CAMERAS=all` widens both.

## 3. Run The Data Pipeline

Build the Docker image used for Waymo extraction:

```bash
make setup-env
```

Then extract images, camera transforms, and LiDAR point clouds:

```bash
make extract
```

The processed outputs are written to:

```text
data/waymo/processed/
```

Expected generated files include:

- `transforms.json` — the index everything else is read through
  - `camera_model`: `"PINHOLE_ROLLING_SHUTTER"`. The images are **rectified** (the lens distortion is removed, and the coefficients kept under `distortion_removed` as a record of what was taken out), and each frame carries the **rolling-shutter timing**: the sensor is read out column by column over ~45 ms while the car covers ~0.6 m, so an image has a pose per column rather than one pose. The renderer reproduces that; see `docs/experiments.md`.
  - `cameras`: intrinsics per extracted camera, plus `rolling_shutter_direction`
  - `frames`: one entry per `(frame, camera)` with `file_path`, `mask_path`, `camera`, `frame_index`, `transform_matrix` (the nominal 4×4 cam→world), `rolling_shutter` (pose, velocity, trigger/readout times) and `lidar_sweep`. **Index by `frame_index`, not by position.**
- `images/<camera>/frame_*.png` — rectified camera images
- `masks/<camera>/frame_*.png` — 255 = usable, 0 = a moving object (or a pixel rectification left without a source). Identified once from the Waymo 3D boxes and applied to the LiDAR *and* the images, so the two cannot disagree. Parked cars are kept: they are static background.
- `lidar/frame_*.npz` — **per-frame sweeps**: that frame's own returns, coloured from that frame's own cameras, with the moving-object returns flagged. This is what training reads. Aggregating everything and colouring from every camera is what leaked held-out RGB into the initial Gaussian colours.
- `manifest.json` — size + SHA-256 of every file above, **written last**, so it doubles as the extraction's completion marker. Training verifies the dataset against it and fingerprints the run through it (`verify_manifest` / `dataset_fingerprint`); checkpoints and model sidecars copy that fingerprint, and resume/evaluation refuse a dataset that no longer matches byte for byte.
- `LiDAR_full.ply` / `LiDAR_static.ply` / `LiDAR_sparse.ply` — **diagnostics only**, for the viewer notebooks

Extraction is transactional: it builds into `processed.incoming` and swaps that in only on success, so an interrupted run cannot leave a dataset spliced together from two extractions.

To remove generated processed data:

```bash
make clean
```

## 4. Run The Notebooks

After the data pipeline has completed, the notebooks can be run individually from the `notebooks/` directory. They are published with their outputs cleared, because executed they show dataset imagery (see [`NOTICE.md`](NOTICE.md)); they produce their figures when run on your own extracted data.

Recommended order:

1. `render_sample_lidar.ipynb` — the LiDAR's two roles: the colourised cloud that seeds the Gaussians, the per-pixel depth that supervises them, and the voxel + visibility init pipeline.
2. `rendering_technique_comp.ipynb` — point cloud vs triangle mesh vs Gaussian splatting on a synthetic torus: side by side, then zoomed in, where the differences become obvious.
3. `render_sample_2d_training.ipynb` / `render_sample_2d_inference.ipynb` — the 2D demo: fit Gaussians to one image, then re-render them at 2× resolution to show the representation is continuous, not a pixel grid.
4. `render_sample_3d_training.ipynb` / `render_sample_3d_inference.ipynb` — single-view sanity run: seed from the frame's **own** LiDAR sweep, overfit one camera on a short budget, save `.ply` + sidecar `.json`; the inference notebook renders it back at the full 1920×1280 sensor resolution. (No dynamic-object handling on purpose: at a single instant nothing is dynamic.)
5. `render_sample_3d_multiview_training.ipynb` / `render_sample_3d_multiview_inference.ipynb` — **the main experiment**. Every 4th FRONT frame is **held out** (Street Gaussians' protocol: 149 train / 50 test on the 199-frame main segment), views are drawn as a shuffled bag (each once per pass, as in the reference), and the paper defaults are the config defaults. The compute-driven deviations (¼ resolution, Gaussian cap, 7K iterations) are documented in the setup cell — note that the 7K profile is a *scaled* schedule, not the papers' 7K checkpoint. The inference notebook runs the held-out evaluation (PSNR / SSIM on static pixels, plus a depth comparison against each test frame's own LiDAR sweep, which entered neither the initialization nor the loss) and writes it as a versioned `<model>_eval.json` report next to the model.
6. `render_sample_scene.ipynb` — load a trained model and walk through the scene with interactive sliders. Reads the sidecar `.json` to place the camera in the exact local frame the model was trained in.

Every training notebook has an inference twin: the first trains and saves, the second loads the weights and renders them against any dataset frame. Some notebooks assume `data/waymo/processed/` is already populated; the scene viewer and the inference notebooks expect a trained model plus its sidecar `.json`.

## 5. Run The Test Suite

The repository ships two pytest suites, both run from the repo root: `libs/micro_splatting/tests` (correctness regressions, gradient flow, save/load and checkpoint/resume round-trips, densification edge cases, provenance) and `libs/waymo_scene/tests` (the extractor↔training dataset contract, including the rolling-shutter model pinned against Waymo's own projections — that test needs a fixture of real dataset points, which is not distributed, and skips without it).

```bash
make test              # both suites (uv run pytest, from the repo root)
uv run pytest -v       # verbose listing
uv run pytest -k cov   # filter by keyword
```

The root configuration (testpaths for both suites) lives in `pyproject.toml` under `[tool.pytest.ini_options]`; CI runs the same command plus `uvx ruff@0.14.14 check .`.

## Library Overview

`libs/micro_splatting` is a pure-PyTorch implementation of the 3DGS pipeline (Kerbl et al. 2023), targeted at Apple Silicon (MPS) — no CUDA. Grouped by concern:

```text
src/micro_splatting/
├── constants.py                 # Cross-module numerics only (eps, near plane, SH degree)
├── data/
│   ├── camera.py                # Camera (OpenCV pinhole, optionally rolling-shutter) — projection in torch AND numpy, EWA Jacobian, top-down debug view
│   ├── rolling_shutter.py       # The rolling shutter, differentiably: per-column poses, batched over Gaussians (waymo_scene owns the validated model)
│   ├── waymo.py                 # Scene loading: Waymo→OpenCV convention, local frame, reference scene extent, fail-closed schema checks
│   ├── sweeps.py                # Per-frame LiDAR sweeps — re-export of waymo_scene.sweeps so both sides share one format
│   ├── model_store.py           # The saved-model contract: PLY + the sidecar that makes its coordinates interpretable
│   ├── provenance.py            # What a result must be able to answer for: dataset manifest verification + fingerprint, git commit + diff hash, environment record
│   ├── lidar.py                 # The cloud's two jobs: seeding the Gaussians (voxel + visibility) and supervising them (depth targets)
│   └── ply_io.py                # PLY ↔ tensor I/O (LiDAR loader + the official 3DGS Gaussian layout)
├── gaussians/
│   ├── gaussian_set_base.py     # Adaptive density control — prune/clone/split/reset — written once, for any dimension
│   ├── gaussian_set_2d.py       # 2D demo: pixel-space sprites, flat RGB
│   ├── gaussian_set_3d.py       # 3D scene: log scales, logit opacities, 3-NN init, SH colour
│   ├── adam_state.py            # Keeping Adam's moments aligned when the Gaussian count changes
│   └── spherical_harmonics.py   # Real SH basis up to degree 3 (eval_sh, rgb_to_sh_dc)
├── render/
│   ├── output.py                # RenderOutput (image, alpha, depth, screen_means, screen_radius)
│   ├── tiling.py                # Tile partitioning (Alg. 2), shared by both rasterizers
│   ├── renderer_2d.py           # Differentiable 2D rasterizer
│   └── renderer_3d.py           # Differentiable 3D rasterizer (Alg. 2: cull → sort → tile → blend, + depth)
├── training/
│   ├── config.py                # TrainerConfig — ALL hyperparameters; the defaults ARE the paper profile
│   ├── schedule.py              # WHEN each phase happens — every derivation from the one budget
│   ├── densifier.py             # WHICH Gaussians to prune, split and clone (paper Alg. 1)
│   ├── splat_loss.py            # WHAT the objective is: L_color + λ₁·L_depth + λ₄·L_reg, and its gating
│   ├── splat_trainer.py         # The loop that drives the three above, plus the run history and identity
│   ├── checkpoint.py            # Checkpoint/resume: Adam moments, densifier stats, RNG, policies — an interrupted run continues bit-exactly, a different run is refused
│   ├── loss_functions.py        # The individual losses (L1 + D-SSIM, trimmed depth L1, alpha entropy)
│   └── optimizer.py             # Per-parameter Adam (named groups, eps=1e-15, extent-scaled position LR)
└── utils/
    └── device_context.py        # Device + dtype context with tensor-constructor helpers
```

The second package, `libs/waymo_scene`, is the dataset contract between the Docker extractor and the training code: the on-disk layout, the `transforms.json` schema, the camera and rolling-shutter geometry (validated against Waymo's own projections via a pinned fixture), the 3D-box logic that decides what counts as dynamic, and the sweep format. It lives outside the Docker image so the contract is tested where it is consumed.

Method naming follows the whitepaper where possible: `Renderer*.rasterize`, `GaussianSet*.clone_gaussian`, `split_gaussian`, `remove_gaussians`, `SplatTrainer._refine`. A line-by-line mapping of Kerbl et al. 2023 Algorithm 1 and Algorithm 2 to the implementation — including which paper features are implemented, which are MPS-host approximations, and which are not yet implemented — lives in [`docs/paper_mapping.md`](docs/paper_mapping.md).

### Paper conformance summary

The implementation covers Algorithm 1 and Algorithm 2 of the whitepaper end-to-end, with one platform-driven simplification:

- ✅ **Multi-view training loop** (Alg. 1 step 3) — `SplatTrainer.fit_multiview(frames, …)` samples a random `(target_image, camera)` pair per iteration.
- ✅ **Spherical Harmonics** for view-dependent colour (paper §5.1) — per-Gaussian `sh_dc` (DC) and `sh_rest` (degrees 1–3) parameters with `lr_sh_rest = lr_sh_dc / 20`; the trainer starts at SH degree 0 and raises the active band every 1000 iterations.
- ✅ **`IsTooLarge`** (Alg. 1) covers all three reference-impl criteria: opacity < 0.005, view-space radius > 20 px, and world-space `max(scale) > 0.1 × scene_extent` — both size prunes armed at the first opacity reset (iter 3000 at the reference budget, scaled with a shorter one). The multiview profile leaves the view-space prune unarmed, as it is in effect in the reference implementation (see [`docs/experiments.md`](docs/experiments.md)).
- ✅ **Per-pixel early-termination** (paper §6) now follows the reference exactly: the Gaussian whose blend would push a pixel's transmittance below 10⁻⁴ is itself skipped (`forward.cu`'s `test_T` semantics), per pixel, via a mask on the running product — so the render is provably invariant to the tile and chunk sizes. A tile-level break survives purely as a performance exit. The custom CUDA tile-rasterizer kernel of the paper is replaced by a pure-PyTorch tile loop.

See [`docs/paper_mapping.md`](docs/paper_mapping.md) for the full step-by-step table.

## Documentation

The source carries only paper citations and a handful of measured-constraint notes;
everything else that explains *why* the code looks the way it does lives in `docs/`:

| Document | Contents |
|---|---|
| [`paper_mapping.md`](docs/paper_mapping.md) | Every algorithm step and published constant of Kerbl et al. 2023 and Street Gaussians mapped to its call site, with the deliberate deviations. |
| [`implementation_notes.md`](docs/implementation_notes.md) | Conventions and contracts the code alone doesn't state: coordinate frames, the sidecar contract, Adam-state surgery, renderer contracts, the data pipeline, gotchas. |
| [`performance_mps.md`](docs/performance_mps.md) | The measured MPS performance model — why the rasterizer is dispatch-bound, what `TILE_SIZE` and `train_chunk_size` must be, and the traps. |
| [`experiments.md`](docs/experiments.md) | Run log: configurations, results, and what they mean. |
| [`papers/`](docs/papers/README.md) | The source papers (Kerbl et al. 2023, Street Gaussians, and the 3DGS survey): links to the exact arXiv versions the docs cite, and what each one contributes. |

## Project Layout

```text
.
├── data/
│   └── waymo/
│       ├── raw/                  # Place .tfrecord files here
│       └── processed/            # Generated images, transforms, and point clouds
├── libs/
│   ├── micro_splatting/
│   │   ├── src/micro_splatting/  # Training + rendering library
│   │   ├── tests/                # pytest suite
│   │   └── pyproject.toml
│   └── waymo_scene/              # Extractor↔training dataset contract (+ its own tests)
├── models/                       # Run reports (sidecar .json + *_eval.json); the .ply models are git-ignored
├── notebooks/                    # Experiments and visualizations
├── src/
│   └── data_extractor/           # Dockerized Waymo extraction pipeline
├── Makefile
├── pyproject.toml
└── uv.lock
```

## Common Commands

```bash
# Install runtime dependencies
uv sync

# Run both test suites
make test

# Lint (the same pin CI uses)
uvx ruff@0.14.14 check .

# Build the Waymo extraction Docker image
make setup-env

# Extract processed data from data/waymo/raw/
make extract

# Start Jupyter
uv run jupyter notebook

# Clear every notebook's outputs (before publishing — see NOTICE.md)
make strip-notebooks

# Clean processed Waymo outputs
make clean
```

## License and attribution

The code is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE): free for
any noncommercial use, including research, teaching and personal study.

This software was made using the Waymo Open Dataset, provided by Waymo LLC under the
Waymo Dataset License Agreement for Non-Commercial Use, available at
[waymo.com/open/terms](https://waymo.com/open/terms), and your access and use of such
work are governed by the terms and conditions therein. The repository contains no dataset
content, imagery or trained models; [`NOTICE.md`](NOTICE.md) has the details and the
attributions to the methods this code implements.

## Citing

Please cite the release you used. [`CITATION.cff`](CITATION.cff) has the metadata (GitHub
shows it under "Cite this repository"):

> Fár, G. (2026). *thesis-3dgs: 3D Gaussian Splatting for street scenes* (Version 1.0.1)
> [Computer software]. https://github.com/gergofar/thesis-3dgs
