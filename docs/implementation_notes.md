# Implementation notes

Design decisions, conventions and contracts that the code alone does not state.
Paper-derived choices are **not** repeated here — they live in
[`paper_mapping.md`](paper_mapping.md), which maps every algorithm step and every
published constant to its call site. Performance decisions live in
[`performance_mps.md`](performance_mps.md); run results in
[`experiments.md`](experiments.md).

This file exists because the source was deliberately stripped of prose comments:
the code keeps only paper citations and a handful of measured-constraint notes.
Everything else that a future reader (or a future me) needs is written down here.

---

## 0. Module map

Each module has one job. The training policies in particular are separate objects
rather than one fat trainer, because they change for different reasons:

| Module | Responsibility |
|---|---|
| `data/camera.py` | The camera: projection (torch **and** numpy, so the two cannot drift), the EWA Jacobian, and the top-down debug view. |
| `data/rolling_shutter.py` | The rolling shutter, differentiably: per-column poses batched over Gaussians. The model itself — and its validation against Waymo's projections — lives in `waymo_scene.rolling_shutter`; this is its torch twin. |
| `data/waymo.py` | Loading a scene: the Waymo→OpenCV convention, the local frame, the reference extent, and the fail-closed schema checks (camera model, rolling-shutter timing, path containment). |
| `data/sweeps.py` | Re-export of `waymo_scene.sweeps` — the per-frame sweep format, shared with the extractor so the two sides cannot disagree. |
| `data/model_store.py` | The saved-model contract: PLY + the sidecar that makes its coordinates interpretable and its provenance answerable. |
| `data/provenance.py` | Run identity: manifest verification + dataset fingerprint, git commit + dirty-diff hash, environment record — what a result must still be able to answer for in six months. |
| `data/lidar.py` | The cloud's two jobs: seeding the Gaussians (voxel + visibility) and supervising them (depth targets). |
| `data/ply_io.py` | The official 3DGS PLY layout, in and out. |
| `gaussians/gaussian_set_base.py` | Adaptive density control — prune, clone, split, opacity reset — written once, for any dimension. |
| `gaussians/gaussian_set_{2d,3d}.py` | What actually differs: the parameters, their activations, and three split/reset hooks. |
| `gaussians/adam_state.py` | Keeping Adam's moments aligned when the Gaussian count changes. |
| `render/renderer_3d.py` | Alg. 2: cull → project → sort → tile → blend, plus the depth and densification signals. |
| `training/config.py` | ALL hyperparameters in one dataclass; the defaults are the paper profile, and `validate()` refuses a config that cannot mean what it says. |
| `training/schedule.py` | **When** each phase happens, all derived from one budget. |
| `training/densifier.py` | **Which** Gaussians to prune, split and clone. |
| `training/splat_loss.py` | **What** the objective is, and when each term is gated in. |
| `training/splat_trainer.py` | The loop that drives the three above, the run history, and the run's identity (config record, seed, dataset binding, code identity). |
| `training/checkpoint.py` | The RESUMABLE run: Adam moments, densifier stats, RNG, view bag, effective policies — save, verify, resume; a different run is refused, not merged. |

The trainer used to hold all of this. Splitting it out is what made the
budget-scaling bug in §8 visible in the first place: the derivations were scattered
across 39 assignments in one constructor, so nothing owned them.

---

## 1. Coordinate conventions

**Waymo camera axes → OpenCV.** The extractor writes `transforms.json` with
camera-to-world matrices in the *Waymo* convention: **X = optical axis, Y = left,
Z = up**. The renderer assumes OpenCV: **Z = optical, X = right, Y = down**. The
permutation is

```
x_cv = −y_waymo,  y_cv = −z_waymo,  z_cv = x_waymo
```

and lives in exactly one place: `WAYMO_TO_OPENCV` in `data/waymo.py`. Getting this
wrong produces a plausible-looking but geometrically wrong projection — it was an
early bug. Any code that builds a camera from `transforms.json` must apply it.

**World frame vs local frame.** Waymo world coordinates are huge (~1e4 m offsets),
which wrecks float32 precision in the rasterizer. `load_waymo_scene` therefore
subtracts a `scene_center` (by default the camera position of the middle pool
frame) from everything, and the model is trained and saved in that **local frame**.

**The sidecar contract.** Because the PLY coordinates are meaningless without the
local frame's origin, `save_gaussians_with_meta` writes a `<model>.json` next to the
`<model>.ply` with `scene_center`, `center_frame`, `camera`, `frame_indices`,
`test_frame_indices` (the split is part of the model), `scene_extent`,
`render_size`, `iterations`, the PLY's own SHA-256, and a `provenance` block —
config, seed, git commit + dirty-diff hash, dataset fingerprint, environment,
init profile, `trained_on` device/dtype, `completed` flag (see `provenance.py`).
Any consumer (inference notebook, scene viewer) **must** load the sidecar and pass
`scene_center=` back into `load_waymo_scene`, otherwise the camera is misplaced by
tens of meters; the held-out evaluator additionally refuses a sidecar without a
manifest-identity dataset fingerprint. `load_scene_meta` returns `None` when the
sidecar is missing.

---

## 2. Parameter storage and activations

Gaussian parameters are stored in an unconstrained space and activated on read, so
that plain Adam can optimize them without projection:

| Attribute | Stored as | Activated by |
|---|---|---|
| scales | log-scale | `exp` (`get_scales`) |
| opacities | logit | `sigmoid` (`get_opacities`) |
| rotations | raw quaternion | normalized in `clamp_()` after each step |
| color | SH coefficients | `eval_sh(...) + 0.5`, clamped ≥ 0 |

Two consequences worth remembering:

- **Opacity operations happen in logit space.** `reset_opacities` implements
  `α ← min(α, 0.01)` as `opacities.clamp_(max=logit(0.01))` — valid because sigmoid
  is monotone.
- **`rgb_to_sh_dc` inverts the deg-0 SH equation** (`(rgb − 0.5) / SH_C0`) so a
  Gaussian initialized from a LiDAR point reproduces that point's RGB exactly,
  from any view direction, as long as the higher SH bands are still zero.

`clamp_()` is called after **every** optimizer step: it re-normalizes quaternions
(3D) and clamps colors/opacities/scales into their valid ranges (2D).

---

## 3. Adam state surgery during densification

Cloning, splitting and pruning change the **number of rows** in every parameter
tensor. Adam's `exp_avg` / `exp_avg_sq` buffers are indexed by row, so they must be
resized in lockstep or the optimizer applies one Gaussian's momentum to another.

`resize_adam_state` (in `gaussians/adam_state.py`, used by `GaussianSetBase`) does
this surgically, mirroring the reference implementation's `_prune_optimizer` /
`cat_tensors_to_optimizer` / `replace_tensor_to_optimizer`:

- `keep_mask=` → drop the rows of pruned Gaussians;
- `append_zeros_like=` → append zero momentum for new (cloned/split) rows;
- `reset_to_zero=` → wipe momentum entirely (used by `reset_opacities`, because the
  opacity value was just overwritten and its old momentum is meaningless).

**If you add a new densification operation, it must call `resize_adam_state`.**
Forgetting it produces a slow, silent corruption that looks like bad convergence.

---

## 4. Optimizer param groups are named

`build_3d_optimizer` names its groups (`"means"`, `"sh_dc"`, …). The position-LR
schedule looks the means group up **by name**, not by index:

```python
for group in self.optimizer.param_groups:
    if group.get("name") == "means":
        group["lr"] = lr
```

`build_2d_optimizer` deliberately leaves its groups **unnamed**. The 2D demo lives
in pixel space, where the paper's world-space position-LR schedule is meaningless;
because no group is called `"means"`, the schedule silently skips the 2D optimizer
and its pixel-space `lr_means = 1.0` survives the whole run. Indexing by position
instead of name would have overwritten it — that was a real bug.

---

## 5. Renderer contracts

**`RenderOutput`** carries `image` (3, H, W), `alpha` (1, H, W), `depth` (1, H, W),
`screen_means` (N, 2) and `screen_radius` (N,). The last two exist only for
densification, see below.

**The 3D renderer returns the RAW composite.** No clamp to [0, 1]. SH colors can
push a pixel above 1, and clamping would zero the gradient exactly on the saturated
pixels the loss most needs to fix. **Display code must therefore `.clip(0, 1)`
itself.** The 2D renderer *does* clamp, because its colors are parameter-clamped to
[0, 1] anyway and it feeds no view-dependent term — there the clamp is a safety net.

**`screen_means` is routed through a full-size zero buffer via `index_copy`.** Only
the visible Gaussians are projected, but densification needs a gradient slot for
every Gaussian; `index_copy` into an `(N, 2)` zero tensor gives that, and
`screen_means.grad` then carries the view-space positional gradient the paper's τ
threshold is defined on. This mirrors the reference's `means2D` trick.

**`screen_radius`** is the per-Gaussian 2D bounding radius (0 for culled rows). The
trainer keeps its running max to drive the view-space size prune.

**The mean has TWO gradient paths, and they must stay separate.** ∂L/∂μ flows both
through the projected centre (μ_x, μ_y) and through Σ₂D, whose EWA Jacobian J is
itself a function of the mean. `_screenspace_gaussians` therefore passes `means_cam`
to `compute_jacobian` **undetached** — autograd then reproduces exactly what the
reference computes by hand in `computeCov2DCUDA`'s backward. This is load-bearing: the
code carried a `.detach()` there for a long time, and measured against central finite
differences the resulting positional gradient was **78.6 % off in magnitude and only
0.64 cosine-aligned** with the truth — not the "small correction" it was assumed to be.
On MPS it costs nothing measurable (the rasterizer is dispatch-bound; see
`performance_mps.md`). Regression test: `tests/render/test_renderer_3d_gradients.py`.

The covariance path must **not** reach `screen_means`, though. The reference's
densification statistic is the gradient of `means2D` — the projection alone — and
τ = 2e-4 is calibrated on that. The zero-buffer routing above keeps the two apart, and
the second test in that file pins the invariant.

**Depth is the α-blended expected depth, normalized by accumulated alpha:**
`D = Σ wᵢ zᵢ / (O + 1e-10)` with the same weights `wᵢ = αᵢTᵢ` as the color. The
normalization matters: without it a half-covered pixel would read half its true
depth. On near-empty pixels (sky, `O ≈ 0`) the quotient is numerically meaningless
— that is fine, because the depth loss only supervises LiDAR-covered pixels, which
are opaque. Do not "fix" the sky depth; it is out of scope.

---

## 6. Known deviations from the papers

Each of these is a conscious trade-off. They are also listed with their paper
context in `paper_mapping.md`.

1. **No sky model.** Street Gaussians add a cubemap + a BCE sky loss. Out of scope
   for a static-only model. Consequence: full-image PSNR is dragged down by the
   sky, which is why the evaluation also reports PSNR restricted to LiDAR-covered
   pixels. Euclidean Gaussians cannot represent an infinitely distant sky in
   principle — say this in the limitations, do not try to fix it.
2. **No semantic head, and no dynamic-object model.** Both are Street Gaussians
   features outside the static scope. The moving objects are still *removed* rather
   than ignored: the extractor identifies them once from the Waymo 3D boxes and masks
   them out of the LiDAR and the images from that same source. Parked cars are kept —
   they are genuine static background.

> **Superseded.** This list used to open with "depth targets come from the aggregated
> cloud, not per-sweep", and that is no longer true — it was the leak, not a trade-off.
> The extractor now stores **per-frame sweeps**, each frame is supervised by its own,
> and the initialization aggregates the TRAINING frames only. Colouring one accumulated
> cloud from every frame's cameras put RGB sampled from held-out images straight into
> the initial Gaussian colours. See `experiments.md`.
3. **Off-paper caps:** `max_gaussians` (MPS compute guard) and
   `max_anisotropy_ratio = 100` (defensive needle-Gaussian prune, not in the paper).
4. **Adam steps on a run's final iteration.** The reference gates the optimizer step on
   `iteration < iterations`, so its last gradient is computed but never applied; here
   every iteration steps. Deliberate: honouring that gate would require the trainer to
   know the run's total budget, and the `total_steps` parameter that once carried it
   caused two rounds of resume bugs (see §8). A one-Adam-step deviation at the very
   end — where the *position* LR has decayed to its floor, though the other groups'
   rates are constant — is the cheaper side of that trade.
5. **A fully-masked frame is a zero-gradient step, not a skipped one.** When the
   dynamic-object mask excludes every pixel, the loss and every gradient are exactly
   zero — but Adam still steps, and its *momentum* moves the parameters slightly. That
   is ordinary Adam semantics, not a supervision leak; it is noted here because the
   loss docstrings call such a frame "a no-op", which is true of its gradient, not of
   the update. No frame of the main segment masks more than 16.1 % of its pixels, so
   the case does not arise there.

The pure-PyTorch tile loop is a platform consequence rather than a trade-off; it lives
in `performance_mps.md`. Two former entries are gone because they were **fixed**, not
excused: the constant-J approximation (§5 — the positional gradient is now exact) and
the tile-level early termination (per-pixel termination now follows the reference
exactly; a tile-level break survives purely as a performance exit).

---

## 7. Data pipeline

**Extractor** (`src/data_extractor/extract_waymo_dataset.py`, runs in Docker with
the Waymo SDK) reads one `.tfrecord` segment and writes into
`data/waymo/processed/`:

- `images/<camera>/frame_XXXX.png` — **rectified** images, one directory per camera;
- `masks/<camera>/frame_XXXX.png` — 255 = usable, 0 = moving object or a pixel
  rectification left without a source;
- `lidar/frame_XXXX.npz` — **per-frame sweeps** (xyz + rgb + dynamic/coloured flags);
  this is what training reads;
- `transforms.json` — `{camera_model, cameras: {NAME: intrinsics +
  rolling_shutter_direction}, frames: [{file_path, mask_path, camera, frame_index,
  transform_matrix, rolling_shutter, lidar_sweep}]}`, matrices being **camera-to-world
  in the Waymo convention** (`vehicle_pose @ cam_to_vehicle`);
- `manifest.json` — SHA-256 of every file above plus the raw tfrecord's; written
  **last**, so it doubles as the completion marker, and it is what
  `dataset_fingerprint` / `verify_manifest` anchor to. It also records the
  `extractor_identity`: the producing image's git commit/dirty state (baked in as
  build-args by `make setup-env`), the base-image digest (the Dockerfile pins the
  base by digest — a tag is a moving target), and the runtime library versions.
  The live dataset predates this recording: its producer's base image can
  no longer be named, which is exactly the gap the pin closes for every future
  extraction. Crash recovery re-verifies every listed file (size + SHA-256)
  before promoting an `.incoming` directory — a manifest proves the writer
  finished, not that the bytes survived;
- `LiDAR_{full,static,sparse}.ply` — diagnostics only, for the viewer notebooks.

**Point colorization.** Waymo's `camera_projections` payload gives each LiDAR point
up to two camera projections. `colourise_lidar_points` walks `CAMERA_PRIORITY`
(FRONT first) and takes the first slot that matches a *selected* camera's image and
lands on an unmasked pixel; points outside every frustum stay neutral grey with
`coloured=False`. This is where the Gaussians' initial colors come from.

**Extractor gotcha:** `open_dataset.CameraName.Name.Name(enum)` — the doubled
`.Name.Name` is intentional. `CameraName` is a proto *message* containing a nested
enum also called `Name`, whose int→string lookup method is itself `Name`.

**Scene loading** (`load_waymo_scene`) filters `transforms.json` to one camera,
rescales the intrinsics to `render_size`, converts to OpenCV, re-centres on
`scene_center`, and returns `(target_image, Camera)` pairs plus the reference scene
extent.

**`extent_over`.** The reference scene extent (`getNerfppNorm`: 1.1 × the radius of
the training-camera bounding sphere) degenerates to **0** when there is only one
training camera, which would zero the position LR and the split threshold.
`extent_over="trajectory"` computes the extent over the camera's whole drive
instead — an off-paper fallback used *only* by the single-view demo notebook.

**The LiDAR cloud has two jobs**, and both matter:
1. **Initialization** — voxel-downsample (0.15 m, centroid + mean color) then drop
   points no training camera sees, then subsample to the Gaussian budget.
2. **Depth supervision** — per-frame depth targets for the Street Gaussians depth
   loss.

---

## 8. Trainer contracts

- **`fit_multiview(frames, ...)`** — each `frames` entry is `(target_image, camera)`
  or `(target_image, camera, target_depth)`. One frame is sampled **per iteration**,
  so the pool size does not change the per-iteration cost (see
  `performance_mps.md`). `fit()` is a one-frame wrapper; it passes `camera=None` for
  the 2D renderer, which has no camera attribute.
- **Both street-scene loss terms are self-gating.** The depth loss only fires on
  frames that carry a depth target; the alpha-entropy only after
  `densify_until_iter`. A depth-free run that stops inside the densify window is
  therefore the plain Kerbl profile — which is exactly what the 2D demo path gets.
- **`trainer.history`** — aligned per-step lists (`loss`, `loss_depth`,
  `loss_alpha_entropy`, `lr_pos`, `n_gaussians`); an inactive term stores `NaN` so
  its curve simply shows a gap. Must be recorded during the run, hence on the
  trainer.
- **Schedule scaling.** `position_lr_max_steps` is the *budget*, and the rest of the
  schedule derives from it: `densify_until_iter = budget // 2`,
  `opacity_reset_every = budget // 10`. At the paper's 30 000 these reproduce the
  reference exactly (15 000 and 3 000); on a shortened run they stay proportional.
  See `experiments.md` for what happens when they do not — and for the floor where
  proportionality itself breaks down: `densify_every` and the opacity Adam recovery
  are absolute, so at a 3 k budget a reset cycle offers 3 densify rounds instead of
  the reference's 30, and the single-view demo disables resets outright
  (`opacity_reset_every = 0`). Disabling resets also disarms BOTH size prunes —
  their gate is the first opacity reset, which never arrives — unless an explicit
  `view_space_prune_from_iter` names an iteration.
- **Run identity.** `SplatTrainer` captures its code identity (`git_commit()`:
  commit + dirty flag + diff hash, untracked contents included) at construction and
  its dataset identity at `bind_dataset` (the notebook fingerprints the verified
  bytes; rebinding to different data is refused). Checkpoints and the final sidecar
  **copy** both identities — the path only proves the data is *still* the same —
  and saving re-checks them: a changed commit raises, a dirty-diff drift warns, a
  swapped dataset raises (the final save re-hashes every file). `resume` requires
  the same commit + diff, the same dtype/device/torch major.minor, the same config
  key set and the same *effective* policy record (`CHECKPOINT_VERSION = 5`) — a
  mutated schedule/loss/densifier cannot silently continue a run. Overrides exist
  (`allow_commit_mismatch`, `allow_environment_mismatch`) and are loud.

---

## 9. PLY interchange

`save_gaussian_ply` writes the **official 3DGS layout** — field names *and* order
from the reference's `construct_list_of_attributes`: `x y z, nx ny nz, f_dc_*,
f_rest_*, opacity, scale_*, rot_*`. Zero normals are included because external
viewers (SuperSplat et al.) expect the fields.

**`f_rest` is channel-major**: `[R c1..c15, G c1..c15, B c1..c15]`, matching the
reference's `features_rest.transpose(1, 2).flatten()`. Files written before
2026-07 used coefficient-major order, but every one of those was trained with SH
disabled (all-zero rest), so they load identically — no migration needed.

`load_gaussian_ply` also accepts a legacy flat-RGB PLY (`red/green/blue` instead of
`f_dc_*`) by converting through `rgb_to_sh_dc`.

The **2D** set has no interchange format; `GaussianSet2D.save/load` just pickles the
raw pixel-space tensors to `.pt`.

---

## 10. Gotchas worth not re-learning

- **Grep notebook call sites from the repo root with a full glob.** A refactor once
  missed the 2D notebook's call site because the verification grep used a wrong
  relative path and silently matched nothing; the user's run then broke.
- **The renderer returns raw values** (see §5) — every display path needs
  `.clip(0, 1)`.
- **`np.floor` (not a cast) for voxel keys**, so that −0.01 and +0.01 land in
  *different* voxels rather than merging across the origin.
- **Depth maps and visibility masks must be computed in the same frame as the
  cameras** (local, i.e. after subtracting `scene_center`). Mixing world points with
  local cameras silently produces garbage.
