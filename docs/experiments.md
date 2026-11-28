# Experiments — runs, results, diagnoses

A log of what was actually trained, what came out, and what it means. Kept so the
findings survive outside of any one conversation.

Commit hashes in this log (and the `git.commit` fields of the run reports under
`models/`) refer to the private development history. The public repository starts from a
single release commit; its sources differ from the ones the reports record (`source_sha256`)
only in comments, docstrings, the package description, one help text, one printed
message, and the notebooks' `import json, re` split into one import per name (which the
linter requires). That is checked at export: with docstrings dropped and string constants masked,
every Python file and notebook code cell has the same syntax tree as at the commit the
runs executed.

Metrics are produced by the held-out evaluation cell in
`render_sample_3d_multiview_inference.ipynb`, which also writes each evaluation as a
versioned report next to the model (`<model>_eval.json`: model hash, dataset
fingerprint, split, evaluator commit + environment, metric definitions, per-frame
rows). **All of them are computed on the static-object mask** — the same mask the training used. They are not full-image numbers,
and reporting them as such would be wrong in the flattering direction: a pixel showing a
car that drove away is one the model is explicitly not trying to explain, and scoring it
would punish the model for the one thing it is right about. On this segment the mask keeps
89.2 % of pixels on average (the worst frame: 83.9 %).

- **PSNR / SSIM** — photometric, on the static mask.
- **PSNR (LiDAR px)** — further restricted to LiDAR-covered pixels. The sky is
  deliberately not modelled (see `implementation_notes.md` §6) and dominates a
  whole-image metric; this variant isolates the part of the image the method actually
  claims.
- **depth-consistency (median |rendered − LiDAR|)** — over LiDAR-covered pixels, in
  meters. **The TRAIN and TEST columns are different quantities and must be read
  separately:**
  - on **TRAIN** frames it is *self-consistency*. The same sweep initialized the
    Gaussians and supplied the depth-loss target, so the model was trained toward this
    very reference. It is not geometric accuracy. (It was called "depth MedAE — purely
    geometric" here until that circularity was caught.)
  - on **TEST** frames it *is* a geometric measurement: each held-out frame is scored
    against its **own** sweep, which entered neither the initialization nor the loss.
    This only became true with per-frame sweeps; against the old aggregated cloud both
    columns were circular.

**Train/test split (Street Gaussians protocol):** every 4th FRONT frame is held out, the
rest is training data. Over the **whole 198-frame segment: 148 train + 50 test.** The
split is defined in the training notebook, written into the model sidecar, and read back
by the evaluator; it is never re-derived.

> Two earlier versions of this, both corrected. The split was once *inverted* — training
> on every 4th frame (41 views) and testing on the midpoints, i.e. holding out *three*
> quarters rather than one — and the evaluator re-derived "the midpoints" independently,
> so nothing would have caught the two notebooks disagreeing. It was then run over frames
> 0–160 only (120 train + 41 test), quietly discarding 37 frames while the notebook's own
> comment claimed "every frame in the segment". The data cell now asserts the segment is
> the length the split assumes.

## What the model is allowed to see

The pipeline is split-aware end to end, which is what makes the held-out numbers mean
what they say. The extractor stores **per-frame LiDAR sweeps** rather than one
aggregated cloud, and identifies **dynamic objects once, from the Waymo 3D boxes**,
masking them out of the LiDAR *and* the images from that single source of truth:

| | training frames | held-out frames |
|---|---|---|
| images | photometric loss, on static pixels | evaluation only |
| own LiDAR sweep | init colour, init geometry, depth target | evaluation only |
| dynamic objects | masked out of image and cloud | masked out of the metrics too |

Consequences worth naming:

- **The depth metric on the TEST rows is now a real geometric measurement.** Each test
  frame is scored against its own sweep, which entered neither the initialization nor
  the loss. On the TRAIN rows it remains self-consistency — the same sweep supervised
  the model. The two columns are not the same quantity; read them separately.
- **Parked cars are kept.** "Dynamic" means *observed to move*: the box centre's **exact
  diameter** — the largest distance between any two of its observed positions — exceeds
  0.5 m over the segment. A parked car is genuine static background, it is in every image,
  and deleting its points while leaving it in the photometric loss would ask the Gaussians
  for geometry that no longer exists.

  This was originally approximated as *twice the largest deviation from the mean*, which is
  an upper bound on the diameter and a loose one when the samples are lopsided: 99 centres
  at rest plus one 0.30 m label jitter reports 0.59 m and condemns the car. The failure
  hides itself, because a dynamic track is cut from the initialization, the loss **and the
  evaluation mask** — so a static object misfiled as dynamic stops being scored, and the
  reported PSNR improves. Measured on this segment after the fix: the two rules agree
  exactly (103 of 262 tracks dynamic), so no result here was affected — but the algorithm
  no longer depends on that luck.
- **All photometric metrics are computed on the same mask the training used.** Scoring
  the model on a pixel showing a car that drove away would punish it for the one thing
  it is explicitly not trying to do.

**These fixed a real leak.** Previously the extractor coloured each LiDAR point from
its own frame's cameras and merged every frame into one cloud, so the initial Gaussian
colours carried RGB sampled from held-out images — the test set reaching the model
through the point colours — and every frame's depth target contained geometry that
frame never observed, including cars that had since driven off. Any number produced
before this is transductive at best.

## The camera model: measured, then fixed

The renderer is an ideal pinhole. Waymo's FRONT camera is not (k1 = 0.032, k2 = −0.321),
and the gap was *assumed* to be small until it was measured:

| region | mean | p95 | max |
|---|---|---|---|
| image centre (inner 20 %) | 0.04 px | 0.12 px | 0.16 px |
| whole image, 1920×1280 | 2.18 px | 10.4 px | 29.2 px |
| whole image, 480×320 (training) | — | 2.6 px | **7.3 px** |

The centre is pinhole to a sixth of a pixel — which is why nobody noticed, since every
debug render anyone looks at is centred. The periphery, where the kerb and the buildings
are, is off by up to 7 px at training resolution.

What made this a correctness bug rather than a cosmetic one is *who* disagreed with
whom. The renderer and the LiDAR projection both assume an ideal pinhole, so they agreed
with each other; it was the IMAGES that were distorted. The photometric loss therefore
spent every iteration pulling Gaussians away from where the LiDAR put them, at the edge
of every frame — corrupting the geometry and, with it, the depth metric that is supposed
to be the independent check on the geometry.

**The extractor now rectifies the images onto the same K**, so image, LiDAR, renderer and
object mask all speak one camera model, and `micro_splatting` refuses to load a dataset
that does not declare it (the loader requires `camera_model = PINHOLE_ROLLING_SHUTTER`,
i.e. rectified optics *plus* the per-column timing below; an un-rectified or
global-shutter dataset is rejected, not silently accepted). Two details that would each
fail silently: LiDAR colouring reads the RAW image, because Waymo's `camera_projections`
are coordinates in the *distorted* frame; and the rim of pixels rectification leaves
without a source is missing data, not black scenery, so it goes into the exclusion mask.

## The rolling shutter — the bigger error, and it was hiding behind the first one

Rectifying the lens distortion left a LARGER error in place. A Waymo camera does not
expose its sensor at once: it reads it out column by column, left to right, over **44.7
ms**, and the car is doing ~14 m/s the whole time. The vehicle travels **0.61 m between
the first and the last column of a single image** — the two edges of one photograph were
taken from places two thirds of a metre apart.

Measured against Waymo's own (rolling-shutter-aware) `camera_projections`:

| | median | p95 |
|---|---|---|
| single pose, no rolling shutter | 4.68 px | 25.46 px |
| with the per-column model | 1.33 px | 3.09 px |
| **at 480×320 (training)** | **0.31 px** | **0.65 px** — vs 1.17 / 6.37 |

Unlike distortion, this **cannot be resampled out of the image**: undoing it would need
the scene depth. The image is a rolling-shutter image, so the renderer is a
rolling-shutter camera — it projects every Gaussian through the pose of the column it
lands in. The time model was *fitted* against Waymo's reference rather than guessed:
`t(u) = trigger + (u/W)·readout`, with the ego pose extrapolated at constant velocity
from `pose_timestamp` — which turns out to sit within 0.8 ms of the centre column's
readout. The residual is flat across the image (1.27 → 1.49 px from left edge to right),
so what is left is not a skewed time model but the gap between our constant-velocity
extrapolation and Waymo's internal pose interpolation.

`libs/waymo_scene/tests/fixtures/waymo_rs_reference.npz` holds two real frames with the
pixels Waymo's own model puts them at, so this is pinned against Waymo's numbers with no
TensorFlow in the loop. Being dataset content, the fixture is not distributed with the
repository; the test skips without it.

The object masks use Waymo's **`camera_synced_box`** — where the object was when the
camera's rows were read out — while the LiDAR uses the LiDAR-time `box`. Waymo ships both
because they are different instants; on this segment their centres differ by a median of
6.3 cm and up to 85 cm.

## Depth supervision is now 6× sparser — and that is the point

Switching from the aggregated cloud to per-frame sweeps drops the LiDAR depth coverage
from **57–61 % of pixels to a mean of 10.4 %** (9.0–11.4 % across the 148-frame
training pool). That is not a regression; it is what one sweep actually sees. The old figure came from handing every frame all 198 sweeps, including
geometry that frame never observed.

The consequence is real, though, and belongs in any write-up: **λ₁ = 0.01 now acts on six
times fewer pixels**, so the depth term's effective weight fell without anyone touching
λ. Read the depth ablation with that in mind.

Similarly, `--cameras front` means points are coloured from the FRONT camera alone, so
the coloured fraction drops from 60.2 % to 11.6 % (the LiDAR is 360°, the camera is not).
Harmless: `visible_points_mask` would discard the rest anyway. The init pool stays
ample — on the 148-frame training pool, 2.12 M coloured static points → voxel 0.15 m →
360 757 → visibility filter → 360 746, against a 50 k budget. (The single-view demo is
a different story: one sweep's 15.6 k coloured points voxel down to ~7.6 k, so its init
is pool-limited, not budget-limited.)

**Still open — to be stated with the results:**

- **The sky is unmodelled but scored.** It is excluded from the LiDAR-pixel metrics yet
  still present in the photometric loss, so finite Gaussians are asked to explain it. A
  sky mask (or an explicit background model) would settle this.
- **The rolling-shutter model covers the mean, the eye and the timing; ONE term remains
  approximate.** The per-column pose projects each Gaussian's centre; the SH colour is
  evaluated from the per-column camera centre (the eye moves ~0.6 m during the readout,
  and it is in the gradient path — detaching it cost 0.31 % of the positional gradient);
  and each column is timed from its exposure MIDPOINT (`shutter` is applied). Deliberately
  NOT modelled, each with its measurement: the covariance is projected with
  `J_pinhole @ R(dt)` and omits the implicit derivative of `dt(pixel(point))` — median
  0.88 % of the full Jacobian, p95 2.6 %, below the EWA affine approximation's own error
  and absorbed by the learned scales (see the note at the projection site in
  renderer_3d.py); and the column time uses the rectified column rather than the raw one
  the sensor read — a MEDIAN of 0.0007 px at training resolution, measured before being
  rejected. State that claim as the median it is: the distribution has a tail (an
  independent re-measurement put its p95 near 0.05 px and its maximum near 0.3 px, i.e.
  the worst pixels approach the model's own residual rather than sitting four orders
  below it). In a write-up, call this a rolling-shutter camera with a frozen-time
  covariance Jacobian, not a "full" rolling-shutter Jacobian.

**Deviations from Street Gaussians that a direct number-to-number comparison would hide:**
this model uses **SH degree 3** where the paper's street model uses degree 1; it reports
**PSNR/SSIM** where the paper also reports **LPIPS**; and it reconstructs the **static**
scene only, where the paper models the full dynamic one. The experiment is legitimate on
its own terms, but its numbers do not belong in the same column as the paper's.

---

## Run 1 — single view, 3 000 iters (sanity)

Frame 0, 480×320, 20 k init Gaussians, Street Gaussians losses on.

- loss 0.184 → **0.0222**; `L_depth` 1.77 m → **0.58 m**
- alpha-entropy engaged at 1 500 (post-densify gate) and fell 0.046 → 0.001
- 20 k → 27 377 Gaussians

Rendered at **full 1920×1280** from the ¼-resolution model: **L1 = 0.0249** against
the native image — i.e. the training-error level. This is the resolution-independence
demonstration: the representation is continuous, only the intrinsics rescale.

Single-view training is outside the papers' setting; this run exists to validate the
pipeline end to end (projection, rasterization, densification, SH, depth loss).

### Run 1 re-run under the current code (2026-07-14) — and the reset cadence at 3 k

The same demo after the correctness fixes looks different, and mostly for honest
reasons. The init pool is now what one sweep actually measured (15 648 coloured points
→ voxel → **7 596**, versus Run 1's 20 k drawn from the leaky 198-frame aggregate), the
alpha-entropy term is off by default, and the depth target is the frame's own sweep —
so the final `L_depth` of **0.092 m** is not comparable to Run 1's 0.58 m, which was
measured against a different (aggregate, leak-carrying) target.

The avoidable part: the run ended at **7 349 Gaussians with loss 0.0418** (Run 1:
27 377 / 0.0222), visibly softer. At `EPOCHS = 3 000` the budget-scaled reset cadence
(every 300) fired **three resets inside the 1 000-iteration densify window**. Scaling
keeps the reset *count* proportional, but `densify_every = 100` and the opacity Adam
recovery are absolute — each cycle offered 3 densify rounds to rebuild instead of the
reference's 30. `L_depth` spiked 0.13 → 3.3 m after each reset, and the densify phase
ended *below* its init count (7 596 → 7 349 net). The single-view notebook therefore
now sets `opacity_reset_every = 0` explicitly. The multiview profile is untouched —
at a 700 cadence the cycles are long enough to recover, which Run 3 measured
directly.

**The reset = 0 re-run (2026-07-15) then exposed two more things.** It ended at
14 072 Gaussians, loss 0.0368 — better — but the loss still spiked once per densify
round, and the bottom fifth of the image stayed effectively empty (the near-field
lane markings the old runs rendered are gone). Two separate causes:

1. **The near-field blind zone is real and inherent.** The frame's own sweep has no
   returns closer than ~6.6 m, so the bottom image rows have *zero* init Gaussians
   and *zero* depth supervision — the init-render neon panel shows the void
   directly. The old runs' crisp near-field lanes were painted by the aggregate
   init: later frames' sweeps had driven over exactly that road. Densification
   clones and splits what exists; it cannot seed a void. This is the honest cost of
   the own-sweep init and belongs in the demo's story, not on its bug list.
2. **A gate bug, introduced together with the reset = 0 option (fixed).** Both size
   prunes are gated on the first opacity reset. With resets disabled the trainer
   hands the densifier `None` — which the world-space prune read as "never" while
   the view-space prune's fallback read as 0, "from the first refinement": the same
   None with two opposite meanings. Every splat wide enough to cover the near road
   (> 20 px, i.e. wider than ~z/26 m at fx ≈ 514) was sheared off at every densify
   round — those are the spikes, and they also guaranteed nothing large could
   stretch down into the unseeded region. Fixed in the densifier: with resets
   disabled and no explicit `view_space_prune_from_iter`, **neither** size prune
   ever arms (pinned by `test_disabled_resets_disarm_both_size_prunes`); an
   explicit gate keeps its meaning.

**The post-fix re-run (2026-07-15) confirmed the diagnosis on every axis.** No
spikes: the loss fell monotonically 0.228 → **0.0106** (half of even the original
Run 1's 0.0222, on the honest own-sweep init), the count grew monotonically
7 596 → **21 984** through the densify window and froze there, and the final
`L_depth` is **0.023 m** self-consistency. The render is visually close to the
target, near field included — the surviving large splats do stretch into the
unseeded bottom region. The demo's story is now clean: honest init + no resets on
a short budget + size prunes disarmed with them.

---

## Run 2 — 5 frames, wide baseline, 7 000 iters

Pool `[0, 40, 80, 120, 160]` (~4 s apart), 480×320, 50 k init, 150 k cap.
Final model: **66 530 Gaussians**.

### Results

| Split | PSNR | SSIM | depth MedAE |
|---|---|---|---|
| **Train** (5 views) | **30.3 dB** | 0.885 | **0.35 m** |
| **Test** (midpoints [20, 60, 100, 140]) | 12.2 dB | 0.418 | 7.03 m |

### What it means

**The reconstruction works.** 30 dB and sub-meter depth on the supervised views, with
cars, road markings ("KEEP" legible), traffic lights and buildings all reproduced.
The **0.35 m depth MedAE is the concrete payoff of the LiDAR depth loss** — the
geometry is right, not just the pixels.

**Novel-view synthesis collapses.** 12 dB, and the renders show the characteristic
needle/streak artifacts: Gaussians stretched to satisfy the five training views,
seen edge-on from anywhere else. The 7 m test depth MedAE confirms the *geometry* is
overfit, not merely the appearance.

**Diagnosis: the baseline is too sparse, not the model wrong.** The test views sit
~20 frames (tens of meters) from the nearest training camera; nothing constrains that
volume. This is textbook sparse-view 3DGS overfitting and it is a *data-coverage*
limit. It is also a legitimate result: it demonstrates the capability and the
limitation in one experiment.

### Secondary finding: the opacity-reset schedule was wrong

`opacity_reset_every` was a **fixed 3 000** while `densify_until_iter` scales with the
budget (`7000 // 2 = 3500`). So exactly one reset fired, at 3 000 — **500 iterations
before densification ended**:

- iter 3 000: loss 0.023, 139 540 Gaussians
- iter 3 100: loss 0.152, 95 363 Gaussians
- iter 3 200: loss 0.180, **58 801** Gaussians (a 58 % prune)
- recovery only reached the pre-reset loss again around iter 4 900; the count froze
  at 66 530 once densification closed at 3 500.

The reset dropped every opacity to ≤ 0.01, the following refine pruned everything
that failed to recover, and there was no densification window left to rebuild the
capacity. The second half of the run merely clawed back what the reset destroyed.

**Fix (implemented).** `opacity_reset_every` now defaults to `position_lr_max_steps //
10`, which *is* the reference cadence (3 000 of 30 000) and stays proportional on a
shortened budget. A 7 k run now resets at 700 / 1400 / 2100 / 2800 — FOUR resets, each
with room to re-densify; the 3500 tick does not fire, because resets live strictly
INSIDE the densify window (`step < densify_until_iter`, the reference's own gate) and
3500 is where that window closes. (This paragraph once claimed five, counting the tick
the gate exists to exclude.) The 30 k behaviour is bit-identical to before.

**What Run 3 then measured about this cadence.** Each 700-tick reset still cuts deep
(the baseline dropped 53.4 k → ~5 k around the first one), but seven densify rounds per
cycle plus the 700-iteration tail after the last reset were enough to rebuild into a
compact model whose held-out numbers are healthy (see Run 3). The proportional rule has
a floor, though: at a 3 k budget it produces a 300 cadence — 3 densify rounds per
cycle — which measurably net-shrank the single-view demo (see the Run 1 re-run above),
so that notebook disables resets explicitly. The default, and the 30 k behaviour,
are unchanged.

### Incidental

The macOS GPU watchdog fired once around iteration 2 350 (see
`performance_mps.md` §7). The loss continued unbroken, which was read as harmless at the
time; §7 now explains why an abort can corrupt a step without breaking the curve.

---

> ⚠ **Runs 1 and 2 are superseded and must not be quoted.** They were trained before
> several correctness fixes, each of which changes the optimum they were converging to:
>
> - the **EWA-Jacobian** was detached, so ∂L/∂μ was 78.6 % off in magnitude
>   (`implementation_notes.md` §5);
> - the **SH view direction** was detached, so the mean's third gradient path was
>   missing entirely — with non-zero higher SH bands it disagreed with finite
>   differences *in sign*;
> - **D-SSIM** was `(1 − SSIM)/2`, halving the effective structural weight;
> - the **alpha-entropy** term was on by default at λ₄ = 0.1;
> - the **train/test split was inverted** (see above), so their held-out numbers do
>   not describe the protocol we now run.
>
> Their numbers stand as a record of what was measured; the checkpoints in `models/`
> inherit every one of these. Re-run before reporting any of them.

---

## Run 3 — dense pool, Street Gaussians split

The novel-view experiment. **148 train + 50 test** over the whole 198-frame segment:
every 4th frame held out, the rest trained on. Each test view sits one frame — a couple
of meters — from its nearest supervision.

**Cost per iteration is unchanged.** `fit_multiview` samples one frame per step, so a
larger pool does not slow the run (measured 2.37 s/iter at 41 frames vs 2.48 s at 5).
What grows is the one-time setup: depth maps for 148 cameras (~1 min) and the pool's
image memory. At 7 000 iters each of the 148 views is seen ~47×, which is thinner than
the reference's regime (30 k iters over 100–300 views = 100–300× per view) — the
argument for the 30 k budget, not against the split.

### Baseline, seed 0 — run 2026-07-14 → 15

Code `4496296` (clean, the recorded dirty diff covers notebook outputs only), dataset
`f2d1cf2b76fa…` (verified at load, re-verified at save). 7 000/7 000 iterations,
0 skipped steps, final loss 0.0737. Capacity: 50 k init → 53.4 k peak → **18 016
final** — the four resets each cut deep and rebuilt (the count never came near the
150 k cap; the earlier worry that it might, extrapolated from the pre-reset-fix
5-frame run, did not survive contact with the fixed schedule). Artefacts:
`models/scene_multiview_dense_seed0.ply` + sidecar, checkpoint, and
`models/scene_multiview_dense_seed0_eval.json`.

| Split | n | PSNR | SSIM | PSNR (LiDAR px) | depth MedAE |
|---|---|---|---|---|---|
| train | 148 | 23.28 | 0.750 | 26.70 | 0.87 m |
| **test** | 50 | **23.21** | **0.748** | **26.58** | **1.03 m** |

- **The train↔test gap is 0.07 dB.** Run 2's 30 → 12 dB collapse is gone entirely:
  with supervision one frame away, the model renders views it never saw as well as the
  ones it did. State the claim at its actual strength: **no generalization gap was
  measured on these densely interleaved, adjacent held-out views.** Not more — both
  arms show visible under-fitting (the near-field blur below appears on train AND
  test), and an under-fitted, smoothing model earns a small gap for that reason too.
  What the number does rule out is Run 2's failure mode: view memorization that
  collapses off the training rays.
- **Per-frame spread on the test arm:** PSNR 19.99–25.47 (median 23.57). The weakest
  frames sit at the very end of the segment (frame 196: 20.0 dB, 192: 20.6) — the
  pool's edge, where fewer cameras constrain the volume. A fair limitation sentence.
- **The test-row depth is a genuine geometric measurement**: the median of the
  per-frame medians is **0.55 m**; the 1.03 m mean is pulled by a tail (worst frame
  9.9 m). Against Run 2's 7.03 m test MedAE, the geometry now transfers to unseen
  views instead of collapsing off the training rays.
- The whole-image PSNR is dragged by the unmodelled sky, by design; the LiDAR-pixel
  column scores what the method actually claims (see the metric definitions above).
- Resolution independence at scale: the 480×320-trained model renders **1920×1280 in
  30.6 s** on MPS.
- **Near-field softness, worth a limitation sentence:** in the full-res frame-80
  render the bottom third of the road is a smooth wash — the dashed lane marks of
  the target fade out. The 20 px view-space cap at the training resolution
  (fx ≈ 514) bounds a road splat to ~z/26 m (≈ 40 cm at 10 m), so the near road
  must be tiled by many sub-metre Gaussians, and the compact 18 k model does not
  spend its capacity there. A budget/resolution trade, uniform across ablation
  arms — not a defect in the comparison.

The absolute level (23.3 dB train) is far below Run 2's 30.3 dB train column, and
should be: 148 views seen ~47× each instead of 5 views seen ~1 400× each is a
generalization experiment, not an overfit demo. Before setting these numbers next to
the papers', re-read the deviations note above (SH 3 vs 1, no LPIPS, static-only).

**Superseded.** Run 3 never got its ablation arm. Its live view-space prune — inert in
the reference — is what held it at 18 k Gaussians, and the main runs moved to segment
15868 with the prune unarmed (next section).

**Profile naming.** `EPOCHS = 7_000` is a *scaled* schedule (`position_lr_max_steps =
EPOCHS`), so the LR decays fully, densification ends at 3 500 and opacity resets fire
every 700. This is **not** the papers' "7K checkpoint", which is the 7000th step of the
full 30 k schedule — there densification is still running, the LR has not bottomed out,
and resets are on a 3 000 cadence. Two different things; keep them in separate rows:

| profile | what it is |
|---|---|
| `fast_7k_scaled` | the whole recipe compressed into 7 k steps — a compute-budget experiment, ours |
| `paper_30k` | the reference schedule; its 7 k save is a genuine reference checkpoint |

---

## Segment 15868 — the first main runs

> Superseded as the main segment by 14869 on 2026-11-24 (next section); kept as a
> second data point. These runs predate the watchdog guard (`performance_mps.md` §7),
> and whether any of their steps was silently corrupted can no longer be checked.

The documented runs moved to segment `15868625208244306149_4340_000_4360_000`: a
residential street, ~97 m of travel, few moving objects (90 tracked, 3 moving), the car
standing still between frames 36 and 52. Same protocol as Run 3 — 198 FRONT frames,
**148 train + 50 test**, every 4th held out — so the test views at 36, 40, 44, 48 and 52
are taken from practically a training pose; the numbers below are also given without
them where it matters.

**Profile** (`render_sample_3d_multiview_training.ipynb`, the multiview profile): 480×320,
LiDAR init voxelized at 0.15 m (3.06 M points → 252,557 voxels → **100,000** sampled),
**200,000** cap, `fast_7k_scaled` (densify 500–3500 every 100, resets at 700/1400/2100/2800,
SH bands every 1000), trimmed-L1 depth loss λ_depth = 0.01 (95 % kept), entropy off.
**The view-space prune is never armed** (`view_space_prune_from_iter = EPOCHS`): it is
inert in the reference (`paper_mapping.md`, the `IsTooLarge` row), and the live version
here is what collapsed Run 3 from 53.4 k to 6.9 k Gaussians at iteration 800. So Run 3's
numbers above describe a model the reference would not have produced; the 15868 runs
follow the reference's effective behaviour.

### Baseline, seed 0 — 2026-10-25 → 26

Code `dd3128d`, clean. 7 000/7 000 iterations, 0 skipped. Capacity: 100 k init → the
200 k cap at ~1 300 → each reset prunes at most ~14 k, refilled before 3 500 →
**199,883 final**. The cap binds for most of the densification window — a budget
limit, and reported as one.

**The run died once.** At step 6000 the kernel was killed by a Metal GPU watchdog error
(`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`, on display wake). It resumed
from the step-6000 checkpoint by executing the notebook with `RESUME = True` flipped **in
memory only** (nbclient): editing the line on disk would change the notebook's semantic
source hash, and `resume` refuses a checkpoint written by different source. The executed
notebook says "Resumed at step 6000"; the sidecar covers the whole run. Wall time
**15.9 h** — steps 1–6000 at 8.43 s/step on average.

**The step time grows within one process.** At a constant ~200 k Gaussians it went from
7.3 to 11.4 s/step over the run, and dropped to ~5–6 s/step after the restart. Nothing
in the model changes to explain it. The ablation below therefore restarted the kernel at
every checkpoint (exact resume, so a restart only costs the start-up cells) and finished
in 10.0 h instead of ~16. A `sample` of a slowed process shows the time in
`MPSGraphCache::CreateCachedGraph` for `where` — data-dependent shapes missing the MPS
graph cache — a lead, not a verified cause.

| Split | n | PSNR | SSIM | PSNR (LiDAR px) | depth MedAE (mean / median of per-frame medians) |
|---|---|---|---|---|---|
| train | 148 | 29.93 | 0.918 | 31.22 | 0.088 / 0.090 m |
| **test** | 50 | **29.58** | **0.913** | **30.77** | **0.092 / 0.091 m** |

Evaluator `d07649e`, clean (`models/scene_multiview_dense_15868_seed0_eval.json`).

- **Train↔test gap 0.36 dB.** Without the five stationary test frames: 29.22 dB on 45.
- Per-frame test PSNR 24.24–33.88 dB (median 29.16). Best on the stationary section
  (36: 33.88, 48: 33.82), worst at the segment's start (0: 24.24), then 88 and 196.
- Test depth per frame 5.8–14.3 cm; the largest around frames 140–160.
- 1920×1280 from the 480×320 model: ~55 s per render.

### Depth ablation, seed 0 — 2026-10-26

`THESIS_ABLATE_DEPTH=1` on `e16be1f` — **the same source identity as the baseline**
(`source_sha256` 926fc2ed5699; `dd3128d` → `e16be1f` only added run artefacts). The one
configuration difference is λ_depth 0.01 → 0; split, init, seed and schedule identical
(checked field by field in the two sidecars). 7 000/7 000, 0 skipped, 199,888 final.
Executed notebook kept locally under `models/runs/` (git-ignored), so it does not
overwrite the baseline's executed record.

| test, n = 50 | with depth loss | without | |
|---|---|---|---|
| PSNR | 29.58 | 29.61 | +0.04 |
| SSIM | 0.913 | 0.914 | +0.001 |
| PSNR (LiDAR px) | 30.77 | 31.26 | +0.49 |
| depth MedAE, mean of per-frame medians | **0.092 m** | **0.753 m** | ×8.2 |
| depth MedAE, median of per-frame medians | 0.091 m | 0.797 m | |

Evaluator `bf56e49`, clean (`models/scene_multiview_dense_15868_seed0_nodepth_eval.json`).
A first evaluation ran before the sidecar was committed, so it recorded a dirty tree
(the untracked sidecar itself); re-run on the clean commit, every row bit-identical.

- **The images cannot tell the two models apart; the geometry is 8× worse.** The depth
  error is larger on **every** frame, 50/50 test and 148/148 train (test per frame
  0.35–1.18 m, vs 0.06–0.14 m).
- **It is a bias toward the camera, proportional to range.** Over the test frames'
  LiDAR pixels the signed median of rendered − LiDAR is −0.48 m (baseline −0.001 m);
  71 % of pixels are too close (baseline 50 %). Relative |error| 3–6 % in every range bin
  from 5 m out (baseline 0.4–0.7 %), so beyond 50 m the median is −3.25 m. Not
  uniform: on frame 80 the façade and the hedge come closer while the near road moves
  away.
- **Not concentrated at the focus of expansion.** Binned by distance from each frame's
  FoE (the next camera centre projected into the frame; 45 moving test frames), the
  relative error is ~4 % in every bin. The parallax argument predicts the blow-up for
  depth TRIANGULATED from images; this model starts from LiDAR geometry, and what the
  ablation shows is that geometry drifting during training because nothing holds it.
- **Why PSNR is blind to it:** a test view is ~0.55 m from its nearest training view, and
  a 4 % depth error changes that baseline's parallax by ~4 % — at 20 m and 100 px from
  the centre, 2.83 → 2.95 px at 480×320, about a tenth of a pixel.
- PSNR on LiDAR pixels is 0.49 dB *higher* without the term: the two objectives compete
  slightly. Final training loss (last 100 steps): baseline 0.0323 total, of which
  λ·L_depth ≈ 0.0017; ablation 0.0302.
- One seed per arm. The depth difference is large and goes the same way on every
  frame; the photometric differences (hundredths of a dB, half a dB on LiDAR pixels) need more
  seeds before they mean anything.

## Segment 14869 — the main runs (final)

Segment `14869732972903148657_2420_000_2440_000`: a San Francisco residential street,
119 m at ~6.0 m/s, no stops, a 13° turn. **199 FRONT frames → 149 train + 50 test**, every
4th held out (`SEGMENT_LEN` follows, `2daebf0`). No stationary section, so no test view
sits on a training pose; a test view is ~0.60 m from its nearest training view. The 15868
dataset is archived byte-identically under `data/waymo/archive/`. Profile as for 15868.

Both runs: code `2daebf0`. The tree was recorded dirty, but the library source is that
of `2daebf0` (the same `source_sha256`, d761d2fcf5ef, in all four artefacts). Both were driven
in 25-step chunks with watchdog rollback and a kernel restart every 500 steps
(`performance_mps.md` §7).

### Baseline, seed 0 — 2026-11-25 → 26

7 000/7 000 iterations, 0 skipped. 100 k init → the 200 k cap at ~1 800; the largest
post-reset deletion ~18.4 k (the reset at 2 100), refilled by ~3 000 → **199,706 final**.

**The first run of this baseline was discarded.** It finished, but about 220 GPU watchdog
aborts had silently corrupted training steps. They matched the loss spikes between steps
1 300 and 3 000 one for one, and the non-finite guard caught none of them. Two more hit
the evaluation (frames 4 and 14 at ~12 dB / ~10 m). The run was repeated from its clean
step-1000 checkpoint under the guard, which repeated the chunks of 48 aborts. The loss
spikes left are the scheduled ones at the 700/1400/2100/2800 resets.

| Split | n | PSNR | SSIM | PSNR (LiDAR px) | depth MedAE (mean / median of per-frame medians) |
|---|---|---|---|---|---|
| train | 149 | 27.30 | 0.882 | 31.65 | 0.091 / 0.089 m |
| **test** | 50 | **26.96** | **0.874** | **31.10** | **0.095 / 0.091 m** |

`models/scene_multiview_dense_14869_seed0_eval.json`.

- **Train↔test gap 0.34 dB.**
- **The gap to 15868 is outside the LiDAR pixels.** On the full static mask the test PSNR
  is 2.6 dB below 15868's, but on LiDAR pixels it is 0.3 dB above (full vs LiDAR px:
  4.1 dB here, 1.2 dB there).
- **Per-frame test PSNR 23.55–29.09 dB** (median 26.94), worst at the segment's start
  (0: 23.55, 8: 24.68, 4: 24.83), best around 155–170 (164: 29.09). The SD is 1.09 dB,
  but neighbouring test frames correlate (lag-1 0.75, n_eff ≈ 7).
- **Test depth per frame 7.2–17.9 cm**, the largest on the first frames (0: 17.9, 4: 14.3).

### Depth ablation, seed 0 — 2026-11-26 → 27

The one configuration difference is λ_depth 0.01 → 0; source, split, init, seed and
schedule identical (sidecars compared field by field). 7 000/7 000, 0 skipped,
199,741 final.

**It ran out of MPS memory near step 3495** under the 0.9 allocator cap (40.5 GiB live).
The bit-exact retry would have failed at the same step, so the run was restarted from the
step-3000 checkpoint at `PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0`. The chunk losses at 3025
and 3475 match the failed attempt bit for bit.

| test, n = 50 | with depth loss | without | |
|---|---|---|---|
| PSNR | 26.96 | 26.66 | −0.31 |
| SSIM | 0.874 | 0.876 | +0.002 |
| PSNR (LiDAR px) | 31.10 | 31.69 | +0.59 |
| depth MedAE, mean of per-frame medians | **0.095 m** | **0.893 m** | ×9.4 |
| depth MedAE, median of per-frame medians | 0.091 m | 0.886 m | |

`models/scene_multiview_dense_14869_seed0_nodepth_eval.json`.

- **The geometry is 9× worse; the images differ by tenths of a dB, in both directions.**
  The depth error is larger on every frame, 50/50 test and 149/149 train (test per frame
  0.61–1.22 m). Without the term:
  - full-image PSNR is 0.31 dB lower (45/50 test frames; train −0.33 dB, 135/149);
  - PSNR on LiDAR pixels is 0.59 dB higher (47/50).

  So on this segment the term costs the LiDAR pixels a little and helps the rest; on
  15868 the full-image PSNR was equal.
- **A bias toward the camera, roughly proportional to range.** Over the test frames'
  LiDAR pixels the signed median is −0.59 m (baseline −0.001 m), and 75 % are too close
  (baseline 50 %). The signed relative median is −2.7 to −5.2 % in every 10 m range bin;
  beyond 50 m it is −3.1 m. The baseline's |relative| median is 0.6 %, with no direction.
  On frame 80 the road around the direction of travel comes more than 1 m closer in large
  patches (30 % of its LiDAR pixels), while the parked car on the right moves away.
- **Here it IS concentrated toward the focus of expansion.** Binned by the angle between
  the pixel's ray and the direction of travel (from the neighbouring test cameras'
  centres), the signed relative median is:

  | angle | 0–5° | 5–10° | 10–15° | 15–20° | 20–30° |
  |---|---|---|---|---|---|
  | signed relative median | −9.0 % | −6.0 % | −4.6 % | −3.6 % | −2.1 % |

  The trend holds within a fixed range bin (10–20 m: −10.1 % at 5–10°, −1.8 % beyond 15°).
  On 15868 it was flat. The quadratic growth with range that triangulation would show is
  still absent: the model starts from LiDAR geometry and drifts, most where the images
  constrain it least.
- **Why PSNR is blind to it:** at b = 0.602 m, a point 20 m away and 100 px from the
  centre has 3.10 px of parallax at 480×320; a 4 % depth error makes it 3.24 px.
- **One seed per arm.** The depth result needs no more seeds; the photometric differences do.

---

## Adaptive density control: the order was wrong, and the split was not reproducible

Two more silent ones, both found before the final runs rather than after.

**The refinement ran prune → split → clone; the reference runs clone → split → prune.**
Not a numerical detail — it changes which Gaussians exist. A Gaussian with a high
view-space gradient *and* a world-space size above the prune threshold is a candidate for
both stages at the same refinement, and whichever runs first decides it. Pruned first, it
is deleted. Split first, it becomes two children at 1/φ its size, and *they then pass the
very size prune the parent failed*. At a parent of 0.15 · extent with the threshold at
0.1 · extent: prune-first leaves nothing, reference order leaves two children at
0.094 · extent. That is a different scene, not a different seed. The Adam step also moved
to *after* the refinement, as in the reference, which makes the step on a densification
iteration a no-op — the reference gets this implicitly by rebuilding each parameter as a
fresh tensor.

**The split's randomness was not in the checkpoint.** A split draws its children from the
parent as a PDF, and it drew them from the *global* torch RNG, which no checkpoint saves.
So a resumed run grew **different Gaussians** from the run it claimed to continue — same
count, 0.84 m maximum mean displacement, on a device that is otherwise bit-deterministic —
and `seed` never reproduced a run, because it only ever seeded the view sampler. The
split now has its own generator, seeded from the run's seed and carried in the checkpoint.
The existing resume test could not see any of this: it ran 12 iterations while
densification starts at 500, so it never split at all.

Also aligned to the reference: iterations are **1-based everywhere** (densification counted
from 1 while the LR and SH schedules counted from 0, so the first SH band landed on the
reference's 1001st render), and the size prunes are gated strictly, first firing at 3100
rather than 3000.

## Open items

- **Depth-loss ablation — done** on segments 15868 and 14869 (above): the held-out depth
  error grows 8× and 9×, the images change by at most a few tenths of a dB. Open: seeds
  1–2 for both arms (`THESIS_SEED`), to put a spread on the photometric differences.
- **Alpha-entropy ablation.** Now off by default. If it earns its place on a static
  scene, it does so here, not by citation.
- **Full 30 k budget** (`paper_30k`), if wall-time allows — at the 15868 profile's
  measured 5–8 s/step (200 k Gaussians) that is ~2–3 days, the lower end with a kernel
  restart at every checkpoint. Checkpoint/resume is a prerequisite, not a nicety.
## Long runs: what makes a resumed run the same run

A 30 k run is ~20 hours on MPS. The question is not whether it gets interrupted but what
happens when it does — and until now the answer was "you start again", because the PLY +
sidecar save is a MODEL, not a run. `training/checkpoint.py` saves what the PLY does not:
Adam's moments, the global step, the densifier's running statistics, the RNG and the view
bag. Verified bit-for-bit on the real dataset: 30 + resume + 30 lands exactly where 60
straight through does (MPS is bit-deterministic here, so "exactly" is literal).

Getting there turned up two bugs, both silent:

- **The schedule was half-global.** The LR decay and the SH bands read the global step;
  densification and the opacity resets read `fit_multiview`'s LOCAL epoch. So a second
  call kept decaying the learning rate — the thing anyone would look at — while
  restarting the densify window and the reset cadence from zero.
- **`is_last_iter` was per-call — and then the whole mechanism was removed.** Skipping
  schedule events on "the final iteration" required defining "final", and both attempts
  were bugs: per-call, a checkpoint boundary swallowed a reset; per-run, every resumed
  call had to announce the true budget via `total_steps` and forgetting it reintroduced
  the same bug. The reference has no final-step special case FOR SCHEDULE EVENTS — its
  densify window closes at half budget, so no event can land there — and neither does
  this code any more: N steps is N steps, however many calls deliver them. (The
  reference DOES gate its Adam step on `iteration < iterations`, skipping exactly the
  last one; honouring that would resurrect `total_steps`, so this code deliberately
  steps on every iteration instead — the one-step deviation is recorded in
  `implementation_notes.md` §6.)

Also in place: the view sampler is a **shuffled bag** (each view once per pass) rather
than IID draws, which on the 41-frame pool used to leave 12 cameras entirely unseen in a
41-draw pass; the optimizer **does not step on a non-finite gradient** (a NaN folded into
Adam's moments poisons every later step of that parameter, and the run keeps going for
hours producing nothing — `trainer.skipped_steps` counts them); and **float16 is refused
at construction** rather than "supported" (Adam's eps underflows, the entropy's
log(1 − a) hits log(0), and the NaNs arrive thousands of iterations later looking like a
mysterious divergence).
