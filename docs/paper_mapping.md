# Paper → code mapping

This document maps each step of the two algorithms in **Kerbl et al. 2023, "3D Gaussian Splatting for Real-Time Radiance Field Rendering"** ([arXiv:2308.04079v1](https://arxiv.org/abs/2308.04079v1); whitepaper Algorithm 1 and Algorithm 2) to the corresponding implementation site in this repository's `micro_splatting` package. A [final section](#street-gaussians-adoptions) maps the street-scene additions taken from **Yan et al. 2024, "Street Gaussians"** ([arXiv:2401.01339v3](https://arxiv.org/abs/2401.01339v3)). Both papers, and the survey the discussion draws on, are indexed in [`papers/`](papers/).

The implementation is **pure-PyTorch on Apple Silicon (MPS)** — no CUDA. Where the paper relies on warp-level GPU primitives (per-pixel early termination, atomic tile lists), the code uses a structurally equivalent host-side construction; those approximations are flagged explicitly below.

File paths are relative to the repo root. Navigate by method name when refactors move line numbers.

---

## Algorithm 1 — Optimization and Densification

> ```
> w, M, S, C, A ← InitAttributes()
> i ← 0
> while not converged do
>     V, Î ← SampleTrainingView()
>     I ← Rasterize(M, S, C, A, V)                    ▷ Alg. 2
>     L ← Loss(I, Î)
>     M, S, C, A ← Adam(∇L)
>     if IsRefinementIteration(i) then
>         for all Gaussians (μ, Σ, c, α) in (M, S, C, A) do
>             if α < ε or IsTooLarge(μ, Σ) then
>                 RemoveGaussian()
>             end if
>             if ∇_p L > τ_p then
>                 if ‖S‖ > τ_S then
>                     SplitGaussian(μ, Σ, c, α)
>                 else
>                     CloneGaussian(μ, Σ, c, α)
>                 end if
>             end if
>         end for
>     end if
>     i ← i + 1
> end while
> ```

> **The pseudocode above and the authors' own code disagree, and this repository follows
> the code.** Algorithm 1 as printed does `Adam(∇L)`, then *remove*, then *split/clone*.
> The reference implementation does the opposite: `densify_and_prune` runs **clone →
> split → prune**, and the whole block runs **before** `optimizer.step()`.
>
> The difference is observable, not stylistic. A Gaussian that is both under-reconstructing
> (high positional gradient) and too large in world space is a candidate for *both* stages
> at the same refinement, and whichever runs first decides its fate: pruned first it is
> deleted; split first it becomes two children at 1/φ its size, and they then survive the
> very size prune the parent failed. At a parent of 0.15 · extent against a 0.1 · extent
> prune threshold, the printed order leaves nothing where the code leaves two children.
>
> This repository matches the **code**, because that is what produced the published
> numbers and what every comparison in the literature is against. The printed order was
> implemented here first, which is how the discrepancy surfaced.

| Paper step | Implementation | Status |
|---|---|---|
| `InitAttributes()` — load SfM / LiDAR points | [`load_lidar_points`](../libs/micro_splatting/src/micro_splatting/data/ply_io.py) | ✅ |
| `InitAttributes()` — build initial Gaussians (means, scales, rotations, opacities, colors) | [`GaussianSet3D.from_point_cloud`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_3d.py) | ✅ |
| Init scale from the 3 nearest neighbours (paper §5) | [`_mean_knn_distance`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_3d.py) — the **root-mean-square** distance, as the reference computes it (`simple_knn`'s `distCUDA2` returns squared distances; `gaussian_model.py` takes their sqrt). This averaged the distances themselves until it was caught: for neighbours at 1, 1, 10 m that is 4.00 instead of 5.83, and a Gaussian initialized 30 % too small takes thousands of iterations to grow back. Now a KD-tree, so a 50 k-point init costs 0.02 s instead of 2.5 billion pairwise distances | ✅ |
| Init opacity = 0.1 (paper §5) | [`from_point_cloud`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_3d.py) — stored as `logit(0.1)` for `sigmoid` activation | ✅ |
| Parameter activations: `s = exp(s_log)`, `α = sigmoid(α_logit)` (paper §4) | [`GaussianSet3D.get_scales` / `get_opacities`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_3d.py) | ✅ |
| Iteration loop `while not converged` | [`SplatTrainer.fit`](../libs/micro_splatting/src/micro_splatting/training/splat_trainer.py) (single-view) and [`fit_multiview`](../libs/micro_splatting/src/micro_splatting/training/splat_trainer.py) (multi-view) | ✅ |
| `SampleTrainingView()` — random camera per iter | [`SplatTrainer._next_view`](../libs/micro_splatting/src/micro_splatting/training/splat_trainer.py) — a **shuffled bag**: each view once per pass, in a random permutation, as the reference does (`viewpoint_stack.pop(randint(...))`). IID draws, which this used to do, left 12 of 41 cameras entirely unseen in a 41-draw pass. The bag and its RNG are checkpointed, so a resumed run does not replay views it already trained on | ✅ |
| `Rasterize(M, S, C, A, V)` (= Alg. 2) | [`Renderer3D.rasterize`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) | ✅ |
| `Loss(I, Î)` — `(1−λ)·L1 + λ·D-SSIM`, λ=0.2 | [`reconstruction_loss`](../libs/micro_splatting/src/micro_splatting/training/loss_functions.py), composed by [`SplatLoss`](../libs/micro_splatting/src/micro_splatting/training/splat_loss.py). **D-SSIM = 1 − SSIM**, as in the reference `train.py`. The competing convention `(1 − SSIM)/2` was used here until it was caught: it halves the structural term, so λ = 0.2 under it buys what the paper gets from λ = 0.1, and every λ quoted in this repo would have meant something else. Pinned by `test_reconstruction_loss_matches_reference_formula` | ✅ |
| `Adam(∇L)` — per-parameter optimizer | [`build_3d_optimizer`](../libs/micro_splatting/src/micro_splatting/training/optimizer.py) — means at `position_lr_init` 1.6e-4 **× scene extent** (reference `spatial_lr_scale`; it is the same knob the decay schedule then drives, not a second one), lr_sh_dc 2.5e-3, lr_sh_rest 1.25e-4 (= lr_sh_dc/20), lr_scales 5e-3, lr_opacities 5e-2, lr_rotations 1e-3, Adam `eps=1e-15` (reference) | ✅ |
| Position lr exp. decay 1.6e-4 → 1.6e-6 over 30k iter (paper §5) | [`TrainingSchedule.position_lr`](../libs/micro_splatting/src/micro_splatting/training/schedule.py) — both endpoints multiplied by `spatial_lr_scale` (defaults to `scene_extent`), matching the reference schedule | ✅ |
| `Adam(∇L)` — backward + step | [`SplatTrainer.train_step`](../libs/micro_splatting/src/micro_splatting/training/splat_trainer.py) | ✅ |
| `IsRefinementIteration(i)` | [`TrainingSchedule.should_densify`](../libs/micro_splatting/src/micro_splatting/training/schedule.py) — `step % densify_every == 0` **strictly inside** `(densify_from_iter, densify_until_iter)`, as in the reference (`if iteration < until:` wrapping `if iteration > from and iteration % interval == 0`). At the defaults: 600 … 14 900, 144 events. Inclusive bounds gave 146 and a fifth opacity reset at 15 000 — zeroing every opacity on the last iteration of the densify window, with no cycle left to recover from it. The step is GLOBAL, so a resumed run continues the schedule rather than restarting it | ✅ |
| `α < ε` — prune low-opacity (reference: ε = 0.005) | [`Densifier.refine`](../libs/micro_splatting/src/micro_splatting/training/densifier.py) — `sigmoid(α_logit) < TrainerConfig.prune_opacity_threshold` (0.005, reference `densify_and_prune(min_opacity)`) → [`GaussianSetBase.remove_gaussians`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_base.py) | ✅ |
| `IsTooLarge` — view-space footprint > 20 px (paper §5.2, reference impl) | [`Densifier._prune`](../libs/micro_splatting/src/micro_splatting/training/densifier.py) — `_max_screen_radius > view_space_radius_max_px`, where the radius is the reference's `my_radius` REPRODUCED EXACTLY, quirks included: `ceil(3·√λ₁)` with the discriminant floored at 0.1 (`_cov2d_radius_3sigma`). The exact un-ceiled 3σ was used until a boundary case was caught: at Σ₂D = diag(44.43, 44.43) it gives 19.997 (kept) where the reference gives 21 (pruned) — a different decision at the very threshold the 20 px constant calibrates. Gated STRICTLY on `step > view_space_prune_from_iter`. The gate defaults to the FIRST OPACITY RESET — the reference's `size_threshold = 20 if iteration > opacity_reset_interval else None` — so it is 3000 at the 30 k budget and scales with a shortened one (700 on the 7 k profile), the first applying refinement being 3100 / 800 respectively. It was a fixed 3000 once, which made a "scaled" 7 k profile secretly hybrid. With resets DISABLED (`opacity_reset_every = 0`) and no explicit gate, **neither size prune ever arms** — the shared gate never arrives. This is a coherent LOCAL EXTENSION, not reference semantics: the reference has no resets-disabled mode, so there is nothing to be faithful to there. (The first fallback armed the view prune at 0 while the world prune stayed off, shearing every near-field-sized splat at every refinement — `experiments.md`, Run 1 re-runs.) Freshly split children carry NO screen-radius history (inheriting the parent's would delete them on birth, undoing every split); the reference zeroes `max_radii2D` for the whole set at this point, which avoids the same trap by forgetting more. **And that zeroing makes the reference's prune INERT** (checked against `scene/gaussian_model.py`, 2026-10-25): `densify_and_prune` reads `self.max_radii2D > max_screen_size` only AFTER `densify_and_clone` and `densify_and_split`, and both end in `densification_postfix`, which sets `max_radii2D` to zeros, so `big_points_vs` is always empty and the view-space prune never removes anything there. Here the prune is live, and that is not harmless: on Run 3 it armed at the first reset and took the model from 53,400 to 6,925 Gaussians at iteration 800 (never above 18k again); at init 54% of the LiDAR-seeded Gaussians exceed 20 px in some training view (15868… segment, 480×320). The multiview training notebook therefore sets `view_space_prune_from_iter = EPOCHS` (never armed), which is the reference's EFFECTIVE behaviour; the library default keeps the paper-text semantics | ⚠ live here, inert in the reference; the multiview training notebook leaves it unarmed |
| `IsTooLarge` — world-space size > 0.1·scene_extent (paper Alg. 1) | [`Densifier._prune`](../libs/micro_splatting/src/micro_splatting/training/densifier.py) — `scales_act.max(-1).values > world_space_prune_frac · scene_extent`, gated strictly on the first opacity reset | ✅ |
| `IsTooLarge` — anisotropy ratio cap (axis_max / axis_min > 100) | [`Densifier._anisotropy_ratio_exceeded`](../libs/micro_splatting/src/micro_splatting/training/densifier.py) — not in paper, defensive against pathological needle Gaussians | ➕ extra |
| `∇_p L > τ_p` — densification gate, view-space gradient, τ = 2e-4 (paper §5) | [`Densifier._accumulate_grads`](../libs/micro_splatting/src/micro_splatting/training/densifier.py) — `screen_means.grad` scaled to **NDC units** (pixel-grad × W/2, H/2 — exactly the reference `backward.cu` convention that τ = 2e-4 is calibrated for), averaged with a **per-Gaussian visibility denominator** (reference `denom[update_filter] += 1`); threshold check in [`Densifier.refine`](../libs/micro_splatting/src/micro_splatting/training/densifier.py) | ✅ |
| `‖S‖ > τ_S` split selector, τ_S = 0.01·scene_extent (paper §5.2) | [`Densifier.refine`](../libs/micro_splatting/src/micro_splatting/training/densifier.py) — `max_scale > densify_size_threshold` splits, `<=` clones, matching the reference's boundary | ✅ |
| `SplitGaussian(μ, Σ, c, α)` — sample two children **using the original Gaussian as PDF**, child scale /= φ (φ = 1.6) | [`GaussianSetBase.split_gaussian`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_base.py) — offsets drawn with the parent's activated scale; log-space `new_scales = scales − ln φ` | ✅ |
| `CloneGaussian(μ, Σ, c, α)` — duplicate; the copy then moves along the positional-gradient descent direction (paper §5.2) | [`Densifier.refine`](../libs/micro_splatting/src/micro_splatting/training/densifier.py) → [`GaussianSetBase.clone_gaussian`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_base.py) — **in-place copy like the reference `densify_and_clone`**; the movement is realized by the subsequent Adam steps, not by an explicit offset | ✅ |
| Periodic opacity reset every 3000 iter to sigmoid(RESET_OPACITY) (paper §5.2) | [`SplatTrainer._adaptive_control`](../libs/micro_splatting/src/micro_splatting/training/splat_trainer.py) — `should_reset_opacity`: `% opacity_reset_every == 0`, **strictly inside the densification window** (`step < densify_until_iter`, the reference's own gate — at the reference defaults 3000 / 6000 / 9000 / 12000, and the 15 000 tick does not fire) → [`GaussianSetBase.reset_opacities`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_base.py) (logit conversion). The cadence defaults to `budget // 10` ([`schedule.py`](../libs/micro_splatting/src/micro_splatting/training/schedule.py)), which reproduces the reference's 3000-of-30000 and stays proportional on a shortened budget — with a floor worth knowing: at a 3 k budget that is a 300 cadence, 3 densify rounds per cycle, which measurably net-shrinks the model (`experiments.md`, Run 1 re-run) — the single-view demo opts out with `opacity_reset_every = 0`. reference semantics: `α ← min(α, 0.01)` (`RESET_OPACITY = 0.01`, taken in logit space) — recovered Gaussians survive the 0.005 prune, unrecovered ones die at the next `_refine` | ✅ |
| **Order of the refinement**: clone → split → prune, and the whole block runs BEFORE the Adam step (reference `densify_and_prune` / `train.py`) | [`Densifier.refine`](../libs/micro_splatting/src/micro_splatting/training/densifier.py) — a Gaussian that is both under-reconstructing and oversized is a candidate for both stages, and whichever runs first decides it: pruned first it is deleted, split first it becomes two children at 1/φ that then survive the size prune. The parameter surgery drops `param.grad`, so the Adam step on a densification iteration is a no-op — what the reference gets implicitly by rebuilding each tensor as a fresh `nn.Parameter` | ✅ |
| Gradient accumulator across the densify cycle | [`Densifier._accumulate_grads`](../libs/micro_splatting/src/micro_splatting/training/densifier.py) — NDC-scaled view-space magnitudes (`_grad_accum`) with per-Gaussian visibility counts (`_grad_denom`) | ✅ |
| Adam state migration after parameter-count change | [`resize_adam_state`](../libs/micro_splatting/src/micro_splatting/gaussians/adam_state.py) — surgical in-place resize (keep-mask / zero-append / zero-reset) invoked by `remove_gaussians` / `clone_gaussian` / `split_gaussian` / `reset_opacities`, mirroring the reference `_prune_optimizer` / `cat_tensors_to_optimizer` / `replace_tensor_to_optimizer`. | ✅ |

---

## Algorithm 2 — Differentiable Tile Rasterizer

> ```
> function Rasterize(w, h, M, S, C, A, V)
>     CullGaussian(p, V)
>     M', S' ← ScreenspaceGaussians(M, S, V)
>     T ← CreateTiles(w, h)
>     L, K ← DuplicateWithKeys(M', T)
>     SortByKeys(K, L)
>     R ← IdentifyTileRanges(T, K)
>     I ← 0
>     for all Tiles t in I do
>         for all Pixels i in t do
>             r ← GetTileRange(R, t)
>             I[i] ← BlendInOrder(i, L, r, K, M', S', C, A)
>         end for
>     end for
>     return I
> end function
> ```

| Paper step | Implementation | Status |
|---|---|---|
| `CullGaussian(p, V)` — near-plane + frustum + size cull | [`Renderer3D._cull_gaussians`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) — near plane > 0.2 m + the EXACT support∩canvas test: a Gaussian survives iff its ±3.329σ support box touches at least one pixel, which is the same criterion the reference realizes via `getRect()` (zero covered tiles → never instanced, radius stays 0). No size cull, like the reference — a screen-filling near splat's support covers the canvas, so it survives; testing its *centre* alone would not. A fixed 20 % margin stood here before and manufactured PHANTOM VISIBILITY: fully off-canvas splats inside the margin contributed nothing yet carried a positive screen radius, inflating the densifier's gradient denominator (0.26–9.9 % of "visible" Gaussians per camera on the real model) and even feeding the view-space prune. When nothing survives, [`_empty_render`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) returns zeros that are still a function of the parameters, so `loss.backward()` on a view no Gaussian touches yields zero gradients instead of raising | ⚠ criterion exact, radius deviates (the support box is ±3.329σ, not the reference's 3.0σ — see the radius row below; the cull inherits it) |
| `ScreenspaceGaussians` — μ projection | [`Renderer3D._screenspace_gaussians`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) — pinhole projection through `Camera`. The pinhole assumption is now TRUE of the data: the extractor rectifies Waymo's distortion away ([`waymo_scene.cameras`](../libs/waymo_scene/src/waymo_scene/cameras.py)), and `load_waymo_scene` refuses a dataset that was not rectified. Against the raw images this projection was off by up to 7 px at the periphery of a 480×320 frame, and since the LiDAR projection shares the same pinhole, the photometric loss spent the run pulling Gaussians away from where the LiDAR put them | ✅ |
| `ScreenspaceGaussians` — Σ_3D = R · diag(s²) · Rᵀ | [`GaussianSet3D.compute_covariance`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_3d.py) — uses `get_scales()` (exp activation) | ✅ |
| `ScreenspaceGaussians` — EWA Jacobian J (2×3, with ∂/∂z terms) | [`Camera.compute_jacobian`](../libs/micro_splatting/src/micro_splatting/data/camera.py) | ✅ |
| `ScreenspaceGaussians` — Σ_2D = (J·W)·Σ_3D·(J·W)ᵀ + low-pass | [`Renderer3D._screenspace_gaussians`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) — adds isotropic 0.3·I per the paper antialiasing trick | ✅ |
| Σ_2D inversion (for the per-pixel exponent) | [`Renderer3D._invert_cov2d`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) — analytic 2×2 inverse with det floor | ✅ |
| Screen-space support radius | [`Renderer3D._cov2d_radius`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) — `r · sqrt(λ_max)` with **r = √(2·ln 255) ≈ 3.329**, not the reference's 3.0. The bounding box decides which *tiles* a Gaussian is evaluated on, and every pixel of a touched tile gets the full contribution — so the render only stops depending on the tile size if everything outside the box is below the blend's 1/255 skip threshold. At 3.0σ it is not: `exp(−4.5) ≈ 0.011 > 1/255`, which is why the reference's own output depends on its tile size (it just pins the tile at 16 and never has to notice). Deriving `GAUSSIAN_RADIUS_SIGMA` from `ALPHA_SKIP_MIN` closes that. See [`tiling.py`](../libs/micro_splatting/src/micro_splatting/render/tiling.py) | ⚠ deliberate deviation |
| `CreateTiles(w, h)` — tile grid (paper: 16×16) | [`Renderer3D.rasterize`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) — `n_ty`, `n_tx` derived from `TILE_SIZE = 32`. The paper/reference use 16×16 on CUDA; the pure-PyTorch MPS tile loop is **dispatch-bound** (time tracks tile count, not pixel count — measured), so 32×32 quarters the tile count for a ~3× speedup. With the support radius above, the tile size is a pure scheduling knob: image, alpha, depth and ∂L/∂μ are invariant to it to float64 reassociation noise, pinned across tiles 8/16/32/64 by [`test_tile_invariance.py`](../libs/micro_splatting/tests/render/test_tile_invariance.py). (An earlier version of this table claimed a "numerically identical blend" at 3.0σ. That was false — the tile size shifted pixels by ~8e-3.) | ⚠ MPS (perf knob) |
| `DuplicateWithKeys(M', T)` — one entry per (Gaussian, touched tile) | [`build_tile_assignment`](../libs/micro_splatting/src/micro_splatting/render/tiling.py) — `repeat_interleave` + segmented arange explodes each Gaussian over its bbox-covered tiles | ✅ |
| `SortByKeys(K, L)` — sort by (tile_id, depth) | [`Renderer3D.rasterize`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) does a global depth sort first, then [`build_tile_assignment`](../libs/micro_splatting/src/micro_splatting/render/tiling.py) calls `torch.argsort(tile_id, stable=True)`. The stable secondary key preserves the depth order within each tile — equivalent to a composite `(tile_id, depth)` sort | ✅ |
| `IdentifyTileRanges(T, K)` | [`build_tile_assignment`](../libs/micro_splatting/src/micro_splatting/render/tiling.py) — `torch.bincount(tile_id_sorted).cumsum()` + a single `.cpu().tolist()` produces `boundaries[t:t+2]` ranges with no per-tile GPU↔CPU sync | ✅ |
| Per-tile + per-pixel composite loop | [`Renderer3D.rasterize`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) — outer (ty, tx) Python loop indexes `gauss_sorted[boundaries[t]:boundaries[t+1]]` and runs a chunked inner alpha-composite | ⚠ MPS |
| SH-based view-dependent colour evaluation per visible Gaussian (paper §5.1) | [`Renderer3D._prepare_blend_inputs`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) calls [`eval_sh`](../libs/micro_splatting/src/micro_splatting/gaussians/spherical_harmonics.py) with `view_dirs = normalize(means - camera.position)` — **undetached**, so the mean's third gradient path (through the direction the SH colour is evaluated along) survives, as it does in the reference's `computeColorFromSH` backward (`dL_dmean += dL_ddir · ∂dir/∂mean`). It was detached until it was caught; the old `means.grad` disagreed with central differences **in sign**, and the existing gradient test could not see it because its scene had `sh_rest = 0`, making the colour constant in the view direction. Now pinned by `test_means_grad_with_view_dependent_sh_matches_finite_differences` | ✅ |
| `BlendInOrder(...)` — front-to-back α-composite with `T ← T · (1 − α)` | [`Renderer3D.rasterize`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) — `cumprod(1 − α)` over each chunk; `tile_T` carried across chunks. α is capped at 0.99 and contributions with α < 1/255 are skipped (reference `forward.cu` semantics — T stays > 0 so gradients survive behind saturated splats) | ✅ |
| Per-pixel early termination on T < 10⁻⁴ | PER-PIXEL, with the reference's exact semantics: the Gaussian whose blend would cross the threshold is itself skipped (`forward.cu`: `test_T = T·(1−α); if (test_T < 1e-4) done`), realized as a mask on the running transmittance product ([`Renderer3D._blend_tiles`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py)). The output T is the reference's frozen T. A tile-level `break` remains as a pure performance exit. Testing the INCOMING T instead — one brief revision did — blends exactly one extra Gaussian per pixel: 0.029 max RGB / 7 cm p95 depth on real geometry | ✅ |

The same alpha-composite math (without the projection / tile structure / SH evaluation) drives [`Renderer2D.rasterize`](../libs/micro_splatting/src/micro_splatting/render/renderer_2d.py) — the 2D demo path uses flat per-Gaussian RGB (view direction is undefined in 2D), has no `screen_means`/`screen_radius` surface, and the trainer naturally falls back to world-space gradient (no view-space prune) for it.

---

## Beyond the two algorithms

Paper features that affect quality but are not part of Algorithm 1 or 2 directly:

| Feature | Paper § | Status |
|---|---|---|
| Spherical Harmonics for view-dependent colour (degree 3, 16 coeffs per channel) | §5.1 | ✅ — [`spherical_harmonics.eval_sh`](../libs/micro_splatting/src/micro_splatting/gaussians/spherical_harmonics.py); per-Gaussian `sh_dc` (N, 1, 3) + `sh_rest` (N, 15, 3) on [`GaussianSet3D`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_3d.py); `lr_sh_rest = lr_sh_dc / 20` (paper §5) |
| Progressive SH band activation (start at degree 0, raise every 1000 iter up to 3) | §5.1 | ✅ — [`TrainingSchedule.sh_degree`](../libs/micro_splatting/src/micro_splatting/training/schedule.py) syncs `renderer.active_sh_degree = step // SH_BAND_EVERY` at the start of each `train_step` |
| Multi-view training (random camera per step) | Alg. 1 step 3 | ✅ — [`SplatTrainer.fit_multiview(frames, …)`](../libs/micro_splatting/src/micro_splatting/training/splat_trainer.py) |
| Tile-based GPU parallelism with per-pixel early-out and atomic tile lists | §5 / §6 | Paper-equivalent at the algorithmic level, including per-pixel termination; **MPS-host approximation** at the kernel level — no CUDA, pure-PyTorch tile loop |
| EWA Jacobian differentiable w.r.t. μ | §4 | ✅ — [`Renderer3D._screenspace_gaussians`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) passes `means_cam` to `compute_jacobian` **undetached**, so autograd propagates ∂L/∂Σ₂D into the 3D mean through J — the same term the reference derives by hand in `computeCov2DCUDA`'s backward (`dL_dtx = −h_x·tz²·dL_dJ02`, …). Verified against central finite differences ([`test_renderer_3d_gradients.py`](../libs/micro_splatting/tests/render/test_renderer_3d_gradients.py)): the positional gradient is now **exact**, where the earlier constant-J approximation was 78.6 % off in magnitude and only 0.64 cosine-aligned with the truth. Densification is unaffected: `screen_means.grad` is fed by the projection path alone, which is the convention τ = 2e-4 is calibrated on |
| Init colour from SfM-track colour (SH band-0 = (C − 0.5) / SH_C0) | §5 | ✅ — the extractor colours every LiDAR point from the *selected training cameras'* images (occlusion-checked; see `colourise_lidar_points`), and the training notebooks pass those colours in via `colors=…`. [`from_point_cloud`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_3d.py) falls back to random `uniform[0, 1]` only when the caller supplies none (tests, synthetic demos). [`rgb_to_sh_dc`](../libs/micro_splatting/src/micro_splatting/gaussians/spherical_harmonics.py) inverts the +0.5 / SH_C0 offset so the band-0 SH reproduces the input RGB exactly |

---

## Street Gaussians adoptions

The static-background recipe of **Yan et al. 2024, "Street Gaussians: Modeling Dynamic Urban Scenes with Gaussian Splatting" (arXiv:2401.01339)** supplies the street-scene-specific pieces the Kerbl paper (object-centric scenes, SfM init) does not cover. Their total loss is `L = L_color + λ₁·L_depth + λ₂·L_sky + λ₃·L_sem + λ₄·L_reg`; this repo adopts **`L_depth` only**, at its published weight (λ₁ = 0.01), plus their LiDAR initialization steps. `L_reg` is deliberately NOT adopted: in the paper it regularizes the accumulated alpha of the *decomposed foreground objects*, and this model has no such decomposition, so the same formula on a whole-scene alpha map is a different regularizer wearing the same name. It ships switched off (`lambda_alpha_entropy = 0.0`) and belongs in an ablation, not the baseline — see the table row below. The dynamic-vehicle machinery (tracked-pose graph, 4D SH), the sky cubemap and the semantic head are out of scope.

| Street Gaussians element | Published value | Implementation | Status |
|---|---|---|---|
| LiDAR depth loss `L_depth = ‖D − D_lidar‖₁`, trimmed to the smallest per-pixel errors (§4.3) | λ₁ = 0.01, keep 95% | [`depth_loss`](../libs/micro_splatting/src/micro_splatting/training/loss_functions.py); applied per-frame in [`SplatTrainer.train_step`](../libs/micro_splatting/src/micro_splatting/training/splat_trainer.py) when the frame carries a depth target (`TrainerConfig.lambda_depth`, `depth_keep_fraction`) | ✅ |
| Rendered depth = α-blended expected depth normalized by accumulated alpha, `D = Σ wᵢzᵢ / (O + ε)` (their `expected_depth = depth / (acc + 1e-10)`) | ε = 1e-10 | [`Renderer3D._blend_tiles`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) accumulates `Σ wᵢzᵢ` with the same weights `wᵢ = αᵢTᵢ` as the color; normalization in [`rasterize`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) → `RenderOutput.depth` | ✅ |
| LiDAR depth targets: project LiDAR points onto the camera plane | — | [`lidar_depth_maps_per_frame`](../libs/micro_splatting/src/micro_splatting/data/lidar.py) — nearest return per pixel (z-buffer), 0 = unsupervised, each camera supervised by **its own frame's sweep** as in the paper. The extractor stores per-frame sweeps ([`sweeps.py`](../libs/micro_splatting/src/micro_splatting/data/sweeps.py)) precisely so this is possible; it previously projected one aggregated world-space cloud into every camera, which put geometry into a frame's target that the frame never observed | ✅ |
| Dynamic-object handling (they model moving vehicles explicitly; this is a static-only reconstruction) | — | Out of scope by design — but the moving objects still have to be *removed*, not ignored. The extractor identifies them once from the Waymo 3D boxes (a track is dynamic when its world-space centre travels > 0.5 m) and masks them out of the LiDAR sweeps **and** the images from that same source, so the two masks cannot disagree. Parked cars are kept: they are static background. The masks gate the photometric and depth terms ([`SplatLoss`](../libs/micro_splatting/src/micro_splatting/training/splat_loss.py)) and the evaluation metrics alike | ⚠ static-only substitute |
| Alpha-entropy regularizer `L_reg = −Σ(O·log O + (1−O)·log(1−O))` on the accumulated alpha, added **after the adaptive control process** (§4.3) | λ₄ = 0.1, from `densify_until_iter` | [`alpha_entropy_loss`](../libs/micro_splatting/src/micro_splatting/training/loss_functions.py), gated in [`SplatTrainer.train_step`](../libs/micro_splatting/src/micro_splatting/training/splat_trainer.py) by `self._step >= self.densify_until_iter`. **NOT paper-equivalent, and now OFF by default (`lambda_alpha_entropy = 0.0`).** In the appendix this term regularizes the accumulated alpha of the *decomposed foreground objects*, to separate each object from the background. This model has no foreground/background decomposition, so applying it to the whole scene's alpha map is a different regularizer that happens to share a formula — a scene-level opacity/sky heuristic. It may well help; it has to earn that with an ablation rather than a citation | ❌ not equivalent |
| Init: voxel-downsample the aggregated LiDAR cloud (§ Initialization) | voxel = 0.15 m | [`voxel_downsample`](../libs/micro_splatting/src/micro_splatting/data/lidar.py) — centroid position + mean color per occupied voxel. The cloud it downsamples is [`aggregate`](../libs/micro_splatting/src/micro_splatting/data/sweeps.py)d from the **training frames' sweeps only**, so no held-out image ever contributes a colour. Aggregating everything (as this did) leaked test-set RGB into the model through the point colours | ✅ |
| Init: "filter out the points which are invisible to the training cameras" (§ Initialization) | — | [`visible_points_mask`](../libs/micro_splatting/src/micro_splatting/data/lidar.py) — union of the training cameras' frustums | ✅ |
| LiDAR + SfM initialization for street scenes (SfM alone "can not provide good initialization for urban street scenes") | — | This repo seeds from the Waymo LiDAR cloud ONLY. The paper is the citable justification for preferring LiDAR over pure SfM — but it does not drop SfM: its background model initializes from LiDAR **and** incremental-SfM points together, and its appendix ablation degrades when either source is removed (SfM reaches where LiDAR does not: far field, high structures). A COLMAP pass is outside this pipeline, so the far-field/sky-adjacent seeds the paper gets from SfM simply do not exist here | ⚠ deliberate deviation (LiDAR-only, no SfM points) |

Of the two, only **`L_depth` is a `TrainerConfig` default** (λ₁ = 0.01), and it is genuinely self-gating: a frame without a LiDAR target contributes nothing.

**`L_reg` is off by default (λ₄ = 0.0)**, for two reasons that compounded. First, it is not the paper's regularizer on this model — see the table row above. Second, its gate is not self-limiting the way the depth term's is: it fires on *any* render carrying an alpha, including the 2D demo's, from `densify_until_iter` onward. An earlier version of this document claimed the 2D path "remains the plain Kerbl profile" for free; that was wrong, and the 2D notebook silently picked up the street-scene regularizer for the last third of its run (measured: ≈6 % worse final loss, plus a visible kink in the loss curve at the gate). Defaulting the weight to zero fixes both: a run that wants the term now has to ask for it, which is also what makes it an ablation rather than a hidden ingredient.

---

## MPS-only platform notes

The project targets Apple Silicon (Mac Studio); there is no CUDA fallback. The structural consequences:

- **Pure-PyTorch tile loop** replaces the paper's custom CUDA kernel ([`Renderer3D.rasterize`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py)). All hot-path operators (`repeat_interleave` with tensor repeats, `argsort(stable=True)`, `bincount`, `index_copy` on the autograd graph) are natively supported on MPS.
- **Four explicit GPU↔CPU synchronisation SITES** per render (sites, not events): the empty-cull `valid.any()`, the tile-entry guard's `n_per.sum().item()`, the one-shot `boundaries.cpu().tolist()`, and — the only one that fires more than once — `(tile_T_full < ε).all().item()` per chunk of every occupied tile (~786 events per render on the real 66 k model at the training chunk size; the break it guards only fires once every pixel of the tile has terminated). See `performance_mps.md` §6.
- **No `torch.compile`**: an `aot_eager` compilation of the rasterizer was measured at 0.95× (slower) on MPS — the early-out `.item()` graph break negates any gain — so the former `compile_for_inference()` was removed.
- **Dispatch-bound, not compute-bound**: profiling showed the render time tracks the *tile count*, not the pixel count — 240×160 with 150 tiles costs the same as 480×320 with 150 tiles (4× the pixels). The single-threaded Python tile loop cannot feed the GPU fast enough with 16×16 tiles (600 dispatches per frame), so `TILE_SIZE = 32` (150 dispatches) is measured faster at every stage of a real `train_step` — ~1.2× early (large-footprint init Gaussians) to ~2.4× late (small refined Gaussians) — for a numerically identical blend. `train_chunk_size` stays at **256**: it broadcasts to a `(chunk, tile, tile)` tensor retained for backward, so raising it is measured net-slower (a 1024 chunk was ~2× *slower* on the large-Gaussian init state). More CPU cores don't help — MPS has a single command stream, so the lever is *bigger tiles* (fewer, larger kernels), not more threads or bigger chunks.

---

## Reading order suggestion

To trace a single training iteration end-to-end through the code, follow these files in order:

1. [`SplatTrainer.fit`](../libs/micro_splatting/src/micro_splatting/training/splat_trainer.py) / [`fit_multiview`](../libs/micro_splatting/src/micro_splatting/training/splat_trainer.py) — outer iteration loop (Alg. 1)
2. [`SplatTrainer.train_step`](../libs/micro_splatting/src/micro_splatting/training/splat_trainer.py) — sync SH band + render + retain_grad on `screen_means` + loss + backward + accumulate + step
3. [`Renderer3D.rasterize`](../libs/micro_splatting/src/micro_splatting/render/renderer_3d.py) — Alg. 2 in full (cull → screen-space → SH colour eval → tile assignment → blend → early-out)
4. [`eval_sh`](../libs/micro_splatting/src/micro_splatting/gaussians/spherical_harmonics.py) — real SH basis evaluation up to `active_sh_degree`
5. [`GaussianSet3D.compute_covariance`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_3d.py) — Σ = R · diag(s²) · Rᵀ with `s = exp(s_log)`
6. [`Camera.compute_jacobian`](../libs/micro_splatting/src/micro_splatting/data/camera.py) — EWA projection Jacobian
7. [`reconstruction_loss`](../libs/micro_splatting/src/micro_splatting/training/loss_functions.py), composed by [`SplatLoss`](../libs/micro_splatting/src/micro_splatting/training/splat_loss.py) — L1 + D-SSIM, λ = 0.2
8. [`Densifier.refine`](../libs/micro_splatting/src/micro_splatting/training/densifier.py) — densification body (prune α / prune anisotropy / prune world-space size / prune view-space footprint / split / clone)

The densification operations themselves (`remove_gaussians`, `clone_gaussian(offset=…)`, `split_gaussian`, `reset_opacities`) live on [`GaussianSet3D`](../libs/micro_splatting/src/micro_splatting/gaussians/gaussian_set_3d.py).
