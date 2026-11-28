"""Tier 1-3 + multiview coverage for SplatTrainer.

These tests target paper-conformity branches not exercised by the base
test_splat_trainer suite: position-LR schedule (extent-scaled), view-space
prune, clone/split paths, NDC-scaled view-space gradient accumulation,
_max_screen_radius accumulator, fit_multiview sampling, and the constructor
guard.
"""
from __future__ import annotations

import math

import pytest
import torch

from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.render.renderer_3d import Renderer3D
from micro_splatting.training.config import TrainerConfig
from micro_splatting.training.optimizer import build_3d_optimizer
from micro_splatting.training.splat_trainer import SplatTrainer


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _trainer(cam, ctx, *, n_gauss: int = 30, init_scale: float = 0.05,
             scene_extent: float = 1.0, spatial_lr_scale: float | None = None,
             seed: int = 0, **cfg_overrides):
    torch.manual_seed(0)
    gauss = GaussianSet3D.from_point_cloud(torch.randn(n_gauss, 3) * 0.5, init_scale=init_scale)
    opt   = build_3d_optimizer(gauss)
    cfg   = TrainerConfig(
        densify_every=0,
        opacity_reset_every=0,
        max_gaussians=200,
        position_lr_max_steps=20,
        # Tests want algorithmic validation, not paper-style warmup gating.
        densify_from_iter=0,
        densify_until_iter=10**9,
        view_space_prune_from_iter=0,
    )
    for key, value in cfg_overrides.items():
        setattr(cfg, key, value)
    trainer = SplatTrainer(
        gauss, Renderer3D(cam, ctx), opt,
        scene_extent=scene_extent,
        spatial_lr_scale=spatial_lr_scale,
        config=cfg,
        seed=seed,
    )
    return trainer, gauss


# ─── Constructor guard ───────────────────────────────────────────────────

def test_construct_refuses_a_nonpositive_scene_extent(cpu_ctx, cam):
    """Every extent-scaled threshold (split size, world-space prune) inherits the
    extent's sign — a negative extent condemns or splits everything silently, even
    when an explicit positive spatial_lr_scale keeps the LR schedule looking sane."""
    import pytest

    with pytest.raises(ValueError, match="scene_extent"):
        _trainer(cam, cpu_ctx, scene_extent=-1.0, spatial_lr_scale=10.0)
    # An explicit spatial_lr_scale keeps the LR guard quiet, so the extent check
    # itself has to catch the non-finite value.
    with pytest.raises(ValueError, match="scene_extent"):
        _trainer(cam, cpu_ctx, scene_extent=float("inf"), spatial_lr_scale=10.0)


def test_construct_requires_scene_extent_or_threshold():
    """ValueError when neither scene_extent nor densify_size_threshold is given."""
    torch.manual_seed(0)
    gauss = GaussianSet3D.from_point_cloud(torch.randn(10, 3) * 0.5, init_scale=0.05)
    opt   = build_3d_optimizer(gauss)
    with pytest.raises(ValueError, match="scene_extent"):
        SplatTrainer(
            gauss, None, opt,
        )


# ─── Position-LR schedule (paper §5 exponential decay) ───────────────────

def test_position_lr_endpoints_and_geometric_midpoint(cpu_ctx, cam):
    tr, _ = _trainer(cam, cpu_ctx,
                     position_lr_init=1.6e-4, position_lr_final=1.6e-6,
                     position_lr_max_steps=100)
    # scene_extent=1.0 in the helper → spatial_lr_scale=1.0, endpoints unscaled.
    assert tr.schedule.position_lr(0)   == pytest.approx(1.6e-4)
    assert tr.schedule.position_lr(50)  == pytest.approx(1.6e-5, rel=1e-3)
    assert tr.schedule.position_lr(100) == pytest.approx(1.6e-6, rel=1e-3)
    # clamp above max
    assert tr.schedule.position_lr(200) == pytest.approx(1.6e-6, rel=1e-3)


def test_position_lr_scaled_by_scene_extent(cpu_ctx, cam):
    """Reference impl multiplies the whole position-lr schedule by the scene
    extent (`position_lr_init * self.spatial_lr_scale`); the paper's 1.6e-4 →
    1.6e-6 numbers are defined in that extent-normalized space."""
    tr, _ = _trainer(cam, cpu_ctx, scene_extent=10.0,
                     position_lr_init=1.6e-4, position_lr_final=1.6e-6,
                     position_lr_max_steps=100)
    assert tr.schedule.spatial_lr_scale == pytest.approx(10.0)
    assert tr.schedule.position_lr(0)   == pytest.approx(1.6e-3)
    assert tr.schedule.position_lr(100) == pytest.approx(1.6e-5, rel=1e-3)


def test_spatial_lr_scale_overrides_scene_extent(cpu_ctx, cam):
    """An explicit spatial_lr_scale wins over the scene_extent default —
    callers may pass the camera-trajectory extent (reference definition) while
    keeping a point-cloud-based scene_extent for the densify thresholds."""
    tr, _ = _trainer(cam, cpu_ctx, scene_extent=10.0, spatial_lr_scale=2.0,
                     position_lr_init=1.6e-4)
    assert tr.schedule.position_lr(0) == pytest.approx(3.2e-4)


def test_train_step_writes_lr_to_optimizer(cpu_ctx, cam, small_image_size):
    """`means` param-group lr is rewritten to the schedule value each step.

    Iterations are 1-BASED, as in the reference loop (`for iteration in range(1, ...)`,
    which calls `update_learning_rate(iteration)` before rendering). So the first
    train_step applies ``position_lr(1)`` — already one step into the decay — not
    ``position_lr(0)``. Every other schedule in the trainer reads the same index.
    """
    W, H = small_image_size
    tr, _ = _trainer(cam, cpu_ctx, position_lr_max_steps=10)
    expected_first = tr.schedule.position_lr(1)
    tr.train_step(torch.rand(3, H, W))
    assert tr._step == 1
    assert tr.optimizer.param_groups[0]["lr"] == pytest.approx(expected_first)
    expected_second = tr.schedule.position_lr(2)
    tr.train_step(torch.rand(3, H, W))
    assert tr.optimizer.param_groups[0]["lr"] == pytest.approx(expected_second)
    assert expected_second < expected_first   # schedule must be strictly decaying


# ─── Split path (paper §5.2 max-scale > τ_S → split) ─────────────────────

def test_refine_splits_large_gaussians(cpu_ctx, cam):
    """Activated max-scale ≥ τ_S routes to split (5 parents → 10 children)."""
    tr, gauss = _trainer(cam, cpu_ctx, scene_extent=5.0, densify_grad_threshold=0.0)
    # τ_S = 0.01 · 5.0 = 0.05 (activated, post-exp).
    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.5))
        gauss.scales.fill_(math.log(0.01))       # below τ_S → clone path
        gauss.scales[:5] = math.log(0.5)         # above τ_S → split path
    n_before = gauss.num_gaussians
    tr.densifier._grad_accum     = torch.ones(n_before)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    tr.densifier.refine(tr._step)
    # 5 split → -5 +10; remaining 25 clone → +25 → total 60.
    assert gauss.num_gaussians == n_before - 5 + 10 + (n_before - 5)


def test_refine_cap_mask_truncates_to_budget(cpu_ctx, cam):
    """When candidates exceed max_gaussians, _cap_mask keeps the head only."""
    tr, gauss = _trainer(cam, cpu_ctx, scene_extent=1.0,
                         densify_grad_threshold=0.0,
                         max_gaussians=35)        # only 5 more Gaussians allowed
    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.5))
        gauss.scales.fill_(math.log(0.01))        # all clone path
    n_before = gauss.num_gaussians
    tr.densifier._grad_accum     = torch.ones(n_before)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    tr.densifier.refine(tr._step)
    assert gauss.num_gaussians <= 35


# ─── Clone (paper §5.2 under-reconstruction → duplicate) ─────────────────

def test_refine_clone_copies_parents_in_place(cpu_ctx, cam):
    """Reference-faithful clone: the copy is *identical* to its parent (no
    offset). The paper's "move in the direction of the positional gradient"
    is realized by the subsequent Adam steps, not by an explicit shift —
    exactly like `densify_and_clone` in the reference implementation."""
    tr, gauss = _trainer(cam, cpu_ctx, scene_extent=10.0,
                         densify_grad_threshold=0.0,
                         densify_every=4)
    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.5))
        gauss.scales.fill_(math.log(0.01))        # pure clone path
    n_before     = gauss.num_gaussians
    means_before = gauss.means.detach().clone()
    tr.densifier._grad_accum = torch.ones(n_before)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    tr.densifier.refine(tr._step)
    assert gauss.num_gaussians == 2 * n_before
    assert torch.allclose(gauss.means.detach()[n_before:], means_before)


# ─── View-space size prune (paper §5.2 footprint > 0.1·image) ────────────

def test_refine_view_space_prune_fires_at_threshold(cpu_ctx, cam):
    tr, gauss = _trainer(cam, cpu_ctx, view_space_radius_max_px=10.0)
    n_before = gauss.num_gaussians
    sr       = torch.full((n_before,), 5.0)        # below threshold
    sr[:7]   = 20.0                                # above 10 px
    tr.densifier._max_screen_radius = sr
    tr.densifier._grad_accum        = torch.zeros(n_before)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    # Iteration 1, not 0: the size prunes are gated on `step > from_iter` (strictly, as the
    # reference's `iteration > opacity_reset_interval` is), and this fixture starts them
    # at 0.
    tr.densifier.refine(1)
    assert gauss.num_gaussians == n_before - 7


def test_refine_view_space_prune_skipped_on_shape_mismatch(cpu_ctx, cam):
    """A stale _max_screen_radius (wrong N) is silently ignored."""
    tr, gauss = _trainer(cam, cpu_ctx)
    n_before = gauss.num_gaussians
    tr.densifier._max_screen_radius = torch.zeros(n_before + 100)
    tr.densifier._grad_accum        = torch.zeros(n_before)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    tr.densifier.refine(tr._step)
    assert gauss.num_gaussians == n_before


# ─── World-space size prune (paper Alg. 1 IsTooLarge — world-space half) ─

def test_refine_world_space_prune_fires_after_opacity_reset(cpu_ctx, cam):
    """Gaussians with max(scale) > world_space_prune_frac × scene_extent are
    removed once the iteration counter passes the first opacity reset."""
    tr, gauss = _trainer(
        cam, cpu_ctx,
        scene_extent=10.0,
        world_space_prune_frac=0.1,    # threshold = 1.0 m
        opacity_reset_every=2,
    )
    tr._step = 5                       # > opacity_reset_every → gate open
    n_before = gauss.num_gaussians

    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.5))     # all above prune threshold
        gauss.scales.fill_(math.log(0.1))      # activated 0.1 m, well below 1.0
        gauss.scales[:6] = math.log(2.0)       # activated 2.0 m, above 1.0 → prune

    tr.densifier._grad_accum     = torch.zeros(n_before)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    tr.densifier.refine(tr._step)
    assert gauss.num_gaussians == n_before - 6


def test_refine_world_space_prune_gated_before_opacity_reset(cpu_ctx, cam):
    """Before iter ≥ opacity_reset_every the world-space prune must NOT fire."""
    tr, gauss = _trainer(
        cam, cpu_ctx,
        scene_extent=10.0,
        world_space_prune_frac=0.1,
        opacity_reset_every=10,
    )
    tr._step = 0                       # gate closed
    n_before = gauss.num_gaussians

    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.5))
        gauss.scales.fill_(math.log(0.1))
        gauss.scales[:6] = math.log(2.0)       # above threshold but gate closed

    tr.densifier._grad_accum     = torch.zeros(n_before)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    tr.densifier.refine(tr._step)
    assert gauss.num_gaussians == n_before


# ─── _refine guard branches ──────────────────────────────────────────────

def test_refine_early_returns_without_accumulator(cpu_ctx, cam):
    """No grad accumulator yet ⇒ _refine returns immediately, set unchanged."""
    tr, gauss = _trainer(cam, cpu_ctx)
    n_before = gauss.num_gaussians
    assert tr.densifier._grad_accum is None
    tr.densifier.refine(tr._step)
    assert gauss.num_gaussians == n_before


def test_refine_prune_with_negative_budget_keeps_optimizer_identity(cpu_ctx, cam, small_image_size):
    """When prune drops ``changed=True`` but budget then goes ≤ 0, the
    paper-conform path mutates the Adam state in place (instead of rebuilding
    the optimizer) — so the optimizer object stays the same Python instance
    and the Adam buffers stay shape-aligned with the truncated parameters."""
    W, H = small_image_size
    tr, gauss = _trainer(cam, cpu_ctx, densify_grad_threshold=0.0)
    # Take one real step first so Adam state actually exists for the params.
    tr.train_step(torch.rand(3, H, W))
    n_before = gauss.num_gaussians
    tr.densifier.max_gaussians = n_before - 10           # after 4 prunes budget = -6
    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.5))
        gauss.scales.fill_(math.log(0.01))
        gauss.opacities.data[:4] = -15.0       # 4 below 1/255 → prune
    tr.densifier._grad_accum     = torch.ones(n_before)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    opt_before = tr.optimizer
    tr.densifier.refine(tr._step)
    assert gauss.num_gaussians == n_before - 4
    # Paper-conform: in-place state migration; the optimizer object is
    # the same instance, and its Adam buffers now match the new param shape.
    assert tr.optimizer is opt_before
    st = tr.optimizer.state.get(gauss.means, None)
    assert st is not None
    assert st["exp_avg"].shape[0] == gauss.num_gaussians


def test_refine_budget_negative_skips_densify(cpu_ctx, cam):
    """max_gaussians smaller than current count ⇒ budget ≤ 0; densify is skipped
    after the optional prune."""
    tr, gauss = _trainer(cam, cpu_ctx, densify_grad_threshold=0.0)
    n_before = gauss.num_gaussians
    tr.densifier.max_gaussians = n_before - 5   # budget = -5
    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.5))   # all above threshold → no prune
        gauss.scales.fill_(math.log(0.01))
    tr.densifier._grad_accum     = torch.ones(n_before)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    tr.densifier.refine(tr._step)
    # No prune (opacities ok), and budget<=0 → no clone/split. Set unchanged.
    assert gauss.num_gaussians == n_before


# ─── _accumulate_grads paths ─────────────────────────────────────────────

def test_accumulate_grads_view_space_via_train_step(cpu_ctx, cam, small_image_size):
    """A real train_step populates the magnitude accumulator and the
    per-Gaussian visibility denominator (reference `denom[update_filter] += 1`)."""
    W, H = small_image_size
    tr, gauss = _trainer(cam, cpu_ctx)
    tr.train_step(torch.rand(3, H, W))
    assert tr.densifier._grad_accum is not None
    assert tr.densifier._grad_accum.shape == (gauss.num_gaussians,)
    assert tr.densifier._grad_denom is not None
    assert tr.densifier._grad_denom.shape == (gauss.num_gaussians,)
    # One step → every Gaussian was visible at most once.
    assert tr.densifier._grad_denom.max().item() <= 1.0


def test_accumulate_grads_world_fallback_when_no_screen_means(cpu_ctx, cam, small_image_size):
    """Direct call with screen_means=None falls back to means.grad."""
    W, H = small_image_size
    tr, gauss = _trainer(cam, cpu_ctx)
    tr.optimizer.zero_grad()
    pred = tr.renderer.rasterize(tr.model)
    (pred.image - torch.rand(3, H, W)).pow(2).mean().backward()
    tr.densifier._reset_grad_accum()
    tr.densifier._accumulate_grads(screen_means=None)
    assert tr.densifier._grad_accum is not None
    assert tr.densifier._grad_accum.shape == (gauss.num_gaussians,)


def test_accumulate_grads_noop_when_all_grads_none(cpu_ctx, cam):
    """No screen_means AND no means.grad ⇒ accumulator stays untouched."""
    tr, gauss = _trainer(cam, cpu_ctx)
    assert gauss.means.grad is None
    tr.densifier._accumulate_grads(screen_means=None)
    assert tr.densifier._grad_accum is None
    assert tr.densifier._grad_denom is None


def test_accumulate_grads_scales_viewspace_grad_to_ndc_units(cpu_ctx, cam):
    """The reference CUDA backward stores dL/d(mean2D) in NDC units: the
    pixel-space gradient is multiplied by W/2 (x) resp. H/2 (y) before the
    norm the densify threshold τ = 2e-4 is compared against (`ddelx_dx =
    0.5 * W` in backward.cu). Regression for the unit-mismatch bug that made
    densification ~W/2× less sensitive than the paper's."""
    tr, gauss = _trainer(cam, cpu_ctx)
    n  = gauss.num_gaussians
    sm = torch.zeros(n, 2, requires_grad=True)
    sm.grad = torch.zeros(n, 2)
    sm.grad[: n // 2, 0] = 2e-3          # pure-x pixel gradient
    sm.grad[n // 2 :, 1] = 2e-3          # pure-y pixel gradient
    tr.densifier._accumulate_grads(screen_means=sm)
    exp_x = 2e-3 * 0.5 * cam.width
    exp_y = 2e-3 * 0.5 * cam.height
    assert torch.allclose(tr.densifier._grad_accum[: n // 2], torch.full((n // 2,), exp_x))
    assert torch.allclose(tr.densifier._grad_accum[n // 2 :], torch.full((n - n // 2,), exp_y))


def test_accumulate_grads_denominator_counts_visible_only(cpu_ctx, cam):
    """avg_grad divides by the number of iterations each Gaussian was
    *visible* in, not by the global step count — a Gaussian seen in 1 of 2
    frames must not have its average diluted by the frame it missed."""
    tr, gauss = _trainer(cam, cpu_ctx)
    n  = gauss.num_gaussians
    sm = torch.zeros(n, 2, requires_grad=True)
    sm.grad = torch.ones(n, 2)
    vis = torch.zeros(n, dtype=torch.bool)
    vis[0] = True
    tr.densifier._accumulate_grads(screen_means=sm, visible=vis)      # only #0 visible
    tr.densifier._accumulate_grads(screen_means=sm)                   # everyone visible
    assert tr.densifier._grad_denom[0].item() == 2.0
    assert tr.densifier._grad_denom[1].item() == 1.0
    # Invisible iterations contribute nothing to the numerator either.
    assert tr.densifier._grad_accum[1].item() == tr.densifier._grad_accum[0].item() / 2.0


# ─── _max_screen_radius accumulator ──────────────────────────────────────

def test_max_screen_radius_accumulates_then_resets(cpu_ctx, cam, small_image_size):
    """train_step keeps the per-Gaussian max; _reset_grad_accum clears it."""
    W, H = small_image_size
    tr, gauss = _trainer(cam, cpu_ctx)
    target = torch.rand(3, H, W)
    for _ in range(3):
        tr.train_step(target)
    assert tr.densifier._max_screen_radius is not None
    assert tr.densifier._max_screen_radius.shape == (gauss.num_gaussians,)
    snapshot = tr.densifier._max_screen_radius.clone()
    tr.train_step(target)
    assert torch.all(tr.densifier._max_screen_radius >= snapshot - 1e-6)

    tr.densifier._reset_grad_accum()
    assert tr.densifier._max_screen_radius is None


# ─── fit_multiview ───────────────────────────────────────────────────────

def test_fit_multiview_rejects_empty_frames(cpu_ctx, cam):
    tr, _ = _trainer(cam, cpu_ctx)
    with pytest.raises(ValueError, match="at least one frame"):
        tr.fit_multiview([], epochs=1, log_every=0)


def test_fit_multiview_seed_yields_deterministic_camera_sequence(cpu_ctx, cam, small_image_size):
    """Same seed → identical camera-id sequence (paper Alg. 1 step 3 sampling)."""
    W, H = small_image_size
    # Build distinct cameras by tagging unique attributes; all share fixture's intrinsics
    from micro_splatting.data.camera import Camera
    cams = [
        Camera(width=cam.width, height=cam.height, fx=cam.fx, fy=cam.fy,
               cx=cam.cx, cy=cam.cy,
               world_to_camera_matrix=cam.world_to_camera_matrix.clone(),
               ctx=cpu_ctx)
        for _ in range(4)
    ]
    frames = [(torch.rand(3, H, W), c) for c in cams]

    def run(seed: int) -> list[int]:
        tr, _ = _trainer(cam, cpu_ctx, seed=seed)
        seq: list[int] = []
        real_step = tr.train_step
        def spy(t, **kwargs):
            seq.append(id(tr.renderer.camera))
            return real_step(t, **kwargs)
        tr.train_step = spy
        tr.fit_multiview(frames, epochs=8, log_every=0)
        return seq

    assert run(11) == run(11)
    assert run(11) != run(99)


def test_fit_multiview_camera_drawn_from_pool(cpu_ctx, cam, small_image_size):
    """Every iteration installs a camera that came from the frames list."""
    W, H = small_image_size
    from micro_splatting.data.camera import Camera
    cams = [
        Camera(width=cam.width, height=cam.height, fx=cam.fx, fy=cam.fy,
               cx=cam.cx, cy=cam.cy,
               world_to_camera_matrix=cam.world_to_camera_matrix.clone(),
               ctx=cpu_ctx)
        for _ in range(3)
    ]
    frames = [(torch.rand(3, H, W), c) for c in cams]
    pool_ids = {id(c) for c in cams}

    tr, _ = _trainer(cam, cpu_ctx)
    seen: list[int] = []
    real_step = tr.train_step
    def spy(t, **kwargs):
        seen.append(id(tr.renderer.camera))
        return real_step(t, **kwargs)
    tr.train_step = spy
    tr.fit_multiview(frames, epochs=5, log_every=0)
    assert all(s in pool_ids for s in seen)
    assert len(seen) == 5


def test_fit_multiview_log_path_runs(cpu_ctx, cam, small_image_size):
    """log_every > 0 + epoch hit must produce a tqdm.write call without error."""
    W, H = small_image_size
    frames = [(torch.rand(3, H, W), cam) for _ in range(2)]
    tr, _ = _trainer(cam, cpu_ctx)
    # log_every=1 fires on every iter; covers the formatted-message branch.
    hist = tr.fit_multiview(frames, epochs=3, log_every=1)
    assert len(hist) == 3


# ─── Opacity reset wired into fit ────────────────────────────────────────

def test_fit_triggers_opacity_reset_mid_run(cpu_ctx, cam, small_image_size):
    """fit must run reset_opacities at every opacity_reset_every (except final)."""
    from micro_splatting.gaussians.gaussian_set_3d import RESET_OPACITY
    W, H = small_image_size
    tr, gauss = _trainer(cam, cpu_ctx, opacity_reset_every=2, position_lr_max_steps=20)
    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.7))
    tr.fit(torch.rand(3, H, W), epochs=3, log_every=0)
    # Iter 2 resets to logit(RESET_OPACITY); iter 3 is the final, no second reset.
    reset_raw = _logit(RESET_OPACITY)
    diff = (gauss.opacities.detach() - reset_raw).abs().mean().item()
    assert diff < 0.5, f"opacities should be near logit({RESET_OPACITY}), mean diff={diff:.3f}"


def test_fit_skips_opacity_reset_after_densify_until_iter(cpu_ctx, cam, small_image_size):
    """Reference impl resets opacities only inside the densification window
    (`iteration < densify_until_iter`) — past it there is no prune/densify
    cycle left to recover from a reset, so a late reset would destroy the
    trained opacities of the final model."""
    W, H = small_image_size
    tr, gauss = _trainer(cam, cpu_ctx, opacity_reset_every=2,
                         densify_until_iter=3, position_lr_max_steps=20)
    resets = {"n": 0}
    real_reset = gauss.reset_opacities
    def spy(value=None, optimizer=None):
        resets["n"] += 1
        if value is None:
            return real_reset(optimizer=optimizer)
        return real_reset(value, optimizer=optimizer)
    gauss.reset_opacities = spy
    tr.fit(torch.rand(3, H, W), epochs=6, log_every=0)
    # reset_every=2 → candidates at iters 2, 4, 6; only iter 2 is inside the
    # densify window (≤ 2). 4 and 6 must be suppressed.
    # Strictly INSIDE the window, as in the reference: step 2 < 3 fires, step 4 does not.
    assert resets["n"] == 1


# ─── Paper-conform Adam-state preservation across densification ──────────

def test_remove_truncates_adam_buffers(cpu_ctx, cam, small_image_size):
    """After remove, the optimizer's exp_avg / exp_avg_sq buffers stay
    shape-aligned with the truncated parameter and the *kept* rows preserve
    their accumulated momentum (cold start would zero them)."""
    W, H = small_image_size
    tr, gauss = _trainer(cam, cpu_ctx)
    # Warm up Adam state with a real step.
    tr.train_step(torch.rand(3, H, W))
    means_state = tr.optimizer.state[gauss.means]
    assert means_state["exp_avg"].shape == gauss.means.shape
    kept_idx        = torch.tensor([0, 2, 4, 7])
    kept_exp_avg    = means_state["exp_avg"][kept_idx].clone()
    n_before        = gauss.num_gaussians

    remove = torch.ones(n_before, dtype=torch.bool); remove[kept_idx] = False
    gauss.remove_gaussians(remove, optimizer=tr.optimizer)

    new_state = tr.optimizer.state[gauss.means]
    assert new_state["exp_avg"].shape == gauss.means.shape
    assert new_state["exp_avg"].shape[0] == kept_idx.numel()
    # The kept rows must carry the *same* momentum values as before — proves
    # we didn't cold-start.
    assert torch.allclose(new_state["exp_avg"], kept_exp_avg, atol=1e-6)


def test_clone_appends_zero_adam_rows(cpu_ctx, cam, small_image_size):
    """Clone appends zero-initialized Adam rows for the new copies, while
    leaving the parents' momentum untouched (paper-conform)."""
    W, H = small_image_size
    tr, gauss = _trainer(cam, cpu_ctx)
    tr.train_step(torch.rand(3, H, W))
    n_before = gauss.num_gaussians
    parent_exp_avg = tr.optimizer.state[gauss.means]["exp_avg"].clone()

    mask = torch.zeros(n_before, dtype=torch.bool); mask[:5] = True
    gauss.clone_gaussian(mask, offset=None, optimizer=tr.optimizer)

    new_state = tr.optimizer.state[gauss.means]
    assert new_state["exp_avg"].shape[0] == n_before + 5
    # Parent rows unchanged.
    assert torch.allclose(new_state["exp_avg"][:n_before], parent_exp_avg, atol=1e-6)
    # Cloned children: zero momentum.
    assert torch.all(new_state["exp_avg"][n_before:] == 0)


def test_split_drops_parents_and_appends_zero_children(cpu_ctx, cam, small_image_size):
    """Split correctly removes the parent rows from Adam and appends zero
    momentum for the 2N children, in one consistent buffer."""
    W, H = small_image_size
    tr, gauss = _trainer(cam, cpu_ctx)
    tr.train_step(torch.rand(3, H, W))
    n_before = gauss.num_gaussians
    means_exp_avg = tr.optimizer.state[gauss.means]["exp_avg"].clone()

    mask = torch.zeros(n_before, dtype=torch.bool); mask[:4] = True   # 4 parents → 8 children
    keep_idx = torch.where(~mask)[0]
    expected_kept = means_exp_avg[keep_idx]
    gauss.split_gaussian(mask, optimizer=tr.optimizer)

    new_state = tr.optimizer.state[gauss.means]
    assert gauss.num_gaussians == n_before + 4
    assert new_state["exp_avg"].shape[0] == gauss.num_gaussians
    # Head = original non-split rows preserved.
    head_len = expected_kept.shape[0]
    assert torch.allclose(new_state["exp_avg"][:head_len], expected_kept, atol=1e-6)
    # Tail = 8 fresh zero-momentum children.
    assert torch.all(new_state["exp_avg"][head_len:] == 0)


def test_reset_opacities_zeros_only_opacity_momentum(cpu_ctx, cam, small_image_size):
    """reset_opacities zeroes the Adam buffers on the opacity parameter only;
    other parameters keep their momentum."""
    W, H = small_image_size
    tr, gauss = _trainer(cam, cpu_ctx)
    tr.train_step(torch.rand(3, H, W))
    means_before = tr.optimizer.state[gauss.means]["exp_avg"].clone()

    gauss.reset_opacities(0.01, optimizer=tr.optimizer)

    # Opacity momentum zeroed.
    assert torch.all(tr.optimizer.state[gauss.opacities]["exp_avg"] == 0)
    assert torch.all(tr.optimizer.state[gauss.opacities]["exp_avg_sq"] == 0)
    # Means momentum untouched.
    assert torch.allclose(tr.optimizer.state[gauss.means]["exp_avg"], means_before, atol=1e-6)


def test_refine_keeps_optimizer_identity_and_shape(cpu_ctx, cam, small_image_size):
    """Across a full densify (prune + split + clone), the optimizer object
    stays the same instance and every parameter's Adam buffer shape matches
    its data shape — proves we never silently cold-start."""
    W, H = small_image_size
    tr, gauss = _trainer(cam, cpu_ctx, scene_extent=5.0, densify_grad_threshold=0.0)
    tr.train_step(torch.rand(3, H, W))
    opt_before = tr.optimizer

    # Engineer a refine that exercises all three branches:
    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.5))
        gauss.scales.fill_(math.log(0.01))     # below τ_S → clone
        gauss.scales[:3] = math.log(0.5)       # above τ_S → split
        gauss.opacities.data[3:6] = -15.0      # below 1/255 → prune
    tr.densifier._grad_accum     = torch.ones(gauss.num_gaussians)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    tr.densifier.refine(tr._step)

    assert tr.optimizer is opt_before
    for name, param in gauss._param_iter():
        st = tr.optimizer.state.get(param, None)
        assert st is not None, f"missing optimizer state for {name}"
        assert st["exp_avg"].shape    == param.shape, f"{name} exp_avg shape mismatch"
        assert st["exp_avg_sq"].shape == param.shape, f"{name} exp_avg_sq shape mismatch"


def test_fit_log_path_runs(cpu_ctx, cam, small_image_size):
    """fit's log_every branch runs without crashing."""
    W, H = small_image_size
    tr, _ = _trainer(cam, cpu_ctx, position_lr_max_steps=20)
    hist = tr.fit(torch.rand(3, H, W), epochs=2, log_every=1)
    assert len(hist) == 2


# ─── Paper §5.2 staged densification windows ────────────────────────────

def test_fit_skips_refine_before_densify_from_iter(cpu_ctx, cam, small_image_size):
    """No densification until ``densify_from_iter``."""
    W, H = small_image_size
    tr, _ = _trainer(cam, cpu_ctx, densify_every=1, densify_from_iter=4,
                     position_lr_max_steps=20)
    n_calls = {"refine": 0}
    real = tr.densifier.refine
    def spy(step):
        n_calls["refine"] += 1
        real(step)
    tr.densifier.refine = spy
    tr.fit(torch.rand(3, H, W), epochs=6, log_every=0)
    # STRICTLY after densify_from_iter, as the reference does it
    # (`if iteration > opt.densify_from_iter`): iterations 5 and 6 refine, 1..4 do not.
    # The inclusive version also fired at 4; an older version additionally suppressed
    # the final iteration, a special case the reference does not have.
    assert n_calls["refine"] == 2


def test_fit_skips_refine_after_densify_until_iter(cpu_ctx, cam, small_image_size):
    """No densification past ``densify_until_iter`` — only fine-tuning."""
    W, H = small_image_size
    tr, _ = _trainer(cam, cpu_ctx, densify_every=1, densify_from_iter=0,
                     densify_until_iter=3, position_lr_max_steps=20)
    n_calls = {"refine": 0}
    real = tr.densifier.refine
    def spy(step):
        n_calls["refine"] += 1
        real(step)
    tr.densifier.refine = spy
    tr.fit(torch.rand(3, H, W), epochs=6, log_every=0)
    # iters 1..3 → refine; iters 4..5 → above until_iter, skipped; iter 6 → last, skipped.
    # STRICTLY before densify_until_iter (`if iteration < opt.densify_until_iter`): steps
    # 1 and 2. The inclusive version also densified AT 3 — on the very iteration the window
    # closed, adding Gaussians that adaptive control then never got to prune.
    assert n_calls["refine"] == 2


def test_the_default_schedule_matches_the_reference_event_by_event(cpu_ctx, cam):
    """The paper profile's actual event sequence, pinned.

    At the reference defaults (densify 500→15000 every 100, reset every 3000) the
    reference fires:

        densification  600, 700, …, 14 900   — 144 events
        opacity reset  3000, 6000, 9000, 12 000 — 4 events

    Inclusive bounds gave 146 densifications (adding 500 and 15 000) and a FIFTH reset at
    15 000 — zeroing every opacity on the last iteration of the densify window, with no
    prune/densify cycle left to recover from it. The tests used to pin that sequence
    rather than this one.
    """
    tr, _ = _trainer(cam, cpu_ctx, densify_every=100, densify_from_iter=500,
                     densify_until_iter=15_000, opacity_reset_every=3_000,
                     position_lr_max_steps=30_000)

    densify = [s for s in range(1, 30_001) if tr.schedule.should_densify(s)]
    resets  = [s for s in range(1, 30_001) if tr.schedule.should_reset_opacity(s)]

    assert densify[0] == 600 and densify[-1] == 14_900
    assert len(densify) == 144
    assert resets == [3_000, 6_000, 9_000, 12_000]


def test_refine_view_space_prune_gated_by_iter_floor(cpu_ctx, cam):
    """View-space size pruning is suppressed until ``_step >=
    view_space_prune_from_iter`` (paper §5.2 warmup)."""
    tr, gauss = _trainer(cam, cpu_ctx, view_space_prune_from_iter=10**6)
    n_before = gauss.num_gaussians
    max_dim  = max(cam.width, cam.height)
    # Inflate every Gaussian's radius far above the threshold.
    tr.densifier._max_screen_radius = torch.full((n_before,), 0.5 * max_dim)
    tr.densifier._grad_accum     = torch.zeros(n_before)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    tr.densifier.refine(tr._step)
    # Step 0 << prune-from-iter → view-space prune never fires → set unchanged.
    assert gauss.num_gaussians == n_before


def test_disabled_resets_disarm_both_size_prunes(cpu_ctx, cam):
    """``opacity_reset_every = 0`` → NEITHER size prune ever arms.

    The reference arms both size prunes with one condition — `iteration >
    opacity_reset_interval`, the first opacity reset. With resets disabled that
    gate never arrives, and the two prunes must agree on what that means. The old
    fallback did not: the world-space prune read the resulting None as "never",
    the view-space prune as 0, "from the first refinement" — the same None with
    two opposite meanings. Measured on the single-view demo, that sheared off
    every splat wide enough to cover the near-field road at every densify round,
    spiking the loss ~7× once per round and leaving the bottom of the image
    unreconstructable.
    """
    tr, gauss = _trainer(cam, cpu_ctx, view_space_prune_from_iter=None)
    assert tr.densifier.view_space_prune_from_iter is None
    assert tr.densifier.world_space_prune_from_iter is None

    n_before = gauss.num_gaussians
    max_dim  = max(cam.width, cam.height)
    # Oversized on BOTH criteria: screen radius far above the 20 px cap, world
    # scale far above 0.1 · extent — isotropic, so the anisotropy guard is quiet.
    gauss.scales.data[:] = math.log(0.5)
    tr.densifier._max_screen_radius = torch.full((n_before,), 0.5 * max_dim)
    tr.densifier._grad_accum = torch.zeros(n_before)
    tr.densifier._grad_denom = torch.ones_like(tr.densifier._grad_accum)
    tr.densifier.refine(10**6)
    # Arbitrarily late step, grotesquely oversized Gaussians: with no reset to
    # anchor the gates, neither size prune may fire.
    assert gauss.num_gaussians == n_before


def test_explicit_view_gate_arms_even_with_resets_disabled(cpu_ctx, cam):
    """An explicit ``view_space_prune_from_iter`` keeps its meaning when resets
    are off: the override names an iteration, not the reset schedule."""
    tr, gauss = _trainer(cam, cpu_ctx, view_space_prune_from_iter=5)
    assert tr.densifier.view_space_prune_from_iter == 5

    n_before = gauss.num_gaussians
    max_dim  = max(cam.width, cam.height)
    radius = torch.ones(n_before)
    radius[: n_before // 2] = 0.5 * max_dim   # half oversized, half fine —
    tr.densifier._max_screen_radius = radius  # keeps the all-prunable guard out
    tr.densifier._grad_accum = torch.zeros(n_before)
    tr.densifier._grad_denom = torch.ones_like(radius)
    tr.densifier.refine(6)
    assert gauss.num_gaussians == n_before - n_before // 2


def test_opacity_reset_keeps_densification_statistics(cpu_ctx, cam):
    """A reset changes no Gaussian's index, and the reference keeps its gradient /
    visibility statistics across it — at its defaults every reset tick is also a
    densify tick whose refine just cleared them, which is coincidence, not policy.
    Dropping them here made any non-densify-aligned cadence (say reset 750 /
    densify 100) decide the next refine from a fraction of a cycle's evidence."""
    tr, gauss = _trainer(cam, cpu_ctx, densify_every=2, opacity_reset_every=3,
                         densify_from_iter=0, densify_until_iter=10**9)
    n = gauss.num_gaussians
    tr.densifier._grad_accum        = torch.full((n,), 2.0)
    tr.densifier._grad_denom        = torch.full((n,), 4.0)
    tr.densifier._max_screen_radius = torch.full((n,), 3.0)

    tr._adaptive_control(3)     # 3 % 3 == 0 → reset fires; 3 % 2 != 0 → no refine

    assert tr.densifier._grad_accum is not None, "the reset dropped the statistics"
    assert float(tr.densifier._grad_accum.sum())        == 2.0 * n
    assert float(tr.densifier._grad_denom.sum())        == 4.0 * n
    assert float(tr.densifier._max_screen_radius.sum()) == 3.0 * n


def test_fit_triggers_refine_at_cycle(cpu_ctx, cam, small_image_size):
    """fit must call _refine at every densify_every iteration (except final)."""
    W, H = small_image_size
    tr, _ = _trainer(cam, cpu_ctx, densify_every=2, position_lr_max_steps=20)
    refine_calls = {"n": 0}
    real_refine = tr.densifier.refine
    def spy(step):
        refine_calls["n"] += 1
        real_refine(step)
    tr.densifier.refine = spy
    tr.fit(torch.rand(3, H, W), epochs=3, log_every=0)
    # iter 2 → refine fires (not_last_iter); iter 3 (epochs) → final, skipped.
    assert refine_calls["n"] == 1


def test_fit_multiview_triggers_refine_and_reset(cpu_ctx, cam, small_image_size):
    """fit_multiview wires the same densify + opacity-reset bookkeeping as fit."""
    W, H = small_image_size
    frames = [(torch.rand(3, H, W), cam) for _ in range(2)]
    tr, gauss = _trainer(cam, cpu_ctx,
                         densify_every=2,
                         opacity_reset_every=4,
                         position_lr_max_steps=20)
    counters = {"refine": 0, "reset": 0}
    real_refine = tr.densifier.refine
    real_reset  = gauss.reset_opacities
    def spy_refine(step):
        counters["refine"] += 1
        real_refine(step)
    def spy_reset(value=None, optimizer=None):
        counters["reset"] += 1
        kwargs = {}
        if value is not None:
            kwargs["value"] = value
        if optimizer is not None:
            kwargs["optimizer"] = optimizer
        return real_reset(**kwargs)
    tr.densifier.refine = spy_refine
    gauss.reset_opacities = spy_reset
    tr.fit_multiview(frames, epochs=5, log_every=0)
    # densify_every=2 fires at iters 2 and 4 (5 is final → skip) ⇒ 2 refines.
    # opacity_reset_every=4 fires at iter 4 only ⇒ 1 reset.
    assert counters["refine"] == 2
    assert counters["reset"]  == 1
