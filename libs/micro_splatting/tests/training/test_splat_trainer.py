from __future__ import annotations

import math

import pytest
import torch

from micro_splatting.gaussians.gaussian_set_2d import GaussianSet2D
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.render.renderer_2d import Renderer2D
from micro_splatting.render.renderer_3d import Renderer3D
from micro_splatting.training.config import TrainerConfig
from micro_splatting.training.optimizer import build_2d_optimizer, build_3d_optimizer
from micro_splatting.training.splat_trainer import SplatTrainer


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _build_trainer(cam, ctx, n_gauss: int = 30, max_gaussians: int = 200, densify_every: int = 0):
    torch.manual_seed(0)
    gauss     = GaussianSet3D.from_point_cloud(torch.randn(n_gauss, 3) * 0.5, init_scale=0.05)
    renderer  = Renderer3D(cam, ctx)
    optimizer = build_3d_optimizer(gauss)
    cfg       = TrainerConfig(densify_every=densify_every, max_gaussians=max_gaussians)
    trainer   = SplatTrainer(
        gauss, renderer, optimizer,
        scene_extent=1.0,
        config=cfg,
    )
    return trainer, gauss


def test_train_step_returns_loss(cpu_ctx, cam, small_image_size):
    W, H = small_image_size
    trainer, _ = _build_trainer(cam, cpu_ctx)
    target = torch.rand(3, H, W)
    metrics = trainer.train_step(target)
    assert "loss" in metrics
    assert isinstance(metrics["loss"], float)
    assert metrics["loss"] > 0.0


def test_train_step_updates_parameters(cpu_ctx, cam, small_image_size):
    """A step must change at least the colors (they're random init, target is random)."""
    W, H = small_image_size
    trainer, gauss = _build_trainer(cam, cpu_ctx)
    colors_before = gauss.colors.detach().clone()
    target = torch.rand(3, H, W)
    trainer.train_step(target)
    assert not torch.allclose(colors_before, gauss.colors.detach())


def test_refine_respects_max_gaussians(cpu_ctx, cam, small_image_size):
    """``_refine`` must never push num_gaussians above max_gaussians."""
    W, H = small_image_size
    # Allow up to 100 Gaussians; init with 40, training will trigger densification.
    trainer, gauss = _build_trainer(
        cam, cpu_ctx, n_gauss=40, max_gaussians=100, densify_every=2,
    )
    target = torch.rand(3, H, W)
    for _ in range(10):
        trainer.train_step(target)
        if trainer.densifier._grad_accum is not None:
            trainer.densifier.refine(trainer._step)
    assert gauss.num_gaussians <= 100


def test_refine_prunes_all_but_the_best_when_everything_is_prunable(cpu_ctx, cam):
    """Every Gaussian is transparent enough to delete. Deleting them all leaves nothing to
    train, so ONE survives — the one whose view-space gradient says it is trying hardest
    to explain something — and the next cycles rebuild around it.

    The old code kept ALL of them: at the one moment the scene had gone degenerate, the
    prune did nothing whatsoever. The name of this test still said "keeps at least one",
    which is the property that mattered; the assertion checked all twenty.

    Bypasses ``train_step`` because Adam's first step would push the opacities back above
    the threshold and hide the scenario.
    """
    trainer, gauss = _build_trainer(cam, cpu_ctx, n_gauss=20)

    with torch.no_grad():
        gauss.opacities.fill_(-15.0)   # sigmoid(-15) ≈ 3e-7, well below 1/255

    # Below the densify threshold (2e-4), so this measures the PRUNE alone — otherwise the
    # survivor is immediately a split candidate and the count comes back as 2.
    grads = torch.zeros(20)
    grads[7] = 1e-5                    # the one Gaussian still pulling, however faintly
    trainer.densifier._grad_accum = grads
    trainer.densifier._grad_denom = torch.ones(20)
    survivor = gauss.means[7].clone()

    trainer.densifier.refine(trainer._step)

    assert gauss.num_gaussians == 1, "the degenerate set was left untouched"
    assert torch.allclose(gauss.means[0], survivor), "the wrong Gaussian survived"


def test_the_final_iteration_is_not_special(cpu_ctx, cam, small_image_size):
    """A reset scheduled on the run's last iteration FIRES, exactly like any other.

    This pins the removal of a special case, not the presence of one. Skipping
    schedule events on "the final iteration" sounds harmless — their result is never
    trained on — but defining "final" is where two consecutive bugs lived: first it
    meant final-of-this-call and a checkpoint boundary swallowed a reset, then it
    required every resumed call to announce the run's true end and forgetting that
    reintroduced the same bug. The reference has no such case: its densify window
    closes at half budget, so no event CAN land on the final step, and a synthetic
    schedule that puts one there gets exactly what it asked for.
    """
    W, H = small_image_size
    trainer, gauss = _build_trainer(cam, cpu_ctx, n_gauss=10, max_gaussians=50)
    trainer.schedule.opacity_reset_every = 2   # cycles every 2 iterations
    trainer.schedule.densify_every       = 0   # disable refinement for clarity

    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.7))    # raw logit, activated ≈ 0.7
    target = torch.rand(3, H, W)
    trainer.fit(target, epochs=4, log_every=0)

    # reset_every=2, epochs=4: resets fire at iterations 2 AND 4 — the 4th lands on
    # the final iteration and fires regardless, capping every opacity at 0.01.
    final = torch.sigmoid(gauss.opacities.detach())
    assert (final <= 0.011).all(), (
        f"the final iteration's reset was suppressed — the special case is back "
        f"(max activated opacity {final.max():.4f})"
    )


def test_refine_prunes_needle_gaussians(cpu_ctx, cam):
    """``_refine`` removes Gaussians whose anisotropy ratio exceeds the limit.

    Paper Alg. 1 IsTooLarge analogue: a Gaussian with one huge axis and
    near-zero others manifests as a "needle" in the render — bright
    concentrated streaks. Without this prune, such Gaussians eat budget
    and dominate the visible output (the failure mode we hit in the
    real Waymo training run).
    """
    trainer, gauss = _build_trainer(cam, cpu_ctx, n_gauss=10)
    trainer.densifier.max_anisotropy_ratio = 50.0   # tighten for the test
    n_before = gauss.num_gaussians

    # First 5: extreme needles (ratio ~10000); rest: isotropic.
    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.5))           # activated 0.5 — above 1/255
        gauss.scales.fill_(math.log(0.1))            # activated 0.1, isotropic baseline
        gauss.scales[:5, 0] = math.log(1.0)          # activated 1.0
        gauss.scales[:5, 1:] = math.log(1e-4)        # activated 1e-4

    trainer.densifier._grad_accum = torch.zeros(n_before)
    trainer.densifier._grad_denom = torch.ones(n_before)

    trainer.densifier.refine(trainer._step)

    # The 5 needles should be gone; the 5 isotropic ones kept.
    assert gauss.num_gaussians == n_before - 5


def test_refine_keeps_anisotropic_but_not_pathological(cpu_ctx, cam):
    """Moderately stretched Gaussians (e.g. ratio 20:1) must survive.

    Legitimate scene geometry — building walls, road markings, car bodies —
    has aspect ratios up to ~30. The default ``max_anisotropy_ratio = 100``
    leaves comfortable headroom for these.
    """
    trainer, gauss = _build_trainer(cam, cpu_ctx, n_gauss=10)
    n_before = gauss.num_gaussians

    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.5))
        gauss.scales.fill_(math.log(0.1))
        gauss.scales[:5, 0] = math.log(2.0)   # activated ratio 2.0/0.1 = 20 — well below default 100

    trainer.densifier._grad_accum = torch.zeros(n_before)
    trainer.densifier._grad_denom = torch.ones(n_before)

    trainer.densifier.refine(trainer._step)
    assert gauss.num_gaussians == n_before


def test_refine_prunes_only_below_threshold(cpu_ctx, cam):
    """``_refine`` removes only the Gaussians whose opacity is below threshold.

    Complements ``test_refine_keeps_at_least_one_gaussian`` by checking the
    partial-prune branch: first ``k`` Gaussians are below, the rest are not.
    """
    trainer, gauss = _build_trainer(cam, cpu_ctx, n_gauss=20)
    n_before = gauss.num_gaussians
    k = 5

    with torch.no_grad():
        gauss.opacities.fill_(_logit(0.5))     # activated 0.5 — above 1/255
        gauss.opacities[:k] = -15.0            # sigmoid(-15) ≈ 3e-7 — below 1/255
    trainer.densifier._grad_accum = torch.zeros(n_before)
    trainer.densifier._grad_denom = torch.ones(n_before)

    trainer.densifier.refine(trainer._step)
    assert gauss.num_gaussians == n_before - k


# ---------------------------------------------------------------------------
# Street Gaussians §4.3 loss integration
# ---------------------------------------------------------------------------

def test_train_step_depth_loss_engages_with_target(cpu_ctx, cam, small_image_size):
    W, H = small_image_size
    trainer, _ = _build_trainer(cam, cpu_ctx)
    target       = torch.rand(3, H, W)
    target_depth = torch.full((1, H, W), 3.0)

    no_depth = trainer.train_step(target)
    assert "loss_depth" in trainer.train_step(target, target_depth=target_depth)
    assert "loss_depth" not in no_depth


def test_train_step_depth_loss_pulls_total_loss(cpu_ctx, cam, small_image_size):
    """With identical model state, adding a wildly wrong depth target must
    raise the total loss by λ_depth · L_depth."""
    W, H = small_image_size
    target       = torch.rand(3, H, W)
    target_depth = torch.full((1, H, W), 50.0)   # everything says 50 m — huge error

    trainer_a, _ = _build_trainer(cam, cpu_ctx)
    torch.manual_seed(1)
    base = trainer_a.train_step(target)["loss"]

    trainer_b, _ = _build_trainer(cam, cpu_ctx)   # fresh identical trainer
    torch.manual_seed(1)
    m = trainer_b.train_step(target, target_depth=target_depth)
    assert m["loss"] > base
    assert m["loss"] == pytest.approx(
        base + trainer_b.loss.lambda_depth * m["loss_depth"], rel=1e-4
    )


def test_alpha_entropy_starts_after_densify_window(cpu_ctx, cam, small_image_size):
    """Once switched ON, the entropy term is gated to fire only from
    densify_until_iter — 'after the adaptive control process'."""
    W, H = small_image_size
    trainer, _ = _build_trainer(cam, cpu_ctx)
    trainer.schedule.densify_until_iter = 3
    trainer.loss.lambda_alpha_entropy = 0.1     # opt in; the default is off
    target = torch.rand(3, H, W)

    # Iterations are 1-based, so these calls are iterations 1, 2, 3.
    assert "loss_alpha_entropy" not in trainer.train_step(target)   # iteration 1
    assert "loss_alpha_entropy" not in trainer.train_step(target)   # iteration 2
    inside = trainer.train_step(target)                             # iteration 3 ≥ until
    assert "loss_alpha_entropy" in inside
    assert inside["loss_alpha_entropy"] >= 0.0


def test_alpha_entropy_is_off_by_default(cpu_ctx, cam, small_image_size):
    """The entropy term must stay out of the loss unless a run asks for it.

    It is not the paper's L_reg — that one regularizes the alpha of *decomposed
    foreground objects*, and this model has no such decomposition. On a whole-scene
    alpha map it is a different regularizer that has to be justified by ablation, so
    it cannot be something a run picks up merely by not mentioning it. The gate is
    also not self-limiting: it fires on any render carrying an alpha, including the
    2D demo's.
    """
    W, H = small_image_size
    trainer, _ = _build_trainer(cam, cpu_ctx)
    trainer.schedule.densify_until_iter = 0     # gate open from the very first step
    target = torch.rand(3, H, W)

    assert trainer.loss.lambda_alpha_entropy == 0.0
    assert "loss_alpha_entropy" not in trainer.train_step(target)


def test_fit_multiview_accepts_depth_carrying_frames(cpu_ctx, cam, small_image_size):
    W, H = small_image_size
    trainer, _ = _build_trainer(cam, cpu_ctx)
    frames = [
        (torch.rand(3, H, W), cam, torch.full((1, H, W), 4.0)),   # with depth
        (torch.rand(3, H, W), cam),                                # without
    ]
    history = trainer.fit_multiview(frames, epochs=4, log_every=0)
    assert len(history) == 4
    assert all(torch.isfinite(torch.tensor(h)) for h in history)


def test_history_records_every_step(cpu_ctx, cam, small_image_size):
    """trainer.history: aligned per-step lists; inactive terms hold NaN."""
    W, H = small_image_size
    trainer, gauss = _build_trainer(cam, cpu_ctx)
    target = torch.rand(3, H, W)

    trainer.train_step(target)                                          # no depth
    trainer.train_step(target, target_depth=torch.full((1, H, W), 3.0)) # with depth

    h = trainer.history
    assert all(len(v) == 2 for v in h.values())
    assert math.isnan(h["loss_depth"][0])
    assert math.isfinite(h["loss_depth"][1])
    assert h["n_gaussians"] == [float(gauss.num_gaussians)] * 2
    assert all(math.isfinite(v) for v in h["loss"])


# ---------------------------------------------------------------------------
# 2D parity — the trainer is model-agnostic, so all the regression fixes
# (opacity-reset skip on final iter, anisotropy prune) must apply equally
# when training a GaussianSet2D + Renderer2D pair.
# ---------------------------------------------------------------------------

def _build_2d_trainer(ctx, image_size, n_gauss: int = 10):
    torch.manual_seed(0)
    W, H = image_size
    gauss     = GaussianSet2D.init_random(n_gauss, W, H, ctx=ctx)
    renderer  = Renderer2D(W, H, ctx)
    optimizer = build_2d_optimizer(gauss)
    cfg       = TrainerConfig(
        densify_size_threshold=20.0,   # 2D path: pixel-space override
        densify_every=0,
        max_gaussians=50,
    )
    trainer   = SplatTrainer(
        gauss, renderer, optimizer,
        config=cfg,
    )
    return trainer, gauss


def test_fit_2d_final_iteration_is_not_special(cpu_ctx, small_image_size):
    """The 2D path shares the trainer, so it sheds the same special case."""
    W, H = small_image_size
    trainer, gauss = _build_2d_trainer(cpu_ctx, (W, H))
    trainer.schedule.opacity_reset_every = 2

    with torch.no_grad():
        gauss.opacities.fill_(0.7)
    target = torch.rand(3, H, W)
    trainer.fit(target, epochs=4, log_every=0)

    # 2D opacities are stored activated: the reset at the final iteration caps them.
    final = gauss.opacities.detach()
    assert (final <= 0.011).all(), \
        "the final iteration's reset was suppressed — the special case is back"


def test_refine_2d_prunes_needle_gaussians(cpu_ctx, small_image_size):
    """Anisotropy prune fires for 2D Gaussians (scales shape (N, 2))."""
    trainer, gauss = _build_2d_trainer(cpu_ctx, small_image_size)
    trainer.densifier.max_anisotropy_ratio = 50.0
    n_before = gauss.num_gaussians

    # First 5: 2D needles (one axis 100 px, the other clamped near MIN_SCALE_2D)
    with torch.no_grad():
        gauss.opacities.fill_(0.5)
        gauss.scales.fill_(5.0)
        gauss.scales[:5, 0] = 100.0
        gauss.scales[:5, 1] = 0.5     # MIN_SCALE_2D → ratio 200, above 50

    trainer.densifier._grad_accum = torch.zeros(n_before)
    trainer.densifier._grad_denom = torch.ones(n_before)

    trainer.densifier.refine(trainer._step)
    assert gauss.num_gaussians == n_before - 5
