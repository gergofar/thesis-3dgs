"""Paper §5.1: SH degree starts at 0 and is raised every ``sh_band_every`` iters."""
from __future__ import annotations

import torch

from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.render.renderer_3d import Renderer3D
from micro_splatting.training.config import TrainerConfig
from micro_splatting.training.optimizer import build_3d_optimizer
from micro_splatting.training.splat_trainer import SplatTrainer


def _build(cam, ctx, sh_band_every: int = 5, max_sh_degree: int = 3):
    torch.manual_seed(0)
    gauss     = GaussianSet3D.from_point_cloud(torch.randn(10, 3) * 0.5, init_scale=0.05)
    renderer  = Renderer3D(cam, ctx)
    optimizer = build_3d_optimizer(gauss)
    cfg = TrainerConfig(
        densify_every=0,
        opacity_reset_every=0,
        max_gaussians=100,
        sh_band_every=sh_band_every,
        max_sh_degree=max_sh_degree,
    )
    return SplatTrainer(
        gauss, renderer, optimizer,
        scene_extent=1.0,
        config=cfg,
    ), gauss, renderer


def test_initial_active_sh_degree_is_zero(cpu_ctx, cam):
    _, _, renderer = _build(cam, cpu_ctx)
    assert renderer.active_sh_degree == 0


def test_active_sh_degree_advances_with_iterations(cpu_ctx, cam, small_image_size):
    W, H = small_image_size
    trainer, _, renderer = _build(cam, cpu_ctx, sh_band_every=3, max_sh_degree=3)
    target = torch.rand(3, H, W)

    # The band is raised at the START of the iteration, before the render, and iterations
    # are 1-BASED — exactly the reference, whose loop does `if iteration % 1000 == 0:
    # oneupSHdegree()` ahead of the render, so iteration 1000 is the FIRST one rendered at
    # degree 1. Here sh_band_every=3, so the degree the i-th call renders at is
    # (i + 1) // 3, capped at max_sh_degree.
    expected = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3]
    for i, exp in enumerate(expected):
        trainer.train_step(target)
        assert renderer.active_sh_degree == exp, (
            f"iteration {i + 1}: active_sh_degree={renderer.active_sh_degree}, "
            f"expected {exp}"
        )


def test_active_sh_degree_saturates_at_max(cpu_ctx, cam, small_image_size):
    W, H = small_image_size
    trainer, _, renderer = _build(cam, cpu_ctx, sh_band_every=1, max_sh_degree=2)
    target = torch.rand(3, H, W)
    for _ in range(20):
        trainer.train_step(target)
    assert renderer.active_sh_degree == 2


def test_disabled_band_schedule_keeps_max_degree(cpu_ctx, cam):
    """``sh_band_every=0`` disables the progressive schedule — start at max degree."""
    trainer, _, renderer = _build(cam, cpu_ctx, sh_band_every=0, max_sh_degree=3)
    assert renderer.active_sh_degree == 3
