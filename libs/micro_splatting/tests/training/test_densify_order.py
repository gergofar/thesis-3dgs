"""Adaptive density control runs CLONE → SPLIT → PRUNE, and the order is observable.

Kerbl et al.'s `densify_and_prune` densifies before it prunes. Reversing that is not a
numerical detail — it changes which Gaussians exist. A Gaussian that is both
under-reconstructing (high view-space gradient) and too large in world space is a split
candidate AND a prune candidate at the same refinement, and whichever stage runs first
decides its fate: pruned first it is deleted outright; split first it becomes two children
at 1/φ its size, and they then pass the very size prune the parent failed.

The scene that comes out is different, so this is a correctness property, not a seed.
"""
from __future__ import annotations

import math

import torch

from micro_splatting.data.camera import Camera
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.render.renderer_3d import Renderer3D
from micro_splatting.training.config import TrainerConfig
from micro_splatting.training.densifier import Densifier
from micro_splatting.training.optimizer import build_3d_optimizer

SCENE_EXTENT = 1.0

# TrainerConfig defaults, made explicit because this test is about exactly these numbers.
PERCENT_TOO_BIG   = 0.01   # split above this fraction of the extent  → τ_S = 0.01
WORLD_PRUNE_FRAC  = 0.1    # prune above this fraction of the extent
SPLIT_PHI         = 1.6

# The parent: too big to survive the world-space prune (0.15 > 0.1), big enough to be a
# split candidate (0.15 > 0.01), and its children land safely below the prune threshold
# (0.15 / 1.6 = 0.09375 < 0.1). The one configuration where the two stages disagree.
PARENT_SCALE = 0.15
CHILD_SCALE  = PARENT_SCALE / SPLIT_PHI

# The bystander: small, healthy, low gradient. It exists so the densifier's
# "everything is prunable, keep the best one" guard cannot mask the effect being tested.
HEALTHY_SCALE = 0.005

PRUNE_STEP = 3_100   # first refinement past the size prunes' start iteration (3000)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _camera(ctx) -> Camera:
    w2c = torch.eye(4)
    w2c[2, 3] = 6.0
    return Camera(width=32, height=24, fx=30.0, fy=30.0, cx=16.0, cy=12.0,
                  world_to_camera_matrix=w2c, ctx=ctx)


def _one_big_one_healthy(ctx):
    """A two-Gaussian scene: [0] the oversized split-or-prune candidate, [1] a bystander."""
    model = GaussianSet3D.from_point_cloud(
        torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        init_scale=HEALTHY_SCALE,
    )
    with torch.no_grad():
        model.scales.data[0] = math.log(PARENT_SCALE)      # isotropic: no needle guard
        model.opacities.data[:] = _logit(0.9)              # both well above the 0.005 prune
    return model


def _densifier(model, ctx):
    cfg = TrainerConfig(
        max_gaussians=1_000,
        densify_percent_too_big=PERCENT_TOO_BIG,
        world_space_prune_frac=WORLD_PRUNE_FRAC,
    )
    return Densifier(
        model, Renderer3D(_camera(ctx), ctx), build_3d_optimizer(model, cfg), cfg,
        scene_extent=SCENE_EXTENT,
        world_space_prune_from_iter=3_000,
    )


def test_oversized_high_gradient_gaussian_is_split_not_pruned(cpu_ctx):
    """The whole point, in one assertion.

    Prune-first would delete the parent and leave the bystander alone: 1 Gaussian.
    Reference order splits it first, and both children clear the size prune: 3.
    """
    model = _one_big_one_healthy(cpu_ctx)
    dens  = _densifier(model, cpu_ctx)

    # Parent screams for detail; bystander is content.
    dens._grad_accum = torch.tensor([1.0, 0.0])
    dens._grad_denom = torch.ones(2)

    dens.refine(PRUNE_STEP)

    assert model.num_gaussians == 3, (
        "expected the bystander plus the parent's two children; got "
        f"{model.num_gaussians}. One Gaussian means the parent was pruned before it "
        "could be split — the reference order is clone → split → prune."
    )

    # Two children at PARENT_SCALE / φ, and the untouched bystander.
    scales = model.get_scales().detach().max(dim=-1).values
    assert torch.isclose(scales, torch.tensor(CHILD_SCALE)).sum() == 2
    assert torch.isclose(scales, torch.tensor(HEALTHY_SCALE)).sum() == 1

    # And nothing survives ABOVE the prune threshold, which is what the prune is for.
    assert (scales <= WORLD_PRUNE_FRAC * SCENE_EXTENT).all()


def test_split_children_are_not_pruned_by_the_parents_screen_radius(cpu_ctx):
    """A child inherits its parent's position, not its parent's 20-px verdict.

    `_max_screen_radius` is measured per Gaussian. Carrying the parent's value onto the
    children would hand each of them a "too big on screen" verdict earned by a Gaussian
    1.6x their size — and the prune, now running last, would delete them the same
    iteration they were born, silently undoing every split.
    """
    model = _one_big_one_healthy(cpu_ctx)
    dens  = _densifier(model, cpu_ctx)

    dens._grad_accum = torch.tensor([1.0, 0.0])
    dens._grad_denom = torch.ones(2)
    # The parent was, in fact, enormous on screen — far past the 20-px prune.
    dens._max_screen_radius = torch.tensor([500.0, 1.0])

    dens.refine(PRUNE_STEP)

    assert model.num_gaussians == 3, (
        "the split children inherited the parent's screen radius and were pruned on "
        f"birth; {model.num_gaussians} Gaussians left"
    )


def test_prune_still_removes_the_transparent(cpu_ctx):
    """Moving the prune last must not turn it off."""
    model = _one_big_one_healthy(cpu_ctx)
    with torch.no_grad():
        model.opacities.data[1] = _logit(1e-4)   # the bystander fades out

    dens = _densifier(model, cpu_ctx)
    dens._grad_accum = torch.tensor([1.0, 0.0])
    dens._grad_denom = torch.ones(2)

    dens.refine(PRUNE_STEP)

    # Parent split into two; the transparent bystander is gone.
    assert model.num_gaussians == 2
    assert (model.get_opacities().detach() > 0.005).all()


def test_size_prunes_are_gated_strictly_after_their_start_iteration(cpu_ctx):
    """Reference: `size_threshold = 20 if iteration > opacity_reset_interval else None`.

    Strictly greater. With the defaults the first refinement that applies the size prunes
    is 3100, not 3000 — an inclusive bound brings a whole refinement cycle of pruning
    forward, at the exact iteration the first opacity reset also lands.
    """
    model = _one_big_one_healthy(cpu_ctx)
    dens  = _densifier(model, cpu_ctx)
    dens._grad_accum = torch.zeros(2)            # no densification, so only the prune acts
    dens._grad_denom = torch.ones(2)

    dens.refine(3_000)
    assert model.num_gaussians == 2, "the world-space prune fired AT its start iteration"

    dens._grad_accum = torch.zeros(2)
    dens._grad_denom = torch.ones(2)
    dens.refine(3_001)
    assert model.num_gaussians == 1, "the world-space prune never fired after it"
