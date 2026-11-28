"""A configuration that cannot mean what it says must be refused, not run.

Every value here produces no exception and no warning on its own. It produces a run: one
that trains to completion, writes a model, and reports numbers that are wrong. That is the
only reason these checks exist — a config error that crashed would not need them.
"""
from __future__ import annotations

import math

import pytest
import torch

from micro_splatting.constants import SH_DEGREE
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.training.config import TrainerConfig
from micro_splatting.training.optimizer import build_3d_optimizer


def test_default_config_is_valid():
    """The paper profile must pass its own validation."""
    TrainerConfig().validate()


def test_zero_position_lr_init_is_refused():
    """The exponential decay divides by it."""
    with pytest.raises(ValueError, match="position_lr_init"):
        TrainerConfig(position_lr_init=0.0).validate()


def test_negative_position_lr_final_is_refused():
    """(init/final)^t with a negative base is a COMPLEX number, not an error."""
    with pytest.raises(ValueError, match="position_lr_final"):
        TrainerConfig(position_lr_final=-1e-6).validate()


def test_negative_depth_keep_fraction_is_refused():
    """The trimmed depth loss keeps `ceil(k · N)` residuals, and clamps to at least one.

    At k = -1 it therefore keeps exactly one pixel: the single largest depth residual in
    the frame. The loss does not raise, it does not go to zero — it supervises the model on
    its worst outlier, which is close to the opposite of what a trimmed loss is for.
    """
    with pytest.raises(ValueError, match="depth_keep_fraction"):
        TrainerConfig(depth_keep_fraction=-1.0).validate()

    with pytest.raises(ValueError, match="depth_keep_fraction"):
        TrainerConfig(depth_keep_fraction=1.5).validate()


def test_sh_degree_above_the_renderer_ceiling_is_refused():
    """Higher bands would be allocated, optimized, checkpointed — and never rendered."""
    with pytest.raises(ValueError, match="max_sh_degree"):
        TrainerConfig(max_sh_degree=SH_DEGREE + 1).validate()


def test_negative_loss_weight_is_refused():
    """A negative weight pays the model to get that term wrong."""
    with pytest.raises(ValueError, match="loss weights"):
        TrainerConfig(lambda_depth=-0.01).validate()


def test_negative_densify_grad_threshold_is_refused():
    """It is compared against a NORM, so a negative threshold densifies everything."""
    with pytest.raises(ValueError, match="densify_grad_threshold"):
        TrainerConfig(densify_grad_threshold=-1e-4).validate()


def test_building_the_optimizer_validates():
    """The check has to sit on the path a run actually takes, not only where it is called
    explicitly."""
    torch.manual_seed(0)
    model = GaussianSet3D.from_point_cloud(torch.randn(8, 3), init_scale=0.1)
    with pytest.raises(ValueError, match="position_lr_init"):
        build_3d_optimizer(model, TrainerConfig(position_lr_init=0.0))


def test_means_group_uses_the_position_lr(cpu_ctx):
    """The means' rate IS position_lr_init × extent — the same knob the schedule decays.

    There used to be a separate `lr_means` field. It was dead: the first train step
    overwrote the group's rate with `position_lr(1)` before Adam read it, so setting
    lr_means changed nothing while appearing to set the learning rate.
    """
    torch.manual_seed(0)
    model = GaussianSet3D.from_point_cloud(torch.randn(8, 3), init_scale=0.1)
    cfg   = TrainerConfig(position_lr_init=1e-3)
    opt   = build_3d_optimizer(model, cfg, spatial_lr_scale=2.0)

    means_group = next(g for g in opt.param_groups if g["name"] == "means")
    assert means_group["lr"] == pytest.approx(1e-3 * 2.0)
    assert not hasattr(cfg, "lr_means"), "the dead knob is back"
    assert math.isfinite(means_group["lr"])


def test_a_nan_hyperparameter_is_refused():
    """NaN passes every range check by failing all of them — `nan <= 0` is False —
    so without an explicit finiteness gate a NaN learning rate trains for thousands
    of iterations before surfacing as a NaN loss with no visible cause."""
    with pytest.raises(ValueError, match="lr_scales.*non-finite"):
        TrainerConfig(lr_scales=float("nan")).validate()
    with pytest.raises(ValueError, match="lambda_depth"):
        TrainerConfig(lambda_depth=float("inf")).validate()


def test_a_negative_densify_interval_is_refused():
    """A negative interval disables densification exactly like 0 does — but 0 says
    'disabled' and a negative number says 'typo'."""
    with pytest.raises(ValueError, match="densify_every"):
        TrainerConfig(densify_every=-100).validate()


def test_a_negative_reset_cadence_is_refused():
    with pytest.raises(ValueError, match="opacity_reset_every"):
        TrainerConfig(opacity_reset_every=-3000).validate()


def test_a_fractional_gaussian_cap_is_refused():
    """The cap is compared against an integer count; 1.5 Gaussians is a budget
    nobody chose."""
    with pytest.raises(ValueError, match="max_gaussians"):
        TrainerConfig(max_gaussians=100.5).validate()


def test_a_whole_number_float_cap_is_refused():
    """10.0 passes every comparison a fractional check makes, then fails inside
    topk the first time the cap engages — mid-run, hours in."""
    with pytest.raises(ValueError, match="max_gaussians"):
        TrainerConfig(max_gaussians=10.0).validate()


def test_a_negative_learning_rate_is_refused():
    """Adam with a negative rate ASCENDS the loss — no error, just a run
    optimizing for the worst image it can produce."""
    with pytest.raises(ValueError, match="lr_opacities"):
        TrainerConfig(lr_opacities=-5e-2).validate()
    with pytest.raises(ValueError, match="lr_sh_rest"):
        TrainerConfig(lr_sh_rest=-1e-4).validate()


def test_a_nonpositive_view_space_prune_radius_is_refused():
    """Every rendered Gaussian has a positive screen radius, so a non-positive
    threshold prunes the whole scene at the first armed refinement."""
    with pytest.raises(ValueError, match="view_space_radius_max_px"):
        TrainerConfig(view_space_radius_max_px=0.0).validate()


def test_remaining_negative_config_values_are_refused():
    """Each of these describes a schedule or threshold nobody meant, without
    producing an error on its own."""
    for kwargs, match in [
        (dict(densify_from_iter=-5),          "densify_from_iter"),
        (dict(prune_opacity_threshold=-0.1),  "prune_opacity_threshold"),
        (dict(world_space_prune_frac=0.0),    "world_space_prune_frac"),
        (dict(densify_percent_too_big=-0.01), "densify_percent_too_big"),
        (dict(max_anisotropy_ratio=0.5),      "max_anisotropy_ratio"),
        (dict(sh_band_every=-1),              "sh_band_every"),
    ]:
        with pytest.raises(ValueError, match=match):
            TrainerConfig(**kwargs).validate()


def test_int_fields_reject_floats_and_bools():
    """Iteration arithmetic on a float truncates silently (a 3.5-step budget is
    not a schedule), and a bool passes `isinstance(x, int)` — `max_gaussians=True`
    is a cap of ONE Gaussian wearing a flag's clothes."""
    for kwargs in [
        dict(max_gaussians=True),
        dict(position_lr_max_steps=3.5),
        dict(densify_every=2.0),
        dict(opacity_reset_every=False),
        dict(densify_until_iter=100.0),
    ]:
        (field,) = kwargs
        with pytest.raises(ValueError, match=f"{field} must be an int"):
            TrainerConfig(**kwargs).validate()


def test_a_prune_threshold_at_or_above_one_is_refused():
    """Opacities are sigmoids, strictly below 1 — a threshold of 1.1 prunes every
    Gaussian at every refinement while reading like a loose setting."""
    with pytest.raises(ValueError, match="prune_opacity_threshold must be < 1"):
        TrainerConfig(prune_opacity_threshold=1.1).validate()


def test_a_nonpositive_size_threshold_override_is_refused():
    """The split-vs-clone boundary at -1 sends every selected Gaussian down the
    split arm regardless of its size."""
    with pytest.raises(ValueError, match="densify_size_threshold"):
        TrainerConfig(densify_size_threshold=-1.0).validate()


def test_a_negative_view_prune_gate_is_refused():
    """A negative gate arms the view-space prune before the first iteration while
    reading like a warmup."""
    with pytest.raises(ValueError, match="view_space_prune_from_iter"):
        TrainerConfig(view_space_prune_from_iter=-10).validate()
