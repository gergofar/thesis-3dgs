from __future__ import annotations

import math

import pytest
import torch

from micro_splatting.training.loss_functions import (
    alpha_entropy_loss,
    depth_loss,
    reconstruction_loss,
    ssim,
)


def test_ssim_identical_images_equals_one():
    """SSIM(x, x) = 1 (up to numerical noise) for any image."""
    torch.manual_seed(0)
    img = torch.rand(3, 32, 32)
    s = ssim(img, img)
    assert torch.allclose(s, torch.tensor(1.0), atol=1e-5)


def test_reconstruction_loss_identical_is_near_zero():
    """L1 = 0 and D-SSIM = 0 ⇒ reconstruction_loss ≈ 0 for matching inputs."""
    torch.manual_seed(0)
    img = torch.rand(3, 16, 16)
    loss = reconstruction_loss(img, img)
    assert loss.item() < 1e-4


def test_reconstruction_loss_nonnegative():
    torch.manual_seed(0)
    pred   = torch.rand(3, 16, 16)
    target = torch.rand(3, 16, 16)
    loss   = reconstruction_loss(pred, target)
    assert loss.item() >= 0.0


def test_reconstruction_loss_matches_reference_formula():
    """Pins D-SSIM = 1 − SSIM, the reference `train.py`'s definition:

        loss = (1 − λ)·L1 + λ·(1 − SSIM(pred, gt))

    The competing convention, D-SSIM = (1 − SSIM)/2, is defensible on its own terms
    but halves the structural term — under it λ = 0.2 buys the same weight the paper
    gets from λ = 0.1, so every λ this repo cites would mean something else.
    """
    torch.manual_seed(0)
    pred   = torch.rand(3, 24, 24)
    target = torch.rand(3, 24, 24)
    lam    = 0.2

    expected = (1.0 - lam) * torch.nn.functional.l1_loss(pred, target) \
        + lam * (1.0 - ssim(pred, target))

    assert torch.allclose(reconstruction_loss(pred, target, lambda_dssim=lam),
                          expected, atol=1e-7)


def test_reconstruction_loss_is_pure_l1_at_zero_lambda():
    """λ = 0 must leave exactly L1 — a scaling slip inside the D-SSIM term would not
    show up here, which is precisely why it isolates the other half of the formula."""
    torch.manual_seed(0)
    pred   = torch.rand(3, 16, 16)
    target = torch.rand(3, 16, 16)
    assert torch.allclose(reconstruction_loss(pred, target, lambda_dssim=0.0),
                          torch.nn.functional.l1_loss(pred, target), atol=1e-7)


# ---------------------------------------------------------------------------
# Street Gaussians §4.3 losses
# ---------------------------------------------------------------------------

def test_depth_loss_l1_on_supervised_pixels_only():
    """Pixels without a LiDAR return (target == 0) must not contribute."""
    pred   = torch.tensor([[[2.0, 7.0], [9.0, 1.0]]])
    target = torch.tensor([[[3.0, 5.0], [0.0, 0.0]]])   # bottom row unsupervised
    # errors on supervised pixels: |2−3| = 1, |7−5| = 2 → mean 1.5
    loss = depth_loss(pred, target, keep_fraction=1.0)
    assert loss.item() == pytest.approx(1.5)


def test_depth_loss_trims_largest_errors():
    """keep_fraction=0.95 on 20 pixels keeps k=19 → the single outlier drops."""
    pred   = torch.ones(1, 4, 5)
    target = torch.ones(1, 4, 5) * 2.0     # every error = 1
    pred[0, 0, 0] = 100.0                  # one outlier, error = 98
    trimmed = depth_loss(pred, target, keep_fraction=0.95)
    assert trimmed.item() == pytest.approx(1.0)
    untrimmed = depth_loss(pred, target, keep_fraction=1.0)
    assert untrimmed.item() == pytest.approx((19 * 1.0 + 98.0) / 20)


def test_depth_loss_no_supervision_is_zero():
    pred   = torch.rand(1, 4, 4)
    target = torch.zeros(1, 4, 4)
    loss = depth_loss(pred, target)
    assert loss.item() == 0.0


def test_depth_loss_gradient_flows_to_pred():
    pred   = torch.full((1, 3, 3), 5.0, requires_grad=True)
    target = torch.full((1, 3, 3), 6.0)
    depth_loss(pred, target, keep_fraction=1.0).backward()
    assert pred.grad is not None
    assert pred.grad.abs().sum().item() > 0.0


def test_alpha_entropy_maximal_at_half():
    """Binary entropy peaks at O = 0.5 with value ln 2 and vanishes at 0/1."""
    half = alpha_entropy_loss(torch.full((1, 8, 8), 0.5))
    assert half.item() == pytest.approx(math.log(2.0), abs=1e-6)
    sure = alpha_entropy_loss(torch.cat([torch.zeros(1, 4, 8), torch.ones(1, 4, 8)], dim=1))
    assert sure.item() < 1e-4
    assert half.item() > sure.item()


def test_alpha_entropy_finite_and_differentiable_at_bounds():
    """alpha can hit exactly 0 (empty pixel) / ~1 (saturated) — no NaN/inf."""
    a = torch.tensor([[[0.0, 1.0], [0.5, 0.999999]]], requires_grad=True)
    loss = alpha_entropy_loss(a)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(a.grad).all()
