"""Masked losses: the pixels a static model must not be asked to explain.

A moving car is in the training image but is not in the scene the model reconstructs.
Left in the photometric loss, it is a demand the Gaussians can only satisfy by inventing
geometry — a floater that then corrupts every other view. The mask removes the demand;
these tests pin that it actually does, in the loss VALUE and in the GRADIENT.
"""
from __future__ import annotations

import torch

from micro_splatting.training.loss_functions import depth_loss, reconstruction_loss, ssim


def _split_mask(H: int, W: int) -> torch.Tensor:
    """Left half valid, right half masked out."""
    mask = torch.zeros(1, H, W)
    mask[:, :, : W // 2] = 1.0
    return mask


def test_masked_content_cannot_change_the_loss_at_all():
    """Whatever sits in the masked half of the TARGET, the loss must not move — not
    "not much", not "within the SSIM window's bleed". Exactly.

    This used to fail. The mask was applied only when averaging the finished SSIM map, so
    the 11×11 windows still drew their local statistics from the masked pixels five wide
    on either side. Rewriting the masked target moved the loss, and the 8-px box dilation
    the extractor applies is only ~2 px at training resolution — no defence at all against
    a 5-px reach.
    """
    torch.manual_seed(0)
    pred   = torch.rand(3, 32, 32)
    target = torch.rand(3, 32, 32)
    mask   = _split_mask(32, 32)

    base = reconstruction_loss(pred, target, mask=mask)

    wrecked = target.clone()
    wrecked[:, :, 16:] = 1.0 - wrecked[:, :, 16:]   # ruin the masked half only

    assert torch.allclose(base, reconstruction_loss(pred, wrecked, mask=mask), atol=1e-6)


def test_masked_pixels_receive_no_gradient_through_ssim_either():
    """The real requirement: no signal, from any term, out of a pixel showing a car that
    has driven away.

    The earlier version of this test set lambda_dssim=0 and checked only the L1 term —
    honest about what it was measuring, but it meant the SSIM leak went unmeasured. With
    the full loss and the old code, EVERY masked pixel received gradient.
    """
    torch.manual_seed(0)
    pred   = torch.rand(3, 32, 32, requires_grad=True)
    target = torch.rand(3, 32, 32)
    mask   = torch.zeros(1, 32, 32)
    mask[:, 8:24, 8:24] = 1.0        # only this patch is supervised

    reconstruction_loss(pred, target, mask=mask).backward()   # full loss, D-SSIM included

    g = pred.grad
    assert (g[:, 8:24, 8:24].abs() > 0).any(), "the supervised patch got no gradient"
    assert torch.all(g[:, :8, :] == 0), "a masked pixel produced gradient through SSIM"
    assert torch.all(g[:, 24:, :] == 0), "a masked pixel produced gradient through SSIM"
    assert torch.all(g[:, :, :8] == 0), "a masked pixel produced gradient through SSIM"
    assert torch.all(g[:, :, 24:] == 0), "a masked pixel produced gradient through SSIM"


def test_an_all_zero_mask_is_a_no_op():
    """A frame with nothing to supervise must contribute nothing.

    It used to contribute a constant 0.2: the L1 term went to zero, but SSIM over an empty
    mask returned 0, so D-SSIM = 1 − 0 = 1 and λ·1 = 0.2 of loss the optimizer could never
    reduce — a floor under every masked run, and a gradient pointing nowhere.
    """
    torch.manual_seed(0)
    pred   = torch.rand(3, 16, 16, requires_grad=True)
    target = torch.rand(3, 16, 16)

    loss = reconstruction_loss(pred, target, mask=torch.zeros(1, 16, 16))

    assert float(loss.detach()) == 0.0
    loss.backward()
    assert pred.grad is None or torch.all(pred.grad == 0)


def test_l1_averages_over_valid_pixels_only():
    """Not just 'zeroed and divided by everything' — that would silently scale the loss
    down as the mask grows, making a heavily masked frame count for less."""
    pred   = torch.zeros(3, 4, 4)
    target = torch.zeros(3, 4, 4)
    target[:, :, :2] = 1.0        # error of 1.0, exactly on the valid half
    mask   = _split_mask(4, 4)

    loss = reconstruction_loss(pred, target, lambda_dssim=0.0, mask=mask)

    assert torch.allclose(loss, torch.tensor(1.0), atol=1e-6)


def test_ssim_of_identical_images_is_one_under_a_mask():
    torch.manual_seed(0)
    img  = torch.rand(3, 32, 32)
    mask = _split_mask(32, 32)

    assert torch.allclose(ssim(img, img, mask=mask), torch.tensor(1.0), atol=1e-5)


def test_depth_loss_ignores_masked_pixels():
    pred   = torch.zeros(1, 4, 4)
    target = torch.full((1, 4, 4), 5.0)     # every pixel supervised, error 5 m
    target[:, :, 2:] = 100.0                # the masked half is wildly wrong
    mask   = _split_mask(4, 4)

    loss = depth_loss(pred, target, keep_fraction=1.0, mask=mask)

    assert torch.allclose(loss, torch.tensor(5.0), atol=1e-6), \
        "the masked half leaked into the depth error"


def test_depth_loss_is_zero_when_the_mask_removes_all_supervision():
    """A frame whose LiDAR returns are all on moving objects supervises nothing. That
    must be a no-op, not a division by zero."""
    pred   = torch.zeros(1, 4, 4)
    target = torch.full((1, 4, 4), 5.0)
    mask   = torch.zeros(1, 4, 4)

    loss = depth_loss(pred, target, mask=mask)

    assert float(loss.detach()) == 0.0


def test_unmasked_behaviour_is_unchanged():
    """mask=None must be exactly the old path — every existing number depends on it."""
    torch.manual_seed(0)
    pred   = torch.rand(3, 16, 16)
    target = torch.rand(3, 16, 16)
    ones   = torch.ones(1, 16, 16)

    assert torch.allclose(reconstruction_loss(pred, target),
                          reconstruction_loss(pred, target, mask=ones), atol=1e-6)
