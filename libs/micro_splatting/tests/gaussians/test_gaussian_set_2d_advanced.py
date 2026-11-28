"""Tier 3 coverage for GaussianSet2D: clone-with-offset interface parity
with the 3D path, identity get_scales/get_opacities, and split scale shrink."""
from __future__ import annotations

import torch



def test_2d_get_scales_and_opacities_are_identity(tiny_gauss_2d):
    """The 2D set stores activated values directly — no log/logit reparam."""
    assert torch.equal(tiny_gauss_2d.get_scales(),    tiny_gauss_2d.scales)
    assert torch.equal(tiny_gauss_2d.get_opacities(), tiny_gauss_2d.opacities)


def test_2d_clone_with_offset_shifts_appended_copies(tiny_gauss_2d):
    g = tiny_gauss_2d
    means_before = g.means.detach().clone()
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[:3] = True
    offset = torch.full((3, 2), 7.5)
    g.clone_gaussian(mask, offset=offset)
    n0 = means_before.shape[0]
    assert torch.allclose(g.means.detach()[:n0], means_before)
    assert torch.allclose(g.means.detach()[n0:], means_before[mask] + offset)


def test_2d_clone_without_offset_duplicates_in_place(tiny_gauss_2d):
    g = tiny_gauss_2d
    means_before = g.means.detach().clone()
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[:4] = True
    g.clone_gaussian(mask)
    n0 = means_before.shape[0]
    assert torch.allclose(g.means.detach()[n0:], means_before[mask])


def test_2d_split_divides_scale_by_phi(tiny_gauss_2d):
    """Like the 3D variant: the two children carry scale/φ — linear-space here."""
    g = tiny_gauss_2d
    parent_scale = g.scales.detach()[2].clone()
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[2] = True
    phi = 1.6
    g.split_gaussian(mask, phi=phi)
    assert torch.allclose(g.scales.detach()[-2], parent_scale / phi, atol=1e-6)
    assert torch.allclose(g.scales.detach()[-1], parent_scale / phi, atol=1e-6)


def test_2d_reset_opacities_fills_with_target_value(tiny_gauss_2d):
    """2D path: opacities live in [0, 1] directly, reset = literal fill."""
    g = tiny_gauss_2d
    g.reset_opacities(0.02)
    assert torch.allclose(g.opacities, torch.full_like(g.opacities, 0.02))
