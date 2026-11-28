from __future__ import annotations

import torch

from micro_splatting.gaussians.gaussian_set_2d import GaussianSet2D


def test_init_random_shapes(cpu_ctx, small_image_size):
    W, H = small_image_size
    g = GaussianSet2D.init_random(num_points=15, image_width=W, image_height=H, ctx=cpu_ctx)
    assert g.num_gaussians == 15
    assert g.means.shape     == (15, 2)
    assert g.scales.shape    == (15, 2)
    assert g.rotations.shape == (15,)
    assert g.opacities.shape == (15, 1)
    assert g.colors.shape    == (15, 3)


def test_init_random_means_inside_image(cpu_ctx, small_image_size):
    """All initial Gaussian means should land within the image bounds."""
    W, H = small_image_size
    g = GaussianSet2D.init_random(50, W, H, ctx=cpu_ctx)
    assert (g.means[:, 0] >= 0).all() and (g.means[:, 0] <= W).all()
    assert (g.means[:, 1] >= 0).all() and (g.means[:, 1] <= H).all()


def test_remove_gaussians(tiny_gauss_2d):
    g = tiny_gauss_2d
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[:3] = True
    n0 = g.num_gaussians
    g.remove_gaussians(mask)
    assert g.num_gaussians == n0 - 3


def test_clone_gaussian(tiny_gauss_2d):
    g = tiny_gauss_2d
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[:3] = True
    n0 = g.num_gaussians
    g.clone_gaussian(mask)
    assert g.num_gaussians == n0 + 3


def test_split_gaussian(tiny_gauss_2d):
    g = tiny_gauss_2d
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[:3] = True
    n0 = g.num_gaussians
    g.split_gaussian(mask)
    # Same N - n_split + 2*n_split = N + n_split rule
    assert g.num_gaussians == n0 - 3 + 6


def test_clamp_enforces_bounds(tiny_gauss_2d):
    g = tiny_gauss_2d
    with torch.no_grad():
        g.opacities.fill_(2.0)
        g.colors.fill_(-1.0)
        g.scales.fill_(0.01)   # below MIN_SCALE_2D=0.5
    g.clamp_()
    assert torch.all(g.opacities <= 1.0) and torch.all(g.opacities >= 0.0)
    assert torch.all(g.colors    <= 1.0) and torch.all(g.colors    >= 0.0)
    assert torch.all(g.scales    >= 0.5)


def test_reset_opacities(tiny_gauss_2d):
    g = tiny_gauss_2d
    g.reset_opacities(value=0.3)
    assert torch.all(g.opacities == 0.3)


def test_save_load_roundtrip(tiny_gauss_2d, cpu_ctx, tmp_path):
    """All five raw parameter tensors survive a .pt save/load unchanged."""
    path = str(tmp_path / "gaussians_2d.pt")
    tiny_gauss_2d.save(path)
    loaded = GaussianSet2D.load(path, cpu_ctx)
    assert loaded.num_gaussians == tiny_gauss_2d.num_gaussians
    for (name, orig), (_, back) in zip(tiny_gauss_2d._param_iter(), loaded._param_iter(),
                                       strict=True):
        assert torch.allclose(orig.detach(), back.detach()), name
