from __future__ import annotations

import math
import tempfile
from pathlib import Path

import torch

from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D


def test_from_point_cloud_shapes(tiny_gauss_3d):
    g = tiny_gauss_3d
    assert g.num_gaussians == 50
    assert g.means.shape     == (50, 3)
    assert g.scales.shape    == (50, 3)
    assert g.rotations.shape == (50, 4)
    assert g.opacities.shape == (50, 1)
    assert g.sh_dc.shape     == (50, 1, 3)
    assert g.sh_rest.shape   == (50, 15, 3)
    # Backwards-compat: `colors` is a derived view-independent RGB.
    assert g.colors.shape    == (50, 3)


def test_from_point_cloud_sh_rest_is_zero(tiny_gauss_3d):
    """Initial higher-order SH coefficients are zero — appearance is view-independent."""
    assert torch.all(tiny_gauss_3d.sh_rest == 0.0)


def test_from_point_cloud_color_round_trips_through_sh(cpu_ctx):
    """`sh_dc` initialisation inverts the +0.5 / SH_C0 offset so colours survive."""
    rgb = torch.tensor([[0.1, 0.5, 0.9], [0.0, 1.0, 0.25]])
    pts = torch.zeros(2, 3)
    g   = GaussianSet3D.from_point_cloud(pts, colors=rgb)
    assert torch.allclose(g.colors, rgb, atol=1e-6)


def test_from_point_cloud_detaches_input():
    """C1 regression: means must be a true leaf, not carrying input grad-history."""
    pts = torch.randn(10, 3, requires_grad=True)
    g = GaussianSet3D.from_point_cloud(pts)
    assert g.means.is_leaf
    assert g.means.grad_fn is None


def test_identity_quaternion_yields_identity_rotmat(tiny_gauss_3d):
    """Default ``from_point_cloud`` rotations are identity quaternions [1,0,0,0]."""
    R = GaussianSet3D._quaternion_to_rotation_matrix(tiny_gauss_3d.rotations)
    expected = torch.eye(3).unsqueeze(0).expand(tiny_gauss_3d.num_gaussians, -1, -1)
    assert torch.allclose(R, expected, atol=1e-6)


def test_45deg_y_rotation_quaternion():
    """45° rotation about Y produces the textbook rotation matrix."""
    q = torch.tensor([[math.cos(math.pi / 8), 0.0, math.sin(math.pi / 8), 0.0]])
    R = GaussianSet3D._quaternion_to_rotation_matrix(q)[0]
    expected = torch.tensor([
        [math.cos(math.pi / 4),  0.0, math.sin(math.pi / 4)],
        [0.0,                    1.0, 0.0],
        [-math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4)],
    ])
    assert torch.allclose(R, expected, atol=1e-6)


def test_compute_covariance_is_symmetric(tiny_gauss_3d):
    """Σ = R · diag(s²) · Rᵀ is symmetric by construction."""
    cov = tiny_gauss_3d.compute_covariance()
    assert torch.allclose(cov, cov.transpose(-1, -2), atol=1e-6)


def test_remove_gaussians_drops_selected(tiny_gauss_3d):
    g = tiny_gauss_3d
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[:5] = True
    n0 = g.num_gaussians
    g.remove_gaussians(mask)
    assert g.num_gaussians == n0 - 5


def test_clone_gaussian_duplicates_selected(tiny_gauss_3d):
    g = tiny_gauss_3d
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[:5] = True
    n0 = g.num_gaussians
    g.clone_gaussian(mask)
    # Clone appends — N + n_clone, not N + 2*n_clone
    assert g.num_gaussians == n0 + 5


def test_split_gaussian_replaces_with_two(tiny_gauss_3d):
    """split_gaussian removes N selected and appends 2*N new — net +N."""
    g = tiny_gauss_3d
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[:5] = True
    n0 = g.num_gaussians
    g.split_gaussian(mask)
    assert g.num_gaussians == n0 - 5 + 10


def test_save_load_roundtrip(cpu_ctx, tiny_gauss_3d):
    """PLY save → load round-trips parameters within float32 precision.

    Opacities are deliberately varied (not all equal to ``INIT_OPACITY``) so
    that ``torch.allclose`` cannot mask a shape-bug via broadcasting + a
    constant value. Without this, a regression that returns ``(N, 1, 1)``
    instead of ``(N, 1)`` would slip past the comparison.
    """
    N = tiny_gauss_3d.num_gaussians
    with torch.no_grad():
        tiny_gauss_3d.opacities.copy_(torch.linspace(0.1, 0.9, N).view(N, 1))

    with tempfile.NamedTemporaryFile(suffix=".ply", delete=False) as f:
        path = Path(f.name)
    try:
        tiny_gauss_3d.save(str(path))
        loaded = GaussianSet3D.load(str(path), ctx=cpu_ctx)

        # Shape must match exactly (no silent (N, 1, 1) regression).
        assert loaded.num_gaussians     == tiny_gauss_3d.num_gaussians
        assert loaded.means.shape       == tiny_gauss_3d.means.shape
        assert loaded.scales.shape      == tiny_gauss_3d.scales.shape
        assert loaded.rotations.shape   == tiny_gauss_3d.rotations.shape
        assert loaded.opacities.shape   == tiny_gauss_3d.opacities.shape
        assert loaded.sh_dc.shape       == tiny_gauss_3d.sh_dc.shape
        assert loaded.sh_rest.shape     == tiny_gauss_3d.sh_rest.shape

        assert torch.allclose(loaded.means.detach(),     tiny_gauss_3d.means.detach(),     atol=1e-5)
        assert torch.allclose(loaded.scales.detach(),    tiny_gauss_3d.scales.detach(),    atol=1e-5)
        assert torch.allclose(loaded.rotations.detach(), tiny_gauss_3d.rotations.detach(), atol=1e-5)
        assert torch.allclose(loaded.opacities.detach(), tiny_gauss_3d.opacities.detach(), atol=1e-5)
        assert torch.allclose(loaded.sh_dc.detach(),     tiny_gauss_3d.sh_dc.detach(),     atol=1e-5)
        assert torch.allclose(loaded.sh_rest.detach(),   tiny_gauss_3d.sh_rest.detach(),   atol=1e-5)
    finally:
        path.unlink(missing_ok=True)


def test_clamp_enforces_bounds(tiny_gauss_3d):
    """clamp_() normalises rotations. Scales/opacities live in log/logit space
    so their activated values are always valid by construction; SH coefficients
    are unbounded and the derived ``colors`` view clamps to [0, 1] on read."""
    g = tiny_gauss_3d
    with torch.no_grad():
        g.opacities.fill_(7.5)            # raw logit; sigmoid is bounded regardless
        g.sh_dc.fill_(-100.0)             # huge negative — pre-clamp colour would be negative
        g.scales.fill_(-1e-10)            # raw log; exp is positive regardless
    g.clamp_()
    assert torch.all(g.get_opacities() <= 1.0) and torch.all(g.get_opacities() >= 0.0)
    assert torch.all(g.colors          <= 1.0) and torch.all(g.colors          >= 0.0)
    assert torch.all(g.get_scales()    > 0.0)
    qn = g.rotations.norm(dim=-1)
    assert torch.allclose(qn, torch.ones_like(qn), atol=1e-5)
