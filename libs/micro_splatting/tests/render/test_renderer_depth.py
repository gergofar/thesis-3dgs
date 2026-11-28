"""Expected-depth and accumulated-alpha rendering (Street Gaussians §4.3).

The camera fixture sits 5 m behind the origin looking down +Z with the
principal point at exact integer pixel coordinates (cx=32, cy=24), so a
Gaussian at the origin lands dead-center on a pixel and its unattenuated
activation there is exactly 1 — the blend weights become closed-form.
"""
from __future__ import annotations

import math

import pytest
import torch

from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.render.renderer_3d import Renderer3D
from micro_splatting.training.loss_functions import depth_loss


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _single_splat(z_world: float, opacity: float) -> GaussianSet3D:
    g = GaussianSet3D.from_point_cloud(
        torch.tensor([[0.0, 0.0, z_world]]),
        init_scale=0.3,
        init_opacity=opacity,
    )
    return g


def test_depth_is_camera_z_regardless_of_opacity(cpu_ctx, cam):
    """Normalization check: D = Σwz / (O + ε) cancels the opacity, so a lone
    splat at camera depth 5 reads 5 even though it is far from opaque."""
    g = _single_splat(0.0, opacity=0.8)          # z_cam = 0 + 5 = 5
    out = Renderer3D(cam, cpu_ctx).rasterize(g)
    center = out.depth[0, 24, 32].item()
    assert center == pytest.approx(5.0, abs=1e-4)
    assert out.alpha[0, 24, 32].item() == pytest.approx(0.8, abs=1e-4)


def test_depth_blends_front_to_back():
    """Two splats on the same ray: w₁ = α₁, w₂ = (1−α₁)α₂ ⇒
    D = (0.9·5 + 0.06·8) / 0.96 = 5.1875."""
    from micro_splatting.utils.device_context import DeviceContext
    from micro_splatting.data.camera import Camera

    ctx = DeviceContext.from_value("cpu")
    w2c = torch.eye(4)
    w2c[2, 3] = 5.0
    cam = Camera(width=64, height=48, fx=50.0, fy=50.0, cx=32.0, cy=24.0,
                 world_to_camera_matrix=w2c, ctx=ctx)

    g = GaussianSet3D.from_point_cloud(
        torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]]),   # z_cam = 5 and 8
        init_scale=0.3,
    )
    with torch.no_grad():
        g.opacities[0] = _logit(0.9)
        g.opacities[1] = _logit(0.6)

    out = Renderer3D(cam, ctx).rasterize(g)
    expected = (0.9 * 5.0 + (1 - 0.9) * 0.6 * 8.0) / (0.9 + (1 - 0.9) * 0.6)
    assert out.depth[0, 24, 32].item() == pytest.approx(expected, abs=1e-3)
    assert out.alpha[0, 24, 32].item() == pytest.approx(0.96, abs=1e-3)


def test_depth_and_alpha_zero_when_nothing_visible(cpu_ctx, cam, small_image_size):
    W, H = small_image_size
    g = _single_splat(-10.0, opacity=0.8)        # z_cam = −5: behind the camera
    out = Renderer3D(cam, cpu_ctx).rasterize(g)
    assert out.depth.shape == (1, H, W)
    assert out.alpha.shape == (1, H, W)
    assert out.depth.abs().sum().item() == 0.0
    assert out.alpha.abs().sum().item() == 0.0


def test_depth_loss_gradient_reaches_gaussian_positions(cpu_ctx, cam):
    """The Street Gaussians depth term must move Gaussians along the ray:
    ∂L/∂means_z ≠ 0 when the rendered depth misses the LiDAR depth."""
    g = _single_splat(0.0, opacity=0.9)
    out = Renderer3D(cam, cpu_ctx).rasterize(g)
    target = torch.zeros_like(out.depth)
    target[0, 24, 32] = 6.0                       # LiDAR says 6 m, splat sits at 5 m
    depth_loss(out.depth, target).backward()
    assert g.means.grad is not None
    assert g.means.grad[0, 2].abs().item() > 0.0
