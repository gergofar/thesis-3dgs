"""Shared pytest fixtures for the micro_splatting test suite.

Determinism is enforced via ``torch.manual_seed(0)`` for every test that
requests a fixture from this file, so tests are reproducible across runs.
"""
from __future__ import annotations

import pytest
import torch

from micro_splatting.data.camera import Camera
from micro_splatting.gaussians.gaussian_set_2d import GaussianSet2D
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.utils.device_context import DeviceContext


@pytest.fixture
def cpu_ctx() -> DeviceContext:
    """Float32 CPU context — keeps tests fast and deterministic."""
    torch.manual_seed(0)
    return DeviceContext.from_value("cpu")


@pytest.fixture
def small_image_size() -> tuple[int, int]:
    """(width, height) — small enough that full-image rendering is cheap."""
    return (64, 48)


@pytest.fixture
def identity_w2c() -> torch.Tensor:
    """4x4 W2C with the camera placed 5m back along +Z, looking at origin."""
    w2c = torch.eye(4)
    w2c[2, 3] = 5.0
    return w2c


@pytest.fixture
def cam(cpu_ctx, small_image_size, identity_w2c) -> Camera:
    """Pinhole camera with simple intrinsics, on cpu_ctx."""
    W, H = small_image_size
    return Camera(
        width=W, height=H,
        fx=50.0, fy=50.0, cx=W / 2, cy=H / 2,
        world_to_camera_matrix=identity_w2c,
        ctx=cpu_ctx,
    )


@pytest.fixture
def tiny_gauss_3d() -> GaussianSet3D:
    """50 random Gaussians around the origin — covers a small scene visible to ``cam``."""
    torch.manual_seed(0)
    pts = torch.randn(50, 3) * 0.5
    return GaussianSet3D.from_point_cloud(pts)


@pytest.fixture
def tiny_gauss_2d(cpu_ctx, small_image_size) -> GaussianSet2D:
    """20 random 2D Gaussians inside the image."""
    torch.manual_seed(0)
    W, H = small_image_size
    return GaussianSet2D.init_random(20, W, H, ctx=cpu_ctx)
