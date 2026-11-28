"""The positional gradient of the 3D rasterizer, checked against finite differences.

The mean reaches the image along two paths: the projected centre (μ_x, μ_y) and the
screen-space covariance Σ₂D, whose EWA Jacobian J is itself a function of the mean.
The reference propagates BOTH (`computeCov2DCUDA`'s backward feeds dL_dmean3D); the
covariance path is worth ~⅓ of the gradient direction, so dropping it is not a
rounding error.

Everything here runs in float64 on CPU: central differences need the precision, and a
12-Gaussian scene keeps the 72 extra renders cheap.
"""
from __future__ import annotations

import pytest
import torch

from micro_splatting.data.camera import Camera
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.render.renderer_3d import Renderer3D
from micro_splatting.utils.device_context import DeviceContext

N_GAUSSIANS = 12
FD_EPS = 1e-6


@pytest.fixture
def ctx64() -> DeviceContext:
    return DeviceContext(device=torch.device("cpu"), dtype=torch.float64)


@pytest.fixture
def cam64(ctx64) -> Camera:
    w2c = torch.eye(4, dtype=torch.float64)
    w2c[2, 3] = 6.0
    return Camera(width=48, height=32, fx=40.0, fy=40.0, cx=24.0, cy=16.0,
                  world_to_camera_matrix=w2c, ctx=ctx64)


@pytest.fixture
def target(cam64) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(3, cam64.height, cam64.width, dtype=torch.float64)


def _build() -> GaussianSet3D:
    torch.manual_seed(0)
    pts = torch.randn(N_GAUSSIANS, 3, dtype=torch.float64) * 0.9
    cols = torch.rand(N_GAUSSIANS, 3, dtype=torch.float64)
    return GaussianSet3D.from_point_cloud(pts, cols, init_scale=0.30).to(torch.float64)


def _build_view_dependent() -> GaussianSet3D:
    """Same scene, but with the degree ≥ 1 SH bands actually populated.

    `from_point_cloud` leaves `sh_rest` at zero, which makes the SH colour constant in
    the view direction — and a constant has no gradient, so a scene built that way
    cannot see whether the view-direction path reaches the mean at all.
    """
    model = _build()
    torch.manual_seed(1)
    with torch.no_grad():
        model.sh_rest.copy_(torch.randn_like(model.sh_rest) * 0.5)
    return model


def _loss(model, renderer, target) -> torch.Tensor:
    return ((renderer.rasterize(model).image - target) ** 2).sum()


def test_means_grad_matches_finite_differences(ctx64, cam64, target):
    """Analytic ∂L/∂μ equals central differences — which holds only while the EWA
    Jacobian carries its gradient (see `_screenspace_gaussians`)."""
    renderer = Renderer3D(cam64, ctx64, train_chunk_size=64)

    model = _build()
    _loss(model, renderer, target).backward()
    analytic = model.means.grad.clone()

    numeric = torch.zeros_like(analytic)
    for i in range(N_GAUSSIANS):
        for j in range(3):
            plus, minus = _build(), _build()
            with torch.no_grad():
                plus.means[i, j] += FD_EPS
                minus.means[i, j] -= FD_EPS
            numeric[i, j] = (_loss(plus, renderer, target).item()
                             - _loss(minus, renderer, target).item()) / (2 * FD_EPS)

    rel_err = (analytic - numeric).norm() / numeric.norm()
    assert rel_err < 1e-5, f"positional gradient is off by {rel_err:.2%}"


def test_means_grad_with_view_dependent_sh_matches_finite_differences(ctx64, cam64, target):
    """The mean's THIRD path to the image: the view direction d = (μ − cam)/‖μ − cam‖
    that the SH colour is evaluated along.

    `test_means_grad_matches_finite_differences` is blind to this path — its scene has
    `sh_rest = 0`, so the colour does not vary with d and the term is legitimately
    zero. Populate the higher bands and the term is real: detaching the view direction
    made this gradient disagree with central differences in SIGN, not just magnitude.
    """
    renderer = Renderer3D(cam64, ctx64, train_chunk_size=64)
    assert renderer.active_sh_degree >= 1, "a degree-0 renderer cannot exercise this"

    model = _build_view_dependent()
    _loss(model, renderer, target).backward()
    analytic = model.means.grad.clone()

    numeric = torch.zeros_like(analytic)
    for i in range(N_GAUSSIANS):
        for j in range(3):
            plus, minus = _build_view_dependent(), _build_view_dependent()
            with torch.no_grad():
                plus.means[i, j] += FD_EPS
                minus.means[i, j] -= FD_EPS
            numeric[i, j] = (_loss(plus, renderer, target).item()
                             - _loss(minus, renderer, target).item()) / (2 * FD_EPS)

    rel_err = (analytic - numeric).norm() / numeric.norm()
    assert rel_err < 1e-5, f"view-dependent positional gradient is off by {rel_err:.2%}"


def test_sh_rest_actually_steers_colour_with_view_direction(ctx64, cam64):
    """Guards the guard: if `_build_view_dependent` ever stopped producing a genuinely
    view-dependent colour, the test above would pass vacuously."""
    renderer = Renderer3D(cam64, ctx64, train_chunk_size=64)
    flat = renderer.rasterize(_build()).image
    lit  = renderer.rasterize(_build_view_dependent()).image
    assert not torch.allclose(flat, lit), "sh_rest is not affecting the render"


def test_screen_means_grad_is_projection_only(ctx64, cam64, target):
    """The densification statistic reads `screen_means.grad`, which the reference
    feeds from the projection alone (`means2D`). Detaching the covariance therefore
    must not change it — the τ = 2e-4 threshold is calibrated on that convention."""
    renderer = Renderer3D(cam64, ctx64, train_chunk_size=64)

    def screen_grad(detach_cov: bool) -> torch.Tensor:
        model = _build()
        original = GaussianSet3D.compute_covariance

        if detach_cov:
            GaussianSet3D.compute_covariance = (
                lambda self: original(self).detach()
            )
        try:
            out = renderer.rasterize(model)
            out.screen_means.retain_grad()
            ((out.image - target) ** 2).sum().backward()
            return out.screen_means.grad.clone()
        finally:
            GaussianSet3D.compute_covariance = original

    assert torch.equal(screen_grad(detach_cov=False), screen_grad(detach_cov=True))
