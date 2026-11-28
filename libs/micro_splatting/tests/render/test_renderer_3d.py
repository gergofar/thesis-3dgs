from __future__ import annotations

import torch

from micro_splatting.data.camera import Camera
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.render.renderer_3d import Renderer3D


def test_rasterize_output_shapes(cpu_ctx, cam, tiny_gauss_3d, small_image_size):
    W, H = small_image_size
    renderer = Renderer3D(cam, cpu_ctx)
    with torch.no_grad():
        out = renderer.rasterize(tiny_gauss_3d)
    assert out.image.shape == (3, H, W)
    assert out.alpha is not None
    assert out.alpha.shape == (1, H, W)


def test_rasterize_image_raw_nonnegative_and_alpha_unit_range(cpu_ctx, cam, tiny_gauss_3d):
    """The composite is returned RAW (reference: the loss sees unclamped
    values; clamping would kill gradients on saturated pixels). Colors are
    clamped ≥ 0, so the image is non-negative; SH colors above 1 may push
    pixels past 1 — clip at display time. Alpha is a transmittance complement,
    always in [0, 1]."""
    renderer = Renderer3D(cam, cpu_ctx)
    with torch.no_grad():
        out = renderer.rasterize(tiny_gauss_3d)
    assert out.image.min() >= 0.0
    assert torch.isfinite(out.image).all()
    assert out.alpha.min() >= 0.0 and out.alpha.max() <= 1.0


def test_rasterize_screen_filling_near_splat_not_culled(cpu_ctx, cam, small_image_size):
    """Regression: there is no size cull (the reference culls by near-plane +
    frustum only). A close splat whose 3σ footprint exceeds the whole image
    must still render — the old `radius < max(W, H)` condition made it pop
    out of existence when walking toward it in the viewer."""
    W, H = small_image_size
    pts   = torch.tensor([[0.0, 0.0, -4.0]])       # 1 m in front of the fixture cam
    gauss = GaussianSet3D.from_point_cloud(pts, init_scale=5.0)
    with torch.no_grad():
        gauss.opacities.fill_(3.0)                 # sigmoid(3) ≈ 0.95
        out = Renderer3D(cam, cpu_ctx).rasterize(gauss)
    assert out.screen_radius.max().item() > max(W, H)   # footprint > image
    assert out.alpha.max().item() > 0.5                 # …and it still renders


def test_rasterize_empty_when_camera_too_far(cpu_ctx, tiny_gauss_3d, small_image_size):
    """When the camera is so far ahead that all Gaussians are behind, image is black."""
    W, H = small_image_size
    w2c_back = torch.eye(4)
    w2c_back[2, 3] = -100.0  # camera 100m in front of the scene
    cam_back = Camera(
        width=W, height=H, fx=50.0, fy=50.0, cx=W / 2, cy=H / 2,
        world_to_camera_matrix=w2c_back, ctx=cpu_ctx,
    )
    renderer = Renderer3D(cam_back, cpu_ctx)
    with torch.no_grad():
        out = renderer.rasterize(tiny_gauss_3d)
    assert out.image.shape == (3, H, W)
    assert out.image.max() == 0.0


def test_rasterize_gradient_flow(cpu_ctx, cam):
    """Gradient must flow back to means, scales, opacities, and SH coefficients."""
    torch.manual_seed(0)
    gauss = GaussianSet3D.from_point_cloud(torch.randn(30, 3) * 0.5, init_scale=0.05)
    # Pre-fill `sh_rest` so degree>0 terms produce a non-zero render and a
    # non-trivial gradient (zero-initialised rest would null its own grad path).
    with torch.no_grad():
        gauss.sh_rest.fill_(0.1)
    renderer = Renderer3D(cam, cpu_ctx)
    out = renderer.rasterize(gauss)
    out.image.sum().backward()

    for name in ("means", "scales", "opacities", "sh_dc", "sh_rest"):
        grad = getattr(gauss, name).grad
        assert grad is not None, f"{name} has no grad"
        assert torch.isfinite(grad).all(), f"{name} grad has NaN/Inf"
        assert grad.norm().item() > 0, f"{name} grad is zero"



def test_empty_gaussian_set_returns_black_image(cpu_ctx, cam, small_image_size):
    """Rasterizing a set with 0 Gaussians must not crash and must yield a black image."""
    W, H = small_image_size
    empty = GaussianSet3D.from_point_cloud(torch.empty(0, 3))
    assert empty.num_gaussians == 0

    renderer = Renderer3D(cam, cpu_ctx)
    with torch.no_grad():
        out = renderer.rasterize(empty)
    assert out.image.shape == (3, H, W)
    assert out.image.max() == 0.0
    assert out.alpha is not None
    assert out.alpha.max() == 0.0


def test_single_wide_gaussian_is_tile_size_invariant(cpu_ctx, cam, small_image_size):
    """A single broad Gaussian whose bbox covers many tiles renders bit-identically.

    For one isolated Gaussian, tile_size only changes which tile the contribution
    is composited into, not the per-pixel math. The output must therefore be
    invariant under tile_size up to fp noise. Regression guard for tile-boundary
    seam bugs and off-by-one indexing in the tile bbox computation.
    """
    W, H   = small_image_size
    pts    = torch.tensor([[0.0, 0.0, 0.0]])
    colors = torch.tensor([[0.8, 0.4, 0.2]])
    gauss  = GaussianSet3D.from_point_cloud(pts, colors=colors, init_scale=0.3)

    with torch.no_grad():
        tiled = Renderer3D(cam, cpu_ctx, tile_size=8).rasterize(gauss).image
        full  = Renderer3D(cam, cpu_ctx, tile_size=max(W, H)).rasterize(gauss).image

    max_diff = (tiled - full).abs().max().item()
    assert max_diff < 1e-5, f"tile-boundary discontinuity: max pixel diff = {max_diff}"


def test_tile_size_yields_visually_equivalent_output(cpu_ctx, cam, tiny_gauss_3d, small_image_size):
    """Multi-Gaussian scenes are tile_size-equivalent within bbox-cull granularity.

    The 3σ axis-aligned bbox used for tile assignment is rounded to whole tiles,
    so smaller tiles get a slightly tighter cull than larger tiles. The
    difference shows up as tiny tail-contribution mismatches (<1e-3 in practice).
    A real seam or mass-cull bug (e.g., the "purple tint" regression) would
    produce a much larger mean shift, so we test against a loose threshold that
    catches those without being noisy.
    """
    W, H = small_image_size
    r_small = Renderer3D(cam, cpu_ctx, tile_size=8)
    r_huge  = Renderer3D(cam, cpu_ctx, tile_size=max(W, H))

    with torch.no_grad():
        out_small = r_small.rasterize(tiny_gauss_3d).image
        out_huge  = r_huge.rasterize(tiny_gauss_3d).image

    diff = (out_small - out_huge).abs()
    assert diff.mean().item() < 1e-3, f"mean diff too large: {diff.mean().item()}"
    assert diff.max().item()  < 1e-2, f"max diff too large:  {diff.max().item()}"


def test_densifier_radius_reproduces_the_reference_quirks():
    """The reference's `my_radius` floors the eigenvalue discriminant at 0.1 and
    ceils the result — and both quirks decide prunes at the 20 px threshold: for
    Σ₂D = diag(44.43, 44.43) the exact 3σ is 19.997 (kept) while the reference
    computes 21 (pruned)."""
    from micro_splatting.render.renderer_3d import Renderer3D

    cov = torch.tensor([[[44.43, 0.0], [0.0, 44.43]],
                        [[1.0, 0.0], [0.0, 1.0]]])
    r = Renderer3D._cov2d_radius_3sigma(cov)
    assert float(r[0]) == 21.0        # exact 3σ would be 19.997
    assert float(r[1]) == 4.0         # λ₁ = 1 + √0.1 → ceil(3·√1.316) = 4


def test_offscreen_support_is_invisible_to_the_densifier(cam, cpu_ctx):
    """A Gaussian whose support box never touches the canvas contributes nothing —
    every pixel sits beyond its 3.329σ radius — so it must not carry a positive
    screen_radius either: the densifier reads radius > 0 as 'this view saw it',
    which inflates its gradient denominator and can even view-space-prune on a
    view that rendered nothing. A fixed cull margin used to let exactly this
    population through (0.26–9.9 % of "visible" Gaussians per camera on the real
    model). The reference never instances a Gaussian whose rect covers no tile."""
    from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
    from micro_splatting.render.renderer_3d import Renderer3D

    # cam: 64×48, fx=50, cx=32, camera 5 m back → u = 50·x/5 + 32.
    pts = torch.tensor([[5.80, 0.0, 0.0],     # u ≈ 90: support fully off-canvas
                        [3.28, 0.0, 0.0]])    # u ≈ 64.8: the tail still reaches it
    g = GaussianSet3D.from_point_cloud(pts, init_scale=0.01)
    out = Renderer3D(cam, cpu_ctx).rasterize(g)

    assert float(out.screen_radius[0]) == 0.0    # culled: never touched a pixel
    assert float(out.screen_radius[1]) > 0.0     # partially off-canvas: still real
