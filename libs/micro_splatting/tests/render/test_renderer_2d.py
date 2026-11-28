from __future__ import annotations

import torch

from micro_splatting.gaussians.gaussian_set_2d import GaussianSet2D
from micro_splatting.render.renderer_2d import Renderer2D


def test_rasterize_output_shapes(cpu_ctx, tiny_gauss_2d, small_image_size):
    W, H = small_image_size
    renderer = Renderer2D(W, H, cpu_ctx)
    out = renderer.rasterize(tiny_gauss_2d)
    assert out.image.shape == (3, H, W)
    assert out.alpha is not None
    assert out.alpha.shape == (1, H, W)


def test_rasterize_image_in_unit_range(cpu_ctx, tiny_gauss_2d, small_image_size):
    W, H = small_image_size
    renderer = Renderer2D(W, H, cpu_ctx)
    out = renderer.rasterize(tiny_gauss_2d)
    assert out.image.min() >= 0.0 and out.image.max() <= 1.0


def test_rasterize_gradient_flow(cpu_ctx, small_image_size):
    W, H = small_image_size
    g = GaussianSet2D.init_random(15, W, H, ctx=cpu_ctx)
    renderer = Renderer2D(W, H, cpu_ctx)
    out = renderer.rasterize(g)
    out.image.sum().backward()
    for name in ("means", "scales", "colors", "opacities"):
        grad = getattr(g, name).grad
        assert grad is not None and torch.isfinite(grad).all()


def test_tiling_does_not_change_the_image(cpu_ctx, small_image_size):
    """Tile partitioning is a work-saving device, not a model change: a Gaussian is
    blended into exactly the pixels it reaches. The only difference from evaluating
    the whole canvas is the 3σ tail the tile bbox cuts, which is below the 1/255 the
    8-bit blend can represent — so a one-tile-per-canvas render must agree with the
    tiled one to well under that."""
    W, H = small_image_size
    g = GaussianSet2D.init_random(40, W, H, ctx=cpu_ctx)

    tiled    = Renderer2D(W, H, cpu_ctx, tile_size=16).rasterize(g).image
    one_tile = Renderer2D(W, H, cpu_ctx, tile_size=max(W, H)).rasterize(g).image

    assert torch.allclose(tiled, one_tile, atol=1.0 / 255.0)


def test_offscreen_gaussians_still_receive_gradient(cpu_ctx, small_image_size):
    """Tile ranges are CLAMPED to the grid rather than culled, so a Gaussian that has
    drifted off-canvas still lands on an edge tile and keeps getting gradient. Culling
    it would strand it outside the image forever."""
    W, H = small_image_size
    g = GaussianSet2D.init_random(4, W, H, ctx=cpu_ctx)
    with torch.no_grad():
        g.means[0] = torch.tensor([-5.0 * W, -5.0 * H])   # far outside the canvas

    out = Renderer2D(W, H, cpu_ctx).rasterize(g)
    out.image.sum().backward()

    assert g.means.grad is not None
    assert torch.isfinite(g.means.grad[0]).all()




def test_empty_set_renders_zero_but_stays_in_the_graph(cpu_ctx):
    """The densifier can prune the 2D set to nothing; the next loss.backward() must not
    crash on a graph-less render. Mirrors the 3D _empty_render contract."""
    empty = GaussianSet2D.init_random(num_points=0, image_width=32, image_height=24,
                                      ctx=cpu_ctx)
    out = Renderer2D(image_width=32, image_height=24, ctx=cpu_ctx).rasterize(empty)

    assert out.image.abs().sum().item() == 0.0
    assert out.image.grad_fn is not None, "the empty render left the autograd graph"
    (out.image.sum() + out.alpha.sum()).backward()   # must not raise


def test_gradient_reach_of_an_offscreen_gaussian(cpu_ctx):
    """What the tile clamping actually buys, pinned so the docstring cannot drift again:
    a Gaussian just past the edge still learns (its tail reaches the canvas above the
    1/255 skip), one far away gets exactly zero and waits for the prune."""
    m = GaussianSet2D.init_random(num_points=3, image_width=64, image_height=64,
                                  ctx=cpu_ctx)
    with torch.no_grad():
        m.means[0] = torch.tensor([32.0, 32.0])     # on canvas
        m.means[1] = torch.tensor([80.0, 32.0])     # 16 px past the edge, ~2 sigma
        m.means[2] = torch.tensor([500.0, 32.0])    # long gone
        m.scales.fill_(8.0)
        m.opacities.fill_(0.9)

    out = Renderer2D(image_width=64, image_height=64, ctx=cpu_ctx).rasterize(m)
    out.image.sum().backward()

    g = m.means.grad.abs().sum(dim=1)
    assert g[0] > 0, "an on-canvas Gaussian got no gradient"
    assert g[1] > 0, "a just-offscreen Gaussian lost its pull-back gradient"
    assert g[2] == 0, (
        "a Gaussian 500 px offscreen received gradient — either the skip threshold "
        "moved or something is evaluating tails it should be dropping"
    )
