"""The tile size must be a scheduling knob, not a rendering parameter.

Tiles decide which pixels a Gaussian is *evaluated* on: a Gaussian is expanded over
the tiles its 3σ bounding box touches, and every pixel of a touched tile then gets the
full contribution — including the pixels that lie outside the box. So if the Gaussian
still carried visible weight out there, a bigger tile would sweep more of that tail
into the image and the render would quietly depend on `TILE_SIZE`.

It does not, because `GAUSSIAN_RADIUS_SIGMA` is set to √(2·ln 255): outside the box
every contribution is below `ALPHA_SKIP_MIN` and the blend drops it. These tests pin
that pairing. They fail if either constant is changed in isolation — which is the
point, since the reference's 3.0σ does *not* have this property.

Everything runs in float64: the tile loop sums contributions in a different order at
each tile size, and the residual must be attributable to that and nothing else.
"""
from __future__ import annotations

import pytest
import torch

from micro_splatting.data.camera import Camera
from micro_splatting.gaussians.gaussian_set_2d import GaussianSet2D
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.render.renderer_2d import Renderer2D
from micro_splatting.render.renderer_3d import Renderer3D
from micro_splatting.utils.device_context import DeviceContext

# Float64 reassociation only; anything structural is orders of magnitude larger (the
# tile-boundary artefact this guards against measured ≈8e-3 on a 0–1 image).
REASSOC_TOL = 1e-9

TILE_SIZES = [8, 16, 32, 64]


@pytest.fixture
def ctx64() -> DeviceContext:
    return DeviceContext(device=torch.device("cpu"), dtype=torch.float64)


@pytest.fixture
def cam64(ctx64) -> Camera:
    w2c = torch.eye(4, dtype=torch.float64)
    w2c[2, 3] = 5.0
    return Camera(width=64, height=64, fx=50.0, fy=50.0, cx=32.0, cy=32.0,
                  world_to_camera_matrix=w2c, ctx=ctx64)


def _scene_3d() -> GaussianSet3D:
    """Big, opaque, overlapping splats — the regime where the tail matters.

    Small or faint Gaussians would hide the effect: their contribution is already
    below the skip threshold well inside the box, so the tile size could not change
    anything even if the radius were wrong.
    """
    torch.manual_seed(0)
    pts  = torch.randn(16, 3, dtype=torch.float64) * 0.8
    cols = torch.rand(16, 3, dtype=torch.float64)
    model = GaussianSet3D.from_point_cloud(pts, cols, init_scale=0.45).to(torch.float64)
    with torch.no_grad():
        model.sh_rest.copy_(torch.randn_like(model.sh_rest) * 0.4)
    return model


@pytest.mark.parametrize("tile_size", TILE_SIZES)
def test_3d_render_is_invariant_to_tile_size(ctx64, cam64, tile_size):
    reference = Renderer3D(cam64, ctx64, tile_size=16, train_chunk_size=64)
    candidate = Renderer3D(cam64, ctx64, tile_size=tile_size, train_chunk_size=64)

    with torch.no_grad():
        model = _scene_3d()
        ref   = reference.rasterize(model)
        got   = candidate.rasterize(model)

    for name in ("image", "alpha", "depth"):
        delta = (getattr(ref, name) - getattr(got, name)).abs().max().item()
        assert delta < REASSOC_TOL, f"{name} changed by {delta:.2e} at tile {tile_size}"


@pytest.mark.parametrize("tile_size", TILE_SIZES)
def test_3d_gradient_is_invariant_to_tile_size(ctx64, cam64, tile_size):
    """The forward being tile-invariant does not imply the backward is: a contribution
    zeroed by the skip must contribute no gradient either, at any tile size."""
    torch.manual_seed(0)
    target = torch.rand(3, cam64.height, cam64.width, dtype=torch.float64)

    def grads(ts: int) -> torch.Tensor:
        renderer = Renderer3D(cam64, ctx64, tile_size=ts, train_chunk_size=64)
        model = _scene_3d()
        ((renderer.rasterize(model).image - target) ** 2).sum().backward()
        return model.means.grad.clone()

    delta = (grads(16) - grads(tile_size)).abs().max().item()
    assert delta < REASSOC_TOL, f"∂L/∂μ changed by {delta:.2e} at tile {tile_size}"


@pytest.mark.parametrize("tile_size", TILE_SIZES)
def test_2d_render_is_invariant_to_tile_size(ctx64, tile_size):
    torch.manual_seed(0)
    model = GaussianSet2D.init_random(num_points=24, image_width=64, image_height=64,
                                      ctx=ctx64)
    with torch.no_grad():
        model.scales.copy_(torch.full_like(model.scales, 9.0))
        model.opacities.copy_(torch.full_like(model.opacities, 0.9))

    with torch.no_grad():
        ref = Renderer2D(image_width=64, image_height=64, ctx=ctx64,
                         tile_size=16).rasterize(model).image
        got = Renderer2D(image_width=64, image_height=64, ctx=ctx64,
                         tile_size=tile_size).rasterize(model).image

    delta = (ref - got).abs().max().item()
    assert delta < REASSOC_TOL, f"2D image changed by {delta:.2e} at tile {tile_size}"


def test_support_radius_reaches_the_skip_threshold():
    """The invariance above is not a coincidence of the test scene — it is an identity
    between the two constants. If someone 'restores' the reference's 3.0σ, this fails
    first and says why."""
    from micro_splatting.render.tiling import ALPHA_SKIP_MIN, GAUSSIAN_RADIUS_SIGMA

    activation_at_boundary = torch.exp(
        torch.tensor(-0.5 * GAUSSIAN_RADIUS_SIGMA ** 2, dtype=torch.float64)
    ).item()
    assert activation_at_boundary <= ALPHA_SKIP_MIN, (
        f"a Gaussian still carries {activation_at_boundary:.5f} at the edge of its "
        f"bounding box, above the {ALPHA_SKIP_MIN:.5f} the blend skips — so the tile "
        f"size leaks into the render"
    )


# ─── Chunk invariance: the OTHER knob that must not be a rendering parameter ──

def _saturating_scene_3d() -> GaussianSet3D:
    """A deep stack of near-opaque splats on the same rays.

    This is the regime that exposed the bug: pixels reach the termination
    threshold partway through the depth-sorted list, so how the list is chunked
    decides how far PAST that point the blend used to run. A thin or transparent
    scene never terminates and would make these tests vacuous.
    """
    torch.manual_seed(3)
    pts  = torch.randn(60, 3, dtype=torch.float64) * 0.05
    pts[:, 2] = torch.linspace(-1.2, 1.2, 60, dtype=torch.float64)   # stacked in depth
    cols = torch.rand(60, 3, dtype=torch.float64)
    model = GaussianSet3D.from_point_cloud(pts, cols, init_scale=1.2,
                                           init_opacity=0.98).to(torch.float64)
    with torch.no_grad():
        model.sh_rest.copy_(torch.randn_like(model.sh_rest) * 0.4)
    return model


CHUNK_SIZES = [1, 7, 50, 256]


@pytest.mark.parametrize("chunk", CHUNK_SIZES)
def test_3d_render_is_invariant_to_chunk_size(ctx64, cam64, chunk):
    """chunk_size schedules the blend; it must not be able to change its result.

    It could: early termination fired only BETWEEN chunks, so a larger chunk blended
    more Gaussians past the point where a pixel was already opaque — 6.2e-5 RGB
    between chunk 1 and 50 on a saturated scene, while the docs called the knob pure
    performance. Termination is per-pixel now, as in the reference, so the residual
    here is float64 reassociation and nothing else.
    """
    renderer = Renderer3D(cam64, ctx64, tile_size=16)
    model = _saturating_scene_3d()

    with torch.no_grad():
        ref = renderer.rasterize(model, chunk_size=1)
        got = renderer.rasterize(model, chunk_size=chunk)

    for name in ("image", "alpha", "depth"):
        delta = (getattr(ref, name) - getattr(got, name)).abs().max().item()
        assert delta < REASSOC_TOL, f"{name} changed by {delta:.2e} at chunk {chunk}"


@pytest.mark.parametrize("chunk", CHUNK_SIZES)
def test_3d_gradient_set_is_invariant_to_chunk_size(ctx64, cam64, chunk):
    """WHICH Gaussians learn must not depend on the chunking.

    This was the worse half of the measurement: with the chunk-level break, 14 vs 50
    SH rows received gradient depending on chunk_size — the knob was silently
    selecting the training set of each iteration. A Gaussian behind an opaque pixel
    must get zero gradient at every chunk size, and one in front the same gradient.
    """
    torch.manual_seed(0)
    target = torch.rand(3, cam64.height, cam64.width, dtype=torch.float64)
    renderer = Renderer3D(cam64, ctx64, tile_size=16)

    def grads(cs: int) -> tuple[torch.Tensor, torch.Tensor]:
        model = _saturating_scene_3d()
        ((renderer.rasterize(model, chunk_size=cs).image - target) ** 2).sum().backward()
        return model.means.grad.clone(), model.sh_dc.grad.clone()

    ref_means, ref_sh = grads(1)
    got_means, got_sh = grads(chunk)

    assert torch.equal(ref_sh.abs().sum(-1).sum(-1) > 0, got_sh.abs().sum(-1).sum(-1) > 0), \
        f"a different SET of Gaussians received SH gradient at chunk {chunk}"
    for name, r, g in (("means", ref_means, got_means), ("sh_dc", ref_sh, got_sh)):
        delta = (r - g).abs().max().item()
        assert delta < REASSOC_TOL, f"∂L/∂{name} changed by {delta:.2e} at chunk {chunk}"


def test_the_saturating_scene_actually_terminates(ctx64, cam64):
    """Guards the two above. If the scene stopped saturating — someone lowers the
    opacity, the termination threshold moves — chunk invariance would hold trivially
    and the tests would be measuring nothing."""
    from micro_splatting.render.renderer_3d import TRANSMITTANCE_TERMINATE

    with torch.no_grad():
        out = Renderer3D(cam64, ctx64, tile_size=16).rasterize(
            _saturating_scene_3d(), chunk_size=256)

    # Under the reference semantics the OUTPUT T is frozen AT termination, so it never
    # falls below the threshold itself — a terminated pixel shows as T within two
    # orders of magnitude above it (the crossing alpha is at most 0.99).
    T_out = 1.0 - out.alpha
    terminated = (T_out < TRANSMITTANCE_TERMINATE * 100).float().mean().item()
    # An ulp of slack: the test value and the accumulated product associate the same
    # factors differently, so the frozen T can land a rounding error below the bound.
    assert (T_out >= TRANSMITTANCE_TERMINATE * (1.0 - 1e-9)).all(), \
        "the reported T dropped below the threshold — termination is compositing past it"
    assert terminated > 0.05, (
        f"only {terminated:.1%} of pixels reach the termination threshold — the "
        f"chunk-invariance tests are running on a scene that cannot expose the bug"
    )


def test_the_crossing_gaussian_is_skipped_not_composited(ctx64, cam64):
    """Reference semantics, exactly: `test_T = T * (1 - alpha); if (test_T < 1e-4)
    { done = true; continue; }` — the Gaussian that would push T below the threshold
    is itself SKIPPED. Testing the incoming T instead blends exactly one extra
    Gaussian per pixel, and it is usually the big opaque one: 0.029 max RGB and 7 cm
    p95 depth on real Waymo geometry. This pins the boundary Gaussian's treatment:
    it must contribute nothing and learn nothing.
    """
    from micro_splatting.render.renderer_3d import TRANSMITTANCE_TERMINATE

    # Three near-opaque splats on the same ray, at opacity 0.98 so nothing sits ON
    # the threshold (0.99 puts the second splat's T at exactly 1e-4, which float
    # rounding then decides). Centre pixel: T after one splat = 0.02, after two =
    # 4e-4 (comfortably composited), the third would leave 8e-6 < 1e-4 -> skipped.
    torch.manual_seed(0)
    pts  = torch.tensor([[0.0, 0.0, -0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.5]],
                        dtype=torch.float64)
    cols = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        dtype=torch.float64)
    model = GaussianSet3D.from_point_cloud(pts, cols, init_scale=2.0,
                                           init_opacity=0.98).to(torch.float64)

    renderer = Renderer3D(cam64, ctx64, tile_size=16)

    out = renderer.rasterize(model)

    cy, cx = cam64.height // 2, cam64.width // 2
    centre = out.image[:, cy, cx]
    # The centre pixel's transmittance after two splats is ~2.25e-4; the third would
    # cross the threshold there, so the blue splat must not appear at the centre.
    # (On the RIM it legitimately composites — the alphas are smaller out there and T
    # decays slower — which is why every assertion here is per-pixel, not global.)
    assert centre[2].item() == 0.0, (
        f"the crossing Gaussian was composited (blue={centre[2].item():.2e}); the "
        f"reference skips it"
    )
    # And the final T at the centre is the value it terminated AT — above the
    # threshold, exactly as the reference's frozen T is.
    T_centre = 1.0 - out.alpha[0, cy, cx].item()
    assert T_centre >= TRANSMITTANCE_TERMINATE

    # Gradient, probed at the same pixel: the centre's colour must not reach the
    # skipped splat's parameters, while it must reach the front splat's.
    out.image[2, cy, cx].backward(retain_graph=True)
    assert model.sh_dc.grad[2].abs().sum().item() == 0.0, (
        "the centre pixel back-propagated into the Gaussian the reference skips there"
    )
    model.zero_grad()
    out.image[0, cy, cx].backward()
    assert model.sh_dc.grad[0].abs().sum().item() > 0.0, \
        "the FRONT Gaussian must learn from the centre pixel"
