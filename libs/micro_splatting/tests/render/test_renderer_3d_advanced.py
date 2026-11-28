"""Tier 2-3 renderer coverage: tile assignment, screen_means/screen_radius,
early termination, and the all-culled fast path."""
from __future__ import annotations

import torch

from micro_splatting.render.renderer_3d import ALPHA_CLAMP_MAX, TRANSMITTANCE_TERMINATE
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.data.camera import Camera
from micro_splatting.render.renderer_3d import Renderer3D
from micro_splatting.render.tiling import build_tile_assignment


# ─── build_tile_assignment invariants ───────────────────────────────────

def test_build_tile_assignment_empty_input():
    """Zero Gaussians ⇒ empty index tensor and zero-only boundaries."""
    n_tx, n_ty = 6, 4
    empty_long  = torch.empty(0, dtype=torch.long)
    gs, bnd = build_tile_assignment(empty_long, empty_long, empty_long, empty_long, n_tx, n_ty)
    assert gs.numel() == 0
    assert bnd == [0] * (n_ty * n_tx + 1)


def test_build_tile_assignment_all_degenerate_bboxes():
    """N>0 but every per-Gaussian tile-bbox is empty (max < min) ⇒ guard branch."""
    n_tx, n_ty = 4, 3
    # max < min on both axes → n_per = (max - min + 1) ≤ 0; repeat_interleave
    # yields a 0-length expansion. The guard inside build_tile_assignment
    # must still return an empty result with correctly-sized boundaries.
    tx_min = torch.tensor([2, 3])
    tx_max = torch.tensor([1, 1])     # max < min → 0
    ty_min = torch.tensor([2, 2])
    ty_max = torch.tensor([1, 1])
    gs, bnd = build_tile_assignment(tx_min, tx_max, ty_min, ty_max, n_tx, n_ty)
    assert gs.numel() == 0
    assert bnd == [0] * (n_ty * n_tx + 1)


def test_build_tile_assignment_total_matches_per_gaussian_footprint():
    """Total entries equal Σ_g (nx · ny) over each Gaussian's tile bbox."""
    n_tx, n_ty = 5, 4
    # 4 Gaussians with deliberately different bboxes
    tx_min = torch.tensor([0, 1, 2, 0])
    tx_max = torch.tensor([2, 1, 4, 4])
    ty_min = torch.tensor([0, 0, 2, 1])
    ty_max = torch.tensor([1, 3, 3, 1])
    expected_total = ((tx_max - tx_min + 1) * (ty_max - ty_min + 1)).sum().item()
    gs, bnd = build_tile_assignment(tx_min, tx_max, ty_min, ty_max, n_tx, n_ty)
    assert len(bnd) == n_ty * n_tx + 1
    assert bnd[0]  == 0
    assert bnd[-1] == gs.shape[0] == expected_total
    # boundaries strictly non-decreasing
    diffs = [bnd[i + 1] - bnd[i] for i in range(len(bnd) - 1)]
    assert all(d >= 0 for d in diffs)


def test_build_tile_assignment_emits_each_gaussian_at_least_once():
    """Every Gaussian appears in at least one tile's slice."""
    n_tx, n_ty = 5, 4
    tx_min = torch.tensor([0, 1, 2, 0])
    tx_max = torch.tensor([2, 1, 4, 4])
    ty_min = torch.tensor([0, 0, 2, 1])
    ty_max = torch.tensor([1, 3, 3, 1])
    gs, _ = build_tile_assignment(tx_min, tx_max, ty_min, ty_max, n_tx, n_ty)
    present = set(gs.tolist())
    assert present == {0, 1, 2, 3}


# ─── screen_means / screen_radius surfaced from rasterize ────────────────

def test_rasterize_surfaces_screen_means_and_radius(cpu_ctx, cam, tiny_gauss_3d):
    r = Renderer3D(cam, cpu_ctx)
    with torch.no_grad():
        out = r.rasterize(tiny_gauss_3d)
    N = tiny_gauss_3d.num_gaussians
    assert out.screen_means  is not None
    assert out.screen_radius is not None
    assert out.screen_means.shape  == (N, 2)
    assert out.screen_radius.shape == (N,)
    # Radii are non-negative; culled rows are zero, surviving rows ≥ 0.
    assert torch.all(out.screen_radius >= 0)


def test_rasterize_view_space_gradient_flows_through_screen_means(cpu_ctx, cam, small_image_size):
    """screen_means must bridge the autograd graph so .grad is the paper view-
    space positional gradient (∂L/∂μ_screen)."""
    W, H = small_image_size
    torch.manual_seed(0)
    pts = torch.rand(30, 3) * 1.5 + torch.tensor([0., 0., 3.0])
    gauss = GaussianSet3D.from_point_cloud(pts, init_scale=0.05)
    r = Renderer3D(cam, cpu_ctx)
    out = r.rasterize(gauss)
    out.screen_means.retain_grad()
    (out.image - torch.rand(3, H, W)).pow(2).mean().backward()
    assert out.screen_means.grad is not None
    assert out.screen_means.grad.shape == (gauss.num_gaussians, 2)
    assert out.screen_means.grad.norm().item() > 0


# ─── Empty-frustum fast path ─────────────────────────────────────────────

def test_rasterize_returns_zero_buffers_when_all_culled(cpu_ctx, small_image_size):
    """When every Gaussian fails the cull, the renderer must short-circuit and
    still produce shape-correct zero buffers for image/alpha/screen_means/
    screen_radius."""
    W, H = small_image_size
    # Camera at origin looking along +Z; place Gaussians far behind it (negative z_world).
    w2c = torch.eye(4)
    cam_back = Camera(width=W, height=H, fx=50., fy=50., cx=W / 2, cy=H / 2,
                      world_to_camera_matrix=w2c, ctx=cpu_ctx)
    pts   = torch.tensor([[0., 0., -10.0]] * 5)   # all behind near plane
    gauss = GaussianSet3D.from_point_cloud(pts, init_scale=0.1)
    r     = Renderer3D(cam_back, cpu_ctx)
    with torch.no_grad():
        out = r.rasterize(gauss)
    assert out.image.shape         == (3, H, W)
    assert out.alpha.shape         == (1, H, W)
    assert out.screen_means.shape  == (gauss.num_gaussians, 2)
    assert out.screen_radius.shape == (gauss.num_gaussians,)
    assert out.image.abs().sum().item() == 0.0
    assert out.alpha.abs().sum().item() == 0.0


def test_all_culled_render_still_backpropagates(cpu_ctx, small_image_size):
    """The all-culled render must be zero in VALUE without leaving the graph.

    A view that no Gaussian survives is not an error — early in training, or on a
    camera pointing away from the reconstructed volume, it is ordinary. But returning
    literal zeros detaches the render, and the trainer's `loss.backward()` then dies
    with 'element 0 of tensors does not require grad', taking the whole run with it.
    The gradient here is legitimately zero; it has to be a zero that *flows*.
    """
    W, H = small_image_size
    w2c = torch.eye(4)
    cam_back = Camera(width=W, height=H, fx=50., fy=50., cx=W / 2, cy=H / 2,
                      world_to_camera_matrix=w2c, ctx=cpu_ctx)
    pts   = torch.tensor([[0., 0., -10.0]] * 5)
    gauss = GaussianSet3D.from_point_cloud(pts, init_scale=0.1)

    out = Renderer3D(cam_back, cpu_ctx).rasterize(gauss)
    assert out.image.requires_grad, "all-culled render is detached from the graph"

    out.image.sum().backward()

    for name, p in gauss.named_parameters():
        assert p.grad is not None, f"{name} got no gradient from an all-culled view"
        assert torch.all(p.grad == 0), f"{name} got a non-zero gradient from nothing"


def test_large_splat_is_not_culled_by_its_centre(cpu_ctx, small_image_size):
    """The cull tests the mean, so it must widen by the splat's own screen radius.

    A Gaussian close to the camera can have its centre outside the frustum margin
    while its support still covers the whole canvas. Culling on the centre alone
    deletes it from the image — and, worse, from the gradient — even though it is the
    most visible thing in the scene.
    """
    W, H = small_image_size
    w2c = torch.eye(4)
    cam = Camera(width=W, height=H, fx=50., fy=50., cx=W / 2, cy=H / 2,
                 world_to_camera_matrix=w2c, ctx=cpu_ctx)

    # Centre well off-canvas to the left, but huge and near: its 3σ support still
    # reaches across the canvas.
    pts   = torch.tensor([[-3.0, 0.0, 1.0]])
    gauss = GaussianSet3D.from_point_cloud(pts, init_scale=2.5)

    with torch.no_grad():
        out = Renderer3D(cam, cpu_ctx).rasterize(gauss)

    assert out.screen_radius[0].item() > 0.0, "the splat was culled on its centre alone"
    assert out.alpha.abs().sum().item() > 0.0, "a canvas-covering splat rendered nothing"


# ─── Early termination ──────────────────────────────────────────────────

def test_rasterize_early_out_break_triggers(cpu_ctx, cam, small_image_size, monkeypatch):
    """Monkeypatch TRANSMITTANCE_TERMINATE to a value the very first chunk
    necessarily crosses (T_max < 1.0 after any non-zero alpha contribution),
    so the chunk-loop ``break`` is deterministically taken regardless of
    scene physics."""
    from micro_splatting.render import renderer_3d as r3
    monkeypatch.setattr(r3, "TRANSMITTANCE_TERMINATE", 10.0)   # always satisfied

    torch.manual_seed(0)
    pts   = torch.rand(20, 3) * 1.5 + torch.tensor([0., 0., 3.0])
    gauss = GaussianSet3D.from_point_cloud(pts, init_scale=0.3)
    r     = r3.Renderer3D(cam, cpu_ctx)
    with torch.no_grad():
        out = r.rasterize(gauss, chunk_size=2)
    # Output must still be finite — the break path doesn't corrupt buffers.
    assert torch.isfinite(out.image).all()


def test_rasterize_saturated_scene_finite_and_alpha_unity(cpu_ctx, cam, small_image_size):
    """Many opaque near-camera Gaussians saturate the front tiles; the renderer
    must remain finite and produce α ≈ 1 there. With a tiny chunk_size the
    early-out branch (``break`` after a saturated chunk) is exercised
    explicitly — the tile still has more entries to process but the loop
    exits without contributing further."""
    W, H = small_image_size
    near = torch.tensor([[0., 0., 1.0]] * 24) + torch.randn(24, 3) * 0.05
    gauss = GaussianSet3D.from_point_cloud(near, init_scale=1.2, init_opacity=0.99)
    r = Renderer3D(cam, cpu_ctx)
    with torch.no_grad():
        # chunk_size=2 forces ~12 chunk iterations per tile, so the
        # "this chunk saturated the tile" break is the only way to exit.
        out = r.rasterize(gauss, chunk_size=2)
    assert torch.isfinite(out.image).all()
    # Reference semantics: T is frozen AT termination, never below it, so the alpha
    # map tops out just SHORT of 1 - eps — the crossing Gaussian is skipped, not
    # blended. Saturation therefore means alpha within two orders of the threshold
    # (the crossing alpha is at most 0.99), not alpha beyond it.
    assert out.alpha.max().item() >= 1.0 - 100 * TRANSMITTANCE_TERMINATE
    assert out.alpha.max().item() <= 1.0 - TRANSMITTANCE_TERMINATE * (1.0 - 1e-6)


# ─── Reference α semantics (cap at 0.99, skip below 1/255) ───────────────

def test_alpha_capped_at_reference_max(cpu_ctx, cam):
    """Reference forward.cu: α = min(0.99, opacity·G). A fully opaque Gaussian
    therefore contributes at most 0.99, so transmittance never reaches exactly
    zero and gradients survive behind saturated splats."""
    pts   = torch.tensor([[0.0, 0.0, 0.0]])      # 5 m in front of the fixture cam
    gauss = GaussianSet3D.from_point_cloud(pts, init_scale=1.0)
    with torch.no_grad():
        gauss.opacities.fill_(20.0)              # sigmoid(20) ≈ 1.0
    with torch.no_grad():
        out = Renderer3D(cam, cpu_ctx).rasterize(gauss)
    peak = out.alpha.max().item()
    assert peak > 0.9                            # the splat did land on screen
    assert peak <= ALPHA_CLAMP_MAX + 1e-6        # …but was capped at 0.99


def test_alpha_below_one_255_skipped_entirely(cpu_ctx, cam):
    """Reference forward.cu skips contributions with α < 1/255 — a Gaussian
    whose activated opacity stays below that must leave the canvas untouched."""
    pts   = torch.tensor([[0.0, 0.0, 0.0]])
    gauss = GaussianSet3D.from_point_cloud(pts, init_scale=1.0, init_opacity=0.003)
    with torch.no_grad():
        out = Renderer3D(cam, cpu_ctx).rasterize(gauss)
    assert out.alpha.max().item() == 0.0
    assert out.image.abs().sum().item() == 0.0
