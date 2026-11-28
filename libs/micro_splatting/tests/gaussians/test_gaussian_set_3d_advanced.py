"""Tier 1-3 coverage for GaussianSet3D internals: the kNN init scale, clone-with-offset,
get_scales/get_opacities activations, and the parameter-space semantics of
from_point_cloud."""
from __future__ import annotations

import math
import time

import pytest
import torch

from micro_splatting.gaussians.gaussian_set_3d import INIT_OPACITY_3D, MIN_SCALE_3D
from micro_splatting.gaussians.gaussian_set_3d import (
    GaussianSet3D,
    _mean_knn_distance,
)


# ─── _mean_knn_distance ──────────────────────────────────────────────────

def test_knn_fallback_when_N_le_k():
    """Sparse point clouds (N ≤ k) cannot compute k-NN; fall back to MIN_SCALE_3D."""
    pts = torch.randn(2, 3)
    out = _mean_knn_distance(pts, k=3)
    assert out.shape == (2,)
    assert torch.all(out == MIN_SCALE_3D)


def test_knn_uses_the_reference_formula_not_the_arithmetic_mean():
    """The init scale is the ROOT-MEAN-SQUARE distance to the k nearest neighbours.

    The reference averages the SQUARED distances and takes the square root
    (`simple_knn`'s distCUDA2 returns squared distances; gaussian_model.py does
    `sqrt(dist2)`). This used to average the distances themselves, which is a different
    number whenever the neighbours are not equidistant — and they never are.

    Neighbours at 1, 1 and 10 metres:  arithmetic mean 4.00, RMS 5.83. A Gaussian
    initialized 30 % too small takes thousands of iterations to grow back, because small
    Gaussians receive small gradients.
    """
    pts = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [10.0, 0.0, 0.0]])

    out = _mean_knn_distance(pts, k=3)

    assert out[0].item() == pytest.approx(math.sqrt((1 + 1 + 100) / 3), rel=1e-6)
    assert out[0].item() != pytest.approx(4.0, rel=1e-3), "this is the arithmetic mean"


def test_knn_excludes_the_point_itself_by_index_not_by_distance():
    """A duplicated point has a real neighbour at distance 0. Dropping "the nearest"
    would throw that neighbour away and keep the point's own zero in its place — the same
    number, for the wrong reason, and one short of k neighbours.

    Point 0 is duplicated, and its three nearest others are at 0, 3 and 4.
    """
    pts = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],   # exact duplicate of point 0
        [3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ])

    out = _mean_knn_distance(pts, k=3)

    assert out[0].item() == pytest.approx(math.sqrt((0 + 9 + 16) / 3), rel=1e-6)


def test_knn_is_fast_enough_for_the_real_init():
    """A multiview run initializes from 50 000 points. The old chunked implementation was still
    O(N²) — 2.5 billion pairwise distances; chunking bounded the memory, not the work."""
    torch.manual_seed(0)
    pts = torch.randn(50_000, 3) * 20.0

    start = time.perf_counter()
    out = _mean_knn_distance(pts, k=3)
    elapsed = time.perf_counter() - start

    assert out.shape == (50_000,)
    assert torch.isfinite(out).all()
    assert elapsed < 5.0, f"the KD-tree took {elapsed:.1f} s on 50k points"

def test_from_point_cloud_stores_log_scale_and_logit_opacity():
    """Raw parameters live in log/logit space; activated values match the API."""
    torch.manual_seed(0)
    pts = torch.randn(40, 3) * 0.5
    g = GaussianSet3D.from_point_cloud(pts, init_scale=0.1)
    # scales stored as log(init_scale)
    assert torch.allclose(g.scales,
                          torch.full_like(g.scales, math.log(0.1)),
                          atol=1e-6)
    # opacities stored as logit(INIT_OPACITY_3D)
    expected_logit = math.log(INIT_OPACITY_3D / (1.0 - INIT_OPACITY_3D))
    assert torch.allclose(g.opacities,
                          torch.full_like(g.opacities, expected_logit),
                          atol=1e-5)
    # Activations bring them back to physical values
    assert torch.allclose(g.get_scales(),
                          torch.full_like(g.scales, 0.1),
                          atol=1e-6)
    assert torch.allclose(g.get_opacities(),
                          torch.full_like(g.opacities, INIT_OPACITY_3D),
                          atol=1e-5)


def test_from_point_cloud_3nn_init_produces_non_uniform_scales():
    """Without init_scale, _mean_knn_distance drives per-Gaussian variation."""
    torch.manual_seed(0)
    pts = torch.randn(80, 3) * 5.0
    g = GaussianSet3D.from_point_cloud(pts)
    activated = g.get_scales()
    # Same value across the 3 axes (isotropic init) but varied across Gaussians.
    assert torch.allclose(activated[:, 0], activated[:, 1])
    assert torch.allclose(activated[:, 0], activated[:, 2])
    assert activated[:, 0].std().item() > 0


# ─── clone_gaussian(mask, offset) ────────────────────────────────────────

def test_remove_without_optimizer_is_pure_data_shrink():
    """API compat: legacy callers that omit ``optimizer`` get just the
    in-place data drop, without any state migration."""
    torch.manual_seed(0)
    pts = torch.randn(20, 3) * 0.5
    g   = GaussianSet3D.from_point_cloud(pts, init_scale=0.05)
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool); mask[:5] = True
    g.remove_gaussians(mask)        # optimizer=None default
    assert g.num_gaussians == 15


def test_clone_with_offset_shifts_only_new_copies():
    """Clone-with-offset moves the *appended* copies; originals stay put."""
    torch.manual_seed(0)
    pts = torch.randn(20, 3) * 0.5
    g   = GaussianSet3D.from_point_cloud(pts, init_scale=0.05)
    means_before = g.means.detach().clone()

    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[:6] = True
    offset = torch.full((6, 3), 0.25)
    g.clone_gaussian(mask, offset=offset)

    n0 = means_before.shape[0]
    # Original heads are untouched.
    assert torch.allclose(g.means.detach()[:n0], means_before)
    # Appended copies = parent[mask] + offset.
    appended = g.means.detach()[n0:]
    assert torch.allclose(appended, means_before[mask] + offset)


def test_clone_without_offset_duplicates_in_place():
    """Default clone (no offset) lands children on top of their parents."""
    torch.manual_seed(0)
    pts = torch.randn(15, 3) * 0.5
    g   = GaussianSet3D.from_point_cloud(pts, init_scale=0.05)
    means_before = g.means.detach().clone()
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[2:7] = True
    g.clone_gaussian(mask)
    n0 = means_before.shape[0]
    assert torch.allclose(g.means.detach()[n0:], means_before[mask])


# ─── Activation properties ────────────────────────────────────────────────

def test_get_scales_is_exp_of_raw():
    torch.manual_seed(0)
    g = GaussianSet3D.from_point_cloud(torch.randn(8, 3) * 0.3, init_scale=0.1)
    with torch.no_grad():
        g.scales.copy_(torch.linspace(-3.0, 1.0, g.scales.numel()).view_as(g.scales))
    assert torch.allclose(g.get_scales(), torch.exp(g.scales))


def test_get_opacities_is_sigmoid_of_raw():
    torch.manual_seed(0)
    g = GaussianSet3D.from_point_cloud(torch.randn(8, 3) * 0.3, init_scale=0.1)
    with torch.no_grad():
        g.opacities.copy_(torch.linspace(-4.0, 4.0, g.opacities.numel()).view_as(g.opacities))
    assert torch.allclose(g.get_opacities(), torch.sigmoid(g.opacities))


# ─── with_flat_color debug copy ──────────────────────────────────────────

def test_with_flat_color_overrides_appearance_keeps_geometry():
    """Debug copy: same means/scales/rotations, flat RGB + uniform opacity,
    zero SH rest; the original set is untouched."""
    torch.manual_seed(0)
    g = GaussianSet3D.from_point_cloud(torch.randn(6, 3) * 0.5, init_scale=0.1)
    opa_before = g.opacities.detach().clone()

    neon = g.with_flat_color((0.2, 1.0, 0.1), opacity=0.3)

    assert torch.equal(neon.means.data, g.means.data)
    assert torch.equal(neon.scales.data, g.scales.data)
    assert torch.equal(neon.rotations.data, g.rotations.data)
    expected_col = torch.tensor([0.2, 1.0, 0.1]).expand(6, 3)
    assert torch.allclose(neon.colors, expected_col, atol=1e-6)
    assert torch.allclose(neon.get_opacities(),
                          torch.full_like(neon.opacities, 0.3), atol=1e-6)
    assert torch.all(neon.sh_rest == 0)
    # Original untouched, and the copy is independent storage.
    assert torch.equal(g.opacities.data, opa_before)
    assert neon.means.data.data_ptr() != g.means.data.data_ptr()

    import pytest as _pytest
    with _pytest.raises(ValueError, match="opacity"):
        g.with_flat_color((1.0, 0.0, 0.0), opacity=1.5)


def test_with_flat_color_isotropic_scale_override():
    """`scale=` replaces the per-Gaussian scales with isotropic debug dots."""
    torch.manual_seed(0)
    g = GaussianSet3D.from_point_cloud(torch.randn(5, 3) * 0.5, init_scale=0.4)
    dots = g.with_flat_color((0.2, 1.0, 0.1), opacity=0.3, scale=0.05)
    assert torch.allclose(dots.get_scales(),
                          torch.full_like(dots.scales, 0.05), atol=1e-6)
    # Geometry positions still shared; original scales untouched.
    assert torch.equal(dots.means.data, g.means.data)
    assert torch.allclose(g.get_scales(), torch.full_like(g.scales, 0.4), atol=1e-5)

    import pytest as _pytest
    with _pytest.raises(ValueError, match="scale"):
        g.with_flat_color((1.0, 0.0, 0.0), opacity=0.3, scale=0.0)


# ─── reset_opacities semantics ──────────────────────────────────────────

def test_reset_opacities_writes_logit_of_target_value():
    """reset_opacities(value) caps opacities at value (init 0.1 > 0.025, so
    every Gaussian lands exactly on the reset value here)."""
    torch.manual_seed(0)
    g = GaussianSet3D.from_point_cloud(torch.randn(5, 3) * 0.3, init_scale=0.1)
    g.reset_opacities(0.025)
    assert torch.allclose(g.get_opacities(),
                          torch.full_like(g.opacities, 0.025),
                          atol=1e-5)


def test_reset_opacities_is_min_with_current(cpu_ctx):
    """Reference `reset_opacity`: new α = min(current, value) — Gaussians
    already below the reset value keep their LOWER opacity (and die at the
    next prune) instead of being revived up to the reset value."""
    torch.manual_seed(0)
    g = GaussianSet3D.from_point_cloud(torch.randn(4, 3) * 0.3, init_scale=0.1)
    with torch.no_grad():
        g.opacities[0] = -15.0               # sigmoid ≈ 3e-7, far below reset
    g.reset_opacities(0.01)
    opa = g.get_opacities().squeeze(-1)
    assert opa[0].item() < 1e-5              # kept its lower value
    assert torch.allclose(opa[1:], torch.full_like(opa[1:], 0.01), atol=1e-5)


# ─── split semantics in log space ────────────────────────────────────────

def test_split_divides_activated_scale_by_phi():
    """After split, every child's activated scale is parent_scale / φ."""
    torch.manual_seed(0)
    g = GaussianSet3D.from_point_cloud(torch.randn(8, 3) * 0.3, init_scale=0.4)
    parent_scale = g.get_scales()[3].clone()
    mask = torch.zeros(g.num_gaussians, dtype=torch.bool)
    mask[3] = True
    phi = 1.6
    g.split_gaussian(mask, phi=phi)
    # The two children sit at the tail.
    expected = parent_scale / phi
    assert torch.allclose(g.get_scales()[-2], expected, atol=1e-5)
    assert torch.allclose(g.get_scales()[-1], expected, atol=1e-5)


def test_split_samples_children_from_parent_pdf():
    """Paper §5.2: child positions are sampled with the ORIGINAL Gaussian as
    the PDF — the sampling std is the parent's activated scale, not the
    φ-reduced child scale (reference `densify_and_split` samples with
    `get_scaling`, then divides only the child scale by 1.6). With 500
    identical anisotropic parents at the origin, the empirical std of the
    children along the long axis must match the parent scale ≈ 1.0; the old
    /φ bug would show up as ≈ 0.625."""
    torch.manual_seed(0)
    n = 500
    g = GaussianSet3D.from_point_cloud(torch.zeros(n, 3), init_scale=1.0)
    with torch.no_grad():
        g.scales[:, 0] = 0.0                  # log 1.0 → long axis
        g.scales[:, 1] = math.log(1e-3)
        g.scales[:, 2] = math.log(1e-3)
    g.split_gaussian(torch.ones(n, dtype=torch.bool))
    children = g.means.detach()               # parents removed → all rows children
    assert children.shape[0] == 2 * n
    std_x = children[:, 0].std().item()
    assert 0.85 < std_x < 1.15, (
        f"empirical child std {std_x:.3f} — expected ≈1.0 (parent-scale PDF), "
        f"≈0.625 would mean the sampling std was divided by φ"
    )
