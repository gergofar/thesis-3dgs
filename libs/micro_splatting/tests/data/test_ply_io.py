from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from plyfile import PlyData, PlyElement

from micro_splatting.data.ply_io import (
    load_gaussian_ply,
    load_lidar_points,
    save_gaussian_ply,
)


# ---------------------------------------------------------------------------
# LiDAR PLY
# ---------------------------------------------------------------------------

def _write_minimal_lidar_ply(path: Path, n: int = 5) -> np.ndarray:
    """Write an N-point float32 PLY and return the source XYZ."""
    pts = np.linspace(-1.0, 1.0, n * 3, dtype=np.float32).reshape(n, 3)
    vertices = np.zeros(n, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    vertices["x"], vertices["y"], vertices["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))
    return pts


def test_load_lidar_points_xyz_only_returns_none_colors(tmp_path):
    """When the PLY has no red/green/blue fields, the colors tuple slot is None."""
    pts = _write_minimal_lidar_ply(tmp_path / "lidar.ply", n=7)
    points, colors = load_lidar_points(str(tmp_path / "lidar.ply"))
    assert points.shape == (7, 3)
    assert points.dtype == np.float32
    assert np.allclose(points, pts)
    assert colors is None


def test_load_lidar_points_missing_vertex_element_raises(tmp_path):
    """A PLY without a 'vertex' element must raise a descriptive error."""
    path = tmp_path / "no_vertex.ply"
    other = np.zeros(3, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    PlyData([PlyElement.describe(other, "other_element")]).write(str(path))
    with pytest.raises(ValueError, match="no 'vertex' element"):
        load_lidar_points(str(path))


def test_load_lidar_points_missing_column_raises(tmp_path):
    """A PLY whose vertex element lacks x/y/z must raise."""
    path = tmp_path / "no_xyz.ply"
    bad = np.zeros(3, dtype=[("a", "f4"), ("b", "f4"), ("c", "f4")])
    PlyData([PlyElement.describe(bad, "vertex")]).write(str(path))
    with pytest.raises(ValueError, match="missing required column"):
        load_lidar_points(str(path))


def test_load_lidar_points_uint8_rgb_normalised(tmp_path):
    """uint8 red/green/blue fields are normalised to [0, 1] float32."""
    n = 4
    path = tmp_path / "lidar_rgb.ply"
    pts = np.linspace(-1.0, 1.0, n * 3, dtype=np.float32).reshape(n, 3)
    rgb_u8 = np.array([[0, 128, 255], [255, 0, 0], [0, 255, 0], [128, 128, 128]],
                      dtype=np.uint8)
    vertices = np.zeros(n, dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    vertices["x"], vertices["y"], vertices["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    vertices["red"], vertices["green"], vertices["blue"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))

    points, colors = load_lidar_points(str(path))
    assert points.shape == (n, 3)
    assert colors is not None
    assert colors.shape == (n, 3)
    assert colors.dtype == np.float32
    assert colors.min() >= 0.0 and colors.max() <= 1.0
    expected = rgb_u8.astype(np.float32) / 255.0
    assert np.allclose(colors, expected, atol=1e-6)


def test_load_lidar_points_float_rgb_passthrough(tmp_path):
    """Float red/green/blue fields are returned as-is (no /255 divide)."""
    n = 3
    path = tmp_path / "lidar_rgb_f4.ply"
    pts = np.zeros((n, 3), dtype=np.float32)
    rgb_f = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
                     dtype=np.float32)
    vertices = np.zeros(n, dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "f4"), ("green", "f4"), ("blue", "f4"),
    ])
    vertices["x"], vertices["y"], vertices["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    vertices["red"], vertices["green"], vertices["blue"] = rgb_f[:, 0], rgb_f[:, 1], rgb_f[:, 2]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))

    _, colors = load_lidar_points(str(path))
    assert colors is not None
    assert np.allclose(colors, rgb_f, atol=1e-6)


# ---------------------------------------------------------------------------
# Gaussian PLY
# ---------------------------------------------------------------------------

def _make_gaussian_arrays(n: int, rest_count: int = 15):
    rng = np.random.default_rng(42)
    means     = rng.standard_normal((n, 3)).astype(np.float32)
    scales    = rng.uniform(0.05, 0.5, (n, 3)).astype(np.float32)
    rotations = np.zeros((n, 4), dtype=np.float32); rotations[:, 0] = 1.0
    opacities = rng.uniform(0.1, 0.9, (n, 1)).astype(np.float32)  # varied!
    sh_dc     = rng.standard_normal((n, 1, 3)).astype(np.float32)
    sh_rest   = rng.standard_normal((n, rest_count, 3)).astype(np.float32) * 0.1
    return means, scales, rotations, opacities, sh_dc, sh_rest


def test_save_and_load_gaussian_ply_roundtrip(cpu_ctx, tmp_path):
    n = 8
    means, scales, rotations, opacities, sh_dc, sh_rest = _make_gaussian_arrays(n)
    path = tmp_path / "gauss.ply"

    save_gaussian_ply(
        str(path),
        means=means, scales=scales, rotations=rotations,
        opacities=opacities, sh_dc=sh_dc, sh_rest=sh_rest,
    )

    loaded = load_gaussian_ply(str(path), ctx=cpu_ctx)

    # Shapes must match the GaussianSet3D parameter convention exactly.
    assert loaded["means"].shape     == (n, 3)
    assert loaded["scales"].shape    == (n, 3)
    assert loaded["rotations"].shape == (n, 4)
    assert loaded["opacities"].shape == (n, 1)
    assert loaded["sh_dc"].shape     == (n, 1, 3)
    assert loaded["sh_rest"].shape   == (n, 15, 3)

    # Values round-trip within float32 precision.
    assert torch.allclose(loaded["means"],     torch.from_numpy(means),     atol=1e-6)
    assert torch.allclose(loaded["scales"],    torch.from_numpy(scales),    atol=1e-6)
    assert torch.allclose(loaded["rotations"], torch.from_numpy(rotations), atol=1e-6)
    assert torch.allclose(loaded["opacities"], torch.from_numpy(opacities), atol=1e-6)
    assert torch.allclose(loaded["sh_dc"],     torch.from_numpy(sh_dc),     atol=1e-6)
    assert torch.allclose(loaded["sh_rest"],   torch.from_numpy(sh_rest),   atol=1e-6)


def test_save_gaussian_ply_official_layout(cpu_ctx, tmp_path):
    """Interop contract with the reference PLY format: zero normals are
    present, and f_rest is CHANNEL-major (`[R c1..c15, G c1..c15, B c1..c15]`,
    the reference's `features_rest.transpose(1, 2).flatten`) — external
    viewers parse SH by that layout."""
    n = 3
    rest_count = 15
    means, scales, rotations, opacities, sh_dc, sh_rest = _make_gaussian_arrays(n, rest_count)
    path = tmp_path / "gauss_layout.ply"
    save_gaussian_ply(
        str(path),
        means=means, scales=scales, rotations=rotations,
        opacities=opacities, sh_dc=sh_dc, sh_rest=sh_rest,
    )

    v = PlyData.read(str(path))["vertex"]
    names = list(v.data.dtype.names)
    assert {"nx", "ny", "nz"}.issubset(names)
    assert np.all(v["nx"] == 0.0) and np.all(v["nz"] == 0.0)
    # f_rest_{ch·15 + coeff} == sh_rest[:, coeff, ch]
    for ch in range(3):
        for coeff in (0, 7, 14):
            field = f"f_rest_{ch * rest_count + coeff}"
            assert np.allclose(v[field], sh_rest[:, coeff, ch], atol=1e-6), field


def test_load_gaussian_ply_missing_vertex_element_raises(cpu_ctx, tmp_path):
    """``load_gaussian_ply`` mirrors ``load_lidar_points`` on the missing-vertex guard."""
    path = tmp_path / "no_vertex_gauss.ply"
    other = np.zeros(3, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    PlyData([PlyElement.describe(other, "not_vertex")]).write(str(path))
    with pytest.raises(ValueError, match="no 'vertex' element"):
        load_gaussian_ply(str(path), ctx=cpu_ctx)


def test_save_gaussian_ply_accepts_1d_opacity(cpu_ctx, tmp_path):
    """``save_gaussian_ply`` accepts both (N,) and (N, 1) for opacity."""
    n = 4
    means, scales, rotations, _, sh_dc, sh_rest = _make_gaussian_arrays(n)
    opacities_1d = np.linspace(0.2, 0.8, n, dtype=np.float32)   # (N,) form
    path = tmp_path / "gauss_1d_opa.ply"
    save_gaussian_ply(
        str(path),
        means=means, scales=scales, rotations=rotations,
        opacities=opacities_1d, sh_dc=sh_dc, sh_rest=sh_rest,
    )
    loaded = load_gaussian_ply(str(path), ctx=cpu_ctx)
    # On load, opacities is always (N, 1)
    assert loaded["opacities"].shape == (n, 1)
    assert torch.allclose(loaded["opacities"].squeeze(-1), torch.from_numpy(opacities_1d), atol=1e-6)
