"""Coloured point clouds on disk: the writer and the reader, side by side.

Only the diagnostic aggregates go through here — the training path reads per-frame
sweeps. These exist so the viewer notebooks keep working and so the effect of the
dynamic mask can be seen with your own eyes.

The 0–255 vs 0–1 boundary is the whole reason this is one module: PLY stores colours as
uint8, everything upstream wants them in [0, 1], and a loader that forgot to divide once
fed RGB values of 255 into an SH conversion that expected 1.0.
"""
from __future__ import annotations

import os

import numpy as np
from plyfile import PlyData, PlyElement


def write_colored_ply(path: str, points: np.ndarray, colors: np.ndarray) -> None:
    """Write a coloured point cloud.

    path:    destination .ply
    points:  (N, 3) float — world-space XYZ
    colors:  (N, 3) uint8 — RGB, 0–255

    Returns: None
    """
    if points.shape[0] != colors.shape[0]:
        raise ValueError(f"{points.shape[0]} points but {colors.shape[0]} colours")

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)

    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    vertices = np.rec.fromarrays(
        [points[:, 0], points[:, 1], points[:, 2],
         colors[:, 0], colors[:, 1], colors[:, 2]],
        names='x, y, z, red, green, blue',
        formats='f4, f4, f4, u1, u1, u1',
    )
    PlyData([PlyElement.describe(vertices, 'vertex')]).write(path)


def read_colored_ply(path: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Read a coloured point cloud.

    path:  the .ply file

    Returns:
      points:  (N, 3) float32 — world-space XYZ
      colors:  (N, 3) float32 in [0, 1], or None when the file carries no colour
    """
    plydata = PlyData.read(path)
    if "vertex" not in plydata:
        raise ValueError(f"{path}: PLY has no 'vertex' element")
    v = plydata["vertex"]

    for col in ("x", "y", "z"):
        if col not in v.data.dtype.names:
            raise ValueError(f"{path}: vertex element is missing required column '{col}'")

    points = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)

    if not {"red", "green", "blue"}.issubset(v.data.dtype.names):
        return points, None

    rgb = np.column_stack([v["red"], v["green"], v["blue"]])
    # uint8 on disk, [0, 1] in memory — every consumer wants the latter, and the one
    # loader that skipped this step handed 255.0 to an SH conversion expecting 1.0.
    if np.issubdtype(rgb.dtype, np.integer):
        rgb = rgb.astype(np.float32) / 255.0
    return points, rgb.astype(np.float32)
