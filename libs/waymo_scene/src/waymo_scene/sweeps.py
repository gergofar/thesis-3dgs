"""Per-frame LiDAR sweeps: the format, its writer and its reader, side by side.

The unit of storage is the sweep — one frame's own returns, coloured from that frame's
own cameras — and never an aggregate over the segment. That is not a storage
preference, it is what makes a train/test split possible at all:

  * aggregating every frame's returns and colouring them from every frame's images puts
    RGB sampled from HELD-OUT pictures into the initial Gaussian colours. The test set
    reaches the model through the point colours, and no metric will tell you;
  * and a depth target built from that aggregate hands each frame geometry it never
    observed — including cars that were somewhere else at the time.

Store sweeps, let the caller choose which frames to merge, and both problems become
impossible rather than merely unlikely.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from waymo_scene.layout import LIDAR_DIR, sweep_path

# The npz keys. Named here so the writer and the reader cannot drift apart: a rename on
# one side alone would not fail to import, it would fail to find a key at runtime — in
# the extractor's case, several minutes into a Docker run.
KEY_POINTS   = "points"
KEY_COLORS   = "colors"
KEY_DYNAMIC  = "dynamic"
KEY_COLOURED = "coloured"


@dataclass
class Sweep:
    """One frame's LiDAR return, in world coordinates.

    points:    (N, 3) float32 — world-space XYZ
    colors:    (N, 3) float32 in [0, 1] — RGB sampled from THIS frame's cameras
    dynamic:   (N,) bool — True on returns inside a moving object's box
    coloured:  (N,) bool — True where the colour came from a real camera projection,
               rather than the neutral-grey placeholder
    """

    points: np.ndarray
    colors: np.ndarray
    dynamic: np.ndarray
    coloured: np.ndarray

    def __len__(self) -> int:
        return int(self.points.shape[0])

    def static(self) -> "Sweep":
        """This sweep with the moving-object returns dropped (a copy, not a view)."""
        keep = ~self.dynamic
        return Sweep(self.points[keep].copy(), self.colors[keep].copy(),
                     self.dynamic[keep].copy(), self.coloured[keep].copy())


def write_sweep(
    root: str,
    frame_index: int,
    points: np.ndarray,
    colors: np.ndarray,
    dynamic: np.ndarray,
    coloured: np.ndarray,
) -> str:
    """Write one frame's sweep.

    root:         dataset directory
    frame_index:  which frame
    points:       (N, 3) — world-space XYZ
    colors:       (N, 3) uint8 — RGB, 0–255 on disk
    dynamic:      (N,) bool
    coloured:     (N,) bool

    Returns: str — the path written
    """
    n = points.shape[0]
    for name, arr, shape in [
        ("colors", colors, (n, 3)), ("dynamic", dynamic, (n,)), ("coloured", coloured, (n,)),
    ]:
        if arr.shape != shape:
            raise ValueError(f"{name} has shape {arr.shape}, expected {shape} for {n} points")

    os.makedirs(os.path.join(root, LIDAR_DIR), exist_ok=True)
    path = os.path.join(root, sweep_path(frame_index))
    np.savez_compressed(
        path,
        **{
            KEY_POINTS:   points.astype(np.float32),
            KEY_COLORS:   colors.astype(np.uint8),
            KEY_DYNAMIC:  dynamic.astype(bool),
            KEY_COLOURED: coloured.astype(bool),
        },
    )
    return path


def read_sweep(root: str, frame_index: int, drop_dynamic: bool = True) -> Sweep:
    """Read one frame's sweep.

    root:          dataset directory
    frame_index:   which frame
    drop_dynamic:  remove returns that fell inside a moving object's box

    Returns: Sweep — colours scaled to [0, 1]
    """
    path = os.path.join(root, sweep_path(frame_index))
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. This dataset predates per-frame sweeps — re-run the "
            f"extractor. The aggregated LiDAR_full.ply cannot stand in for them: it is "
            f"what leaked held-out colour into the model."
        )
    with np.load(path) as z:
        sweep = Sweep(
            points=z[KEY_POINTS].astype(np.float32),
            colors=z[KEY_COLORS].astype(np.float32) / 255.0,
            dynamic=z[KEY_DYNAMIC].astype(bool),
            coloured=z[KEY_COLOURED].astype(bool),
        )
    return sweep.static() if drop_dynamic else sweep


def read_sweeps(root: str, frame_indices: list[int], drop_dynamic: bool = True) -> list[Sweep]:
    """Read several frames' sweeps, in the order given."""
    return [read_sweep(root, i, drop_dynamic) for i in frame_indices]


def aggregate(sweeps: list[Sweep], coloured_only: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Merge sweeps into one cloud, for Gaussian initialization.

    Pass ONLY the training frames' sweeps. Every point's colour then comes from an image
    the model is allowed to see, which is what makes a held-out evaluation held out.

    sweeps:         the sweeps to merge
    coloured_only:  drop points no camera saw. Their colour is the neutral-grey
                    placeholder, and seeding a Gaussian with a colour that was never
                    observed just hands the optimizer a lie to unlearn.

    Returns:
      points:  (N, 3) float32 — world-space XYZ
      colors:  (N, 3) float32 in [0, 1]
    """
    if not sweeps:
        raise ValueError("aggregate() needs at least one sweep")

    pts = np.concatenate([s.points for s in sweeps])
    col = np.concatenate([s.colors for s in sweeps])
    if coloured_only:
        seen = np.concatenate([s.coloured for s in sweeps])
        pts, col = pts[seen], col[seen]
    return pts, col
