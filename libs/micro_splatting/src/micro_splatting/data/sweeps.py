"""Per-frame LiDAR sweeps.

The format, its reader and its writer live in `waymo_scene.sweeps` — the same module the
extractor writes them with, so the two sides cannot disagree about the keys, the dtypes
or the meaning of the `dynamic` flag. This module exists only to keep the import path
where the rest of micro_splatting expects it.

See `waymo_scene.sweeps` for why the unit of storage is the sweep and not an aggregate:
in short, aggregating every frame and colouring from every camera puts held-out RGB into
the initial Gaussian colours, and no metric will tell you.
"""
from __future__ import annotations

from waymo_scene.sweeps import Sweep, aggregate, read_sweep, read_sweeps, write_sweep

__all__ = ["Sweep", "aggregate", "load_sweep", "load_sweeps", "write_sweep"]

# micro_splatting says "load"; waymo_scene, which also writes, says "read". Same call.
load_sweep = read_sweep
load_sweeps = read_sweeps
