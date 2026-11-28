"""Where every file in a processed dataset lives.

Path templates, in one place, because both the writer and the reader need them and a
disagreement between the two shows up as a FileNotFoundError halfway through a run —
or, worse, as a silently skipped frame.
"""
from __future__ import annotations

import os

IMAGES_DIR     = "images"
MASKS_DIR      = "masks"
LIDAR_DIR      = "lidar"
TRANSFORMS     = "transforms.json"

# Diagnostic aggregates. The training path reads per-frame sweeps; these exist for the
# viewer notebooks and for eyeballing the effect of the dynamic mask.
PLY_FULL       = "LiDAR_full.ply"      # every point, dynamic included
PLY_STATIC     = "LiDAR_static.ply"    # dynamic points removed
PLY_SPARSE     = "LiDAR_sparse.ply"    # static, subsampled

# Mask polarity. Stated once, as a constant, because "255 = keep" and "255 = mask out"
# are equally plausible conventions and picking the wrong one inverts the training set
# without raising anything.
MASK_VALID    = 255   # a pixel the model is supposed to explain
MASK_EXCLUDED = 0     # a moving object, or outside the rectified image


def image_path(camera: str, frame_index: int) -> str:
    """Relative path of one camera image."""
    return f"{IMAGES_DIR}/{camera.lower()}/frame_{frame_index:04d}.png"


def mask_path(camera: str, frame_index: int) -> str:
    """Relative path of one exclusion mask."""
    return f"{MASKS_DIR}/{camera.lower()}/frame_{frame_index:04d}.png"


def sweep_path(frame_index: int) -> str:
    """Relative path of one frame's LiDAR sweep."""
    return f"{LIDAR_DIR}/frame_{frame_index:04d}.npz"


def transforms_path(root: str) -> str:
    """Absolute path of the dataset index."""
    return os.path.join(root, TRANSFORMS)
