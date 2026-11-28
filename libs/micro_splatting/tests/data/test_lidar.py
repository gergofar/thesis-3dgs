"""LiDAR initialization and depth supervision (Street Gaussians §4.3, init).

The `cam` fixture sits 5 m behind the origin looking down +Z (64×48, fx=fy=50).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from micro_splatting.data.camera import Camera
from micro_splatting.data.lidar import (
    lidar_depth_maps,
    lidar_depth_maps_per_frame,
    visible_points_mask,
    voxel_downsample,
)



def test_voxel_downsample_merges_within_and_keeps_across_voxels():
    pts = np.array([[0.01, 0.01, 0.01],
                    [0.05, 0.05, 0.05],     # same 0.15 m voxel as the first
                    [1.00, 1.00, 1.00]])    # far-away voxel
    cols = np.array([[0.0, 0.0, 0.0],
                     [1.0, 1.0, 1.0],
                     [0.4, 0.4, 0.4]])
    pts_ds, cols_ds = voxel_downsample(pts, cols, voxel_size=0.15)
    assert pts_ds.shape == (2, 3)
    # np.unique sorts keys, so voxel (0,0,0) precedes (6,6,6)
    assert np.allclose(pts_ds[0], [0.03, 0.03, 0.03])   # centroid
    assert np.allclose(cols_ds[0], [0.5, 0.5, 0.5])     # mean color
    assert np.allclose(pts_ds[1], [1.0, 1.0, 1.0])


def test_voxel_downsample_floor_separates_negative_side():
    """floor() must put −0.01 and +0.01 into DIFFERENT voxels (a cast toward
    zero would merge them across the origin)."""
    pts = np.array([[-0.01, 0.0, 0.0], [0.01, 0.0, 0.0]])
    pts_ds, _ = voxel_downsample(pts, None, voxel_size=0.15)
    assert pts_ds.shape == (2, 3)


def test_voxel_downsample_without_colors():
    pts_ds, cols_ds = voxel_downsample(np.random.default_rng(0).random((10, 3)), None)
    assert cols_ds is None
    assert pts_ds.shape[1] == 3


def test_visible_points_mask_frustum(cpu_ctx, cam):
    pts = np.array([
        [0.0, 0.0,   0.0],    # center of view, z_cam = 5   → visible
        [0.0, 0.0, -20.0],    # behind the camera, z_cam = −15 → invisible
        [100.0, 0.0, 0.0],    # projects ~1000 px off-canvas → invisible
    ])
    mask = visible_points_mask(pts, [cam])
    assert mask.tolist() == [True, False, False]


def test_visible_points_mask_union_over_cameras(cpu_ctx, cam):
    """A point invisible to camera A but visible to camera B must be kept."""
    w2c_back = torch.eye(4)
    w2c_back[2, 3] = 25.0                      # second camera 25 m behind origin
    cam_b = Camera(width=64, height=48, fx=50.0, fy=50.0, cx=32.0, cy=24.0,
                   world_to_camera_matrix=w2c_back, ctx=cpu_ctx)
    pts = np.array([[0.0, 0.0, -20.0]])       # behind cam (z_cam=−15), in front of cam_b (z=5)
    assert visible_points_mask(pts, [cam]).tolist() == [False]
    assert visible_points_mask(pts, [cam, cam_b]).tolist() == [True]


def test_lidar_depth_maps_zbuffer_keeps_nearest(cpu_ctx, cam):
    pts = np.array([
        [0.0, 0.0,  0.0],    # z_cam = 5, pixel (32, 24)
        [0.0, 0.0, -2.0],    # z_cam = 3, SAME pixel — must win the z-buffer
        [0.5, 0.0,  0.0],    # z_cam = 5, pixel (37, 24)
        [0.0, 0.0, -20.0],   # behind the camera — dropped
    ])
    (depth,) = lidar_depth_maps(pts, [cam], cpu_ctx)
    assert depth.shape == (1, 48, 64)
    assert depth[0, 24, 32].item() == pytest.approx(3.0, abs=1e-5)
    assert depth[0, 24, 37].item() == pytest.approx(5.0, abs=1e-5)
    assert depth[0, 0, 0].item() == 0.0                     # no LiDAR → 0
    assert (depth >= 0).all()


def test_lidar_depth_maps_one_map_per_camera(cpu_ctx, cam):
    pts = np.random.default_rng(0).random((50, 3))
    maps = lidar_depth_maps(pts, [cam, cam, cam], cpu_ctx)
    assert len(maps) == 3


def test_per_frame_depth_maps_supervise_each_camera_from_its_own_sweep(cpu_ctx, cam):
    """Each camera must see only what its own frame observed.

    The two sweeps here put a return on the SAME pixel at different depths — as a car
    that moved between the frames would. Aggregating the sweeps hands both cameras the
    nearer return, so the frame that saw the far surface is now supervised toward a
    car that was not there yet. Per-frame pairing keeps each camera honest.
    """
    sweep_a = np.array([[0.0, 0.0, 0.0]])     # z_cam = 5 at pixel (32, 24)
    sweep_b = np.array([[0.0, 0.0, -2.0]])    # z_cam = 3 at the same pixel

    per_frame = lidar_depth_maps_per_frame([sweep_a, sweep_b], [cam, cam], cpu_ctx)
    assert per_frame[0][0, 24, 32].item() == pytest.approx(5.0, abs=1e-5)
    assert per_frame[1][0, 24, 32].item() == pytest.approx(3.0, abs=1e-5)

    # The aggregated path collapses them: both frames get the nearest return.
    aggregated = lidar_depth_maps(np.vstack([sweep_a, sweep_b]), [cam, cam], cpu_ctx)
    assert aggregated[0][0, 24, 32].item() == pytest.approx(3.0, abs=1e-5)
    assert aggregated[1][0, 24, 32].item() == pytest.approx(3.0, abs=1e-5)


def test_per_frame_depth_maps_require_one_sweep_per_camera(cpu_ctx, cam):
    """A silent zip() truncation would misalign every sweep with a camera from another
    frame — the same failure the per-frame targets exist to prevent."""
    with pytest.raises(ValueError, match="own frame"):
        lidar_depth_maps_per_frame([np.zeros((1, 3))], [cam, cam], cpu_ctx)

