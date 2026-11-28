"""The LiDAR cloud's two jobs in the pipeline.

1. **Initialization** — voxel-downsample the aggregated cloud and drop what no
   training camera sees, so the surviving points can seed the Gaussians.
2. **Depth supervision** — project the cloud into each camera to build the per-frame
   depth targets the Street Gaussians depth loss matches (Yan et al. 2024 §4.3).

Both operate on plain numpy: the aggregated cloud is ~31 M points and does not
belong on the GPU. Points must be given in the SAME frame as the cameras.
"""
from __future__ import annotations

import numpy as np
import torch

from micro_splatting.constants import EPS_DEPTH
from micro_splatting.data.camera import Camera
from micro_splatting.utils.device_context import DeviceContext

# ── Street Gaussians (Yan et al. 2024, Initialization): published voxel size
VOXEL_SIZE: float = 0.15


def voxel_downsample(
    points: np.ndarray,
    colors: np.ndarray | None = None,
    voxel_size: float = VOXEL_SIZE,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Collapse the cloud to one point per occupied voxel (Street Gaussians, init).

    Evens out the wildly uneven sweep density — dense rings near the car, sparse far
    walls — before the Gaussians are seeded from it. ``floor`` (not a cast) keeps
    −0.01 and +0.01 in different voxels rather than merging them across the origin.

    points:      (N, 3) float32 — the cloud
    colors:      (N, 3) float32 in [0, 1] — per-point RGB, or None
    voxel_size:  cell edge in meters

    Returns:
      points:  (M, 3) float32 — per-voxel centroids
      colors:  (M, 3) float32 — per-voxel mean colour, or None
    """
    if points.shape[0] == 0:
        return points, colors
    keys = np.floor(points / float(voxel_size)).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    n_voxels = counts.shape[0]

    sums = np.zeros((n_voxels, 3), dtype=np.float64)
    np.add.at(sums, inverse, points.astype(np.float64))
    pts_ds = (sums / counts[:, None]).astype(np.float32)

    cols_ds = None
    if colors is not None:
        csums = np.zeros((n_voxels, colors.shape[1]), dtype=np.float64)
        np.add.at(csums, inverse, colors.astype(np.float64))
        cols_ds = (csums / counts[:, None]).astype(np.float32)
    return pts_ds, cols_ds


def visible_points_mask(points: np.ndarray, cameras: list[Camera]) -> np.ndarray:
    """Points visible to at least one training camera (Street Gaussians, init).

    The paper drops "points which are invisible to the training cameras" — they
    would seed Gaussians that no view can ever supervise.

    points:   (N, 3) float32 — points in the cameras' frame
    cameras:  the training cameras

    Returns: (N,) bool — True where at least one camera sees the point
    """
    mask = np.zeros(points.shape[0], dtype=bool)
    for cam in cameras:
        u, v, z = project_cloud(points, cam)
        mask |= cam.in_frustum_numpy(u, v, z)
    return mask


def project_cloud(points: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray,
                                                            np.ndarray]:
    """Project a cloud with the camera that actually took the picture.

    THE dispatch, in one place. A Waymo camera has a pose per COLUMN, and any path that
    quietly falls back to the single nominal pose is describing a different camera from the
    one the renderer uses. This lives in one function because it was duplicated once and
    the copies drifted: the depth target got the rolling-shutter model while the
    initialization's visibility filter kept the global-shutter one, which put 597 of the
    first frame's 148 141 static points — 3.5 % of the visible set — on the wrong side of
    the frustum test, and so seeded (or failed to seed) Gaussians accordingly.

    points:  (N, 3) float — cloud in the camera's frame of reference
    cam:     the camera

    Returns: (u, v, z) — each (N,) float64
    """
    if cam.is_rolling_shutter:
        return _project_rolling_shutter(points, cam)
    return cam.project_numpy(points)


def lidar_depth_maps(
    points: np.ndarray,
    cameras: list[Camera],
    ctx: DeviceContext,
) -> list[torch.Tensor]:
    """Per-camera LiDAR depth targets from ONE shared cloud.

    Projects the cloud into each camera and keeps the NEAREST return per pixel
    (z-buffer), which mirrors what the camera sees: occluded geometry lands on the
    same pixel but farther away and loses.

    Prefer ``lidar_depth_maps_per_frame`` for training. Feeding every camera the same
    aggregated cloud is a deviation from Street Gaussians (they project each frame's
    own sweep) and it puts geometry into a frame's target that the frame never
    observed. This entry point survives for the diagnostic notebooks, which want to
    project one cloud from an arbitrary viewpoint.

    points:   (N, 3) float32 — the cloud, in the SAME frame as the cameras
    cameras:  the cameras to build targets for
    ctx:      device/dtype the maps are built on

    Returns: list of (1, H, W) float32 — depth in meters, 0 where unsupervised
    """
    return [_project_depth(points, cam, ctx) for cam in cameras]


def lidar_depth_maps_per_frame(
    sweep_points: list[np.ndarray],
    cameras: list[Camera],
    ctx: DeviceContext,
) -> list[torch.Tensor]:
    """Per-camera LiDAR depth targets, each from its OWN frame's sweep (Street
    Gaussians §4.3).

    ``sweep_points[i]`` must be the sweep captured at ``cameras[i]``'s frame. That
    pairing is the whole content of this function: a camera is then supervised only by
    geometry that existed, where it existed, at the moment the shutter opened. An
    aggregated cloud instead hands each frame every other frame's returns — including
    cars that had since driven off — and no amount of trimming in the loss puts that
    back together.

    sweep_points:  per-frame (N_i, 3) float32 clouds, in the SAME frame as the cameras
    cameras:       the cameras to build targets for, parallel to ``sweep_points``
    ctx:           device/dtype the maps are built on

    Returns: list of (1, H, W) float32 — depth in meters, 0 where unsupervised
    """
    if len(sweep_points) != len(cameras):
        raise ValueError(
            f"{len(sweep_points)} sweeps for {len(cameras)} cameras — each camera must "
            f"be paired with the sweep from its own frame"
        )
    return [_project_depth(pts, cam, ctx)
            for pts, cam in zip(sweep_points, cameras, strict=True)]


def _project_depth(points: np.ndarray, cam: Camera, ctx: DeviceContext) -> torch.Tensor:
    """Nearest-return-per-pixel depth map of one cloud in one camera.

    The projection goes through the camera the picture was actually taken with — which,
    on Waymo, has a pose per COLUMN. Using a single pose here while the renderer uses the
    per-column model would reintroduce the very mismatch the rolling-shutter work exists
    to remove, only now between the depth target and the image instead of between the
    image and the render.

    points:  (N, 3) float32 — cloud in the camera's frame of reference
    cam:     the camera
    ctx:     device/dtype the map is built on

    Returns: (1, H, W) float32 — depth in meters, 0 where unsupervised
    """
    u, v, z = project_cloud(points, cam)
    ok = cam.in_frustum_numpy(u, v, z)
    px = np.round(u[ok]).astype(np.int64)
    py = np.round(v[ok]).astype(np.int64)
    flat = py * cam.width + px

    depth = np.full(cam.height * cam.width, np.inf, dtype=np.float64)
    np.minimum.at(depth, flat, z[ok])
    depth[~np.isfinite(depth)] = 0.0

    return torch.tensor(depth.reshape(1, cam.height, cam.width),
                        dtype=ctx.dtype, device=ctx.device)


def _project_rolling_shutter(
    points: np.ndarray, cam: Camera, chunk: int = 1_000_000
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project a cloud through the per-column camera poses.

    Runs the torch model — the same one the rasterizer uses, so the depth target and the
    render cannot disagree about what camera took the picture. Chunked, because the
    diagnostic path hands this a 31 M-point cloud.

    points:  (N, 3) — cloud in the camera's frame of reference
    cam:     a rolling-shutter camera
    chunk:   points per batch

    Returns: (u, v, z) — each (N,) float64
    """
    if points.shape[0] == 0:
        # np.concatenate refuses an empty list; an empty sweep is a valid (if sad)
        # input and must project to an empty result, not a traceback.
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    us, vs, zs = [], [], []
    with torch.no_grad():
        for start in range(0, points.shape[0], chunk):
            P = torch.as_tensor(points[start:start + chunk],
                                device=cam.ctx.device, dtype=cam.ctx.dtype)
            p_cam, _, _ = cam.screen_space(P)
            z = p_cam[:, 2]
            z_safe = z.clamp(min=EPS_DEPTH)
            u = cam.fx * (p_cam[:, 0] / z_safe) + cam.cx
            v = cam.fy * (p_cam[:, 1] / z_safe) + cam.cy
            # .cpu() BEFORE .double(): MPS has no float64, and the z-buffer scatter below
            # wants the same float64 the global-shutter path produces.
            us.append(u.cpu().double().numpy())
            vs.append(v.cpu().double().numpy())
            zs.append(z.cpu().double().numpy())

    return np.concatenate(us), np.concatenate(vs), np.concatenate(zs)
