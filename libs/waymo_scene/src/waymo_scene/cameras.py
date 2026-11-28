"""The Waymo camera model: intrinsics, distortion, and the rectification that removes it.

The renderer is an ideal pinhole. Waymo's cameras are not — and on the FRONT camera the
gap is not a rounding error. Measured on segment 10625026498155904401 (k1 = 0.032,
k2 = −0.321):

    image centre (inner 20 %)     max  0.16 px
    whole image, 1920×1280        p95 10.4 px,  max 29.2 px
    whole image, 480×320 (train)  p95  2.6 px,  max  7.3 px

The centre is fine. The periphery — where the kerb, the road edge and the buildings are
— is off by up to 7 pixels at training resolution.

That mismatch is worse than it sounds, because of WHO disagrees with whom. The renderer
and the LiDAR projection both assume an ideal pinhole, so they agree with each other;
it is the IMAGES that are distorted. So the photometric loss spends the whole run
dragging Gaussians away from where the LiDAR says they are, at the edges of every frame
— corrupting the geometry, and with it the depth metric that is supposed to be the
independent check on the geometry.

The fix does not need a distorted rasterizer. Rectify the images onto the SAME intrinsic
matrix, and image, LiDAR, renderer and object mask all speak the same camera model. What
the model then reconstructs is a real pinhole scene rather than a compromise between two
conventions.

Two things this module exists to keep straight:

  * LiDAR colouring must read the RAW image. Waymo's `camera_projections` are pixel
    coordinates in the DISTORTED frame, so they index the raw pixels. Colour first,
    rectify second — the reverse silently samples the wrong pixels at the periphery.
  * Rectification leaves pixels with no source, at the edges. Those are not black
    scenery; they are absence of data, and they belong in the exclusion mask.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """One Waymo camera's calibration.

    fx, fy, cx, cy:  pinhole intrinsics, pixels
    width, height:   image size
    k1, k2, p1, p2, k3:  OpenCV distortion coefficients. Zero once rectified.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    @property
    def K(self) -> np.ndarray:
        """(3, 3) — the intrinsic matrix."""
        return np.array([
            [self.fx, 0.0,     self.cx],
            [0.0,     self.fy, self.cy],
            [0.0,     0.0,     1.0],
        ], dtype=np.float64)

    @property
    def D(self) -> np.ndarray:
        """(5,) — the distortion coefficients, in OpenCV's order."""
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=np.float64)

    @property
    def is_distorted(self) -> bool:
        return bool(np.any(self.D != 0.0))

    def rectified(self) -> "CameraModel":
        """The same camera with the distortion removed — what `rectify` produces.

        The intrinsics are UNCHANGED: rectifying onto the same K means the poses, the
        LiDAR projection and the renderer all keep working with the numbers already in
        transforms.json. The cost is a rim of pixels with no source, which `rectify`
        reports as a validity mask rather than silently filling with black.
        """
        return CameraModel(self.fx, self.fy, self.cx, self.cy, self.width, self.height)


def undistort_maps(cam: CameraModel) -> tuple[np.ndarray, np.ndarray]:
    """The remap tables that take a distorted image to a pinhole one.

    cam:  the distorted camera

    Returns: (map_x, map_y) for cv2.remap
    """
    return cv2.initUndistortRectifyMap(
        cam.K, cam.D, R=np.eye(3), newCameraMatrix=cam.K,
        size=(cam.width, cam.height), m1type=cv2.CV_32FC1,
    )


def rectify(image: np.ndarray, maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Remap one image onto the ideal pinhole model.

    BORDER_CONSTANT, not BORDER_REPLICATE: a pixel with no source is missing data, and
    smearing the edge pixel across it would invent scenery for the photometric loss to
    reproduce. `validity_mask` marks the same region for exclusion.

    image:  (H, W[, C]) — the raw, distorted image
    maps:   from `undistort_maps`

    Returns: the rectified image, same shape
    """
    return cv2.remap(image, maps[0], maps[1], interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def validity_mask(cam: CameraModel, maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Which rectified pixels actually came from somewhere.

    Rectification pulls each output pixel from a source location that, near the border,
    can lie outside the input image. Those outputs are not black scenery — they are
    absence of data, and supervising on them would ask the Gaussians to reconstruct the
    edge of a JPEG.

    cam:   the distorted camera
    maps:  from `undistort_maps`

    Returns: (H, W) bool — True where the pixel has a source
    """
    map_x, map_y = maps
    # The tolerance is not cosmetic: on an already-pinhole camera the remap table is the
    # identity, and float32 renders pixel 0 as -6.7e-16. A strict `>= 0` would then mark
    # the entire first row and column as having no source, and the mask would eat a rim
    # of every image in a dataset that needed no rectification at all.
    eps = 1e-3
    return (
        (map_x >= -eps) & (map_x <= cam.width - 1 + eps)
        & (map_y >= -eps) & (map_y <= cam.height - 1 + eps)
    )


def distorted_to_rectified(px: np.ndarray, py: np.ndarray,
                           cam: CameraModel) -> tuple[np.ndarray, np.ndarray]:
    """Where a RAW-image pixel lands on the rectified canvas.

    The inverse direction from `undistort_maps` (whose tables go rectified→raw, as
    cv2.remap wants them). It exists for one job: Waymo's `camera_projections` index the
    DISTORTED image, but the exclusion masks live in RECTIFIED space — so checking
    whether a LiDAR point's colour sample comes from a masked pixel means carrying the
    sample's coordinates across the two models.

    px, py:  (N,) float — pixel coordinates in the distorted image
    cam:     the distorted camera

    Returns: (rx, ry) — (N,) float64 each, on the rectified canvas (may land outside it)
    """
    if len(px) == 0:
        return np.zeros(0), np.zeros(0)
    pts = np.stack([px, py], axis=-1).astype(np.float64).reshape(-1, 1, 2)
    out = cv2.undistortPoints(pts, cam.K, cam.D, P=cam.K).reshape(-1, 2)
    return out[:, 0], out[:, 1]


def reprojection_error(cam: CameraModel) -> np.ndarray:
    """Per-pixel distance between where the true camera puts a point and where an ideal
    pinhole puts it.

    This is the measurement that decides whether rectification is worth its cost, and it
    is cheap enough that there is no excuse for guessing instead — which is exactly what
    happened before it existed.

    cam:  the camera to measure

    Returns: (H, W) float64 — displacement in pixels
    """
    u, v = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
    x = (u - cam.cx) / cam.fx
    y = (v - cam.cy) / cam.fy

    r2     = x ** 2 + y ** 2
    radial = 1 + cam.k1 * r2 + cam.k2 * r2 ** 2 + cam.k3 * r2 ** 3
    xd = x * radial + 2 * cam.p1 * x * y + cam.p2 * (r2 + 2 * x ** 2)
    yd = y * radial + cam.p1 * (r2 + 2 * y ** 2) + 2 * cam.p2 * x * y

    return np.hypot((xd - x) * cam.fx, (yd - y) * cam.fy)


def project(points_vehicle: np.ndarray, cam_to_vehicle: np.ndarray, cam: CameraModel) -> np.ndarray:
    """Project vehicle-frame points into a Waymo camera, as an ideal pinhole.

    Waymo's camera frame puts X along the optical axis, Y to the LEFT and Z UP — not
    OpenCV's Z-forward — so the image coordinates are u = fx·(−y/x) + cx and
    v = fy·(−z/x) + cy. Using OpenCV's convention here would mirror the result and look
    entirely plausible while doing so.

    Ideal pinhole, with no distortion applied: the images this is used against are
    rectified, so this IS their camera model.

    points_vehicle:  (N, 3) — vehicle-frame XYZ
    cam_to_vehicle:  (4, 4) — the camera's extrinsic
    cam:             the camera

    Returns: (M, 2) — pixels of the points IN FRONT of the camera (M ≤ N)
    """
    pts = np.asarray(points_vehicle, dtype=np.float64)
    hom = np.hstack([pts, np.ones((pts.shape[0], 1))])
    p_cam = (np.linalg.inv(np.asarray(cam_to_vehicle, dtype=np.float64)) @ hom.T).T[:, :3]

    front = p_cam[:, 0] > 1e-3
    p_cam = p_cam[front]
    if p_cam.shape[0] == 0:
        return np.empty((0, 2))

    u = cam.fx * (-p_cam[:, 1] / p_cam[:, 0]) + cam.cx
    v = cam.fy * (-p_cam[:, 2] / p_cam[:, 0]) + cam.cy
    return np.stack([u, v], axis=1)
