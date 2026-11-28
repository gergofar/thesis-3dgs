from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from micro_splatting.constants import EPS_DEPTH, NEAR_PLANE
from micro_splatting.data.rolling_shutter import FIXED_POINT_ITERS, RollingShutterModel
from micro_splatting.utils.device_context import DeviceContext


@dataclass
class Camera:
    """Pinhole camera in the OpenCV convention (Z = optical, X = right, Y = down).

    Optionally a ROLLING-SHUTTER camera. A Waymo sensor is read out column by column over
    ~45 ms, during which the car covers ~0.6 m — so a real image does not have "a" pose,
    it has one per column. With ``rolling_shutter`` set, ``world_to_camera_matrix`` is
    only the nominal (mid-readout) pose, kept for the scene centre, the extent and the
    culling; the actual projection goes through the per-column model.

    width, height:           image size in pixels
    fx, fy, cx, cy:          intrinsics in pixels
    world_to_camera_matrix:  (4, 4) float32 — world → camera at the nominal pose
    ctx:                     device/dtype the matrix is held on
    rolling_shutter:         per-column poses, or None for a global-shutter camera
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    world_to_camera_matrix: torch.Tensor
    ctx: DeviceContext
    rolling_shutter: RollingShutterModel | None = None

    def __post_init__(self) -> None:
        """Move the extrinsics onto the context device."""
        if self.world_to_camera_matrix.device != self.ctx.device:
            self.world_to_camera_matrix = self.world_to_camera_matrix.to(
                device=self.ctx.device
            )

    @property
    def is_rolling_shutter(self) -> bool:
        return (self.rolling_shutter is not None
                and not self.rolling_shutter.is_global_shutter)

    def screen_space(
        self, points_world: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Camera-space means, the rotation each was projected through, AND the eye.

        For a global-shutter camera these are the ordinary transform, one shared 3×3 and
        one camera centre. For a rolling-shutter camera all three are per-point: the pose
        that took the picture depends on the column the point lands in, and the column
        depends on the pose.

        That circularity is solved by unrolling `FIXED_POINT_ITERS` passes — unrolled, not
        detached, so autograd carries the gradient through the readout time as well. Two
        passes converge because a column's worth of ego motion moves a point by far less
        than a column.

        The eye comes back with them because the SH colour is a function of the direction a
        Gaussian is SEEN FROM, and under a rolling shutter that direction is per-Gaussian
        too. Returning it here rather than recomputing it in the renderer keeps it on the
        same `dt` the mean and the rotation were built from — three quantities from one
        solve, which is the only way they cannot disagree.

        points_world:  (N, 3) — scene-local XYZ (the "world" the renderer works in)

        Returns:
          points_cam:  (N, 3) — camera-space XYZ
          rotation:    (3, 3) or (N, 3, 3) — the world→camera rotation Σ₂D projects through
          eye:         (3,) or (N, 3) — the camera centre each point was seen from
        """
        if not self.is_rolling_shutter:
            return (self.world_to_camera(points_world),
                    self.world_to_camera_matrix[:3, :3].to(dtype=points_world.dtype),
                    self.position.to(dtype=points_world.dtype))

        rs = self.rolling_shutter
        dt = points_world.new_full((points_world.shape[0],), rs.dt_trigger)

        for _ in range(FIXED_POINT_ITERS):
            p_cam = rs.world_to_camera(points_world, dt)
            z     = p_cam[:, 2].clamp(min=EPS_DEPTH)
            u     = self.fx * (p_cam[:, 0] / z) + self.cx
            v     = self.fy * (p_cam[:, 1] / z) + self.cy
            dt    = rs.dt_for_pixel(u, v, self.width, self.height)

        eye = rs.camera_center(dt, self.position.to(dtype=points_world.dtype))
        return rs.world_to_camera(points_world, dt), rs.rotation(dt), eye

    @property
    def position(self) -> torch.Tensor:
        """Camera centre in world coordinates.

        Returns: (3,) float32 — −Rᵀt
        """
        R = self.world_to_camera_matrix[:3, :3]
        t = self.world_to_camera_matrix[:3, 3]
        return -(R.T @ t)

    def world_to_camera(self, points_world: torch.Tensor) -> torch.Tensor:
        """Transform world points into camera space.

        points_world:  (N, 3) float32 — world-space XYZ

        Returns: (N, 3) float32 — camera-space XYZ
        """
        ones = points_world.new_ones((points_world.shape[0], 1))
        points_h = torch.cat([points_world, ones], dim=1)
        w2c_T = self.world_to_camera_matrix.T.to(dtype=points_world.dtype)
        points_cam_h = points_h @ w2c_T
        return points_cam_h[:, :3]

    def project_to_screen(
            self,
            points_world: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perspective-project world points onto the image plane — with THIS camera.

        Routes through ``screen_space``, so a rolling-shutter camera projects with its
        per-column poses here too. It used to use the nominal pose unconditionally,
        which made the public projection API quietly disagree with the renderer by up
        to 25 px on a rolling-shutter camera — an API whose answer depends on which
        method you happened to call is a trap, not a convenience.

        points_world:  (N, 3) float32 — world-space XYZ

        Returns:
          screen:  (N, 2) float32 — pixel coordinates (u, v)
          z:       (N,) float32 — camera-space depth
          valid:   (N,) bool — z beyond the near plane
        """
        points_cam, _, _ = self.screen_space(points_world)

        z = points_cam[:, 2]
        valid_mask = z > NEAR_PLANE

        z_safe = z.clamp(min=EPS_DEPTH)

        u = self.fx * (points_cam[:, 0] / z_safe) + self.cx
        v = self.fy * (points_cam[:, 1] / z_safe) + self.cy
        screen = torch.stack([u, v], dim=1)

        return screen, z, valid_mask

    def project_numpy(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Numpy twin of ``project_to_screen`` — for GLOBAL-SHUTTER cameras only.

        The aggregated LiDAR cloud is ~31 M points; it stays on the CPU. Kept on the
        camera so the two backends cannot drift apart.

        On a rolling-shutter camera this REFUSES to run rather than silently projecting
        with the single nominal pose: that answer disagrees with the renderer by up to
        ~9 px (p95 1.2–3.1 px on the real segment), which is exactly the class of quiet
        camera-model mismatch this codebase exists to keep out. Use
        ``micro_splatting.data.lidar.project_cloud``, which dispatches to the
        per-column model.

        points:  (N, 3) float — points in this camera's frame

        Returns:
          u:  (N,) float64 — pixel x
          v:  (N,) float64 — pixel y
          z:  (N,) float64 — camera depth
        """
        if self.is_rolling_shutter:
            raise ValueError(
                "project_numpy projects with the single nominal pose, but this is a "
                "rolling-shutter camera — the picture was taken from a pose per column, "
                "and the nominal-pose answer is off by up to ~9 px here. Use "
                "micro_splatting.data.lidar.project_cloud, which dispatches to the "
                "per-column model."
            )
        w2c = self.world_to_camera_matrix.detach().cpu().numpy().astype(np.float64)
        p_cam = points @ w2c[:3, :3].T + w2c[:3, 3]
        z = p_cam[:, 2]
        z_safe = np.maximum(z, EPS_DEPTH)
        u = self.fx * (p_cam[:, 0] / z_safe) + self.cx
        v = self.fy * (p_cam[:, 1] / z_safe) + self.cy
        return u, v, z

    def in_frustum_numpy(self, u: np.ndarray, v: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Which projected points land on the canvas, in front of the near plane.

        The renderer samples pixel centres at integer coordinates, so the test is on
        the nearest pixel.

        u, v:  (N,) float — pixel coordinates from ``project_numpy``
        z:     (N,) float — camera depth

        Returns: (N,) bool — True where the point is visible
        """
        r_u = np.round(u)
        r_v = np.round(v)
        return ((z > NEAR_PLANE)
                & (r_u >= 0) & (r_u < self.width)
                & (r_v >= 0) & (r_v < self.height))

    def compute_jacobian(self, points_cam: torch.Tensor) -> torch.Tensor:
        """EWA projection Jacobian, used to push Σ₃D into screen space (Kerbl §4).

        points_cam:  (N, 3) float32 — camera-space means

        Returns: (N, 2, 3) float32 — ∂(u, v) / ∂(x, y, z)
        """
        z = points_cam[:, 2].clamp(min=EPS_DEPTH)
        # Reference `computeCov2D` clamps x/z, y/z to 1.3× the frustum half-tangent:
        # Gaussians outside the view but inside the cull margin would otherwise
        # produce exploding ∂/∂z terms.
        lim_x = 1.3 * 0.5 * self.width  / self.fx
        lim_y = 1.3 * 0.5 * self.height / self.fy
        x = (points_cam[:, 0] / z).clamp(min=-lim_x, max=lim_x) * z
        y = (points_cam[:, 1] / z).clamp(min=-lim_y, max=lim_y) * z

        J = points_cam.new_zeros((points_cam.shape[0], 2, 3))

        J[:, 0, 0] = self.fx / z
        J[:, 0, 2] = -(self.fx * x) / (z ** 2)
        J[:, 1, 1] = self.fy / z
        J[:, 1, 2] = -(self.fy * y) / (z ** 2)

        return J


def make_top_down_camera(
    pts: torch.Tensor,
    render_size: tuple[int, int],
    ctx: DeviceContext,
    margin: float = 1.1,
    clearance: float = 100.0,
) -> Camera:
    """Debug camera looking straight down at a point cloud, framed to fill the canvas.

    pts:          (N, 3) float32 — the cloud to frame
    render_size:  (width, height) in pixels
    ctx:          device/dtype context
    margin:       padding factor around the cloud's extent
    clearance:    height above the cloud's top, in meters

    Returns: Camera — a pinhole camera above the scene
    """
    W, H   = render_size
    pts_np = pts.detach().cpu().numpy()
    cx_w, cy_w = float(np.median(pts_np[:, 0])), float(np.median(pts_np[:, 1]))
    x_half = float(np.abs(pts_np[:, 0] - cx_w).max()) * margin
    y_half = float(np.abs(pts_np[:, 1] - cy_w).max()) * margin
    h      = float(pts_np[:, 2].max()) + clearance
    px_per_m = min((W / 2) / x_half, (H / 2) / y_half)
    f = px_per_m * h
    w2c = torch.tensor([
        [1.0, 0.0,  0.0, -cx_w],
        [0.0, 1.0,  0.0, -cy_w],
        [0.0, 0.0, -1.0,   h  ],
        [0.0, 0.0,  0.0,  1.0 ],
    ], dtype=torch.float32, device=ctx.device)
    return Camera(width=W, height=H, fx=f, fy=f, cx=W / 2, cy=H / 2,
                  world_to_camera_matrix=w2c, ctx=ctx)
