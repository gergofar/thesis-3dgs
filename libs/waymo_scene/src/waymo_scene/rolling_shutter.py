"""The rolling shutter: the camera that took the picture is not the camera we assumed.

A Waymo camera does not expose the whole sensor at once. It reads it out column by
column, LEFT_TO_RIGHT, over **44.7 ms** — and the car is moving at ~14 m/s the whole
time, so the vehicle travels **0.64 m between the first and the last column of a single
image**. The left edge and the right edge of one photograph were taken from two different
places.

Treating that image as if one camera pose produced it is not a small approximation.
Measured against Waymo's own (rolling-shutter-aware) `camera_projections`, on the FRONT
camera of segment 10625026498155904401:

                                    median      p95
    single pose, no RS            4.68 px    25.46 px      (native 1920×1280)
    with the model below          1.33 px     3.09 px
                                  ────────────────────
    at 480×320 training res:      0.31 px     0.65 px  vs  1.17 px / 6.37 px

That is a bigger geometric error than the lens distortion we already went to the trouble
of rectifying away — and unlike distortion, it cannot be resampled out of the image,
because undoing it would need the scene depth. The image is a rolling-shutter image. So
the renderer has to BE a rolling-shutter camera.

The model, fitted against Waymo's reference rather than guessed at:

    t(u) = camera_trigger_time + (u / width) · readout_duration

with the ego pose at time t given by a constant-velocity extrapolation from
`pose_timestamp` — which, it turns out, lands within 0.8 ms of the centre column's
readout, i.e. Waymo's `pose` is the mid-readout pose.

The projection is therefore implicit: where a point lands depends on when its column was
read, and when its column was read depends on where it lands. It is solved by fixed-point
iteration, which converges in two passes because a column's worth of motion moves a point
by far less than a column.

The residual (1.3 px native, 0.3 px at training resolution) is the gap between this
constant-velocity extrapolation and whatever pose interpolation Waymo uses internally. It
is below the pixel grid at the resolution we train on, and `tests/test_rolling_shutter.py`
pins it against Waymo's own numbers so it cannot silently grow.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from waymo_scene.cameras import CameraModel

# Waymo's CameraCalibration.RollingShutterReadOutDirection
RS_UNKNOWN        = 0
RS_TOP_TO_BOTTOM  = 1
RS_LEFT_TO_RIGHT  = 2
RS_BOTTOM_TO_TOP  = 3
RS_RIGHT_TO_LEFT  = 4
RS_GLOBAL_SHUTTER = 5


@dataclass(frozen=True)
class RollingShutter:
    """One image's capture timing and the ego motion during it.

    pose:            (4, 4) — vehicle→world at ``pose_timestamp``
    velocity:        (6,) — (v_x, v_y, v_z) in WORLD m/s, (w_x, w_y, w_z) rad/s
    pose_timestamp:  seconds; empirically ≈ the mid-readout time
    trigger_time:    seconds; when the first column's EXPOSURE starts
    readout_done:    seconds; when the last column finishes
    shutter:         exposure duration of one column, seconds
    direction:       Waymo's readout direction enum
    """

    pose: np.ndarray
    velocity: np.ndarray
    pose_timestamp: float
    trigger_time: float
    readout_done: float
    shutter: float = 0.0
    direction: int = RS_LEFT_TO_RIGHT

    def __post_init__(self) -> None:
        """Refuse metadata that cannot describe a capture — at construction, once.

        Every consumer downstream (the extractor writing it, the parser reading it,
        the torch twin projecting through it) would otherwise fail silently: a (3,)
        velocity broadcasts, a negative shutter times columns BEFORE their exposure,
        a NaN answers False to every comparison, and a non-orthonormal "rotation"
        shears the world instead of moving it.
        """
        pose     = np.asarray(self.pose, dtype=np.float64)
        velocity = np.asarray(self.velocity, dtype=np.float64)
        if pose.shape != (4, 4):
            raise ValueError(f"rolling-shutter pose must be (4, 4), got {pose.shape}")
        if not np.isfinite(pose).all():
            raise ValueError("rolling-shutter pose contains non-finite values")
        if not np.allclose(pose[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6):
            raise ValueError(
                "rolling-shutter pose is not an affine transform "
                f"(last row {pose[3].tolist()}, expected [0, 0, 0, 1])")
        rot = pose[:3, :3]
        if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-4):
            raise ValueError("rolling-shutter pose rotation is not orthonormal")
        if velocity.shape != (6,):
            raise ValueError(
                f"velocity must be (6,) = (v_xyz world m/s, w_xyz rad/s), got "
                f"{velocity.shape} — a (3,) velocity is half a twist and would "
                f"broadcast instead of erroring")
        if not np.isfinite(velocity).all():
            raise ValueError("velocity contains non-finite values")
        for name in ("pose_timestamp", "trigger_time", "readout_done", "shutter"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} is {getattr(self, name)} — capture timing "
                                 f"must be finite")
        if self.shutter < 0.0:
            raise ValueError(f"shutter must be >= 0, got {self.shutter}: a negative "
                             f"exposure centres every column BEFORE it opened")
        if self.readout_done < self.trigger_time:
            raise ValueError(
                f"readout_done ({self.readout_done}) precedes trigger_time "
                f"({self.trigger_time}) — the readout cannot end before it starts")
        if self.direction not in (RS_UNKNOWN, RS_TOP_TO_BOTTOM, RS_LEFT_TO_RIGHT,
                                  RS_BOTTOM_TO_TOP, RS_RIGHT_TO_LEFT,
                                  RS_GLOBAL_SHUTTER):
            raise ValueError(f"direction {self.direction!r} is not a Waymo "
                             f"RollingShutterReadOutDirection")

    @property
    def readout_duration(self) -> float:
        """trigger → readout_done. Includes one column's exposure; see ``sweep_duration``."""
        return float(self.readout_done - self.trigger_time)

    @property
    def first_column_center(self) -> float:
        """The instant the FIRST column's exposure is centred on.

        A column integrates light for ``shutter`` seconds; the moment it represents is the
        middle of that window, not its start. `trigger_time` is when the first column
        *opens*, so the first column's effective timestamp is half an exposure later.
        """
        return float(self.trigger_time + 0.5 * self.shutter)

    @property
    def sweep_duration(self) -> float:
        """How long the readout takes to walk from the first column's centre to the last's.

        The trigger→readout_done span contains the whole of the last column's exposure as
        well as the sweep, so the centre-to-centre sweep is that span minus one exposure.
        """
        return max(self.readout_duration - float(self.shutter), 0.0)

    @property
    def is_global_shutter(self) -> bool:
        return self.direction in (RS_GLOBAL_SHUTTER, RS_UNKNOWN)

    def capture_time(self, u: np.ndarray, v: np.ndarray, cam: CameraModel) -> np.ndarray:
        """When each pixel was exposed — the CENTRE of its column's exposure.

        u, v:  (N,) pixel coordinates
        cam:   the camera, for the sensor extent the readout sweeps across

        Returns: (N,) float — absolute seconds
        """
        if self.is_global_shutter:
            return np.full(u.shape, self.first_column_center, dtype=np.float64)

        if self.direction == RS_LEFT_TO_RIGHT:
            frac = np.clip(u, 0, cam.width - 1) / cam.width
        elif self.direction == RS_RIGHT_TO_LEFT:
            frac = 1.0 - np.clip(u, 0, cam.width - 1) / cam.width
        elif self.direction == RS_TOP_TO_BOTTOM:
            frac = np.clip(v, 0, cam.height - 1) / cam.height
        elif self.direction == RS_BOTTOM_TO_TOP:
            frac = 1.0 - np.clip(v, 0, cam.height - 1) / cam.height
        else:
            raise ValueError(f"unknown rolling-shutter direction {self.direction}")

        return self.first_column_center + frac * self.sweep_duration

    def pose_at(self, t: float) -> np.ndarray:
        """The vehicle→world transform at time ``t``.

        Constant-velocity extrapolation from ``pose_timestamp``: the translation follows
        the world-frame linear velocity, the rotation the angular velocity. Over a 45 ms
        readout this is accurate to about a pixel — see the module docstring.

        t:  absolute seconds

        Returns: (4, 4)
        """
        dt = float(t) - self.pose_timestamp
        T  = np.array(self.pose, dtype=np.float64, copy=True)
        T[:3, :3] = _exp_so3(self.velocity[3:6] * dt) @ T[:3, :3]
        T[:3, 3]  = T[:3, 3] + self.velocity[0:3] * dt
        return T


def _skew(a: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0,   -a[2],  a[1]],
        [a[2],   0.0,  -a[0]],
        [-a[1],  a[0],  0.0],
    ])


def _exp_so3(w: np.ndarray) -> np.ndarray:
    """Rodrigues: an axis-angle vector to a rotation matrix."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3)
    K = _skew(np.asarray(w, dtype=np.float64) / theta)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * K @ K


def project(
    points_world: np.ndarray,
    rs: RollingShutter,
    cam: CameraModel,
    cam_to_vehicle: np.ndarray,
    iterations: int = 2,
    distort: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points through a rolling-shutter camera.

    Implicit, and solved as such: a point's pixel depends on the pose at the time its
    column was read, and that time depends on the pixel. Two fixed-point passes suffice —
    a column of ego motion displaces a point by much less than a column, so the iteration
    contracts hard.

    points_world:    (N, 3) — world XYZ
    rs:              this image's timing and ego motion
    cam:             the camera (rectified, unless ``distort``)
    cam_to_vehicle:  (4, 4) — the camera's extrinsic
    iterations:      fixed-point passes; 2 is measured to converge
    distort:         apply the lens distortion. Only for comparing against Waymo's own
                     projection, which is computed on the RAW image — our images are
                     rectified, so training never wants this.

    Returns:
      pixels:  (N, 2) float — (u, v); undefined where ``valid`` is False
      valid:   (N,) bool — in front of the camera
    """
    P = np.asarray(points_world, dtype=np.float64)
    hom = np.hstack([P, np.ones((P.shape[0], 1))])
    c2v_inv = np.linalg.inv(np.asarray(cam_to_vehicle, dtype=np.float64))

    # Seed the iteration at the trigger pose; the first pass corrects it.
    t = np.full(P.shape[0], rs.trigger_time, dtype=np.float64)
    u = np.zeros(P.shape[0])
    v = np.zeros(P.shape[0])
    valid = np.zeros(P.shape[0], dtype=bool)

    for _ in range(iterations + 1):
        # Points sharing a capture time share a pose, so group rather than invert per
        # point. On a real frame this is a few hundred groups, not 150 000.
        for t_i in np.unique(t):
            m = t == t_i
            v2w = rs.pose_at(t_i)
            p_cam = (c2v_inv @ np.linalg.inv(v2w) @ hom[m].T).T[:, :3]

            front = p_cam[:, 0] > 1e-3
            z = np.where(front, p_cam[:, 0], 1.0)
            x = np.where(front, -p_cam[:, 1] / z, 0.0)
            y = np.where(front, -p_cam[:, 2] / z, 0.0)

            if distort:
                x, y = _distort(x, y, cam)

            u[m] = cam.fx * x + cam.cx
            v[m] = cam.fy * y + cam.cy
            valid[m] = front

        t = rs.capture_time(u, v, cam)
        # Quantise: identical times collapse into one pose solve, and the sub-microsecond
        # spread this discards moves a point by ~1e-5 px.
        t = np.round(t, 6)

    return np.stack([u, v], axis=1), valid


def _distort(x: np.ndarray, y: np.ndarray, cam: CameraModel) -> tuple[np.ndarray, np.ndarray]:
    """Apply the OpenCV lens distortion to normalized image coordinates."""
    r2 = x * x + y * y
    radial = 1 + cam.k1 * r2 + cam.k2 * r2 ** 2 + cam.k3 * r2 ** 3
    xd = x * radial + 2 * cam.p1 * x * y + cam.p2 * (r2 + 2 * x * x)
    yd = y * radial + cam.p1 * (r2 + 2 * y * y) + 2 * cam.p2 * x * y
    return xd, yd
