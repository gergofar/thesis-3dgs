"""The rolling shutter, differentiably.

`waymo_scene.rolling_shutter` owns the model and its validation against Waymo's own
projection. This is the torch twin: the same geometry, batched over Gaussians, and
differentiable — because the renderer needs ∂(pixel)/∂(mean) and the camera pose is now
part of that path.

The derivation that makes it cheap. A point's camera-space position at capture time t is

    x_cam(t) = A · v2w(t)⁻¹ · x_world

with v2w(t) the vehicle→world transform, extrapolated at constant velocity from
`pose_timestamp`:

    R(t) = Exp(ω·Δt) · R₀            p(t) = p₀ + v·Δt

Two things fall out. First, the rotation axis is FIXED — only the angle θ = |ω|·Δt varies
with the pixel — so Rodrigues collapses to

    Exp(ω·Δt)ᵀ = I − sin(θ)·K + (1 − cos θ)·K²,     K = skew(ω/|ω|) constant

and each Gaussian needs one scalar, not a matrix exponential. Second, everything constant
folds into a single 3×3 (`B`) and a translation, so the per-Gaussian work is one (3,3)
build and two small matmuls.

The projection is implicit: Δt depends on the column the point lands in, which depends on
Δt. It is solved by unrolling two fixed-point passes — unrolled rather than detached,
so autograd carries the gradient through the readout time as well. Whether that path
MATTERS is a question with a measurable answer, and
`test_renderer_3d_rolling_shutter.py` answers it with finite differences rather than
assuming it away. (The last time a term like this was detached on the grounds that it
looked small, the positional gradient came out with the wrong sign.)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# Waymo's CameraCalibration.RollingShutterReadOutDirection
RS_UNKNOWN        = 0
RS_TOP_TO_BOTTOM  = 1
RS_LEFT_TO_RIGHT  = 2
RS_BOTTOM_TO_TOP  = 3
RS_RIGHT_TO_LEFT  = 4
RS_GLOBAL_SHUTTER = 5

FIXED_POINT_ITERS = 2


@dataclass
class RollingShutterModel:
    """Per-column camera poses for one image, in the scene's LOCAL frame.

    B:          (3, 3) — the constant part of world→camera rotation, A_R · R₀ᵀ
    A_t:        (3,) — the constant camera-space translation
    q0:         (3,) — the vehicle position at pose_timestamp, in LOCAL coordinates
    v:          (3,) — linear velocity, local/world frame, m/s
    K, K2:      (3, 3) — skew(ω/|ω|) and its square; the fixed rotation axis
    omega_norm: |ω| in rad/s
    dt_trigger: seconds from pose_timestamp to the FIRST COLUMN'S EXPOSURE CENTRE
                (negative: it precedes the pose). Not to the trigger: a column integrates
                light for `shutter` seconds and represents the middle of that window, and
                `trigger_time` is when the first column merely opens.
    readout:    the centre-to-centre sweep, seconds — the trigger→readout_done span less
                one exposure, since that span also contains the last column's exposure
    direction:  Waymo's readout direction
    """

    B: torch.Tensor
    A_t: torch.Tensor
    q0: torch.Tensor
    v: torch.Tensor
    K: torch.Tensor
    K2: torch.Tensor
    omega_norm: float
    dt_trigger: float
    readout: float
    direction: int

    @classmethod
    def build(
        cls,
        rs,                       # waymo_scene.rolling_shutter.RollingShutter
        cam_to_vehicle: np.ndarray,
        waymo_to_opencv: np.ndarray,
        scene_center: np.ndarray,
        device,
        dtype,
    ) -> "RollingShutterModel":
        """Assemble the model in the scene's local frame.

        rs:               the image's timing and ego motion, in WORLD coordinates
        cam_to_vehicle:   (4, 4) — the camera's extrinsic
        waymo_to_opencv:  (4, 4) — the axis permutation
        scene_center:     (3,) — the local frame's origin
        device, dtype:    where the tensors live

        Returns: RollingShutterModel
        """
        A = waymo_to_opencv @ np.linalg.inv(np.asarray(cam_to_vehicle, dtype=np.float64))

        R0 = np.asarray(rs.pose, dtype=np.float64)[:3, :3]
        p0 = np.asarray(rs.pose, dtype=np.float64)[:3, 3]

        omega = np.asarray(rs.velocity[3:6], dtype=np.float64)
        n = float(np.linalg.norm(omega))
        axis = omega / n if n > 1e-12 else np.zeros(3)
        K = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])

        def t(x):
            return torch.tensor(np.ascontiguousarray(x), device=device, dtype=dtype)

        return cls(
            B=t(A[:3, :3] @ R0.T),
            A_t=t(A[:3, 3]),
            q0=t(p0 - np.asarray(scene_center, dtype=np.float64)),
            v=t(np.asarray(rs.velocity[0:3], dtype=np.float64)),
            K=t(K),
            K2=t(K @ K),
            omega_norm=n,
            # Derived from the numpy model's properties, not recomputed here — the two
            # implementations of this timing must not be able to disagree.
            dt_trigger=float(rs.first_column_center - rs.pose_timestamp),
            readout=float(rs.sweep_duration),
            direction=int(rs.direction),
        )

    @property
    def is_global_shutter(self) -> bool:
        return self.direction in (RS_GLOBAL_SHUTTER, RS_UNKNOWN) or self.readout <= 0.0

    def dt_for_pixel(self, u: torch.Tensor, v: torch.Tensor,
                     width: int, height: int) -> torch.Tensor:
        """Seconds from `pose_timestamp` to the moment this pixel was exposed.

        u, v:            (N,) projected pixel coordinates
        width, height:   canvas size

        Returns: (N,) — Δt
        """
        if self.direction == RS_LEFT_TO_RIGHT:
            frac = u.clamp(0, width - 1) / width
        elif self.direction == RS_RIGHT_TO_LEFT:
            frac = 1.0 - u.clamp(0, width - 1) / width
        elif self.direction == RS_TOP_TO_BOTTOM:
            frac = v.clamp(0, height - 1) / height
        elif self.direction == RS_BOTTOM_TO_TOP:
            frac = 1.0 - v.clamp(0, height - 1) / height
        else:
            raise ValueError(f"unknown rolling-shutter direction {self.direction}")

        return self.dt_trigger + frac * self.readout

    def world_to_camera(self, points_local: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Camera-space positions, each at its own capture time.

        points_local:  (N, 3) — scene-local XYZ
        dt:            (N,) — seconds from pose_timestamp

        Returns: (N, 3) — camera-space XYZ
        """
        E = self._rotation_transpose(dt)                     # (N, 3, 3)
        y = points_local - self.q0 - dt.unsqueeze(-1) * self.v
        return torch.einsum("ij,njk,nk->ni", self.B, E, y) + self.A_t

    def rotation(self, dt: torch.Tensor) -> torch.Tensor:
        """The world→camera rotation at each capture time — the EWA Jacobian's W.

        With a moving camera, W is no longer one matrix for the whole image; Σ₂D is
        projected through a different rotation for every column.

        dt:  (N,) — seconds from pose_timestamp

        Returns: (N, 3, 3)
        """
        return self.B @ self._rotation_transpose(dt)

    def camera_center(self, dt: torch.Tensor, c0: torch.Tensor) -> torch.Tensor:
        """Where the CAMERA was when each column was read, in the scene's local frame.

        The eye moves during the exposure just as the rotation does, so the direction a
        Gaussian is *seen from* — the argument the SH colour is a function of — is a
        per-Gaussian quantity too. Evaluating every Gaussian's colour from the single
        nominal eye is an error of 0.12° median / 1.17° max on this segment. Small, and
        the SH view direction is not a term to be casual about: it was left detached once,
        and it turned out to carry 52 % of the gradient reaching the mean.

        The camera rides the vehicle, so its centre is the ego position at time dt plus the
        camera's fixed offset, rotated by however far the vehicle has turned:

            C(dt) = q0 + dt·v + Exp(ω·dt) · (C(0) − q0)

        which is C(0) at dt = 0, as it must be.

        dt:  (N,) — seconds from pose_timestamp
        c0:  (3,) — the nominal camera centre, i.e. C(0), in local coordinates

        Returns: (N, 3)
        """
        # _rotation_transpose is Exp(ω·dt)ᵀ; the eye needs Exp(ω·dt) itself.
        R = self._rotation_transpose(dt).transpose(-1, -2)
        offset = (c0 - self.q0).to(dtype=dt.dtype)
        return (self.q0 + dt.unsqueeze(-1) * self.v
                + torch.einsum("nij,j->ni", R, offset))

    def _rotation_transpose(self, dt: torch.Tensor) -> torch.Tensor:
        """Exp(ω·Δt)ᵀ, batched.

        The axis is fixed, so only the angle varies with the pixel and Rodrigues needs
        one scalar per Gaussian rather than a matrix exponential.

        dt:  (N,) — seconds from pose_timestamp

        Returns: (N, 3, 3)
        """
        eye = torch.eye(3, device=dt.device, dtype=dt.dtype).expand(dt.shape[0], 3, 3)
        if self.omega_norm <= 1e-12:
            return eye

        theta = self.omega_norm * dt
        s = torch.sin(theta).view(-1, 1, 1)
        c = (1.0 - torch.cos(theta)).view(-1, 1, 1)
        return eye - s * self.K + c * self.K2
