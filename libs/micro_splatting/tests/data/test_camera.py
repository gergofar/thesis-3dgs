from __future__ import annotations

import pytest
import torch

from micro_splatting.constants import NEAR_PLANE
from micro_splatting.data.camera import Camera, make_top_down_camera
from micro_splatting.utils.device_context import DeviceContext


def test_project_center_point_lands_on_principal_point(cam):
    """A world point on the optical axis projects to (cx, cy)."""
    # cam looks toward origin from (0, 0, -5) (since w2c[2,3]=5 means
    # camera-translation makes the world origin appear at z=5).
    pt = torch.tensor([[0.0, 0.0, 0.0]])
    screen, z, valid = cam.project_to_screen(pt)
    assert valid.item() is True
    assert torch.allclose(screen[0], torch.tensor([cam.cx, cam.cy]))
    assert z.item() > NEAR_PLANE


def test_project_behind_camera_invalid(cam):
    """A point behind the camera is marked invalid."""
    # World z = -10 means cam-space z = -5 < NEAR_PLANE
    pt = torch.tensor([[0.0, 0.0, -10.0]])
    _, _, valid = cam.project_to_screen(pt)
    assert valid.item() is False


def test_world_to_camera_accepts_float64_input(cam):
    """C2 regression: mixed precision input must not crash."""
    pts_f64 = torch.randn(10, 3, dtype=torch.float64)
    out = cam.world_to_camera(pts_f64)
    assert out.dtype == torch.float64
    assert out.shape == (10, 3)


def test_compute_jacobian_shape(cam):
    """C5 regression: jacobian is (N, 2, 3) directly, no (3, 3) overshoot."""
    pts_cam = torch.randn(7, 3) + torch.tensor([0.0, 0.0, 5.0])
    J = cam.compute_jacobian(pts_cam)
    assert J.shape == (7, 2, 3)


def test_compute_jacobian_diagonal_values(cam):
    """∂u/∂x = fx/z and ∂v/∂y = fy/z at a centered point."""
    z_val = 4.0
    pts_cam = torch.tensor([[0.0, 0.0, z_val]])
    J = cam.compute_jacobian(pts_cam)
    assert torch.allclose(J[0, 0, 0], torch.tensor(cam.fx / z_val))
    assert torch.allclose(J[0, 1, 1], torch.tensor(cam.fy / z_val))
    # Off-diagonals at (x=y=0): the −fx·x/z² and −fy·y/z² terms vanish
    assert torch.allclose(J[0, 0, 2], torch.tensor(0.0))
    assert torch.allclose(J[0, 1, 2], torch.tensor(0.0))


def test_compute_jacobian_clamps_offscreen_tangents(cam):
    """Reference computeCov2D clamps x/z to ±1.3·tan(fov/2): a Gaussian far
    outside the view (but inside the cull margin) must not produce exploding
    ∂u/∂z terms. |J[0,2]| = fx·(x/z)/z ≤ fx·lim_x/z regardless of x."""
    z_val   = 4.0
    lim_x   = 1.3 * 0.5 * cam.width / cam.fx
    extreme = torch.tensor([[100.0, 0.0, z_val]])       # x/z = 25 ≫ lim_x
    J = cam.compute_jacobian(extreme)
    bound = cam.fx * lim_x / z_val
    assert abs(J[0, 0, 2].item()) <= bound + 1e-6
    # In-frustum points are untouched by the clamp.
    inside = torch.tensor([[0.1, 0.0, z_val]])
    J_in = cam.compute_jacobian(inside)
    assert torch.allclose(J_in[0, 0, 2], torch.tensor(-cam.fx * 0.1 / z_val**2))


def test_w2c_matrix_lives_on_ctx_device(cam, cpu_ctx):
    """B2: ``__post_init__`` co-locates the W2C matrix with ``ctx.device``.

    Invariant: after construction, ``camera.world_to_camera_matrix.device ==
    camera.ctx.device``. Single-device test verifies the no-op path; the
    Camera contract guarantees the cast even when callers pass a W2C on
    a different device.
    """
    assert cam.world_to_camera_matrix.device == cam.ctx.device

    # Build a Camera with a tensor that's pretend-foreign by re-pinning it
    # explicitly and rebuilding — verifies the cast path runs without error.
    w2c = torch.eye(4)   # always cpu — same as ctx
    cam2 = Camera(
        width=64, height=48, fx=50.0, fy=50.0, cx=32.0, cy=24.0,
        world_to_camera_matrix=w2c, ctx=cpu_ctx,
    )
    assert cam2.world_to_camera_matrix.device == cpu_ctx.device


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="cross-device transfer in __post_init__ needs MPS to differ from the input CPU tensor",
)
def test_post_init_moves_w2c_to_ctx_device_when_mismatched():
    """The Camera dataclass migrates ``world_to_camera_matrix`` to the ctx
    device when the caller passed it on a different device — exercised here
    by handing a CPU tensor to an MPS ctx."""
    mps_ctx = DeviceContext.from_value("mps")
    w2c_cpu = torch.eye(4)
    assert w2c_cpu.device.type != mps_ctx.device.type
    cam_mps = Camera(
        width=64, height=48, fx=50.0, fy=50.0, cx=32.0, cy=24.0,
        world_to_camera_matrix=w2c_cpu, ctx=mps_ctx,
    )
    # Note: torch resolves "mps" to "mps:0" on tensors but leaves the
    # device-spec device unindexed; compare by .type only.
    assert cam_mps.world_to_camera_matrix.device.type == mps_ctx.device.type


def test_compute_jacobian_preserves_input_dtype(cam):
    """C2/C5 regression: ``new_zeros`` follows the input dtype, not ctx.dtype.

    Without dtype-following, a float64 ``points_cam`` would silently downcast
    to ctx.float32 inside the Jacobian. Verified here by asking the function
    for a float64 Jacobian.
    """
    pts_cam_f64 = torch.tensor([[0.5, -0.3, 4.0]], dtype=torch.float64)
    J = cam.compute_jacobian(pts_cam_f64)
    assert J.dtype == torch.float64
    assert J.shape == (1, 2, 3)


def test_make_top_down_camera_projects_cloud_inside_frame(cpu_ctx):
    torch.manual_seed(0)
    pts = torch.randn(200, 3) * torch.tensor([20.0, 10.0, 2.0])
    cam = make_top_down_camera(pts, (64, 48), cpu_ctx)
    screen, z, valid = cam.project_to_screen(pts)
    assert bool(valid.all())                      # everything in front of the camera
    inside = ((screen[:, 0] >= 0) & (screen[:, 0] < 64)
              & (screen[:, 1] >= 0) & (screen[:, 1] < 48))
    assert bool(inside.all())


def _rolling_shutter_camera(cpu_ctx) -> Camera:
    """A minimal LEFT_TO_RIGHT rolling-shutter camera with zero ego motion.

    Zero velocity keeps every per-column pose equal to the nominal one, so the
    torch projection path still works — what is under test is the API contract,
    not the motion model.
    """
    from micro_splatting.data.rolling_shutter import RS_LEFT_TO_RIGHT, RollingShutterModel

    w2c = torch.eye(4)
    w2c[2, 3] = 5.0
    rs = RollingShutterModel(
        B=torch.eye(3), A_t=torch.tensor([0.0, 0.0, 5.0]),
        q0=torch.zeros(3), v=torch.zeros(3),
        K=torch.zeros(3, 3), K2=torch.zeros(3, 3), omega_norm=0.0,
        dt_trigger=-0.02, readout=0.04, direction=RS_LEFT_TO_RIGHT,
    )
    return Camera(width=64, height=48, fx=50.0, fy=50.0, cx=32.0, cy=24.0,
                  world_to_camera_matrix=w2c, ctx=cpu_ctx, rolling_shutter=rs)


def test_project_numpy_refuses_a_rolling_shutter_camera(cpu_ctx):
    """project_numpy projects with the single nominal pose. On a rolling-shutter
    camera that answer silently disagrees with the renderer by pixels (measured up
    to ~9 px on the real segment), so the API refuses instead of guessing — the
    numpy path for RS cameras is lidar.project_cloud, which dispatches per column."""
    import numpy as np

    cam = _rolling_shutter_camera(cpu_ctx)
    assert cam.is_rolling_shutter

    with pytest.raises(ValueError, match="rolling-shutter"):
        cam.project_numpy(np.zeros((3, 3)))


def test_project_cloud_still_serves_a_rolling_shutter_camera(cpu_ctx):
    """The dispatching entry point keeps working where project_numpy refuses."""
    import numpy as np

    from micro_splatting.data.lidar import project_cloud

    cam = _rolling_shutter_camera(cpu_ctx)
    u, v, z = project_cloud(np.array([[0.0, 0.0, 0.0]]), cam)
    assert u.shape == v.shape == z.shape == (1,)
    assert z[0] > 0
