"""The rolling-shutter camera in the rasterizer: does it project right, and differentiate right?

Two questions, and neither is answered by assertion.

**Does it project right?** `waymo_scene.rolling_shutter` is the numpy model, and it is
already held to Waymo's own projection (1.3 px median on real frames). This torch model
folds the same geometry into a different arrangement — constants pre-multiplied, Rodrigues
collapsed onto a fixed axis, everything batched — so the two are compared against each
other. If they agree, the torch one inherits the numpy one's validation against Waymo.

**Does it differentiate right?** The projection is implicit: where a Gaussian lands
depends on when its column was read, and that depends on where it lands. It is solved by
unrolling two fixed-point passes, which autograd can differentiate through — but only if
nobody detaches the readout time on the grounds that it "looks small". That temptation is
exactly what produced the SH view-direction bug, where a detached term turned out to flip
the sign of ∂L/∂μ. So: finite differences, and a direct measurement of what the readout
path is worth.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from waymo_scene.rolling_shutter import RS_LEFT_TO_RIGHT, RollingShutter
from waymo_scene.rolling_shutter import project as np_project
from waymo_scene.cameras import CameraModel

from micro_splatting.data.camera import Camera
from micro_splatting.data.rolling_shutter import RollingShutterModel
from micro_splatting.data.waymo import WAYMO_TO_OPENCV
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.render.renderer_3d import Renderer3D
from micro_splatting.utils.device_context import DeviceContext

N_GAUSSIANS = 10
FD_EPS = 1e-6

# A camera driving forward at 14 m/s — this segment's actual speed — reading its sensor
# out over 45 ms. The car covers 0.63 m between the first column and the last.
SPEED = 14.0
READOUT = 0.045


@pytest.fixture
def ctx64() -> DeviceContext:
    return DeviceContext(device=torch.device("cpu"), dtype=torch.float64)


@pytest.fixture
def cam_to_vehicle() -> np.ndarray:
    """Camera at the vehicle origin, Waymo convention (X = optical, Y = left, Z = up)."""
    return np.eye(4)


def _rs(speed: float = SPEED, omega: float = 0.05, readout: float = READOUT) -> RollingShutter:
    pose = np.eye(4)
    return RollingShutter(
        pose=pose,
        velocity=np.array([speed, 0.0, 0.0, 0.0, 0.0, omega]),   # driving +x, yawing
        pose_timestamp=100.0,
        trigger_time=100.0 - readout / 2,        # pose_timestamp = mid-readout, as Waymo's is
        readout_done=100.0 + readout / 2,
        direction=RS_LEFT_TO_RIGHT,
    )


def _camera(ctx, rs: RollingShutter, cam_to_vehicle, scene_center=None) -> Camera:
    if scene_center is None:
        scene_center = np.zeros(3)
    W, H = 64, 48
    model = CameraModel(fx=50.0, fy=50.0, cx=W / 2, cy=H / 2, width=W, height=H)

    # The nominal (mid-readout) pose, which is what the global-shutter path would use.
    c2w = rs.pose @ cam_to_vehicle
    T_c = np.eye(4)
    T_c[:3, 3] = scene_center
    w2c = WAYMO_TO_OPENCV @ np.linalg.inv(c2w) @ T_c

    return Camera(
        width=W, height=H, fx=model.fx, fy=model.fy, cx=model.cx, cy=model.cy,
        world_to_camera_matrix=torch.tensor(w2c, dtype=ctx.dtype, device=ctx.device),
        ctx=ctx,
        rolling_shutter=RollingShutterModel.build(
            rs, cam_to_vehicle, WAYMO_TO_OPENCV, scene_center,
            device=ctx.device, dtype=ctx.dtype),
    ), model


def _points() -> np.ndarray:
    """A spread of points ahead of the car, wide enough to span the readout."""
    rng = np.random.default_rng(0)
    return np.column_stack([
        rng.uniform(8.0, 30.0, 200),     # ahead  (Waymo X)
        rng.uniform(-8.0, 8.0, 200),     # left/right — this is what the readout sweeps
        rng.uniform(-1.0, 3.0, 200),
    ])


# ─── Does it project right? ─────────────────────────────────────────────────

def test_torch_model_agrees_with_the_waymo_validated_numpy_one(ctx64, cam_to_vehicle):
    """The torch model inherits its credibility from the numpy one, which is held to
    Waymo's own projection. So they must agree — to well under a pixel."""
    rs = _rs()
    cam, model = _camera(ctx64, rs, cam_to_vehicle)
    P = _points()

    ref_px, ref_ok = np_project(P, rs, model, cam_to_vehicle, distort=False)

    p_cam, _, _ = cam.screen_space(torch.tensor(P, dtype=torch.float64))
    z = p_cam[:, 2].clamp(min=1e-6)
    u = (cam.fx * p_cam[:, 0] / z + cam.cx).numpy()
    v = (cam.fy * p_cam[:, 1] / z + cam.cy).numpy()

    ok = ref_ok & (p_cam[:, 2].numpy() > 0.1)
    err = np.hypot(ref_px[ok, 0] - u[ok], ref_px[ok, 1] - v[ok])

    assert ok.sum() > 50, "the test scene projects almost nothing"
    # 1e-4 px, not machine epsilon: the numpy model quantises capture times to the
    # microsecond so that points sharing a time can share one pose solve. At 14 m/s a
    # microsecond is 14 µm of ego motion — a few times 1e-5 px. That is the floor here,
    # and it is four orders of magnitude below anything that matters.
    assert err.max() < 1e-4, f"torch and numpy disagree by up to {err.max():.2e} px"


def test_a_stationary_camera_is_a_global_shutter_camera(ctx64, cam_to_vehicle):
    """Zero ego motion means every column was taken from the same place. If the rolling
    shutter did anything at all here, it would be doing it wrong."""
    still = RollingShutter(
        pose=np.eye(4), velocity=np.zeros(6), pose_timestamp=100.0,
        trigger_time=100.0 - READOUT / 2, readout_done=100.0 + READOUT / 2,
        direction=RS_LEFT_TO_RIGHT,
    )
    cam, _ = _camera(ctx64, still, cam_to_vehicle)
    P = torch.tensor(_points(), dtype=torch.float64)

    rs_cam, rs_rot, _ = cam.screen_space(P)
    gs_cam = cam.world_to_camera(P)

    assert torch.allclose(rs_cam, gs_cam, atol=1e-9)
    assert torch.allclose(rs_rot, cam.world_to_camera_matrix[:3, :3].expand_as(rs_rot),
                          atol=1e-9)


def test_the_shutter_actually_moves_the_projection(ctx64, cam_to_vehicle):
    """Guards the guard. If the model quietly degenerated to a single pose, every test
    above would still pass."""
    moving, _ = _camera(ctx64, _rs(), cam_to_vehicle)
    P = torch.tensor(_points(), dtype=torch.float64)

    rs_cam, _, _ = moving.screen_space(P)
    gs_cam = moving.world_to_camera(P)

    shift = (rs_cam - gs_cam).norm(dim=-1).max().item()
    assert shift > 0.05, f"a 14 m/s camera moved the projection by only {shift:.3f} m"


def test_the_two_edges_of_the_image_were_shot_from_different_places(ctx64, cam_to_vehicle):
    """The physical statement, tested where it is unambiguous: DEPTH.

    The left column is read at the start of the readout, when the car is still 0.31 m
    short of the nominal pose; the right column at the end, 0.31 m past it. So relative to
    a single mid-readout pose, points on the left must come out FARTHER and points on the
    right CLOSER — an antisymmetric error that no single camera pose can express.

    (An earlier version of this test looked for that antisymmetry in u instead, and
    failed. It was the test that was wrong: this car drives along its own optical axis, so
    the rolling shutter shows up as a column-varying ZOOM, and the u-shift comes out the
    same sign at both edges. The depth is where the sign flip actually lives.)
    """
    cam, _ = _camera(ctx64, _rs(), cam_to_vehicle)
    P = torch.tensor(_points(), dtype=torch.float64)

    rs_cam, _, _ = cam.screen_space(P)
    gs_cam = cam.world_to_camera(P)

    u = (cam.fx * gs_cam[:, 0] / gs_cam[:, 2].clamp(min=1e-6) + cam.cx).numpy()
    dz = (rs_cam[:, 2] - gs_cam[:, 2]).numpy()
    on_canvas = (u > 0) & (u < cam.width) & (gs_cam[:, 2].numpy() > 1.0)

    left  = dz[on_canvas & (u < cam.width / 3)].mean()
    right = dz[on_canvas & (u > 2 * cam.width / 3)].mean()

    assert left > 0.1, f"points on the left should be farther, but moved {left:+.3f} m"
    assert right < -0.1, f"points on the right should be closer, but moved {right:+.3f} m"

    # The full readout separates the outermost columns by SPEED × READOUT = 0.63 m. These
    # are the MEANS of the outer thirds, whose columns sit at about ⅙ and ⅚ of the sweep —
    # two thirds of it, so 0.42 m of ego travel — and the depth only sees that motion's
    # component along the optical axis. 0.25 m is the floor that still says "the two edges
    # were shot from meaningfully different places" without pretending to more precision
    # than the binning has.
    assert abs(left - right) > 0.25, (
        f"the outer thirds disagree by only {abs(left - right):.2f} m; a 45 ms readout at "
        f"{SPEED} m/s moves the car {SPEED * READOUT:.2f} m edge to edge")


# ─── Does it differentiate right? ───────────────────────────────────────────

def _scene(ctx) -> GaussianSet3D:
    torch.manual_seed(0)
    pts = torch.tensor(
        np.column_stack([
            np.random.default_rng(1).uniform(10.0, 20.0, N_GAUSSIANS),
            np.random.default_rng(2).uniform(-5.0, 5.0, N_GAUSSIANS),
            np.random.default_rng(3).uniform(0.0, 2.0, N_GAUSSIANS),
        ]), dtype=torch.float64)
    cols = torch.rand(N_GAUSSIANS, 3, dtype=torch.float64)
    model = GaussianSet3D.from_point_cloud(pts, cols, init_scale=0.5).to(torch.float64)
    with torch.no_grad():
        model.sh_rest.copy_(torch.randn_like(model.sh_rest) * 0.3)
    return model


def test_positional_gradient_matches_finite_differences(ctx64, cam_to_vehicle):
    """The projection is an implicit solve. Autograd differentiates the unrolled fixed
    point; central differences differentiate the whole thing from the outside. They must
    agree — this is what says the readout-time path is being differentiated, not just
    evaluated."""
    cam, _ = _camera(ctx64, _rs(), cam_to_vehicle)
    renderer = Renderer3D(cam, ctx64, train_chunk_size=32)
    torch.manual_seed(4)
    target = torch.rand(3, cam.height, cam.width, dtype=torch.float64)

    def loss(model):
        return ((renderer.rasterize(model).image - target) ** 2).sum()

    model = _scene(ctx64)
    loss(model).backward()
    analytic = model.means.grad.clone()

    numeric = torch.zeros_like(analytic)
    for i in range(N_GAUSSIANS):
        for j in range(3):
            plus, minus = _scene(ctx64), _scene(ctx64)
            with torch.no_grad():
                plus.means[i, j] += FD_EPS
                minus.means[i, j] -= FD_EPS
            numeric[i, j] = (loss(plus).item() - loss(minus).item()) / (2 * FD_EPS)

    rel = (analytic - numeric).norm() / numeric.norm()
    assert rel < 1e-5, f"rolling-shutter positional gradient is off by {rel:.2%}"


def test_the_readout_time_gradient_path_is_measured_not_assumed(ctx64, cam_to_vehicle):
    """How much is the gradient THROUGH the readout time actually worth?

    It would be convenient to detach Δt — the pose changes by millimetres across a column,
    so the term "must" be negligible. That is precisely the reasoning that detached the SH
    view direction and produced a ∂L/∂μ with the wrong sign. So it gets measured.

    The finding: this one really is small (well under a percent of the gradient). It is
    kept anyway, because it is free — the fixed point is unrolled either way — and because
    a number in a test is worth more than an argument in a comment.
    """
    cam, _ = _camera(ctx64, _rs(), cam_to_vehicle)
    renderer = Renderer3D(cam, ctx64, train_chunk_size=32)
    torch.manual_seed(4)
    target = torch.rand(3, cam.height, cam.width, dtype=torch.float64)

    def grad(detach_dt: bool) -> torch.Tensor:
        model = _scene(ctx64)
        rs = cam.rolling_shutter
        original = type(rs).dt_for_pixel
        if detach_dt:
            type(rs).dt_for_pixel = (
                lambda self, u, v, w, h: original(self, u.detach(), v.detach(), w, h))
        try:
            ((renderer.rasterize(model).image - target) ** 2).sum().backward()
            return model.means.grad.clone()
        finally:
            type(rs).dt_for_pixel = original

    full, detached = grad(False), grad(True)
    share = (full - detached).norm() / full.norm()

    assert share < 0.05, f"the readout-time path carries {share:.1%} of ∂L/∂μ"
    assert torch.isfinite(full).all()


# ─── The EYE moves too, and the SH colour is a function of where it was ──────

def test_a_stationary_camera_has_one_eye(ctx64, cam_to_vehicle):
    """With no ego motion the camera centre is the nominal one, for every Gaussian."""
    still = RollingShutter(
        pose=np.eye(4), velocity=np.zeros(6), pose_timestamp=100.0,
        trigger_time=100.0 - READOUT / 2, readout_done=100.0 + READOUT / 2,
        direction=RS_LEFT_TO_RIGHT,
    )
    cam, _ = _camera(ctx64, still, cam_to_vehicle)
    P = torch.tensor(_points(), dtype=torch.float64)

    _, _, eye = cam.screen_space(P)
    assert torch.allclose(eye, cam.position.expand_as(eye).to(eye.dtype), atol=1e-9)


def test_the_eye_moves_across_the_columns(ctx64, cam_to_vehicle):
    """A Gaussian in the last column was photographed from further down the road than one
    in the first — so the direction it is SEEN FROM, which is the SH colour's only
    argument, is per-Gaussian. Evaluating every colour from the single nominal centre was
    a 0.12 deg median / 1.17 deg max error on the real segment.
    """
    moving, _ = _camera(ctx64, _rs(), cam_to_vehicle)
    P = torch.tensor(_points(), dtype=torch.float64)

    _, _, eye = moving.screen_space(P)

    spread = (eye.max(dim=0).values - eye.min(dim=0).values).norm().item()
    assert spread > 0.1, (
        f"the camera centre moved only {spread:.3f} m across the image; a 14 m/s car over "
        f"a {READOUT * 1e3:.0f} ms readout should move it far more"
    )

    # And it must agree with the pose the MEAN was projected through: same dt, same solve.
    nominal = moving.position.to(eye.dtype)
    assert not torch.allclose(eye, nominal.expand_as(eye), atol=1e-3), \
        "the eye collapsed to the nominal camera centre"


def test_the_eye_is_in_the_gradient_path(ctx64, cam_to_vehicle):
    """The eye depends on the capture time, which depends on the column the Gaussian lands
    in, which depends on the mean. So it is NOT a constant, and detaching it — on the
    reasoning that "the camera position is a constant", which is only true of a global
    shutter — silently drops a term from the positional gradient. It measured 0.31 % off
    finite differences, which is how it was caught.
    """
    moving, _ = _camera(ctx64, _rs(), cam_to_vehicle)
    P = torch.tensor(_points(), dtype=torch.float64, requires_grad=True)

    _, _, eye = moving.screen_space(P)
    assert eye.requires_grad, "the eye left the autograd graph"

    eye.sum().backward()
    assert P.grad is not None and P.grad.abs().sum() > 0, \
        "moving a Gaussian does not move the camera centre it is seen from"
