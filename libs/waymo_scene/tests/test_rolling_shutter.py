"""The rolling-shutter model, measured against Waymo's own projection.

`fixtures/waymo_rs_reference.npz` holds two real frames: 3000 LiDAR points each, in world
coordinates, together with the pixels **Waymo's own rolling-shutter-aware camera model**
puts them at, and the timing metadata that model used. It was exported from the SDK inside
the extractor's Docker image; these tests then hold our implementation to it without
needing TensorFlow, a TFRecord, or a 2 GB image.

That fixture is the whole point. Every earlier camera mistake in this repo — the dropped
distortion coefficients, the "probably small" distortion, the half-derived support radius
— came from having no ground truth to check against. Here there is one.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

from waymo_scene.cameras import CameraModel
from waymo_scene.rolling_shutter import RS_LEFT_TO_RIGHT, RollingShutter, project

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "waymo_rs_reference.npz"

# What the model has to beat, in pixels of the native 1920×1280 sensor. Assuming a single
# pose for the whole image costs 4.68 px median / 25.5 px p95 on this segment; the model
# below brings that to ~1.3 / ~3.1. The residual is the gap between our constant-velocity
# ego extrapolation and Waymo's internal pose interpolation — at the 480×320 we train on
# it is 0.33 px, comfortably under the pixel grid.
MAX_MEDIAN_PX = 1.6
MAX_P95_PX    = 4.0

# The error a single-pose camera makes. Pinned so nobody can "simplify" the model away
# without the number moving.
SINGLE_POSE_MEDIAN_PX = 4.0


def _frames():
    if not FIXTURE.exists():
        pytest.skip(f"{FIXTURE} missing — it holds Waymo Open Dataset content and is not "
                    "distributed with the repository (see NOTICE.md); export it from the "
                    "extractor image")
    z = np.load(FIXTURE)
    for prefix in sorted({k.split("_", 1)[0] for k in z.files}):
        k = z[f"{prefix}_intrinsic"]
        w, h, rs_dir = z[f"{prefix}_size"]
        cam = CameraModel(
            fx=k[0], fy=k[1], cx=k[2], cy=k[3], width=int(w), height=int(h),
            k1=k[4], k2=k[5], p1=k[6], p2=k[7], k3=k[8],
        )
        ts = z[f"{prefix}_timing"]
        rs = RollingShutter(
            pose=z[f"{prefix}_image_pose"],
            velocity=z[f"{prefix}_velocity"],
            pose_timestamp=float(ts[0]),
            trigger_time=float(ts[1]),
            readout_done=float(ts[2]),
            # ts[3] is the exposure. It was in the fixture from the start and the test
            # simply did not pass it, so `shutter` defaulted to 0 and this suite measured a
            # model the code no longer ships — the exposure-midpoint timing was invisible
            # to the one test that exists to catch exactly that.
            shutter=float(ts[3]),
            direction=int(rs_dir),
        )
        yield (prefix, z[f"{prefix}_points_world"], z[f"{prefix}_ref_pixels"],
               cam, rs, z[f"{prefix}_cam_to_vehicle"])


def _errors(points, ref, cam, rs, c2v, **kw):
    px, ok = project(points, rs, cam, c2v, distort=True, **kw)
    return np.hypot(ref[ok, 0] - px[ok, 0], ref[ok, 1] - px[ok, 1])


def test_degenerate_rolling_shutter_metadata_is_refused():
    """Every one of these constructed silently before: a (3,) velocity broadcasts,
    a negative shutter centres columns before their exposure, a zero pose shears
    the world, NaNs answer False to every later comparison."""
    good = dict(pose=np.eye(4), velocity=np.zeros(6), pose_timestamp=1.0,
                trigger_time=0.98, readout_done=1.02, shutter=0.01,
                direction=RS_LEFT_TO_RIGHT)
    RollingShutter(**good)                       # the valid record constructs

    for field, value in [
        ("velocity",       np.zeros(3)),         # half a twist
        ("velocity",       np.full(6, np.nan)),
        ("pose",           np.zeros((4, 4))),    # not affine
        ("pose",           np.full((4, 4), np.nan)),
        ("pose",           np.diag((2.0, 1.0, 1.0, 1.0))),   # non-orthonormal rotation
        ("shutter",        -0.01),
        ("readout_done",   0.90),                # ends before it starts
        ("pose_timestamp", float("nan")),
        ("direction",      7),
    ]:
        with pytest.raises(ValueError):
            RollingShutter(**{**good, field: value})


def test_the_segment_really_is_rolling_shutter():
    """If it were a global-shutter camera none of this would be worth doing."""
    for _, _, _, _cam, rs, _ in _frames():
        assert rs.direction == RS_LEFT_TO_RIGHT
        assert not rs.is_global_shutter
        assert 0.03 < rs.readout_duration < 0.06, "expected a ~45 ms readout"


def test_matches_waymos_own_projection():
    """The measurement that justifies the whole model."""
    for name, points, ref, cam, rs, c2v in _frames():
        e = _errors(points, ref, cam, rs, c2v)

        assert np.median(e) < MAX_MEDIAN_PX, (
            f"{name}: median {np.median(e):.2f} px against Waymo's own projection")
        assert np.percentile(e, 95) < MAX_P95_PX, (
            f"{name}: p95 {np.percentile(e, 95):.2f} px")


def test_a_single_pose_is_much_worse():
    """Guards the guard. If the fixture or the comparison ever went slack, the naive model
    would start passing too — and the test above would be measuring nothing."""
    for name, points, ref, cam, rs, c2v in _frames():
        frozen = RollingShutter(
            pose=rs.pose, velocity=rs.velocity, pose_timestamp=rs.pose_timestamp,
            trigger_time=rs.pose_timestamp, readout_done=rs.pose_timestamp,  # no readout
            direction=rs.direction,
        )
        e = _errors(points, ref, cam, frozen, c2v)

        assert np.median(e) > SINGLE_POSE_MEDIAN_PX, (
            f"{name}: a single-pose camera scored {np.median(e):.2f} px — either the "
            f"fixture is not rolling-shutter, or this test is not measuring what it thinks")


def test_the_fixed_point_has_converged_after_two_passes():
    """Two passes is a claim in the docstring, not a hope."""
    for name, points, ref, cam, rs, c2v in _frames():
        two  = np.median(_errors(points, ref, cam, rs, c2v, iterations=2))
        five = np.median(_errors(points, ref, cam, rs, c2v, iterations=5))

        assert abs(two - five) < 0.01, f"{name}: still moving at 2 passes ({two:.3f} vs {five:.3f})"


def test_the_error_has_no_structure_left_across_the_readout():
    """A residual that grows toward one edge means the TIME model is wrong, not just
    imprecise — and that is the part we would be getting wrong on purpose."""
    for name, points, ref, cam, rs, c2v in _frames():
        px, ok = project(points, rs, cam, c2v, distort=True)
        e = np.hypot(ref[ok, 0] - px[ok, 0], ref[ok, 1] - px[ok, 1])
        u = ref[ok, 0]

        left  = np.median(e[u < cam.width / 3])
        right = np.median(e[u > 2 * cam.width / 3])

        assert abs(left - right) < 0.5, (
            f"{name}: residual is {left:.2f} px on the left and {right:.2f} px on the "
            f"right — the readout-time model is skewed")


# ─── The pieces, in isolation ───────────────────────────────────────────────

@pytest.fixture
def rs() -> RollingShutter:
    return RollingShutter(
        pose=np.eye(4), velocity=np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        pose_timestamp=100.0, trigger_time=99.98, readout_done=100.02,
        direction=RS_LEFT_TO_RIGHT,
    )


@pytest.fixture
def cam() -> CameraModel:
    return CameraModel(fx=100.0, fy=100.0, cx=50.0, cy=40.0, width=100, height=80)


def test_readout_sweeps_left_to_right(rs, cam):
    u = np.array([0.0, 50.0, 99.0])
    t = rs.capture_time(u, np.zeros(3), cam)

    assert t[0] == pytest.approx(rs.trigger_time)
    assert np.all(np.diff(t) > 0), "the readout must advance with the column"
    assert t[-1] < rs.readout_done


def test_the_ego_moves_between_the_first_and_last_column(rs, cam):
    """0.64 m on the real segment. This is the whole reason the model exists."""
    first = rs.pose_at(rs.trigger_time)
    last  = rs.pose_at(rs.readout_done)

    travel = np.linalg.norm(last[:3, 3] - first[:3, 3])
    assert travel == pytest.approx(10.0 * rs.readout_duration, rel=1e-6)
    assert travel > 0.1


def test_a_global_shutter_camera_has_one_pose(cam):
    gs = RollingShutter(
        pose=np.eye(4), velocity=np.array([10.0, 0, 0, 0, 0, 0]),
        pose_timestamp=100.0, trigger_time=100.0, readout_done=100.04, direction=5,
    )
    t = gs.capture_time(np.array([0.0, 99.0]), np.zeros(2), cam)

    assert t[0] == t[1] == gs.trigger_time
