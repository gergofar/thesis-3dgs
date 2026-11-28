"""The camera model, and the rectification that makes the renderer's pinhole true.

The numbers in the docstrings are not decoration: the decision to rectify at all was
once made by *guessing* that Waymo's distortion was "probably small". It is not — k2 is
−0.32 on the FRONT camera — and the guess was wrong by 7 pixels at the periphery of a
480×320 training image. So the measurement is a test now, not an anecdote.
"""
from __future__ import annotations

import numpy as np
import pytest

from waymo_scene.cameras import (
    CameraModel,
    project,
    rectify,
    reprojection_error,
    undistort_maps,
    validity_mask,
)

# The real FRONT camera of segment 10625026498155904401.
FRONT = CameraModel(fx=2055.6, fy=2055.6, cx=939.7, cy=641.1, width=1920, height=1280,
                    k1=0.0323, k2=-0.3214, p1=0.0008, p2=-0.0006, k3=0.0)


# ─── Is the distortion actually worth removing? ─────────────────────────────

def test_distortion_is_negligible_at_the_image_centre():
    """The half of the guess that was right — and the reason the error went unnoticed:
    every debug render anyone looks at is centred."""
    err = reprojection_error(FRONT)
    cy, cx = FRONT.height // 2, FRONT.width // 2
    centre = err[cy - 100:cy + 100, cx - 100:cx + 100]

    assert centre.max() < 0.5, "the centre should be pinhole to within half a pixel"


def test_distortion_is_large_at_the_periphery():
    """The half that was wrong. This is where the kerb, the road edge and the buildings
    are — and where the photometric loss would drag the Gaussians away from the LiDAR
    for the whole run."""
    err = reprojection_error(FRONT)

    assert err.max() > 20.0, "expected tens of pixels at the corners, natively"
    # At the ¼-resolution the notebook trains on.
    assert err.max() / 4 > 5.0, "still several pixels at training resolution"


def test_an_undistorted_camera_has_no_reprojection_error():
    assert reprojection_error(FRONT.rectified()).max() == pytest.approx(0.0)


# ─── Rectification ──────────────────────────────────────────────────────────

def test_rectified_camera_keeps_its_intrinsics():
    """Rectifying onto the SAME K is what lets the poses, the LiDAR projection and the
    renderer keep working with the numbers already in transforms.json."""
    r = FRONT.rectified()

    assert (r.fx, r.fy, r.cx, r.cy) == (FRONT.fx, FRONT.fy, FRONT.cx, FRONT.cy)
    assert (r.width, r.height) == (FRONT.width, FRONT.height)
    assert not r.is_distorted


def test_rectify_is_a_no_op_on_an_already_pinhole_camera():
    cam = CameraModel(fx=100.0, fy=100.0, cx=32.0, cy=24.0, width=64, height=48)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)

    out = rectify(img, undistort_maps(cam))

    assert np.abs(out.astype(int) - img.astype(int)).max() <= 1   # interpolation only


def test_rectify_moves_pixels_on_a_distorted_camera():
    small = CameraModel(fx=100.0, fy=100.0, cx=32.0, cy=24.0, width=64, height=48,
                        k1=0.1, k2=-0.3)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)

    out = rectify(img, undistort_maps(small))

    assert not np.array_equal(out, img)


def test_validity_mask_marks_the_pixels_with_no_source():
    """Rectification leaves a rim of output pixels whose source lies outside the input.
    Those are missing data, not black scenery — supervising on them would ask the
    Gaussians to reconstruct the edge of a JPEG."""
    cam = CameraModel(fx=100.0, fy=100.0, cx=32.0, cy=24.0, width=64, height=48,
                      k1=0.4, k2=0.2)          # pincushion: pulls the corners inward
    maps  = undistort_maps(cam)
    valid = validity_mask(cam, maps)

    assert valid.shape == (48, 64)
    assert valid.any(), "the whole image cannot be invalid"
    assert not valid.all(), "this distortion must leave SOME pixel without a source"
    assert valid[24, 32], "the principal point always has a source"


def test_a_pinhole_camera_has_no_invalid_pixels():
    cam = CameraModel(fx=100.0, fy=100.0, cx=32.0, cy=24.0, width=64, height=48)
    assert validity_mask(cam, undistort_maps(cam)).all()


# ─── The Waymo axis convention ──────────────────────────────────────────────

@pytest.fixture
def cam() -> CameraModel:
    return CameraModel(fx=100.0, fy=100.0, cx=50.0, cy=40.0, width=100, height=80)


def test_point_on_the_optical_axis_projects_to_the_principal_point(cam):
    px = project(np.array([[10.0, 0.0, 0.0]]), np.eye(4), cam)
    assert np.allclose(px[0], [50.0, 40.0])


def test_waymo_axes_map_left_to_left_and_up_to_up(cam):
    """Waymo's camera frame is X-forward / Y-LEFT / Z-UP, not OpenCV's. A point to the
    vehicle's left lands left of centre (smaller u); a point above lands higher (smaller
    v). Using OpenCV's convention here would mirror every mask, plausibly."""
    left = project(np.array([[10.0, 1.0, 0.0]]), np.eye(4), cam)[0]
    up   = project(np.array([[10.0, 0.0, 1.0]]), np.eye(4), cam)[0]

    assert left[0] < 50.0
    assert up[1]   < 40.0


def test_points_behind_the_camera_are_dropped(cam):
    """Behind the camera x < 0 flips the projection, and a car behind the van would be
    masked in front of it."""
    px = project(np.array([[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]), np.eye(4), cam)
    assert px.shape == (1, 2)


def test_distorted_to_rectified_inverts_the_remap_tables():
    """The two directions must agree: `undistort_maps` says which RAW pixel each
    RECTIFIED pixel reads from; `distorted_to_rectified` must carry that raw pixel back
    to (approximately) the rectified one. This is the mapping the extractor uses to
    check a LiDAR colour sample against the exclusion mask, so an error here silently
    checks the WRONG mask pixel — the exact class of bug it exists to close."""
    from waymo_scene.cameras import distorted_to_rectified, undistort_maps

    cam = CameraModel(fx=200.0, fy=200.0, cx=96.0, cy=64.0, width=192, height=128,
                      k1=0.03, k2=-0.32, p1=0.0008, p2=-0.0006, k3=0.0)
    map_x, map_y = undistort_maps(cam)

    # Sample rectified pixels well inside the canvas (the rim maps outside the raw
    # image, where there is nothing to invert).
    ys, xs = np.meshgrid(np.arange(20, 108, 7), np.arange(30, 162, 11), indexing="ij")
    raw_x = map_x[ys, xs].astype(np.float64)
    raw_y = map_y[ys, xs].astype(np.float64)

    rx, ry = distorted_to_rectified(raw_x.ravel(), raw_y.ravel(), cam)

    err = np.hypot(rx - xs.ravel(), ry - ys.ravel())
    assert err.max() < 0.05, (
        f"round-trip error up to {err.max():.3f} px — the mask would be checked at the "
        f"wrong pixel"
    )


def test_distorted_to_rectified_is_identity_for_a_pinhole():
    """No distortion, no displacement — and no surprise offsets from OpenCV conventions."""
    from waymo_scene.cameras import distorted_to_rectified

    cam = CameraModel(fx=100.0, fy=100.0, cx=50.0, cy=40.0, width=100, height=80)
    px = np.array([0.0, 17.3, 99.0])
    py = np.array([0.0, 41.9, 79.0])
    rx, ry = distorted_to_rectified(px, py, cam)

    assert np.allclose(rx, px, atol=1e-9) and np.allclose(ry, py, atol=1e-9)
