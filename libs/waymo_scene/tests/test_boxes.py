"""The geometry that decides what gets deleted from the dataset.

A sign flip in the heading, or a length/width swap, removes the wrong strip of street
and leaves a hole nothing downstream would complain about — the training loss would
simply be lower, because it stopped being asked about those pixels. So the box test,
the corner layout and the Waymo camera convention each get pinned against a case whose
answer is obvious by hand.
"""
from __future__ import annotations

import numpy as np
import pytest

from waymo_scene.boxes import (
    box_corners,
    classify_dynamic_tracks,
    mask_from_boxes,
    points_in_box,
)
from waymo_scene.cameras import CameraModel
from waymo_scene.layout import MASK_EXCLUDED, MASK_VALID


# ─── Which tracks count as moving ───────────────────────────────────────────

def test_parked_car_is_not_dynamic():
    """A parked car's labelled centre jitters by centimetres. Deleting it would be a
    mistake: it is real static geometry, it is in every image, and the photometric loss
    would still ask for it after the points were gone."""
    rng = np.random.default_rng(0)
    parked = np.array([10.0, 2.0, 1.0]) + rng.normal(scale=0.02, size=(20, 3))

    assert classify_dynamic_tracks({"parked": parked}) == set()


def test_moving_car_is_dynamic():
    driving = np.stack([np.array([0.0, 0.0, 1.0]) + np.array([t * 1.5, 0.0, 0.0])
                        for t in range(20)])

    assert classify_dynamic_tracks({"driving": driving}) == {"driving"}


def test_single_observation_track_is_not_dynamic():
    """One sighting says nothing about motion; guessing 'dynamic' would delete a car
    seen in exactly one frame."""
    assert classify_dynamic_tracks({"blip": np.array([[1.0, 2.0, 3.0]])}) == set()


def test_threshold_is_in_meters_of_travel():
    """The classification is a distance, not a speed — so it does not depend on how
    many frames the track was visible for."""
    slow_creep = np.stack([[t * 0.01, 0.0, 0.0] for t in range(20)])   # 0.19 m total
    assert classify_dynamic_tracks({"c": slow_creep}, displacement_threshold=0.5) == set()
    assert classify_dynamic_tracks({"c": slow_creep}, displacement_threshold=0.1) == {"c"}


def test_diameter_is_exact_not_bounded():
    """A lopsided track must be judged on how far it ACTUALLY moved.

    The old code used twice the largest deviation from the mean — an upper bound on the
    diameter, and a loose one when the samples are lopsided. Here a parked car sits still
    for 99 frames and gets one 0.30 m label jitter: it travelled 0.30 m, comfortably under
    the 0.5 m threshold, but the bound reports 2 × 0.297 = 0.594 m and condemns it.

    Condemning it is not a small error. A dynamic track is cut from the LiDAR
    initialization, from the photometric loss AND from the evaluation mask — so a parked
    car misfiled this way vanishes from the scene AND stops being scored, which makes the
    reported PSNR better rather than worse. The failure hides itself.
    """
    still = np.zeros((99, 3))
    jitter = np.array([[0.30, 0.0, 0.0]])
    lopsided = np.concatenate([still, jitter])

    assert float(np.linalg.norm(lopsided - lopsided.mean(axis=0), axis=1).max()) * 2.0 > 0.5
    assert classify_dynamic_tracks({"parked": lopsided}, displacement_threshold=0.5) == set()


def test_car_that_moves_just_past_the_threshold_is_dynamic():
    """The exact diameter must not become an excuse to miss real motion."""
    crept = np.stack([[0.0, 0.0, 0.0], [0.51, 0.0, 0.0]])
    assert classify_dynamic_tracks({"c": crept}, displacement_threshold=0.5) == {"c"}


# ─── The box test ───────────────────────────────────────────────────────────

def test_points_in_axis_aligned_box():
    center, dims, heading = np.array([0.0, 0.0, 0.0]), np.array([4.0, 2.0, 1.5]), 0.0
    points = np.array([
        [0.0, 0.0, 0.0],     # centre
        [1.9, 0.9, 0.7],     # just inside on every axis
        [3.0, 0.0, 0.0],     # beyond half-length (2.0) + dilation (0.15)
        [0.0, 1.5, 0.0],     # beyond half-width (1.0) + dilation
        [0.0, 0.0, 1.2],     # beyond half-height (0.75) + dilation
    ])
    inside = points_in_box(points, center, dims, heading, dilation=0.15)
    assert list(inside) == [True, True, False, False, False]


def test_box_rotation_follows_heading():
    """A car rotated 90° is long in Y, not in X. Getting the heading's sign wrong here
    would mask a perpendicular strip of the scene — and still look plausible."""
    center, dims = np.array([0.0, 0.0, 0.0]), np.array([4.0, 2.0, 1.5])
    along_x = np.array([[1.8, 0.0, 0.0]])
    along_y = np.array([[0.0, 1.8, 0.0]])

    # Unrotated: long axis is X.
    assert points_in_box(along_x, center, dims, 0.0)[0]
    assert not points_in_box(along_y, center, dims, 0.0)[0]

    # Rotated 90°: the long axis is now Y.
    assert not points_in_box(along_x, center, dims, np.pi / 2)[0]
    assert points_in_box(along_y, center, dims, np.pi / 2)[0]


def test_dilation_widens_the_box():
    """LiDAR returns land on the surface and a little through it; a tight box leaves a
    rim of the car in the cloud."""
    center, dims = np.zeros(3), np.array([4.0, 2.0, 1.5])
    rim = np.array([[2.1, 0.0, 0.0]])   # 0.1 m past the half-length

    assert not points_in_box(rim, center, dims, 0.0, dilation=0.0)[0]
    assert points_in_box(rim, center, dims, 0.0, dilation=0.15)[0]


def test_box_corners_span_the_full_extents():
    corners = box_corners(np.array([5.0, 0.0, 1.0]), np.array([4.0, 2.0, 1.5]), 0.0)

    assert corners.shape == (8, 3)
    assert np.allclose(corners[:, 0].min(), 3.0) and np.allclose(corners[:, 0].max(), 7.0)
    assert np.allclose(corners[:, 1].min(), -1.0) and np.allclose(corners[:, 1].max(), 1.0)
    assert np.allclose(corners[:, 2].min(), 0.25) and np.allclose(corners[:, 2].max(), 1.75)


def test_every_corner_is_inside_its_own_box():
    """Cross-check between the two halves of the geometry: whatever convention
    `box_corners` uses, `points_in_box` must agree with it. If they ever drift apart,
    the image mask and the LiDAR mask stop describing the same object."""
    center, dims, heading = np.array([3.0, -2.0, 0.8]), np.array([4.6, 2.1, 1.7]), 0.7
    corners = box_corners(center, dims, heading)

    assert points_in_box(corners, center, dims, heading, dilation=1e-6).all()


# ─── The image mask ─────────────────────────────────────────────────────────
#
# The Waymo axis convention these projections rely on is pinned in test_cameras.py.

@pytest.fixture
def cam() -> CameraModel:
    """A rectified camera at the vehicle origin, looking along +X (Waymo: X = optical)."""
    return CameraModel(fx=100.0, fy=100.0, cx=50.0, cy=40.0, width=100, height=80)


IDENTITY = np.eye(4)


def test_mask_covers_the_projected_box_and_nothing_else(cam):
    """The box sits ahead and to the LEFT, so the hole must be in the left half and the
    right half must survive untouched. A mirrored projection would still look like a
    perfectly reasonable mask."""
    box  = (np.array([10.0, 2.0, 0.0]), np.array([2.0, 2.0, 2.0]), 0.0)
    mask = mask_from_boxes([box], IDENTITY, cam, dilation_px=0)

    assert (mask == MASK_EXCLUDED).any(), "the dynamic object was not masked at all"
    assert (mask == MASK_VALID).any(), "the whole image was masked"

    _, xs = np.where(mask == MASK_EXCLUDED)
    assert xs.max() < 50, "a box to the LEFT masked pixels right of the principal point"


def test_empty_box_list_masks_nothing(cam):
    """A frame with no moving objects keeps every pixel — the common case, and the one
    where over-masking would quietly throw away most of the dataset."""
    assert (mask_from_boxes([], IDENTITY, cam) == MASK_VALID).all()


def test_mask_dilation_grows_the_hole(cam):
    box = (np.array([10.0, 0.0, 0.0]), np.array([2.0, 2.0, 2.0]), 0.0)

    tight = mask_from_boxes([box], IDENTITY, cam, dilation_px=0)
    grown = mask_from_boxes([box], IDENTITY, cam, dilation_px=5)

    assert (grown == MASK_EXCLUDED).sum() > (tight == MASK_EXCLUDED).sum()


def test_box_outside_the_frame_does_not_wrap_around(cam):
    """A car far off to the side projects outside the image. Clipping must clamp it away,
    not wrap it to the opposite edge."""
    far_left = (np.array([10.0, 100.0, 0.0]), np.array([2.0, 2.0, 2.0]), 0.0)
    assert (mask_from_boxes([far_left], IDENTITY, cam) == MASK_VALID).all()


def test_rectification_holes_are_excluded_too(cam):
    """A pixel with no source after rectification is missing data, not black scenery.
    Supervising on it asks the Gaussians to reconstruct the edge of a JPEG, so it belongs
    in the same mask as the moving cars — one mask, one meaning: 'do not learn here'."""
    valid = np.ones((cam.height, cam.width), bool)
    valid[:, :3] = False                     # a rim with no source

    mask = mask_from_boxes([], IDENTITY, cam, valid=valid)

    assert (mask[:, :3] == MASK_EXCLUDED).all()
    assert (mask[:, 3:] == MASK_VALID).all()
