"""The contract itself: what the extractor writes, the training code must read back.

These are the tests that could not exist before this package did. The extractor lived in
one directory and the loader in another; they agreed on the npz keys, the mask polarity
and the transforms.json schema by nothing more than both authors remembering. A rename
on either side would not have failed to import — it would have surfaced as a missing key
or an inverted training set, several minutes into a Docker run or several hours into a
training one.

Now there is one definition and a round-trip through it.
"""
from __future__ import annotations

import numpy as np
import pytest

from waymo_scene import layout, ply, sweeps, transforms
from waymo_scene.cameras import CameraModel


# ─── Sweeps ─────────────────────────────────────────────────────────────────

def test_sweep_survives_the_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    points   = rng.normal(size=(50, 3)).astype(np.float32)
    colors   = rng.integers(0, 256, (50, 3), dtype=np.uint8)
    dynamic  = rng.random(50) < 0.2
    coloured = rng.random(50) < 0.8

    sweeps.write_sweep(str(tmp_path), 7, points, colors, dynamic, coloured)
    got = sweeps.read_sweep(str(tmp_path), 7, drop_dynamic=False)

    assert np.allclose(got.points, points)
    assert np.array_equal(got.dynamic, dynamic)
    assert np.array_equal(got.coloured, coloured)
    # uint8 on disk, [0, 1] in memory — the boundary this module exists to own.
    assert np.allclose(got.colors, colors / 255.0)
    assert got.colors.max() <= 1.0


def test_written_sweep_lands_where_the_reader_looks(tmp_path):
    """Writer and reader agree on the PATH, not just the bytes. They used to build it
    from two separate f-strings."""
    sweeps.write_sweep(str(tmp_path), 3, np.zeros((1, 3)), np.zeros((1, 3), np.uint8),
                       np.zeros(1, bool), np.ones(1, bool))

    assert (tmp_path / layout.sweep_path(3)).exists()
    assert len(sweeps.read_sweep(str(tmp_path), 3)) == 1


def test_sweep_rejects_misaligned_arrays(tmp_path):
    """Colours filtered but points not (or vice versa) recolours the whole scene, and
    the render still looks like a plausible street. Refuse it at the write."""
    with pytest.raises(ValueError, match="colors"):
        sweeps.write_sweep(str(tmp_path), 0, np.zeros((5, 3)), np.zeros((4, 3), np.uint8),
                           np.zeros(5, bool), np.zeros(5, bool))


def test_missing_sweep_names_the_actual_problem(tmp_path):
    with pytest.raises(FileNotFoundError, match="re-run the extractor"):
        sweeps.read_sweep(str(tmp_path), 0)


def test_aggregate_uses_only_the_sweeps_it_is_given(tmp_path):
    """THE anti-leak property. Frame 1 is held out: neither its geometry nor its colours
    may reach the initialization, though its sweep sits in the same directory."""
    for i, (xyz, rgb) in enumerate([
        ([[0.0, 0.0, 0.0]], [[10, 10, 10]]),
        ([[1.0, 1.0, 1.0]], [[255, 0, 0]]),     # held out
        ([[2.0, 2.0, 2.0]], [[30, 30, 30]]),
    ]):
        sweeps.write_sweep(str(tmp_path), i, np.array(xyz, np.float32),
                           np.array(rgb, np.uint8), np.zeros(1, bool), np.ones(1, bool))

    points, colors = sweeps.aggregate(sweeps.read_sweeps(str(tmp_path), [0, 2]))

    assert len(points) == 2
    assert not np.any(np.all(np.isclose(points, [1.0, 1.0, 1.0]), axis=1)), \
        "a held-out frame's geometry reached the init cloud"
    assert not np.any(np.all(np.isclose(colors, [1.0, 0.0, 0.0]), axis=1)), \
        "a held-out frame's RGB reached the init colours — this is the leak"


# ─── PLY ────────────────────────────────────────────────────────────────────

def test_ply_survives_the_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    points = rng.normal(size=(20, 3)).astype(np.float32)
    colors = rng.integers(0, 256, (20, 3), dtype=np.uint8)

    path = str(tmp_path / "cloud.ply")
    ply.write_colored_ply(path, points, colors)
    got_p, got_c = ply.read_colored_ply(path)

    assert np.allclose(got_p, points, atol=1e-6)
    assert np.allclose(got_c, colors / 255.0, atol=1e-6)


def test_ply_colours_come_back_in_unit_range(tmp_path):
    """The one that bit: a loader that skipped the /255 handed 255.0 to an SH conversion
    expecting 1.0, and the model it produced was wrong rather than broken."""
    path = str(tmp_path / "c.ply")
    ply.write_colored_ply(path, np.zeros((1, 3)), np.array([[255, 128, 0]], np.uint8))

    _, colors = ply.read_colored_ply(path)
    assert colors.max() <= 1.0
    assert np.allclose(colors[0], [1.0, 128 / 255, 0.0], atol=1e-6)


def test_ply_creates_its_parent_directory(tmp_path):
    """A multi-hour run must not die at the very last step because models/ did not
    exist."""
    path = str(tmp_path / "deep" / "nested" / "c.ply")
    ply.write_colored_ply(path, np.zeros((1, 3)), np.zeros((1, 3), np.uint8))
    assert ply.read_colored_ply(path)[0].shape == (1, 3)


# ─── transforms.json ────────────────────────────────────────────────────────

@pytest.fixture
def distorted() -> CameraModel:
    return CameraModel(fx=2055.6, fy=2055.6, cx=939.7, cy=641.1, width=1920, height=1280,
                       k1=0.0323, k2=-0.3214, p1=0.0008, p2=-0.0006, k3=0.0)


def test_rectified_camera_reads_back_undistorted(distorted):
    """A rectified dataset's images ARE pinhole. Loading the removed coefficients back
    into the camera model would apply them a second time and undo the rectification."""
    d = transforms.camera_to_dict(distorted, rectified=True)
    got = transforms.camera_from_dict(d)

    assert not got.is_distorted
    assert got.fx == distorted.fx and got.cx == distorted.cx

    # ... but the coefficients are still on record, so the approximation stays auditable.
    assert d["distortion_removed"]["k2"] == pytest.approx(-0.3214)


def test_unrectified_camera_keeps_its_distortion(distorted):
    got = transforms.camera_from_dict(transforms.camera_to_dict(distorted, rectified=False))

    assert got.is_distorted
    assert got.k2 == pytest.approx(-0.3214)


def test_index_write_is_atomic(tmp_path):
    """Everything else is read THROUGH transforms.json, so a half-written one is worse
    than a missing one: the loader would simply not see the frames that never landed, and
    train on a silently truncated segment."""
    transforms.write(str(tmp_path), {"camera_model": transforms.MODEL_PINHOLE, "frames": []})

    assert not (tmp_path / "transforms.json.tmp").exists()
    assert transforms.read(str(tmp_path))["camera_model"] == transforms.MODEL_PINHOLE


def test_is_rectified_distinguishes_the_two_datasets():
    assert transforms.is_rectified({"camera_model": transforms.MODEL_PINHOLE})
    assert not transforms.is_rectified({"camera_model": transforms.MODEL_UNRECTIFIED})
    assert not transforms.is_rectified({}), "a dataset that says nothing is not rectified"
