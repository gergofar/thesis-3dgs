"""micro_splatting's view of the sweeps.

The FORMAT is pinned in `waymo_scene`'s contract tests, against the same writer the
extractor uses — so nothing here hand-rolls an npz, which would just re-create the
duplicate key list this package was split up to remove. What is left to check is the
part that belongs to micro_splatting: that the import path the training code uses leads
to that reader, and that the leak-relevant behaviour survives the indirection.
"""
from __future__ import annotations

import numpy as np
import pytest
from waymo_scene.sweeps import write_sweep

from micro_splatting.data.sweeps import Sweep, aggregate, load_sweep, load_sweeps


def _write(root, idx, xyz, rgb, dynamic=None, coloured=None):
    n = len(xyz)
    write_sweep(
        str(root), idx,
        np.asarray(xyz, np.float32), np.asarray(rgb, np.uint8),
        np.zeros(n, bool) if dynamic is None else np.asarray(dynamic, bool),
        np.ones(n, bool) if coloured is None else np.asarray(coloured, bool),
    )


def test_load_sweep_is_the_shared_reader(tmp_path):
    """The alias exists so the training code keeps its `load_*` naming; it must not be a
    second implementation."""
    from waymo_scene.sweeps import read_sweep
    assert load_sweep is read_sweep


def test_dynamic_returns_are_dropped_by_default(tmp_path):
    _write(tmp_path, 0,
           xyz=[[0, 0, 0], [1, 1, 1], [2, 2, 2]],
           rgb=[[10, 10, 10], [20, 20, 20], [30, 30, 30]],
           dynamic=[False, True, False])

    assert len(load_sweep(str(tmp_path), 0)) == 2
    assert len(load_sweep(str(tmp_path), 0, drop_dynamic=False)) == 3


def test_dropping_dynamic_keeps_points_and_colours_aligned(tmp_path):
    """Filtering points but not colours would recolour the whole scene — and the render
    would still look like a plausible street."""
    _write(tmp_path, 0,
           xyz=[[0, 0, 0], [9, 9, 9], [2, 2, 2]],
           rgb=[[10, 10, 10], [255, 0, 0], [30, 30, 30]],
           dynamic=[False, True, False])

    s = load_sweep(str(tmp_path), 0)

    assert np.allclose(s.points, [[0, 0, 0], [2, 2, 2]])
    assert np.allclose(s.colors * 255, [[10, 10, 10], [30, 30, 30]])


def test_aggregate_uses_only_the_frames_it_is_given(tmp_path):
    """The anti-leak property, checked through the import path the notebook actually
    uses. Frame 1 is held out: its colours must not reach the initialization."""
    _write(tmp_path, 0, [[0.0, 0.0, 0.0]], [[10, 10, 10]])
    _write(tmp_path, 1, [[1.0, 1.0, 1.0]], [[255, 0, 0]])      # held out
    _write(tmp_path, 2, [[2.0, 2.0, 2.0]], [[30, 30, 30]])

    points, colors = aggregate(load_sweeps(str(tmp_path), [0, 2]))

    assert len(points) == 2
    assert not np.any(np.all(np.isclose(colors, [1.0, 0.0, 0.0]), axis=1)), \
        "a held-out frame's RGB reached the init colours — this is the leak"


def test_uncoloured_points_are_dropped_from_the_init_pool(tmp_path):
    """Their colour is the extractor's neutral-grey placeholder. Seeding a Gaussian with
    a colour that was never observed hands the optimizer a lie to unlearn."""
    _write(tmp_path, 0,
           xyz=[[0, 0, 0], [1, 1, 1]],
           rgb=[[10, 10, 10], [128, 128, 128]],
           coloured=[True, False])

    assert len(aggregate(load_sweeps(str(tmp_path), [0]))[0]) == 1
    assert len(aggregate(load_sweeps(str(tmp_path), [0]), coloured_only=False)[0]) == 2


def test_static_returns_a_copy_not_a_view():
    """`static()` must not alias its parent: an in-place edit of one would silently
    change the other."""
    s = Sweep(points=np.zeros((3, 3), np.float32), colors=np.zeros((3, 3), np.float32),
              dynamic=np.array([False, True, False]), coloured=np.ones(3, bool))

    st = s.static()
    st.points[0, 0] = 99.0

    assert s.points[0, 0] == 0.0


def test_aggregate_rejects_an_empty_pool():
    with pytest.raises(ValueError):
        aggregate([])
