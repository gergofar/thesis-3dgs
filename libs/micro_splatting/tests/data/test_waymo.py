"""Waymo scene loading and the saved-model sidecar contract."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest
import torch

from micro_splatting.data.model_store import load_scene_meta, save_gaussians_with_meta
from micro_splatting.data.waymo import WAYMO_TO_OPENCV, cameras_extent, load_waymo_scene
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D


def _write_transforms(root, positions, w: int = 8, h: int = 6, with_masks: bool = False):
    """Just the index, for tests that write their own images."""
    frames = []
    for i, pos in enumerate(positions):
        c2w = np.eye(4)
        c2w[:3, 3] = pos
        entry = {
            "file_path": f"images/front/frame_{i:04d}.png",
            "camera": "FRONT",
            "frame_index": i,
            "transform_matrix": c2w.tolist(),
            "rolling_shutter": {
                "pose":           np.eye(4).flatten().tolist(),
                "velocity":       [0.0] * 6,
                "pose_timestamp": 0.0,
                "trigger_time":   0.0,
                "readout_done":   0.045,
                "shutter":        0.0005,
                "direction":      2,
            },
        }
        if with_masks:
            entry["mask_path"] = f"masks/front/frame_{i:04d}.png"
        frames.append(entry)

    with open(root / "transforms.json", "w") as f:
        json.dump({
            "camera_model": "PINHOLE_ROLLING_SHUTTER",
            "cameras": {"FRONT": {"fl_x": 100.0, "fl_y": 100.0,
                                  "cx": w / 2, "cy": h / 2, "w": w, "h": h}},
            "frames": frames,
        }, f)


def _write_fake_processed_dir(root, positions, with_masks: bool = False):
    """Minimal extractor output: transforms.json + one tiny PNG per frame.
    Cameras use identity rotation in the WAYMO convention (X = optical).

    with_masks:  also emit masks/ and a mask_path per frame, as the split-aware
                 extractor does. The left half is masked out (0 = dynamic).
    """
    (root / "images" / "front").mkdir(parents=True)
    if with_masks:
        (root / "masks" / "front").mkdir(parents=True)
    frames = []
    for i, pos in enumerate(positions):
        c2w = np.eye(4)
        c2w[:3, 3] = pos
        rel = f"images/front/frame_{i:04d}.png"
        img = np.full((6, 8, 3), 40 * (i + 1), dtype=np.uint8)   # distinct grey per frame
        cv2.imwrite(str(root / rel), img)
        entry = {
            "file_path": rel,
            "camera": "FRONT",
            "frame_index": i,
            "transform_matrix": c2w.tolist(),
            # A stationary camera: the rolling shutter is present (the loader requires it)
            # but does nothing, so these tests measure the geometry they were written for.
            # The rolling shutter itself is exercised in test_renderer_3d_rolling_shutter.
            "rolling_shutter": {
                "pose":           np.eye(4).flatten().tolist(),
                "velocity":       [0.0] * 6,
                "pose_timestamp": 0.0,
                "trigger_time":   0.0,
                "readout_done":   0.045,
                "shutter":        0.0005,
                "direction":      2,          # LEFT_TO_RIGHT
            },
        }
        if with_masks:
            mrel = f"masks/front/frame_{i:04d}.png"
            mask = np.full((6, 8), 255, dtype=np.uint8)
            mask[:, :4] = 0                                       # left half dynamic
            cv2.imwrite(str(root / mrel), mask)
            entry["mask_path"] = mrel
        frames.append(entry)
    transforms = {
        "camera_model": "PINHOLE_ROLLING_SHUTTER",
        "cameras": {"FRONT": {"fl_x": 100.0, "fl_y": 100.0,
                              "cx": 4.0, "cy": 3.0, "w": 8, "h": 6}},
        "frames": frames,
    }
    with open(root / "transforms.json", "w") as f:
        json.dump(transforms, f)


def test_waymo_to_opencv_is_a_rotation_mapping_optical_axis():
    R = WAYMO_TO_OPENCV[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3))
    assert math.isclose(np.linalg.det(R), 1.0, abs_tol=1e-12)
    # Waymo optical axis (+X) must become the OpenCV optical axis (+Z).
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))


def test_cameras_extent_matches_reference_definition():
    frames = [{"transform_matrix": np.eye(4).tolist()} for _ in range(2)]
    frames[1]["transform_matrix"][0][3] = 10.0   # second camera 10 m along x
    # centers: (0,0,0) and (10,0,0) → mean (5,0,0) → radius 5 → ×1.1
    assert cameras_extent(frames) == pytest.approx(5.5)


def test_load_waymo_scene_centers_cameras_and_loads_targets(cpu_ctx, tmp_path):
    positions = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (8.0, 0.0, 0.0)]
    _write_fake_processed_dir(tmp_path, positions)

    scene = load_waymo_scene(str(tmp_path), [0, 1, 2], (8, 6), cpu_ctx)

    assert scene.center_frame == 1
    assert np.allclose(scene.scene_center, positions[1])
    assert scene.scene_extent == pytest.approx(1.1 * 4.0)
    assert len(scene.frames) == 3

    # Camera positions live in the local (centred) frame: world − scene_center.
    for (target, cam), pos in zip(scene.frames, positions, strict=True):
        expected_local = np.asarray(pos) - np.asarray(positions[1])
        assert torch.allclose(cam.position.cpu(),
                              torch.tensor(expected_local, dtype=torch.float32),
                              atol=1e-5)
        assert target.shape == (3, 6, 8)
        assert 0.0 <= target.min().item() and target.max().item() <= 1.0


def test_load_waymo_scene_trajectory_extent_for_single_view(cpu_ctx, tmp_path):
    """extent_over='trajectory' rescues the degenerate one-camera extent."""
    positions = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (8.0, 0.0, 0.0)]
    _write_fake_processed_dir(tmp_path, positions)
    single = load_waymo_scene(str(tmp_path), [0], (8, 6), cpu_ctx)
    assert single.scene_extent == pytest.approx(0.0)                # degenerate
    traj = load_waymo_scene(str(tmp_path), [0], (8, 6), cpu_ctx,
                            extent_over="trajectory")
    assert traj.scene_extent == pytest.approx(1.1 * 4.0)
    with pytest.raises(ValueError, match="extent_over"):
        load_waymo_scene(str(tmp_path), [0], (8, 6), cpu_ctx, extent_over="nope")


def test_load_waymo_scene_respects_explicit_scene_center(cpu_ctx, tmp_path):
    """The viewer path: cameras placed in an EXISTING model's local frame."""
    positions = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0)]
    _write_fake_processed_dir(tmp_path, positions)
    override = np.array([100.0, 0.0, 0.0])
    scene = load_waymo_scene(str(tmp_path), [0], (8, 6), cpu_ctx,
                             scene_center=override)
    (_, cam), = scene.frames
    assert torch.allclose(cam.position.cpu(),
                          torch.tensor([-100.0, 0.0, 0.0]), atol=1e-4)


@pytest.mark.parametrize("model", ["WAYMO_PINHOLE_UNRECTIFIED", "PINHOLE"])
def test_a_dataset_from_an_older_camera_model_is_refused(cpu_ctx, tmp_path, model):
    """Two ways the images can fail to be the camera the renderer assumes, and both are
    refused rather than silently trained on.

    WAYMO_PINHOLE_UNRECTIFIED: the lens distortion is still in the image (7 px at the
    periphery). PINHOLE: rectified, but treated as if one pose took the whole picture —
    which is off by a median of 4.7 px, because the sensor is read out over 45 ms while
    the car moves 0.6 m. Neither would make the loss curve look wrong; both would make the
    geometry wrong."""
    _write_fake_processed_dir(tmp_path, [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0)])
    with open(tmp_path / "transforms.json") as f:
        td = json.load(f)
    td["camera_model"] = model
    with open(tmp_path / "transforms.json", "w") as f:
        json.dump(td, f)

    with pytest.raises(ValueError, match="rolling-shutter timing"):
        load_waymo_scene(str(tmp_path), [0, 1], (8, 6), cpu_ctx)


def test_missing_camera_says_which_ones_exist(cpu_ctx, tmp_path):
    """The extractor's --cameras flag means a dataset may legitimately not have the
    camera being asked for. Say so, rather than dying on an empty-list index."""
    _write_fake_processed_dir(tmp_path, [(0.0, 0.0, 0.0)])

    with pytest.raises(ValueError, match="carries no SIDE_LEFT frames"):
        load_waymo_scene(str(tmp_path), [0], (8, 6), cpu_ctx, camera_name="SIDE_LEFT")


def test_scene_without_masks_reports_none(cpu_ctx, tmp_path):
    """A dataset extracted before dynamic masking still loads — it just cannot claim to
    exclude moving objects, and `has_masks` says so rather than silently passing None
    around as if it were a full mask."""
    _write_fake_processed_dir(tmp_path, [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0)])
    scene = load_waymo_scene(str(tmp_path), [0, 1], (8, 6), cpu_ctx)

    assert scene.masks == []
    assert not scene.has_masks


def test_scene_loads_one_binary_mask_per_frame(cpu_ctx, tmp_path):
    _write_fake_processed_dir(tmp_path, [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0)],
                              with_masks=True)
    scene = load_waymo_scene(str(tmp_path), [0, 1], (8, 6), cpu_ctx)

    assert scene.has_masks
    assert len(scene.masks) == 2
    for m in scene.masks:
        assert m.shape == (1, 6, 8)
        assert set(m.unique().tolist()) <= {0.0, 1.0}, "mask must stay binary"
        assert torch.all(m[:, :, :4] == 0.0)     # left half: dynamic
        assert torch.all(m[:, :, 4:] == 1.0)


def test_mask_stays_binary_when_resized(cpu_ctx, tmp_path):
    """Downsampling a mask with an averaging filter yields grey boundary pixels, and a
    half-masked pixel leaks half a car into the loss."""
    _write_fake_processed_dir(tmp_path, [(0.0, 0.0, 0.0)], with_masks=True)
    scene = load_waymo_scene(str(tmp_path), [0], (4, 3), cpu_ctx)

    m = scene.masks[0]
    assert m.shape == (1, 3, 4)
    assert set(m.unique().tolist()) <= {0.0, 1.0}


def test_mask_downsampling_never_loses_an_excluded_pixel(cpu_ctx, tmp_path):
    """A training pixel covers a block of native pixels, and is valid only if EVERY native
    pixel under it is. So the downsample must ERODE, not sample.

    Nearest-neighbour keeps the mask binary but picks one native pixel per block and
    ignores the rest. Over the real 198 masks, 0.305 % of training pixels came out valid
    while their own 4×4 native block contained excluded ones — a sliver of moving car in
    every frame, and nothing to announce it.

    Here: a single excluded native pixel, alone in its block, must survive the shrink.
    """
    (tmp_path / "images" / "front").mkdir(parents=True)
    (tmp_path / "masks" / "front").mkdir(parents=True)

    cv2.imwrite(str(tmp_path / "images/front/frame_0000.png"),
                np.zeros((8, 8, 3), np.uint8))
    mask = np.full((8, 8), 255, np.uint8)
    mask[1, 1] = 0                                  # one lonely excluded pixel
    cv2.imwrite(str(tmp_path / "masks/front/frame_0000.png"), mask)

    _write_transforms(tmp_path, [(0.0, 0.0, 0.0)], w=8, h=8, with_masks=True)

    scene = load_waymo_scene(str(tmp_path), [0], (4, 4), cpu_ctx)   # 2×2 blocks
    m = scene.masks[0]

    assert m[0, 0, 0] == 0.0, "the excluded pixel vanished in the downsample"
    assert m.sum() == 15, "erosion took more than the block it belonged to"


def test_save_and_load_scene_meta_roundtrip(cpu_ctx, tmp_path):
    positions = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (8.0, 0.0, 0.0)]
    _write_fake_processed_dir(tmp_path, positions)
    scene = load_waymo_scene(str(tmp_path), [0, 2], (8, 6), cpu_ctx)

    g = GaussianSet3D.from_point_cloud(torch.randn(5, 3), init_scale=0.1)
    model_path = str(tmp_path / "model.ply")
    save_gaussians_with_meta(g, model_path, scene, iterations=123,
                             test_frame_indices=[1])

    meta = load_scene_meta(model_path)
    assert meta is not None
    assert meta["iterations"] == 123
    assert meta["frame_indices"] == [0, 2]
    assert meta["test_frame_indices"] == [1]
    assert np.allclose(meta["scene_center"], scene.scene_center)
    assert load_scene_meta(str(tmp_path / "missing.ply")) is None


def test_save_rejects_a_test_split_the_model_was_trained_on(cpu_ctx, tmp_path):
    """A leaked split is worse than a crashed save: the evaluation still runs, still
    prints numbers, and the numbers are meaningless. Refuse it at the save."""
    positions = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (8.0, 0.0, 0.0)]
    _write_fake_processed_dir(tmp_path, positions)
    scene = load_waymo_scene(str(tmp_path), [0, 2], (8, 6), cpu_ctx)

    g = GaussianSet3D.from_point_cloud(torch.randn(5, 3), init_scale=0.1)
    with pytest.raises(ValueError, match="BOTH"):
        save_gaussians_with_meta(g, str(tmp_path / "m.ply"), scene, iterations=1,
                                 test_frame_indices=[2])


def test_save_creates_missing_parent_directory(cpu_ctx, tmp_path):
    """A fresh clone has no models/ directory, and the save is the LAST thing a
    multi-hour run does. Losing the run there is not an acceptable failure mode."""
    positions = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (8.0, 0.0, 0.0)]
    _write_fake_processed_dir(tmp_path, positions)
    scene = load_waymo_scene(str(tmp_path), [0, 2], (8, 6), cpu_ctx)

    g = GaussianSet3D.from_point_cloud(torch.randn(5, 3), init_scale=0.1)
    nested = tmp_path / "does" / "not" / "exist" / "model.ply"
    save_gaussians_with_meta(g, str(nested), scene, iterations=1,
                             test_frame_indices=[1])

    assert nested.exists()
    assert load_scene_meta(str(nested)) is not None


def test_resized_principal_point_uses_the_pixel_centre_convention(tmp_path, cpu_ctx):
    """Pixel index i names the CENTRE of pixel i, so the resize that produced the
    training images maps continuous coordinates as x' = (x + 0.5)·s − 0.5 — and the
    intrinsics must move the same way. The plain product c' = c·s shifted the camera
    +0.375 px against its own image at the 4× training downscale, on both axes, in
    every frame: a constant bias of the same order as the rolling-shutter model's
    entire residual."""
    _write_fake_processed_dir(tmp_path, positions=[[0.0, 0.0, 0.0]])

    # Downscale 8x6 -> 4x3 (s = 0.5). Native principal point (4.0, 3.0).
    scene = load_waymo_scene(str(tmp_path), [0], (4, 3), cpu_ctx)
    _, cam = scene.frames[0]

    assert cam.fx == pytest.approx(100.0 * 0.5)
    assert cam.cx == pytest.approx((4.0 + 0.5) * 0.5 - 0.5)   # 1.75, not 2.0
    assert cam.cy == pytest.approx((3.0 + 0.5) * 0.5 - 0.5)   # 1.25, not 1.5

    # At the native size the intrinsics must come through untouched — the convention
    # fix must not move a camera nobody resized.
    native = load_waymo_scene(str(tmp_path), [0], (8, 6), cpu_ctx)
    _, ncam = native.frames[0]
    assert ncam.cx == pytest.approx(4.0) and ncam.cy == pytest.approx(3.0)


def test_degenerate_rolling_shutter_timing_is_refused(cpu_ctx, tmp_path):
    """RS_UNKNOWN direction (or a non-positive sweep) would silently demote the
    camera to a global shutter — `is_global_shutter` treats both as 'no rolling
    shutter' — skipping the per-column projection this dataset exists to have.
    In a dataset that DECLARES PINHOLE_ROLLING_SHUTTER that is corrupt metadata,
    and the loader must refuse it, not quietly model a different camera."""
    import pytest

    for corrupt in ({"direction": 0},                        # RS_UNKNOWN
                    {"trigger_time": 0.045}):                # zero-length sweep
        root = tmp_path / f"d_{list(corrupt)[0]}"
        root.mkdir()
        _write_fake_processed_dir(root, [(0.0, 0.0, 0.0)])
        with open(root / "transforms.json") as f:
            td = json.load(f)
        td["frames"][0]["rolling_shutter"].update(corrupt)
        with open(root / "transforms.json", "w") as f:
            json.dump(td, f)

        with pytest.raises(ValueError, match="degenerate rolling-shutter"):
            load_waymo_scene(str(root), [0], (8, 6), cpu_ctx,
                             extent_over="trajectory")


def test_unknown_direction_and_nan_timing_are_refused(cpu_ctx, tmp_path):
    """An unrecognised direction enum only explodes at projection time, and NaN
    timing passes every `> 0` comparison by failing all of them — both walk a
    corrupt camera into the renderer unless something refuses them. Since the
    RollingShutter dataclass validates at construction, these die in the PARSER
    (with its messages); the loader's own check remains for the cases the
    dataclass legitimately allows (global shutter, zero-length readout)."""
    import pytest

    for tag, corrupt, msg in (
            ("enum", {"direction": 99},              "RollingShutterReadOutDirection"),
            ("nan",  {"readout_done": float("nan")}, "capture timing")):
        root = tmp_path / f"d_{tag}"
        root.mkdir()
        _write_fake_processed_dir(root, [(0.0, 0.0, 0.0)])
        with open(root / "transforms.json") as f:
            td = json.load(f)
        td["frames"][0]["rolling_shutter"].update(corrupt)
        with open(root / "transforms.json", "w") as f:
            json.dump(td, f)

        with pytest.raises(ValueError, match=msg):
            load_waymo_scene(str(root), [0], (8, 6), cpu_ctx,
                             extent_over="trajectory")


def test_an_image_reference_outside_the_dataset_is_refused(cpu_ctx, tmp_path):
    """The manifest vouches only for files INSIDE the dataset; a `../` file_path
    points past its reach, so the same dataset identity could load different
    training data."""
    import pytest

    root = tmp_path / "d"
    root.mkdir()
    _write_fake_processed_dir(root, [(0.0, 0.0, 0.0)])
    cv2.imwrite(str(tmp_path / "outside.png"), np.zeros((6, 8, 3), np.uint8))
    with open(root / "transforms.json") as f:
        td = json.load(f)
    td["frames"][0]["file_path"] = "../outside.png"
    with open(root / "transforms.json", "w") as f:
        json.dump(td, f)

    with pytest.raises(ValueError, match="OUTSIDE the dataset"):
        load_waymo_scene(str(root), [0], (8, 6), cpu_ctx, extent_over="trajectory")


def test_sidecar_copies_the_code_identity_and_guards_it(cpu_ctx, tmp_path):
    """The final PLY sidecar labels the model with the code the run STARTED on —
    and refuses to save at all if the tree has moved to another commit since. A
    fresh save-time git_commit() once put commit B on a model trained under A."""
    import pytest

    from micro_splatting.data.model_store import load_scene_meta, save_gaussians_with_meta
    from micro_splatting.data.provenance import git_commit
    from micro_splatting.data.waymo import WaymoScene

    current = git_commit()
    if current is None:
        pytest.skip("not inside a git repository")

    torch.manual_seed(0)
    model = GaussianSet3D.from_point_cloud(torch.randn(8, 3), init_scale=0.1)
    scene = WaymoScene(frames=[], masks=[], scene_center=np.zeros(3), scene_extent=1.0,
                       center_frame=0, frame_indices=[0], camera_name="FRONT",
                       render_size=(8, 6))

    # Copied verbatim into the sidecar when the tree still matches.
    path = str(tmp_path / "model.ply")
    save_gaussians_with_meta(model, path, scene, iterations=1, test_frame_indices=[],
                             code_identity=current)
    assert load_scene_meta(path)["provenance"]["git"] == current

    # Refused outright when the run claims to have started at another commit.
    with pytest.raises(ValueError, match="changed mid-run"):
        save_gaussians_with_meta(model, str(tmp_path / "m2.ply"), scene, iterations=1,
                                 test_frame_indices=[],
                                 code_identity={"commit": "0" * 40, "dirty": False})
