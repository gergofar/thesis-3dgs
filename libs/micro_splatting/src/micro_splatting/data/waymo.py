"""Loading a Waymo scene: the axis convention, the local frame, the scene extent.

The on-disk format is `waymo_scene`'s — the same package the extractor writes it with.
What lives HERE is everything that needs torch or a Camera: the conversion out of the
Waymo axis convention, the re-centring that keeps float32 precision usable, and the
tensors the trainer consumes. The model/sidecar contract lives in ``model_store``, and
the LiDAR's roles in ``lidar``.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from waymo_scene import transforms
from waymo_scene.layout import MASK_VALID

from micro_splatting.data.camera import Camera
from micro_splatting.data.rolling_shutter import RollingShutterModel
from micro_splatting.utils.device_context import DeviceContext

# Waymo camera axes (X = optical, Y = left, Z = up) → OpenCV (Z = optical,
# X = right, Y = down). The single place this permutation is defined.
WAYMO_TO_OPENCV = np.array([
    [0., -1.,  0., 0.],
    [0.,  0., -1., 0.],
    [1.,  0.,  0., 0.],
    [0.,  0.,  0., 1.],
])


def _resolve_inside(processed_dir: str, rel_path: str, what: str) -> str:
    """Resolve a transforms.json file reference, refusing paths that leave the dataset.

    The manifest verifier proves every file INSIDE the dataset matches its hash — but
    a `file_path` of `../outside.png` points at a file the manifest never covers, so
    the same manifest identity could load different training data. realpath, so a
    symlink cannot do what `../` no longer can. (An inside-but-unlisted file is the
    verifier's job: it flags those as `unlisted`.)

    processed_dir:  the dataset root
    rel_path:       the reference as written in transforms.json
    what:           for the error message — "image", "mask"

    Returns: str — the absolute path, proven inside the dataset
    """
    root = os.path.realpath(processed_dir)
    full = os.path.realpath(os.path.join(root, rel_path))
    if os.path.isabs(rel_path) or not full.startswith(root + os.sep):
        raise ValueError(
            f"transforms.json references an {what} OUTSIDE the dataset: {rel_path!r}. "
            f"Files beyond {processed_dir} are outside the manifest's reach — the "
            f"dataset identity could stay the same while this file changes. Corrupt "
            f"or tampered index; re-run the extractor."
        )
    return full


def cameras_extent(frames: list[dict]) -> float:
    """Reference `getNerfppNorm`: 1.1 × the radius of the camera bounding sphere.

    Every extent-relative paper quantity (the position-LR scale, the 0.01·extent
    split threshold, the 0.1·extent world-space prune) is defined against THIS
    extent — not against the LiDAR cloud's.

    frames:  transforms.json entries, each with a 4×4 ``transform_matrix``

    Returns: float — scene extent in meters
    """
    centers = np.array([np.asarray(f["transform_matrix"])[:3, 3] for f in frames])
    return 1.1 * float(np.linalg.norm(centers - centers.mean(axis=0), axis=1).max())


@dataclass
class WaymoScene:
    """A training pool: target images, cameras, and the local frame they live in.

    frames:         list of (target CHW in [0, 1], Camera)
    masks:          list of (1, H, W) float32 in {0, 1} — 0 on the dynamic objects a
                    static model must not be asked to explain; empty when the dataset
                    carries no masks (a pre-masking extraction)
    scene_center:   (3,) float64 — world point the local frame is centred on
    scene_extent:   float — reference extent of the training cameras
    center_frame:   index of the frame that defined the centre
    frame_indices:  dataset indices making up the pool
    camera_name:    Waymo camera the pool was drawn from
    render_size:    (width, height) the images were resized to
    """

    frames: list[tuple[torch.Tensor, Camera]]
    masks: list[torch.Tensor]
    scene_center: np.ndarray
    scene_extent: float
    center_frame: int
    frame_indices: list[int]
    camera_name: str
    render_size: tuple[int, int]

    @property
    def has_masks(self) -> bool:
        """Whether this dataset carries dynamic-object masks."""
        return len(self.masks) == len(self.frames) and len(self.masks) > 0


def load_waymo_scene(
    processed_dir: str,
    frame_indices: list[int],
    render_size: tuple[int, int],
    ctx: DeviceContext,
    camera_name: str = "FRONT",
    center_frame: int | None = None,
    scene_center: np.ndarray | None = None,
    extent_over: str = "pool",
) -> WaymoScene:
    """Build a training pool of target images and OpenCV cameras in a local frame.

    Waymo world coordinates sit ~1e4 m from the origin, which wrecks float32
    precision, so everything is re-centred on ``scene_center``. Pass it explicitly to
    place cameras in an EXISTING model's frame (see ``model_store.load_scene_meta``).

    processed_dir:  extractor output directory
    frame_indices:  which frames of ``camera_name`` form the pool
    render_size:    (width, height) the images are resized to
    ctx:            device/dtype context
    camera_name:    Waymo camera, e.g. "FRONT"
    center_frame:   frame whose camera position defines the origin; None → middle
    scene_center:   explicit origin, overriding ``center_frame``
    extent_over:    "pool" (the reference definition) or "trajectory" (the whole
                    drive — an off-paper fallback, because a one-camera pool has a
                    degenerate extent of 0)

    Returns: WaymoScene
    """
    td = transforms.read(processed_dir)
    if not transforms.has_rolling_shutter(td):
        raise ValueError(
            f"{processed_dir} was extracted without the rolling-shutter timing "
            f"(camera_model={td.get('camera_model')!r}). A Waymo camera reads its sensor "
            f"out over ~45 ms while the car covers ~0.6 m, so an image has a pose per "
            f"COLUMN — assuming one pose puts every projection a median of 4.7 px (p95 "
            f"25 px) from where Waymo puts it, which is more than the lens distortion this "
            f"pipeline already rectifies away. Re-run the extractor."
        )

    # Index BY frame_index, not by position. A camera missing from one frame would shift
    # every later entry, and the sweeps — which are loaded by frame index — would then be
    # paired with the wrong camera. Nothing would raise; the scene would just be subtly,
    # unfixably wrong.
    by_index = {f["frame_index"]: f for f in td["frames"] if f["camera"] == camera_name}
    if not by_index:
        available = sorted({f["camera"] for f in td["frames"]})
        raise ValueError(
            f"{processed_dir} carries no {camera_name} frames. Extracted cameras: "
            f"{available or 'none'}. Re-run the extractor with --cameras."
        )
    missing = [i for i in frame_indices if i not in by_index]
    if missing:
        raise ValueError(
            f"{processed_dir} has no {camera_name} frames {missing[:5]}"
            f"{'...' if len(missing) > 5 else ''} — the segment holds "
            f"{min(by_index)}..{max(by_index)}"
        )

    if extent_over not in ("pool", "trajectory"):
        raise ValueError(f"extent_over must be 'pool' or 'trajectory', got {extent_over!r}")
    extent_frames = (list(by_index.values()) if extent_over == "trajectory"
                     else [by_index[i] for i in frame_indices])

    if center_frame is None:
        center_frame = frame_indices[len(frame_indices) // 2]
    if scene_center is None:
        scene_center = np.asarray(by_index[center_frame]["transform_matrix"])[:3, 3].copy()
    scene_center = np.asarray(scene_center, dtype=np.float64)
    T_center = np.eye(4)
    T_center[:3, 3] = scene_center

    intr   = td["cameras"][camera_name]
    W, H   = render_size
    sx, sy = W / intr["w"], H / intr["h"]
    fx, fy = intr["fl_x"] * sx, intr["fl_y"] * sy
    # The principal point does NOT scale as c' = c·s. Pixel indices name pixel CENTRES
    # (index 0 is the sample at 0.5 of a pixel), so the resize that produced the training
    # images maps continuous coordinates as x' = (x + 0.5)·s − 0.5 — and the intrinsics
    # must move the same way or the camera is shifted relative to its own image. The
    # plain product was off by +0.375 px on both axes at the 4× downscale: a constant
    # bias comparable to the rolling-shutter model's whole residual, applied to every
    # pixel of every frame.
    cx = (intr["cx"] + 0.5) * sx - 0.5
    cy = (intr["cy"] + 0.5) * sy - 0.5

    frames: list[tuple[torch.Tensor, Camera]] = []
    masks:  list[torch.Tensor] = []
    for i in frame_indices:
        fr  = by_index[i]
        c2w = np.asarray(fr["transform_matrix"])
        w2c = (WAYMO_TO_OPENCV @ np.linalg.inv(c2w) @ T_center).astype(np.float32)

        # The per-column poses. The nominal matrix above is kept for the scene centre,
        # the extent and the cull; the projection goes through these.
        rs = transforms.rolling_shutter_from_dict(fr["rolling_shutter"], None)
        cam_to_vehicle = np.linalg.inv(rs.pose) @ c2w

        rs_model = RollingShutterModel.build(
            rs, cam_to_vehicle, WAYMO_TO_OPENCV, scene_center,
            device=ctx.device, dtype=ctx.dtype,
        )
        # FAIL CLOSED on any degenerate timing. The dataset-level check above only
        # proves the extraction RECORDED rolling-shutter metadata; a frame could
        # still carry (a) UNKNOWN/global direction or a non-positive sweep, which
        # `is_global_shutter` silently demotes to "no rolling shutter" — a median
        # 4.7 px error wearing a valid-looking camera; (b) an UNRECOGNISED direction
        # enum, which only explodes at projection time; or (c) NaN timing, which
        # passes every `> 0` comparison by failing all of them and walks NaN geometry
        # straight into the renderer.
        rs_valid = (
            rs_model.direction in (1, 2, 3, 4)
            and math.isfinite(rs_model.readout) and rs_model.readout > 0.0
            and math.isfinite(rs_model.dt_trigger)
            and bool(np.isfinite(np.asarray(rs.pose)).all())
            and bool(np.isfinite(np.asarray(rs.velocity)).all())
        )
        if not rs_valid:
            raise ValueError(
                f"frame {i} ({camera_name}): degenerate rolling-shutter metadata "
                f"(direction={rs_model.direction}, sweep={rs_model.readout!r} s, "
                f"trigger offset={rs_model.dt_trigger!r} s) in a dataset that "
                f"declares camera_model=PINHOLE_ROLLING_SHUTTER. This is corrupt "
                f"metadata, not a global-shutter camera — re-run the extractor."
            )

        cam = Camera(
            width=W, height=H, fx=fx, fy=fy, cx=cx, cy=cy,
            world_to_camera_matrix=torch.tensor(w2c, device=ctx.device),
            ctx=ctx,
            rolling_shutter=rs_model,
        )
        img_path = _resolve_inside(processed_dir, fr["file_path"], "image")
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(img_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, render_size, interpolation=cv2.INTER_AREA)
        target = (torch.from_numpy(rgb).to(ctx.device, ctx.dtype)
                  .permute(2, 0, 1) / 255.0)
        frames.append((target, cam))

        if "mask_path" in fr:
            masks.append(_load_mask(processed_dir, fr["mask_path"], render_size, ctx))

    if masks and len(masks) != len(frames):
        raise ValueError(
            "some frames carry a mask_path and others do not — a partially masked pool "
            "would train and evaluate different frames under different rules"
        )

    return WaymoScene(
        frames=frames,
        masks=masks,
        scene_center=scene_center,
        scene_extent=cameras_extent(extent_frames),
        center_frame=center_frame,
        frame_indices=list(frame_indices),
        camera_name=camera_name,
        render_size=(W, H),
    )


def _load_mask(
    processed_dir: str,
    rel_path: str,
    render_size: tuple[int, int],
    ctx: DeviceContext,
) -> torch.Tensor:
    """Load one dynamic-object mask and shrink it CONSERVATIVELY to the render resolution.

    A training pixel covers a whole block of native pixels, and it is valid only if EVERY
    native pixel under it is. So the downsample is a MIN over each block — erode, not
    sample.

    Nearest-neighbour, which this used to do, keeps the mask binary but picks one native
    pixel per block and ignores the rest: measured over the real 198 masks, 0.305 % of
    training pixels came out valid while their own 4×4 native block contained excluded
    ones. A third of a percent of every frame quietly carrying a sliver of moving car is
    exactly the kind of error that never announces itself.

    processed_dir:  extractor output directory
    rel_path:       the mask's path within it
    render_size:    (width, height) to resize to
    ctx:            device/dtype context

    Returns: (1, H, W) float32 in {0, 1} — 1 where the pixel counts
    """
    path = _resolve_inside(processed_dir, rel_path, "mask")
    raw  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(path)

    valid = torch.from_numpy((raw == MASK_VALID).astype(np.float32))
    W, H = render_size
    if valid.shape != (H, W):
        # −max-pool(−x) is min-pool: a block survives only if every native pixel in it did.
        # adaptive_max_pool2d handles a non-integer scale by covering the whole block, so
        # nothing falls between the output pixels.
        valid = -torch.nn.functional.adaptive_max_pool2d(
            -valid.unsqueeze(0).unsqueeze(0), output_size=(H, W)
        ).squeeze(0).squeeze(0)

    return (valid > 0.5).to(device=ctx.device, dtype=ctx.dtype).unsqueeze(0)
