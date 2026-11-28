"""Waymo Open Dataset extractor.

Reads one .tfrecord segment and writes the layout the training code expects. The layout
itself, the file formats, the camera model and the box geometry all live in the shared
`waymo_scene` package — this module only knows how to get data OUT of the Waymo protos
and hand it over. Anything both the extractor and the training code have to agree about
is defined once, there, so the two cannot drift apart.

What it emits:

  images/<cam>/frame_XXXX.png   RECTIFIED camera images (ideal pinhole)
  masks/<cam>/frame_XXXX.png    255 = usable, 0 = moving object or no rectified source
  lidar/frame_XXXX.npz          that frame's OWN sweep: xyz + rgb + dynamic flag
  transforms.json               poses, full intrinsics, provenance
  LiDAR_{full,static,sparse}.ply  diagnostics only — training reads the sweeps

Three properties are deliberate, and each replaces something an earlier version got
wrong:

1. **Per-frame sweeps, not one aggregated cloud.** The consumer decides what to
   aggregate, which is the only way a train/test split can be honoured. Colouring the
   initial points from *every* frame's cameras leaked held-out RGB straight into the
   model, and supervising depth from an all-frames cloud gives a frame geometry it never
   observed.

2. **Dynamic objects are identified once, from the 3D boxes, and masked out of BOTH the
   LiDAR and the images.** A static reconstruction that keeps moving cars in the cloud
   smears them across their trajectories; one that keeps them in the photometric loss
   asks finite Gaussians to explain a car that is not there any more. Same boxes for
   both masks, so they cannot disagree. PARKED vehicles are kept — they are genuine
   static background, and "dynamic" means *observed to move*.

3. **Images are rectified onto the ideal pinhole model the renderer assumes.** Waymo's
   FRONT camera is off by up to 7 px at training resolution near the edges (k2 = −0.32);
   left in, the photometric loss spends the whole run dragging Gaussians away from where
   the LiDAR puts them. Colouring happens BEFORE rectification, because Waymo's
   `camera_projections` are coordinates in the DISTORTED image. See `waymo_scene.cameras`.

Runs inside the Docker image, which carries the Waymo SDK.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import platform
import shutil
import sys

import cv2
import numpy as np
import tensorflow as tf
from waymo_open_dataset import dataset_pb2 as open_dataset
from waymo_open_dataset.utils import frame_utils

from waymo_scene import layout, ply, transforms
from waymo_scene.boxes import (
    BOX_DILATION_M,
    DYNAMIC_DISPLACEMENT_M,
    MASK_DILATION_PX,
    classify_dynamic_tracks,
    mask_from_boxes,
    points_in_box,
)
from waymo_scene.cameras import (
    CameraModel,
    distorted_to_rectified,
    rectify,
    reprojection_error,
    undistort_maps,
    validity_mask,
)
from waymo_scene.layout import MASK_VALID
from waymo_scene.sweeps import write_sweep

DEFAULT_RAW_DIR = '/app/data/waymo/raw'
DEFAULT_OUT_DIR = '/app/data/waymo/processed'

# Colourisation priority: when a LiDAR point projects into several cameras, the earlier
# one here wins.
CAMERA_PRIORITY = [
    open_dataset.CameraName.FRONT,
    open_dataset.CameraName.FRONT_LEFT,
    open_dataset.CameraName.FRONT_RIGHT,
    open_dataset.CameraName.SIDE_LEFT,
    open_dataset.CameraName.SIDE_RIGHT,
]

# ── Which cameras to extract.
#
#    Training currently uses the FRONT camera alone, and extracting all five
#    costs ~5× the disk and the time for images nothing reads. But the choice is not
#    only about storage: the selected set is ALSO the set the LiDAR points are coloured
#    from, so a narrower selection means fewer points carry an observed colour and the
#    initialization pool shrinks. That is the honest behaviour — a point whose colour
#    came from a camera the training never uses is information the model should not have —
#    and it is why this is one flag rather than two.
CAMERA_SETS = {
    "front":  [open_dataset.CameraName.FRONT],
    "front3": [open_dataset.CameraName.FRONT,
               open_dataset.CameraName.FRONT_LEFT,
               open_dataset.CameraName.FRONT_RIGHT],
    "all":    list(CAMERA_PRIORITY),
}


def _cam_label(name: int) -> str:
    """Map a camera enum to its upper-case name, e.g. 'FRONT_LEFT'.

    The doubled ``.Name.Name`` is intentional: ``CameraName`` is a proto message with a
    nested enum also called ``Name``, whose int→string lookup is itself ``Name``.
    """
    return open_dataset.CameraName.Name.Name(name)


# ─── Waymo protos → the plain arrays waymo_scene works on ───────────────────

def _camera_model(calib) -> CameraModel:
    """One Waymo camera calibration as a CameraModel.

    Waymo packs the intrinsics as [f_u, f_v, c_u, c_v, k1, k2, p1, p2, k3]. The first
    version of this extractor kept only the first four and dropped the rest, which made
    the pinhole approximation invisible: no way to measure the error, no way to rectify.
    """
    k = list(calib.intrinsic)
    return CameraModel(
        fx=k[0], fy=k[1], cx=k[2], cy=k[3],
        width=calib.width, height=calib.height,
        k1=k[4], k2=k[5], p1=k[6], p2=k[7], k3=k[8],
    )


def _box_arrays(box):
    """One Waymo label box as (centre, full extents, heading)."""
    return (
        np.array([box.center_x, box.center_y, box.center_z]),
        np.array([box.length, box.width, box.height]),
        float(box.heading),
    )


def scan_dynamic_tracks(
    tfrecord_path: str,
    displacement_threshold: float = DYNAMIC_DISPLACEMENT_M,
) -> tuple[set, int]:
    """First pass: which labelled tracks actually MOVE during the segment.

    Reads only poses and labels — no image decode, no range-image conversion — so it
    costs a small fraction of the extraction. The centres are lifted into WORLD
    coordinates first, because a parked car has a large *vehicle-frame* velocity purely
    from the ego car driving past it.

    tfrecord_path:           the segment to scan
    displacement_threshold:  metres of centre travel above which a track is dynamic

    Returns:
      dynamic_ids:  set of track ids observed to move
      n_tracks:     how many tracks were seen in total
    """
    centers: dict[str, list[np.ndarray]] = {}

    for data in tf.data.TFRecordDataset(tfrecord_path, compression_type=''):
        frame = open_dataset.Frame()
        frame.ParseFromString(data.numpy())
        pose = np.array(frame.pose.transform).reshape(4, 4)

        for label in frame.laser_labels:
            c = np.array([label.box.center_x, label.box.center_y, label.box.center_z, 1.0])
            centers.setdefault(label.id, []).append((pose @ c)[:3])

    tracks  = {tid: np.stack(pts) for tid, pts in centers.items()}
    dynamic = classify_dynamic_tracks(tracks, displacement_threshold)

    # What the discarded approximation would have decided. Dynamic tracks are cut from the
    # initialization, the loss AND the evaluation mask, so a track condemned in error also
    # stops being scored — the metrics improve and nothing complains. Print the difference
    # so the segment's actual number is on the record rather than assumed to be zero.
    bounded = {
        tid for tid, c in tracks.items()
        if c.shape[0] >= 2
        and float(np.linalg.norm(c - c.mean(axis=0), axis=1).max()) * 2.0
        > displacement_threshold
    }
    condemned = bounded - dynamic
    if condemned:
        print(f"  the old 2x-max-deviation bound would have wrongly marked "
              f"{len(condemned)} static track(s) as dynamic")

    return dynamic, len(tracks)


def _camera_box_arrays(label, camera_label: str):
    """The box as THIS camera saw it, falling back to the LiDAR box.

    Waymo ships two boxes per label, and the difference is not decoration. `box` is where
    the object was at LiDAR time; `camera_synced_box` is where it was when the camera's
    rows were read out, corrected for ego motion, object motion and the rolling shutter.
    On this segment the two centres differ by a median of 6.3 cm and up to 85 cm.

    So: the LiDAR returns are masked with `box` (they are LiDAR-time data), and the IMAGE
    is masked with `camera_synced_box` (it is camera-time data). Using one for both puts
    the mask next to the car rather than on it.

    But the synced box is synced to ONE camera — `most_visible_camera_name` names it —
    because the five cameras read out at five different instants and there is no single
    "camera time". For any other camera the synced box describes a moment that camera
    did not photograph, and can sit FARTHER from the truth than the LiDAR box it was
    meant to improve on: this segment has 392 dynamic boxes synced to a non-FRONT camera
    that were nevertheless being applied to the FRONT mask. Those fall back to `box`.

    label:         the laser label
    camera_label:  the camera the mask is being built for, e.g. "FRONT"
    """
    if (label.HasField("camera_synced_box")
            and label.most_visible_camera_name == camera_label):
        return _box_arrays(label.camera_synced_box)
    return _box_arrays(label.box)


def build_dynamic_point_mask(frame, dynamic_ids: set, points_vehicle: np.ndarray) -> np.ndarray:
    """Which of this frame's LiDAR returns fell inside a moving object's box.

    Uses the LIDAR-time box, because these are LiDAR-time points. The image masks use the
    camera-synced box for the same reason in reverse — both come from the same label, so
    they cannot disagree about *which* objects are dynamic, only about where each one was
    at the two different instants it was observed.
    """
    is_dynamic = np.zeros(points_vehicle.shape[0], dtype=bool)
    for label in frame.laser_labels:
        if label.id in dynamic_ids:
            center, dims, heading = _box_arrays(label.box)
            is_dynamic |= points_in_box(points_vehicle, center, dims, heading,
                                        dilation=BOX_DILATION_M)
    return is_dynamic


def colourise_lidar_points(
    cp_all: np.ndarray,
    raw_images: dict,
    cameras: list[int],
    exclusion_masks: dict | None = None,
    cam_models: dict | None = None,
):
    """Give every LiDAR point the colour of the highest-priority camera that saw it.

    ``raw_images`` must hold the RAW, DISTORTED images: Waymo's `camera_projections` are
    pixel coordinates in the distorted frame, so they index those pixels and nothing
    else. Colour first, rectify afterwards — the other order samples the wrong pixel by
    several pixels at the periphery, and looks perfectly fine while doing it.

    Only the SELECTED cameras contribute. A point coloured by a camera the training never
    uses carries information the model has no right to.

    And only from UNMASKED pixels. A static point behind a moving car projects into the
    car — occlusion is not in `camera_projections` — so sampling blindly gives a wall the
    colour of the bus that drove past it, and that point then seeds a Gaussian. Measured
    on this segment before the check existed: 10.6 % of the static coloured points took
    their RGB from a pixel the pipeline itself had declared unsupervisable, and 11.7 % of
    init voxels had EVERY sample from such pixels. The exclusion mask lives in RECTIFIED
    space and the projections in RAW space, so the sample coordinates are carried across
    the distortion model to be checked. A rejected sample leaves the point uncoloured:
    "no colour" is recoverable downstream, a wrong colour is not.

    cp_all:           (N, 6) — [cam1, x1, y1, cam2, x2, y2] projection slots
    raw_images:       {camera enum: (H, W, 3) uint8 RGB} — raw, not rectified
    cameras:          the selected cameras, in colourisation priority order
    exclusion_masks:  {camera enum: (H, W) uint8} — MASK_VALID where supervisable,
                      in RECTIFIED pixel space; None skips the check (tests only)
    cam_models:       {camera enum: CameraModel} — the DISTORTED calibrations, needed
                      to map raw sample coordinates onto the masks

    Returns:
      colors:    (N, 3) uint8 — per-point RGB, neutral grey where nothing saw it
      coloured:  (N,) bool — True where the colour came from a real, unmasked projection
    """
    N        = cp_all.shape[0]
    colors   = np.full((N, 3), 128, dtype=np.uint8)
    coloured = np.zeros(N, dtype=bool)

    for cam in cameras:
        if cam not in raw_images:
            continue
        img = raw_images[cam]
        H_img, W_img = img.shape[:2]
        for slot_cam, slot_x, slot_y in [(0, 1, 2), (3, 4, 5)]:
            sel = (cp_all[:, slot_cam] == cam) & (~coloured)
            if not sel.any():
                continue
            px = np.clip(cp_all[sel, slot_x].astype(np.int32), 0, W_img - 1)
            py = np.clip(cp_all[sel, slot_y].astype(np.int32), 0, H_img - 1)

            ok = np.ones(px.shape[0], dtype=bool)
            if exclusion_masks is not None and cam in exclusion_masks:
                rx, ry = distorted_to_rectified(px.astype(np.float64),
                                                py.astype(np.float64),
                                                cam_models[cam])
                rxi = np.round(rx).astype(np.int64)
                ryi = np.round(ry).astype(np.int64)
                inside = ((rxi >= 0) & (rxi < W_img) & (ryi >= 0) & (ryi < H_img))
                ok &= inside
                m = exclusion_masks[cam]
                ok[inside] &= m[ryi[inside], rxi[inside]] == MASK_VALID

            take = np.where(sel)[0][ok]
            colors[take] = img[py[ok], px[ok]]
            coloured[take] = True

    return colors, coloured


# ─── Extraction ─────────────────────────────────────────────────────────────

def _imwrite_checked(path: str, image: np.ndarray) -> None:
    """cv2.imwrite returns False instead of raising. Do not let that pass silently."""
    if not cv2.imwrite(path, image):
        raise IOError(f"cv2.imwrite failed: {path}")


def extract_waymo_segment(
    tfrecord_path: str,
    output_dir: str,
    cameras: list[int],
    camera_set_name: str,
    sparse_stride: int = 10,
    displacement_threshold: float = DYNAMIC_DISPLACEMENT_M,
) -> None:
    """Extract one segment.

    Camera poses are written as ``vehicle_pose @ cam_to_vehicle`` — camera-to-world in
    the WAYMO convention. The consumer converts; see
    micro_splatting.data.waymo.WAYMO_TO_OPENCV.

    tfrecord_path:           the segment to read
    output_dir:              where to write
    cameras:                 which cameras to extract and colour from
    camera_set_name:         the name of that selection, for provenance
    sparse_stride:           keep every Nth point for the sparse diagnostic cloud
    displacement_threshold:  metres of travel above which a track counts as dynamic

    Returns: None
    """
    print(f"Segment : {os.path.basename(tfrecord_path)}")
    print(f"Cameras : {camera_set_name} ({', '.join(_cam_label(c) for c in cameras)})")

    print("Pass 1/2 — classifying tracks as static or dynamic ...")
    dynamic_ids, n_tracks = scan_dynamic_tracks(tfrecord_path, displacement_threshold)
    print(f"  {len(dynamic_ids)} of {n_tracks} tracks travel more than "
          f"{displacement_threshold} m — masked out of the LiDAR and the images")

    for cam in cameras:
        label = _cam_label(cam)
        os.makedirs(os.path.join(output_dir, layout.IMAGES_DIR, label.lower()), exist_ok=True)
        os.makedirs(os.path.join(output_dir, layout.MASKS_DIR,  label.lower()), exist_ok=True)

    models:   dict[int, CameraModel] = {}
    extrinsic: dict[int, np.ndarray] = {}
    maps:     dict[int, tuple] = {}
    valid:    dict[int, np.ndarray] = {}
    rs_direction: dict[int, int] = {}

    index = {
        # Lens distortion rectified away AND the per-image rolling-shutter timing recorded,
        # so the renderer can reproduce the camera that actually took each picture.
        "camera_model": transforms.MODEL_PINHOLE_RS,
        "segment":      os.path.basename(tfrecord_path),
        "extractor": {
            "camera_set":            camera_set_name,
            "colour_mask_checked":   True,
            "rectified":             True,
            "rolling_shutter":       True,
            "camera_synced_boxes":   "most_visible_only",
            "dynamic_displacement_m": displacement_threshold,
            "box_dilation_m":         BOX_DILATION_M,
            "mask_dilation_px":       MASK_DILATION_PX,
        },
        "cameras": {},
        "frames":  [],
    }

    frame_count = calibrated = 0
    coloured_total = points_total = dynamic_total = 0
    global_points: list[np.ndarray] = []
    global_colors: list[np.ndarray] = []
    global_dyn:    list[np.ndarray] = []

    print("Pass 2/2 — extracting ...")
    for data in tf.data.TFRecordDataset(tfrecord_path, compression_type=''):
        frame = open_dataset.Frame()
        frame.ParseFromString(data.numpy())

        if not calibrated:
            for calib in frame.context.camera_calibrations:
                if calib.name not in cameras:
                    continue
                cam = _camera_model(calib)
                models[calib.name]       = cam
                extrinsic[calib.name]    = np.array(calib.extrinsic.transform).reshape(4, 4)
                maps[calib.name]         = undistort_maps(cam)
                valid[calib.name]        = validity_mask(cam, maps[calib.name])
                rs_direction[calib.name] = calib.rolling_shutter_direction

                index["cameras"][_cam_label(calib.name)] = transforms.camera_to_dict(
                    cam, rectified=True)
                index["cameras"][_cam_label(calib.name)]["rolling_shutter_direction"] = \
                    int(calib.rolling_shutter_direction)

                # Print what the rectification is actually buying, per camera. The
                # decision to rectify at all was once made by guessing that the
                # distortion was "probably small"; it is not, and now nobody has to
                # guess.
                e = reprojection_error(cam)
                print(f"  {_cam_label(calib.name):12s} distortion removed: "
                      f"max {e.max():5.1f} px, p95 {np.percentile(e, 95):4.1f} px "
                      f"(native {cam.width}x{cam.height}); "
                      f"{100 * (~valid[calib.name]).mean():.2f}% of pixels have no source")

            index["context_name"] = frame.context.name
            calibrated = 1

        vehicle_pose = np.array(frame.pose.transform).reshape(4, 4)

        raw_images: dict[int, np.ndarray] = {}
        frame_masks: dict[int, np.ndarray] = {}
        for camera_image in frame.images:
            if camera_image.name not in cameras:
                continue
            name  = camera_image.name
            cam   = models[name]
            label = _cam_label(name)

            # The RAW image is kept for LiDAR colouring — Waymo's camera_projections are
            # coordinates in the DISTORTED frame, so they index these pixels.
            raw = tf.image.decode_jpeg(camera_image.image).numpy()
            raw_images[name] = raw

            # The RECTIFIED image is the training target.
            rect = rectify(raw, maps[name])
            rel  = layout.image_path(label, frame_count)
            _imwrite_checked(os.path.join(output_dir, rel),
                             cv2.cvtColor(rect, cv2.COLOR_RGB2BGR))

            # The mask uses the CAMERA-SYNCED box: where the object was when the camera's
            # rows were read out, not where it was at LiDAR time. On this segment those
            # centres differ by a median of 6.3 cm and up to 85 cm — enough to put the
            # mask beside a car rather than on it.
            boxes = [_camera_box_arrays(l, label) for l in frame.laser_labels
                     if l.id in dynamic_ids]
            mask  = mask_from_boxes(boxes, extrinsic[name], cam,
                                    dilation_px=MASK_DILATION_PX, valid=valid[name])
            frame_masks[name] = mask
            mask_rel = layout.mask_path(label, frame_count)
            _imwrite_checked(os.path.join(output_dir, mask_rel), mask)

            index["frames"].append({
                "file_path":        rel,
                "mask_path":        mask_rel,
                "camera":           label,
                "frame_index":      frame_count,
                "timestamp_micros": int(frame.timestamp_micros),
                # The nominal pose, kept for the scene centre and the extent. It is NOT
                # the pose the picture was taken from — there isn't one; see below.
                "transform_matrix": (vehicle_pose @ extrinsic[name]).tolist(),
                # The pose per COLUMN, which is what actually took the picture. The sensor
                # is read out over ~45 ms while the car covers ~0.6 m, so an image has a
                # pose per column and not one pose. Without these fields the renderer is
                # 4.7 px (median) from where Waymo puts things.
                "rolling_shutter":  transforms.rolling_shutter_to_dict(
                    camera_image, rs_direction[name]),
                "lidar_sweep":      layout.sweep_path(frame_count),
            })

        (range_images, camera_projections, _, range_image_top_pose) = \
            frame_utils.parse_range_image_and_camera_projection(frame)
        points, cp_points = frame_utils.convert_range_image_to_point_cloud(
            frame, range_images, camera_projections, range_image_top_pose)

        points_all = np.concatenate(points, axis=0)     # VEHICLE frame
        cp_all     = np.concatenate(cp_points, axis=0)

        is_dynamic = build_dynamic_point_mask(frame, dynamic_ids, points_all)

        hom          = np.hstack((points_all, np.ones((points_all.shape[0], 1))))
        points_world = (vehicle_pose @ hom.T).T[:, :3].astype(np.float32)

        # RAW images, for the reason spelled out in colourise_lidar_points — and the
        # frame's exclusion masks, so no point takes its colour from a pixel the
        # pipeline itself refuses to supervise on.
        colors, coloured = colourise_lidar_points(
            cp_all, raw_images, cameras,
            exclusion_masks=frame_masks, cam_models=models)

        write_sweep(output_dir, frame_count, points_world, colors, is_dynamic, coloured)

        coloured_total += int(coloured.sum())
        points_total   += int(points_all.shape[0])
        dynamic_total  += int(is_dynamic.sum())
        global_points.append(points_world)
        global_colors.append(colors)
        global_dyn.append(is_dynamic)

        frame_count += 1
        if frame_count % 20 == 0:
            print(f"  {frame_count} frames")

    if frame_count == 0:
        raise RuntimeError(f"{tfrecord_path}: no frames decoded")

    transforms.write(output_dir, index)
    print(f"Index: {len(index['frames'])} (frame, camera) entries, {frame_count} frames")

    full_cloud  = np.vstack(global_points)
    full_colors = np.vstack(global_colors)
    full_dyn    = np.concatenate(global_dyn)
    static      = ~full_dyn

    print(f"LiDAR: {full_cloud.shape[0]:,} points  "
          f"(coloured {100.0 * coloured_total / max(1, points_total):.1f}% from "
          f"{camera_set_name}, dynamic {100.0 * dynamic_total / max(1, points_total):.1f}%)")

    # Diagnostics only — the training path reads per-frame sweeps.
    ply.write_colored_ply(os.path.join(output_dir, layout.PLY_FULL), full_cloud, full_colors)
    ply.write_colored_ply(os.path.join(output_dir, layout.PLY_STATIC),
                          full_cloud[static], full_colors[static])
    ply.write_colored_ply(os.path.join(output_dir, layout.PLY_SPARSE),
                          full_cloud[static][::sparse_stride],
                          full_colors[static][::sparse_stride])

    _write_manifest(output_dir, segment=os.path.basename(tfrecord_path),
                    tfrecord_path=tfrecord_path)
    print(f"Done. Frames: {frame_count}")


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _extractor_identity() -> dict:
    """The implementation behind the bytes: image build identity + library versions."""
    try:
        from importlib import metadata as _metadata
        wod = next((dist.metadata["Name"] + "==" + dist.version
                    for dist in _metadata.distributions()
                    if (dist.metadata["Name"] or "").startswith("waymo-open-dataset")),
                   None)
    except Exception:                                    # noqa: BLE001 — best effort
        wod = None
    return {
        "git_commit":         os.environ.get("EXTRACTOR_GIT_COMMIT"),
        "git_dirty":          os.environ.get("EXTRACTOR_GIT_DIRTY"),
        "base_image":         os.environ.get("EXTRACTOR_BASE_IMAGE"),
        "python":             platform.python_version(),
        "tensorflow":         str(tf.__version__),
        "numpy":              str(np.__version__),
        "opencv":             str(cv2.__version__),
        "waymo_open_dataset": wod,
    }


def _write_manifest(output_dir: str, segment: str, tfrecord_path: str) -> None:
    """SHA-256 every file of the dataset into manifest.json — the dataset's identity.

    `transforms.json` alone identifies the SCHEMA of an extraction, not its bytes: two
    datasets can share an identical index while their images, masks or sweeps differ —
    a re-run with a fixed colouriser changes every npz and not one line of the index. A
    checkpoint or a model that records only the index hash can then be "resumed" on data
    it was never trained on, and nothing will complain. The manifest closes that: its own
    hash changes iff any byte of the dataset does.

    The RAW input is fingerprinted too, so the provenance chain reaches all the way back
    to what Waymo shipped.

    output_dir:     the dataset being finalized
    segment:        the segment's file name
    tfrecord_path:  the raw input, hashed for the chain of custody

    Returns: None
    """
    files = {}
    for root, _, names in os.walk(output_dir):
        for name in sorted(names):
            if name in ("manifest.json", ".gitkeep"):
                continue
            full = os.path.join(root, name)
            rel  = os.path.relpath(full, output_dir)
            files[rel] = {"sha256": _file_sha256(full), "bytes": os.path.getsize(full)}

    manifest = {
        "version": 1,
        "segment": segment,
        "raw_tfrecord": {"name": os.path.basename(tfrecord_path),
                         "sha256": _file_sha256(tfrecord_path),
                         "bytes": os.path.getsize(tfrecord_path)},
        # WHO produced these bytes, not only what they are: the raw→processed hash
        # chain is only as reproducible as the implementation that ran it. The git
        # identity is baked into the image at build time (Makefile build-args); the
        # library versions are read at runtime. Additive, optional keys — version
        # stays 1, and pre-existing manifests simply lack them.
        "extractor_identity": _extractor_identity(),
        "files": files,
    }
    tmp = os.path.join(output_dir, "manifest.json.tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    os.replace(tmp, os.path.join(output_dir, "manifest.json"))
    print(f"Manifest: {len(files)} files hashed (+ the raw tfrecord)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Waymo Open Dataset extractor.")
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR,
                        help="directory of .tfrecord segments")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                        help="where to write the processed dataset")
    parser.add_argument("--segment", default=None,
                        help="path to a specific .tfrecord; default: the first in sorted "
                             "order, which is deterministic (os.listdir is not)")
    parser.add_argument("--cameras", choices=sorted(CAMERA_SETS), default="front",
                        help="which cameras to extract AND colour the LiDAR from. "
                             "'front' is what the training uses; the wider sets cost "
                             "proportionally more disk and time, and give the point "
                             "cloud more coloured points (default: front)")
    parser.add_argument("--sparse-stride", type=int, default=10)
    parser.add_argument("--dynamic-displacement-m", type=float,
                        default=DYNAMIC_DISPLACEMENT_M,
                        help="centre travel above which a track counts as dynamic")
    args = parser.parse_args(argv)

    # Fail on nonsense before hours of extraction, not at the end of it: a zero
    # stride divides at the sparse-cloud step (the LAST one), and a NaN threshold
    # answers False to every displacement comparison — so nothing ever counts as
    # dynamic and every mask is silently empty.
    if args.sparse_stride < 1:
        parser.error(f"--sparse-stride must be >= 1, got {args.sparse_stride}")
    if not math.isfinite(args.dynamic_displacement_m) or args.dynamic_displacement_m < 0:
        parser.error(f"--dynamic-displacement-m must be finite and >= 0, "
                     f"got {args.dynamic_displacement_m}")

    if args.segment:
        segment = args.segment
    else:
        candidates = sorted(glob.glob(os.path.join(args.raw_dir, "*.tfrecord")))
        if not candidates:
            print(f"No .tfrecord found in {args.raw_dir}", file=sys.stderr)
            return 1
        segment = candidates[0]
        if len(candidates) > 1:
            print(f"{len(candidates)} segments present; taking the first in sorted order. "
                  f"Pass --segment to choose.")

    _extract_transactionally(
        segment, args.out_dir,
        cameras=CAMERA_SETS[args.cameras],
        camera_set_name=args.cameras,
        sparse_stride=args.sparse_stride,
        displacement_threshold=args.dynamic_displacement_m,
    )
    return 0


def _manifest_is_complete(path: str) -> bool:
    """Whether a manifest marks a COMPLETE extraction — content, not mere existence.

    The manifest is the completion marker because `_write_manifest` runs last; but an
    empty or malformed file at that path (a crash mid-write, a stray touch) is not a
    marker, and promoting the directory behind it publishes a dataset nothing
    vouches for.
    """
    try:
        with open(path) as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return False
    files = manifest.get("files")
    return manifest.get("version") == 1 and isinstance(files, dict) and bool(files)


def _recovered_intact(dataset_dir: str) -> bool:
    """Every listed file present, at the recorded size and SHA-256.

    A manifest proves the writer REACHED its final step; it does not prove the
    bytes beneath it survived the crash that interrupted the swap. Promoting an
    `.incoming` on the manifest's word alone would publish whatever the crash
    left; verified here, the promotion vouches for content, not structure.
    """
    path = os.path.join(dataset_dir, "manifest.json")
    try:
        with open(path) as f:
            files = json.load(f).get("files", {})
    except (OSError, ValueError):
        return False
    for rel, entry in files.items():
        full = os.path.join(dataset_dir, rel)
        if not isinstance(entry, dict) or not os.path.isfile(full):
            return False
        if os.path.getsize(full) != entry.get("bytes"):
            return False
        if _file_sha256(full) != entry.get("sha256"):
            return False
    return True


def _extract_transactionally(segment: str, out_dir: str, **kwargs) -> None:
    """Build the dataset beside the live one, then swap it in.

    Writing in place is a trap. An extraction that dies halfway leaves the OLD
    transforms.json — which still lists every frame — next to images and sweeps of which
    the first N are from the NEW run. The loader reads the index, finds every file it
    expects, and trains on a dataset spliced together from two extractions. Nothing about
    that is detectable from the inside.

    So: everything lands in `<out>.incoming`, and only a run that reached the end replaces
    `<out>`. The previous dataset is kept as `<out>.previous` until the swap succeeds, and
    a failure leaves it exactly where it was.

    segment:  the .tfrecord to read
    out_dir:  the live dataset directory
    kwargs:   forwarded to `extract_waymo_segment`

    Returns: None
    """
    out_dir  = os.path.abspath(out_dir)
    incoming = out_dir + ".incoming"
    previous = out_dir + ".previous"

    # A previous run may have died BETWEEN its two renames: the live path gone, the new
    # complete dataset still sitting in `.incoming`. But "missing live dir + present
    # incoming" does NOT prove completeness by itself — a FIRST extraction (no live dir
    # yet) that crashes mid-run leaves the exact same signature around a partial
    # directory, and promoting that publishes a dataset with files but no integrity.
    # The manifest is the completion marker: `extract_waymo_segment` writes it as its
    # final step, so an `.incoming` carrying one reached the end. Anything without one
    # is a failed run's debris and falls through to the rmtree below.
    if not os.path.isdir(out_dir) and os.path.isdir(incoming):
        if (_manifest_is_complete(os.path.join(incoming, "manifest.json"))
                and _recovered_intact(incoming)):
            print(f"Recovering an interrupted swap: {incoming} -> {out_dir}")
            os.rename(incoming, out_dir)
            # And STOP. The recovered directory is a complete, byte-verified
            # extraction — the very one the crashed run produced. Continuing into a
            # fresh extraction here would spend an hour re-deriving it and then swap
            # it out again; a user who wants a genuinely new extraction can simply
            # run again.
            print(f"Recovered a complete extraction into {out_dir} (every file "
                  f"verified against its manifest) — not re-extracting. Run again "
                  f"to force a fresh one.")
            return
        else:
            print(f"{incoming} has no manifest, or its files do not match it — "
                  f"a partial or damaged extraction, not an interrupted swap; "
                  f"discarding it", file=sys.stderr)

    if os.path.exists(incoming):
        shutil.rmtree(incoming)     # a FAILED extraction's partial output; safe to drop
    os.makedirs(incoming, exist_ok=True)

    try:
        extract_waymo_segment(segment, incoming, **kwargs)
    except BaseException:
        print(f"Extraction failed — {out_dir} is untouched; "
              f"the partial output is in {incoming}", file=sys.stderr)
        raise

    # The directory is git-tracked through a .gitkeep (the data itself is ignored).
    # Swapping the directory out would take the .gitkeep with it, and a fresh clone would
    # then have nowhere to extract into.
    keep = os.path.join(out_dir, ".gitkeep")
    if os.path.exists(keep):
        shutil.copy2(keep, os.path.join(incoming, ".gitkeep"))

    # Only NOW is the old rollback expendable — the new dataset is complete on disk. An
    # earlier version deleted `.previous` at STARTUP, i.e. before knowing whether this
    # run would produce anything, which destroyed the one recoverable copy exactly when
    # it was about to be needed.
    if os.path.exists(previous):
        shutil.rmtree(previous)

    had_previous = os.path.isdir(out_dir)
    if had_previous:
        os.rename(out_dir, previous)
    os.rename(incoming, out_dir)
    # `.previous` is deliberately KEPT: it is the rollback for this swap, it costs disk
    # only until the next successful run, and deleting it here would reopen the window
    # where a crash after the first rename leaves no dataset at all.

    print(f"Swapped in: {out_dir}" + (f"  (rollback kept at {previous})" if had_previous else ""))


if __name__ == "__main__":
    raise SystemExit(main())
