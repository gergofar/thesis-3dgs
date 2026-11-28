"""`transforms.json`: the dataset index, its schema, its writer and its reader.

Camera-to-world poses are stored in the WAYMO convention (X = optical axis, Y = left,
Z = up). The conversion to OpenCV happens in the consumer, once, in
`micro_splatting.data.waymo.WAYMO_TO_OPENCV` — not here, because a pose file that has
already been half-converted is a trap for whoever reads it next.

`camera_model` is the field that keeps the pipeline honest. The renderer is an ideal
pinhole; whether the images actually ARE one is a property of the extraction, and this
records which. A dataset that says PINHOLE has had its distortion rectified away; one
that says WAYMO_PINHOLE_UNRECTIFIED has not, and its periphery is off by several pixels.
"""
from __future__ import annotations

import json
import os

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from waymo_scene.rolling_shutter import RollingShutter

from waymo_scene.cameras import CameraModel
from waymo_scene.layout import transforms_path

# Lens distortion rectified away, AND the per-image rolling-shutter timing recorded so
# the renderer can reproduce the camera that actually took the picture. This is the only
# model the training code accepts.
MODEL_PINHOLE_RS = "PINHOLE_ROLLING_SHUTTER"

# Older datasets. Kept as values a reader can REJECT, rather than states it has to infer
# from what is missing:
#   PINHOLE                    rectified, but the image is treated as global-shutter —
#                              4.7 px median / 25 px p95 off from where Waymo puts things
#   WAYMO_PINHOLE_UNRECTIFIED  raw images, lens distortion left in as well
MODEL_PINHOLE     = "PINHOLE"
MODEL_UNRECTIFIED = "WAYMO_PINHOLE_UNRECTIFIED"


def rolling_shutter_to_dict(img, rs_direction: int) -> dict:
    """Serialize one image's capture timing and the ego motion during it.

    A Waymo image is read out column by column over ~45 ms while the car covers ~0.6 m,
    so "the camera pose of this image" is not a thing that exists — there is a pose per
    column. These are the fields that let the renderer reconstruct it.

    img:           a Waymo CameraImage proto
    rs_direction:  the camera's RollingShutterReadOutDirection

    Returns: dict
    """
    v = img.velocity
    return {
        # vehicle→world at pose_timestamp — which is, empirically, the mid-readout pose
        "pose":            [float(x) for x in img.pose.transform],
        "velocity":        [v.v_x, v.v_y, v.v_z, v.w_x, v.w_y, v.w_z],
        "pose_timestamp":  img.pose_timestamp,
        "trigger_time":    img.camera_trigger_time,
        "readout_done":    img.camera_readout_done_time,
        "shutter":         img.shutter,
        "direction":       int(rs_direction),
    }


def camera_to_dict(cam: CameraModel, rectified: bool) -> dict:
    """Serialize one camera's calibration.

    The distortion coefficients are written even when the images are rectified — as a
    record of what was REMOVED. Dropping them (as the first version of the extractor
    did) makes the approximation invisible: nobody can then measure the error, or
    rectify later, or even tell that there was anything to rectify.

    cam:        the camera, as calibrated (i.e. WITH its distortion)
    rectified:  whether the images have been remapped onto the pinhole model

    Returns: dict
    """
    d = {
        "fl_x": cam.fx, "fl_y": cam.fy, "cx": cam.cx, "cy": cam.cy,
        "w": cam.width, "h": cam.height,
    }
    key = "distortion_removed" if rectified else "distortion"
    d[key] = {
        "model": "OPENCV",
        "k1": cam.k1, "k2": cam.k2, "p1": cam.p1, "p2": cam.p2, "k3": cam.k3,
    }
    return d


def camera_from_dict(d: dict) -> CameraModel:
    """Read one camera's calibration back.

    A camera whose distortion was rectified away comes back with zero coefficients —
    because that is what the images now are. The coefficients that were removed stay in
    the file under `distortion_removed`, for the record, and are deliberately NOT loaded
    into the model: applying them again would undo the rectification.

    d:  one entry of the "cameras" object

    Returns: CameraModel
    """
    dist = d.get("distortion", {})   # absent, or zeroed, once rectified
    return CameraModel(
        fx=float(d["fl_x"]), fy=float(d["fl_y"]),
        cx=float(d["cx"]),   cy=float(d["cy"]),
        width=int(d["w"]),   height=int(d["h"]),
        k1=float(dist.get("k1", 0.0)), k2=float(dist.get("k2", 0.0)),
        p1=float(dist.get("p1", 0.0)), p2=float(dist.get("p2", 0.0)),
        k3=float(dist.get("k3", 0.0)),
    )


def write(root: str, data: dict) -> str:
    """Write the index atomically.

    Everything else in the dataset is read THROUGH this file, so a half-written one is
    worse than a missing one: the loader would simply not see the frames that never made
    it, and train on a silently truncated segment.

    root:  dataset directory
    data:  the index

    Returns: str — the path written
    """
    path = transforms_path(root)
    tmp  = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=4)
    os.replace(tmp, path)
    return path


def read(root: str) -> dict:
    """Read the index.

    root:  dataset directory

    Returns: dict
    """
    with open(transforms_path(root)) as f:
        return json.load(f)


def rolling_shutter_from_dict(d: dict, cam_to_vehicle: np.ndarray) -> "RollingShutter":
    """Rebuild one image's rolling-shutter model.

    d:               a frame entry's "rolling_shutter" object
    cam_to_vehicle:  unused here, but the caller needs it alongside — kept in the
                     signature so the two are never separated by accident

    Returns: RollingShutter
    """
    from waymo_scene.rolling_shutter import RollingShutter

    return RollingShutter(
        pose=np.asarray(d["pose"], dtype=np.float64).reshape(4, 4),
        velocity=np.asarray(d["velocity"], dtype=np.float64),
        pose_timestamp=float(d["pose_timestamp"]),
        trigger_time=float(d["trigger_time"]),
        readout_done=float(d["readout_done"]),
        # The extractor has always stored this; the model used to drop it on the floor and
        # time each column from when its exposure OPENED rather than from its centre.
        shutter=float(d.get("shutter", 0.0)),
        direction=int(d["direction"]),
    )


def is_rectified(data: dict) -> bool:
    """Whether the lens distortion has been removed from this dataset's images."""
    return data.get("camera_model") in (MODEL_PINHOLE, MODEL_PINHOLE_RS)


def has_rolling_shutter(data: dict) -> bool:
    """Whether this dataset records the per-image timing the rolling shutter needs.

    A dataset that does not is not merely missing a nicety: its images were taken by a
    camera that moved 0.6 m during the exposure, and pretending otherwise puts every
    projection 4.7 px (median) from where Waymo puts it.
    """
    return data.get("camera_model") == MODEL_PINHOLE_RS
