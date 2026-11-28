"""Dynamic-object geometry: which returns and which pixels belong to something moving.

Free of TensorFlow and of the Waymo protos on purpose. This is the code that decides
what gets *deleted* from the dataset — a box a few degrees off, or a sign flip in the
heading, silently removes the wrong strip of street, and nothing downstream complains:
the loss simply gets lower, because it stopped being asked about those pixels. It has to
be testable without a 2 GB Docker image and a TFRecord, so everything here takes plain
arrays and floats; the extractor adapts the protos at the boundary.
"""
from __future__ import annotations

import numpy as np

from waymo_scene.cameras import CameraModel, project
from waymo_scene.layout import MASK_EXCLUDED, MASK_VALID

# A parked car's labelled centre jitters by a few centimetres; a car that pulls away
# moves metres. 0.5 m sits in the empty middle between the two.
DYNAMIC_DISPLACEMENT_M = 0.5

# Boxes are drawn tight, LiDAR returns land on (and slightly through) the surface, and
# the label itself is a few centimetres off. Dilate before testing.
BOX_DILATION_M = 0.15

# The image mask is a projected box — a coarse silhouette. Grow it so the object's own
# edge pixels do not survive just outside it.
MASK_DILATION_PX = 8


def classify_dynamic_tracks(
    track_centers: dict[str, np.ndarray],
    displacement_threshold: float = DYNAMIC_DISPLACEMENT_M,
) -> set[str]:
    """Which tracks actually MOVED over the segment.

    Movement is measured from the world-space box centres rather than from the speed
    metadata, which is not populated in every release. A track counts as dynamic when the
    largest distance between any two of its observed centres — its true diameter — exceeds
    the threshold.

    The distinction matters: PARKED cars are static background. They appear in the same
    place in every image, the geometry is real, and deleting them would leave the
    photometric loss asking for a car the point cloud no longer contains. Only things
    that went somewhere are ghosts.

    Being wrong here is expensive in BOTH directions, which is why the diameter is computed
    exactly rather than bounded. A track marked dynamic is deleted from the LiDAR
    initialization, from the photometric loss AND from the evaluation mask — so a static
    object misfiled as dynamic does not merely lose supervision, it stops being scored, and
    the reported PSNR quietly improves because the model is no longer asked about the part
    of the image it would have got wrong.

    track_centers:           {track id: (T, 3) world-space centres over time}
    displacement_threshold:  metres of centre travel above which a track is dynamic

    Returns: set of track ids observed to move
    """
    dynamic: set[str] = set()
    for track_id, centers in track_centers.items():
        c = np.asarray(centers, dtype=np.float64)
        if c.ndim != 2 or c.shape[0] < 2:
            continue
        # The EXACT diameter: max over all pairs. The old code used twice the largest
        # deviation from the mean, which is an upper bound on the diameter, not the
        # diameter — and a loose one whenever the samples are lopsided. 99 centres at rest
        # and one 0.30 m outlier (a single jittery label on a parked car) have a true
        # diameter of 0.30 m, but the bound reports 0.594 m and the car is condemned as
        # dynamic. A segment is a couple of hundred frames, so the exact O(T²) answer costs
        # nothing.
        diameter = float(np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1).max())
        if diameter > displacement_threshold:
            dynamic.add(track_id)
    return dynamic


def points_in_box(
    points: np.ndarray,
    center: np.ndarray,
    dims: np.ndarray,
    heading: float,
    dilation: float = BOX_DILATION_M,
) -> np.ndarray:
    """Which points fall inside an oriented 3D box (both in the same frame).

    The box is yaw-only, so rotating the offsets by −heading about z makes it
    axis-aligned and the test collapses to three interval checks.

    points:    (N, 3) float — XYZ
    center:    (3,) float — box centre
    dims:      (3,) float — (length, width, height), i.e. the FULL extents
    heading:   float — yaw about z, radians
    dilation:  metres added to each half-extent

    Returns: (N,) bool
    """
    points = np.asarray(points, dtype=np.float64)
    if points.size == 0:
        return np.zeros(points.shape[0], dtype=bool)

    d = points - np.asarray(center, dtype=np.float64)
    c, s = np.cos(-heading), np.sin(-heading)
    x = c * d[:, 0] - s * d[:, 1]
    y = s * d[:, 0] + c * d[:, 1]
    z = d[:, 2]

    half = np.asarray(dims, dtype=np.float64) / 2.0 + dilation
    return (np.abs(x) <= half[0]) & (np.abs(y) <= half[1]) & (np.abs(z) <= half[2])


def box_corners(center: np.ndarray, dims: np.ndarray, heading: float) -> np.ndarray:
    """The 8 corners of an oriented 3D box.

    center:   (3,) float — box centre
    dims:     (3,) float — (length, width, height), full extents
    heading:  float — yaw about z, radians

    Returns: (8, 3) float
    """
    l, w, h = np.asarray(dims, dtype=np.float64) / 2.0
    local = np.array([
        [+l, +w, +h], [+l, +w, -h], [+l, -w, +h], [+l, -w, -h],
        [-l, +w, +h], [-l, +w, -h], [-l, -w, +h], [-l, -w, -h],
    ])
    c, s = np.cos(heading), np.sin(heading)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return local @ R.T + np.asarray(center, dtype=np.float64)


def mask_from_boxes(
    boxes: list[tuple[np.ndarray, np.ndarray, float]],
    cam_to_vehicle: np.ndarray,
    cam: CameraModel,
    dilation_px: int = MASK_DILATION_PX,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Build one camera's exclusion mask: the moving objects, plus anything else the
    model must not be supervised on.

    Each box is projected to its 2D bounding box and filled. A bounding box is coarser
    than the object's silhouette, which is the right direction to be wrong in:
    over-masking costs a little supervision, under-masking leaves a ghost car in the
    photometric loss for the Gaussians to reproduce.

    The projection is an IDEAL PINHOLE, which is correct precisely because the images
    this mask accompanies are rectified. Against the raw, distorted images the same mask
    would sit up to 7 px off at the periphery (see `cameras`) — the two only line up
    because rectification is part of the same pipeline.

    boxes:           the DYNAMIC boxes, each (center (3,), dims (3,), heading)
    cam_to_vehicle:  the camera's extrinsic
    cam:             the camera (rectified)
    dilation_px:     pixels grown on every side of each projected box
    valid:           (H, W) bool — rectification validity; False where the pixel has no
                     source. Folded in, because a pixel with no data is no more
                     supervisable than a pixel showing a car that drove away.

    Returns: (H, W) uint8 — MASK_VALID where the model is supervised, MASK_EXCLUDED elsewhere
    """
    mask = np.full((cam.height, cam.width), MASK_VALID, dtype=np.uint8)

    for center, dims, heading in boxes:
        px = project(box_corners(center, dims, heading), cam_to_vehicle, cam)
        if px.shape[0] < 2:
            continue

        x0 = max(0,          int(np.floor(px[:, 0].min())) - dilation_px)
        x1 = min(cam.width,  int(np.ceil( px[:, 0].max())) + dilation_px)
        y0 = max(0,          int(np.floor(px[:, 1].min())) - dilation_px)
        y1 = min(cam.height, int(np.ceil( px[:, 1].max())) + dilation_px)

        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = MASK_EXCLUDED

    if valid is not None:
        mask[~valid] = MASK_EXCLUDED

    return mask
