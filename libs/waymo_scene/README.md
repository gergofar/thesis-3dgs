# waymo_scene

The on-disk contract between the Waymo extractor and the training code — one source of
truth for what a processed dataset *is*, imported by both sides so they cannot drift.

Deliberately **free of torch and TensorFlow**: the extractor runs in a Linux Docker image
(the Waymo SDK does not support macOS) and the trainer runs on the host, and this package
must install in both.

What lives here:

- **`layout.py`** — path templates and mask constants.
- **`transforms.py`** — the `transforms.json` schema: camera models
  (`PINHOLE_ROLLING_SHUTTER` is the only one the trainer accepts), per-image
  rolling-shutter timing, atomic writes.
- **`sweeps.py`** — per-frame LiDAR sweeps (points, colours, dynamic flags) and their
  aggregation for initialization.
- **`cameras.py`** — the camera model, rectification maps, validity masks, reprojection.
- **`rolling_shutter.py`** — the per-column capture-time model, fitted against Waymo's
  own `camera_projections` (`tests/test_rolling_shutter.py` pins it to Waymo's numbers with
  no TensorFlow in the loop, through a fixture of real dataset points that is not
  distributed with the repository — the test skips without it).
- **`boxes.py`** — dynamic-object classification (exact track diameter) and the
  image/LiDAR exclusion masks derived from the 3D boxes.
- **`ply.py`** — colored-PLY read/write, owning the uint8 ↔ [0, 1] boundary.

Part of this repository; not published to PyPI. Install with `uv sync` from the
repository root; the extractor's Docker build copies it into the image.
