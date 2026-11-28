"""The on-disk contract between the Waymo extractor and the training code.

One dataset, two programs: the extractor (Docker, TensorFlow, the Waymo SDK) writes it,
and micro_splatting (torch, MPS) reads it. Everything they have to agree about lives
here — and only here.

They used to agree by coincidence. The extractor wrote an npz with the keys
``points/colors/dynamic/coloured``, and a loader in another repository directory read
those same keys back; the mask's polarity (255 = usable) was a convention held in two
heads; the layout of `transforms.json` was written in one file and parsed in another.
Nothing connected the two sides, so a rename on either would have surfaced not as an
import error but as a wrong number, halfway through a run.

So: the layout, the file formats, the camera model and the box geometry are defined
once, here, and both sides import them. `micro_splatting.data` wraps these with torch;
the extractor wraps them with the Waymo protos. Neither redefines them.

  layout     where every file lives
  sweeps     per-frame LiDAR: read/write
  ply        coloured point clouds: read/write
  transforms transforms.json: the schema, read/write
  cameras    the Waymo camera model — intrinsics, distortion, rectification
  boxes      3D boxes: which returns and which pixels belong to something moving
"""
from waymo_scene import boxes, cameras, layout, ply, sweeps, transforms

__all__ = ["boxes", "cameras", "layout", "ply", "sweeps", "transforms"]
