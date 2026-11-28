from __future__ import annotations

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from waymo_scene.ply import read_colored_ply

from micro_splatting.constants import SH_DEGREE
from micro_splatting.utils.device_context import DeviceContext

# The extractor writes these clouds; `waymo_scene.ply` owns the format so the writer and
# the reader cannot disagree about whether colours are 0–255 or 0–1. (They did once: a
# loader that skipped the /255 handed RGB of 255.0 to an SH conversion expecting 1.0.)
load_lidar_points = read_colored_ply


def _sh_field_names(rest_count: int) -> tuple[list[str], list[str]]:
    """Build the SH field names of the official layout.

    rest_count:  number of higher-order SH coefficients per channel

    Returns:
      dc_names:    3 DC field names
      rest_names:  rest_count × 3 higher-order field names
    """
    dc_names   = [f"f_dc_{i}" for i in range(3)]
    rest_names = [f"f_rest_{i}" for i in range(rest_count * 3)]
    return dc_names, rest_names


def _gaussian_ply_dtype(rest_count: int) -> list[tuple[str, str]]:
    """Field names and order of the reference `construct_list_of_attributes`.

    Third-party viewers parse this layout directly, so the order is load-bearing.

    rest_count:  number of higher-order SH coefficients per channel

    Returns: list of (field_name, numpy_dtype) in file order
    """
    dc_names, rest_names = _sh_field_names(rest_count)
    return [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        *((n, "f4") for n in dc_names),
        *((n, "f4") for n in rest_names),
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
    ]


def save_gaussian_ply(
    path: str,
    *,
    means:     np.ndarray,
    scales:    np.ndarray,
    rotations: np.ndarray,
    opacities: np.ndarray,
    sh_dc:     np.ndarray,
    sh_rest:   np.ndarray,
) -> None:
    """Write the model in the official 3DGS PLY layout.

    ``f_rest`` is stored channel-major ([R c1..cK, G c1..cK, B c1..cK]), matching
    the reference's ``features_rest.transpose(1, 2).flatten()``.

    path:       destination file
    means:      (N, 3) float32 — positions
    scales:     (N, 3) float32 — LOG scales
    rotations:  (N, 4) float32 — quaternions
    opacities:  (N, 1) float32 — LOGIT opacities
    sh_dc:      (N, 1, 3) float32 — degree-0 SH
    sh_rest:    (N, K, 3) float32 — higher-order SH

    Returns: None
    """
    N = means.shape[0]
    rest_count = sh_rest.shape[1]
    vertices = np.zeros(N, dtype=_gaussian_ply_dtype(rest_count))

    vertices["x"], vertices["y"], vertices["z"] = means[:, 0], means[:, 1], means[:, 2]
    vertices["scale_0"], vertices["scale_1"], vertices["scale_2"] = (
        scales[:, 0], scales[:, 1], scales[:, 2]
    )
    vertices["rot_0"], vertices["rot_1"], vertices["rot_2"], vertices["rot_3"] = (
        rotations[:, 0], rotations[:, 1], rotations[:, 2], rotations[:, 3]
    )
    vertices["opacity"] = opacities.squeeze(-1) if opacities.ndim == 2 else opacities

    dc_names, rest_names = _sh_field_names(rest_count)
    dc_flat   = sh_dc.reshape(N, 3)
    rest_flat = np.ascontiguousarray(sh_rest.transpose(0, 2, 1)).reshape(N, -1)
    for i, name in enumerate(dc_names):
        vertices[name] = dc_flat[:, i]
    for i, name in enumerate(rest_names):
        vertices[name] = rest_flat[:, i]

    PlyData([PlyElement.describe(vertices, "vertex")]).write(path)


def load_gaussian_ply(path: str, ctx: DeviceContext) -> dict[str, torch.Tensor]:
    """Read a 3DGS PLY back into GaussianSet3D constructor arguments.

    Accepts the official layout, and a legacy flat-RGB PLY (red/green/blue with
    no ``f_dc_*``), which is converted into a DC-only SH set.

    path:  PLY file
    ctx:   device/dtype the tensors are built on

    Returns: dict — means, scales, rotations, opacities, sh_dc, sh_rest
    """
    plydata = PlyData.read(path)
    if "vertex" not in plydata:
        raise ValueError(f"{path}: PLY has no 'vertex' element")
    v = plydata["vertex"]

    def _stack(*cols: str) -> torch.Tensor:
        """Column-stack the named PLY fields into one tensor.

        cols:  field names, in output column order

        Returns: (N, len(cols)) tensor on ``ctx``
        """
        return ctx.tensor(np.column_stack([v[c] for c in cols]))

    field_names = set(v.data.dtype.names)
    rest_count = 0
    while f"f_rest_{rest_count * 3}" in field_names:
        rest_count += 1
    if rest_count == 0:
        rest_count = (SH_DEGREE + 1) ** 2 - 1

    dc_names, rest_names = _sh_field_names(rest_count)
    has_dc = all(n in field_names for n in dc_names)

    N = int(v.data.shape[0])
    if has_dc:
        sh_dc = _stack(*dc_names).view(N, 1, 3)
    elif {"red", "green", "blue"}.issubset(field_names):
        from micro_splatting.gaussians.spherical_harmonics import rgb_to_sh_dc
        rgb = _stack("red", "green", "blue")
        # PLY stores colour as uint8. `rgb_to_sh_dc` expects [0, 1] — without the /255 a
        # colour of (255, 128, 0) entered the SH conversion two orders of magnitude too
        # bright, and the model loaded from it was quietly wrong rather than broken.
        if not torch.is_floating_point(rgb) or rgb.max() > 1.0:
            rgb = rgb.float() / 255.0
        sh_dc = rgb_to_sh_dc(rgb).view(N, 1, 3)
    else:
        raise ValueError(f"{path}: PLY missing both f_dc_* and red/green/blue fields")

    if rest_names and all(n in field_names for n in rest_names):
        sh_rest = (_stack(*rest_names)
                   .view(N, 3, rest_count)
                   .transpose(1, 2)
                   .contiguous())
    else:
        sh_rest = ctx.zeros((N, rest_count, 3))

    return {
        "means":     _stack("x", "y", "z"),
        "scales":    _stack("scale_0", "scale_1", "scale_2"),
        "rotations": _stack("rot_0", "rot_1", "rot_2", "rot_3"),
        "opacities": _stack("opacity"),
        "sh_dc":     sh_dc,
        "sh_rest":   sh_rest,
    }
