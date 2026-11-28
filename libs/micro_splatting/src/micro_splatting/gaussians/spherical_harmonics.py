"""Real spherical-harmonic basis evaluation (Kerbl et al. §5.1).

A Gaussian's view-dependent colour is ``c(d) = max(SH(coeffs, d) + 0.5, 0)`` with
16 coefficients per channel at degree 3 (1 DC + 15 rest). The basis constants are
the real-form solid-harmonic normalizations.
"""
from __future__ import annotations

import torch

SH_C0 = 0.28209479177387814

SH_C1 = 0.4886025119029199

SH_C2 = (
     1.0925484305920792,
    -1.0925484305920792,
     0.31539156525252005,
    -1.0925484305920792,
     0.5462742152960396,
)

SH_C3 = (
    -0.5900435899266435,
     2.890611442640554,
    -0.4570457994644658,
     0.3731763325901154,
    -0.4570457994644658,
     1.445305721320277,
    -0.5900435899266435,
)


def eval_sh(deg: int, coeffs: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """Evaluate the real SH basis up to band ``deg`` for every Gaussian.

    deg:     active band 0..3; higher-order coefficients are ignored
    coeffs:  (N, K, 3) float32 — SH coefficients per channel, K ≥ (deg+1)²
    dirs:    (N, 3) float32 — unit-length world-space view directions

    Returns: (N, 3) float32 — RGB offset, before the caller's +0.5 and clamp
    """
    result = SH_C0 * coeffs[:, 0]
    if deg < 1:
        return result

    x = dirs[:, 0:1]
    y = dirs[:, 1:2]
    z = dirs[:, 2:3]

    result = (
        result
        - SH_C1 * y * coeffs[:, 1]
        + SH_C1 * z * coeffs[:, 2]
        - SH_C1 * x * coeffs[:, 3]
    )
    if deg < 2:
        return result

    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z
    result = (
        result
        + SH_C2[0] * xy             * coeffs[:, 4]
        + SH_C2[1] * yz             * coeffs[:, 5]
        + SH_C2[2] * (3 * zz - 1)   * coeffs[:, 6]
        + SH_C2[3] * xz             * coeffs[:, 7]
        + SH_C2[4] * (xx - yy)      * coeffs[:, 8]
    )
    if deg < 3:
        return result

    result = (
        result
        + SH_C3[0] * y * (3 * xx - yy)    * coeffs[:,  9]
        + SH_C3[1] * xy * z               * coeffs[:, 10]
        + SH_C3[2] * y  * (5 * zz - 1)    * coeffs[:, 11]
        + SH_C3[3] * z  * (5 * zz - 3)    * coeffs[:, 12]
        + SH_C3[4] * x  * (5 * zz - 1)    * coeffs[:, 13]
        + SH_C3[5] * z  * (xx - yy)       * coeffs[:, 14]
        + SH_C3[6] * x  * (xx - 3 * yy)   * coeffs[:, 15]
    )
    return result


def rgb_to_sh_dc(rgb: torch.Tensor) -> torch.Tensor:
    """Invert the degree-0 SH equation so a fresh Gaussian renders exactly ``rgb``.

    rgb:  (N, 3) float32 in [0, 1] — target colour

    Returns: (N, 3) float32 — DC coefficients
    """
    return (rgb - 0.5) / SH_C0
