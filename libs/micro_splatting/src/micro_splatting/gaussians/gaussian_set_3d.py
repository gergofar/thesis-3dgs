from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from micro_splatting.constants import EPS_NORM, SH_DEGREE
from micro_splatting.data.ply_io import load_gaussian_ply, save_gaussian_ply
from micro_splatting.gaussians.gaussian_set_base import RESET_OPACITY, GaussianSetBase
from micro_splatting.gaussians.spherical_harmonics import SH_C0, rgb_to_sh_dc
from micro_splatting.utils.device_context import DeviceContext

__all__ = ["GaussianSet3D", "INIT_OPACITY_3D", "MIN_SCALE_3D", "RESET_OPACITY"]

MIN_SCALE_3D: float = 1e-4

# ── Kerbl et al. §5: point-cloud init opacity
INIT_OPACITY_3D: float = 0.1


def _mean_knn_distance(points: torch.Tensor, k: int = 3) -> torch.Tensor:
    """The paper's init scale: the ROOT-MEAN-SQUARE distance to the k nearest neighbours.

    Root-mean-square, not the arithmetic mean of the distances. The reference averages the
    SQUARED distances and takes the square root of that (`simple_knn`'s `distCUDA2` returns
    squared distances, and `scene/gaussian_model.py` does `sqrt(dist2)`), which is a
    different number whenever the neighbours are not equidistant — and they never are. For
    neighbours at 1, 1 and 10 metres:

        arithmetic mean of distances   4.00      (what this used to compute)
        root mean square               5.83      (the reference, and this)

    An initial scale 30 % too small takes the optimizer thousands of iterations to grow
    back, if it ever does — small Gaussians receive small gradients.

    A KD-tree, not a chunked O(N²) sweep. The old version evaluated every pair: a
    50 k-point init is 2.5 billion distances, and chunking bounded the memory
    without touching the arithmetic. The self-match is excluded BY INDEX rather than by
    dropping the smallest distance, so a duplicated point stays a legitimate neighbour at
    range 0 instead of silently masking itself.

    points:  (N, 3) float32 — point cloud
    k:       neighbours averaged over

    Returns: (N,) float32 — RMS kNN distance per point, on the input's device
    """
    N = points.shape[0]
    if N <= k:
        return points.new_full((N,), MIN_SCALE_3D)

    pts = points.detach().cpu().numpy().astype(np.float64)
    tree = cKDTree(pts)
    dist, idx = tree.query(pts, k=k + 1, workers=-1)

    # Drop the point's own entry by INDEX. Dropping "the nearest" instead would, for a
    # duplicated point, throw away a real neighbour sitting at distance 0 and keep the
    # point's own zero in its place — the same number, but for the wrong reason, and one
    # short of k neighbours.
    is_self = idx == np.arange(N)[:, None]
    dist = np.where(is_self, np.inf, dist)
    dist.sort(axis=1)
    d2 = dist[:, :k] ** 2

    rms = np.sqrt(d2.mean(axis=1))
    return torch.as_tensor(rms, dtype=points.dtype, device=points.device)


class GaussianSet3D(GaussianSetBase):
    """The optimizable scene: anisotropic 3D Gaussians with SH colour.

    Parameters are stored unconstrained and activated on read — scales as logs,
    opacities as logits, colour as SH coefficients — so plain Adam can optimize them
    without projection. Densification is inherited from GaussianSetBase.
    """

    def __init__(
        self,
        means: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        opacities: torch.Tensor,
        sh_dc: torch.Tensor,
        sh_rest: torch.Tensor,
    ) -> None:
        """Wrap the raw parameter tensors.

        means:      (N, 3) float32 — world positions
        scales:     (N, 3) float32 — LOG axis lengths
        rotations:  (N, 4) float32 — quaternions (w, x, y, z)
        opacities:  (N, 1) float32 — LOGIT opacities
        sh_dc:      (N, 1, 3) float32 — degree-0 SH per channel
        sh_rest:    (N, K, 3) float32 — higher-order SH per channel
        """
        super().__init__()
        self.means     = nn.Parameter(means)
        self.scales    = nn.Parameter(scales)
        self.rotations = nn.Parameter(rotations)
        self.opacities = nn.Parameter(opacities)
        self.sh_dc     = nn.Parameter(sh_dc)
        self.sh_rest   = nn.Parameter(sh_rest)

    @classmethod
    def from_point_cloud(
        cls,
        points: torch.Tensor,
        colors: torch.Tensor | None = None,
        init_scale: float | None = None,
        init_opacity: float = INIT_OPACITY_3D,
        knn: int = 3,
        sh_degree: int = SH_DEGREE,
    ) -> "GaussianSet3D":
        """Seed one isotropic Gaussian per input point (Kerbl et al. §5).

        Scale defaults to the mean distance to the 3 nearest neighbours; the SH DC
        term is inverted from ``colors`` so the initial render reproduces them.

        ``sh_degree`` above the renderer's ceiling is refused here too, not only in
        TrainerConfig: a set built directly (tests, notebooks, the viewer) would
        otherwise allocate coefficients that are optimized, checkpointed and never
        rendered.

        points:        (N, 3) float32 — seed positions (LiDAR or SfM)
        colors:        (N, 3) float32 in [0, 1] — per-point RGB; None → random
        init_scale:    fixed scale in world units; None → kNN distance
        init_opacity:  activated initial opacity
        knn:           neighbours the init scale averages over
        sh_degree:     highest SH band allocated

        Returns: GaussianSet3D with N Gaussians
        """
        if not 0 <= sh_degree <= SH_DEGREE:
            raise ValueError(
                f"sh_degree must be in [0, {SH_DEGREE}], got {sh_degree}: the SH "
                f"evaluation is implemented to degree {SH_DEGREE}, so higher bands would "
                f"be allocated and optimized but never rendered."
            )

        N   = points.shape[0]
        ctx = DeviceContext(device=points.device, dtype=points.dtype)

        if init_scale is None:
            nn_dist = _mean_knn_distance(points, k=knn).clamp(min=MIN_SCALE_3D)
        else:
            nn_dist = ctx.full((N,), float(init_scale))
        scales_log = torch.log(nn_dist).unsqueeze(1).expand(N, 3).contiguous()

        rotations = ctx.zeros(N, 4)
        rotations[:, 0] = 1.0

        opacity_logit = math.log(init_opacity / (1.0 - init_opacity))
        opacities     = ctx.full((N, 1), opacity_logit)

        if colors is None:
            colors = ctx.rand(N, 3)
        sh_dc   = rgb_to_sh_dc(colors).unsqueeze(1).contiguous()
        n_rest  = (sh_degree + 1) ** 2 - 1
        sh_rest = ctx.zeros((N, n_rest, 3))
        return cls(points.detach().clone(), scales_log, rotations, opacities, sh_dc, sh_rest)

    @property
    def sh_rest_count(self) -> int:
        """Number of higher-order SH coefficients per channel."""
        return int(self.sh_rest.shape[1])

    @property
    def max_sh_degree(self) -> int:
        """Highest SH band the allocated coefficients can represent."""
        K = 1 + self.sh_rest_count
        return int(round(K ** 0.5)) - 1

    def get_features(self) -> torch.Tensor:
        """All SH coefficients in one tensor.

        Returns: (N, 1+K, 3) float32 — DC concatenated with the higher bands
        """
        return torch.cat([self.sh_dc, self.sh_rest], dim=1)

    @property
    def colors(self) -> torch.Tensor:
        """View-independent colour, i.e. the DC term alone.

        Returns: (N, 3) float32 in [0, 1]
        """
        return (SH_C0 * self.sh_dc[:, 0] + 0.5).clamp(0.0, 1.0)

    def get_scales(self) -> torch.Tensor:
        """Activated scales.

        Returns: (N, 3) float32 — axis lengths in world units
        """
        return torch.exp(self.scales)

    def get_opacities(self) -> torch.Tensor:
        """Activated opacities.

        Returns: (N, 1) float32 in [0, 1]
        """
        return torch.sigmoid(self.opacities)

    def compute_covariance(self) -> torch.Tensor:
        """Build Σ = R·diag(s²)·Rᵀ from the rotation and scale parameters (Kerbl §4).

        Returns: (N, 3, 3) float32 — world-space covariances
        """
        R = self._quaternion_to_rotation_matrix(self.rotations)
        s = self.get_scales()
        return (R * (s ** 2).unsqueeze(1)) @ R.transpose(-1, -2)

    def clamp_(self) -> "GaussianSet3D":
        """Re-normalize the quaternions in place after an optimizer step.

        Returns: self
        """
        with torch.no_grad():
            self.rotations.data = (
                self.rotations.data
                / self.rotations.data.norm(dim=-1, keepdim=True).clamp(min=EPS_NORM)
            )
        return self

    def with_flat_color(
        self,
        color: tuple[float, float, float],
        opacity: float,
        scale: float | None = None,
    ) -> "GaussianSet3D":
        """Detached copy with the appearance overridden, for debug rendering.

        Same positions, but a flat colour and opacity — e.g. neon splats that show
        the LiDAR initialization footprint independent of appearance. ``scale``
        shrinks them to isotropic dots so overlapping points stay distinguishable
        instead of saturating into a wall.

        color:    (r, g, b) in [0, 1] — flat colour for every Gaussian
        opacity:  activated opacity in (0, 1)
        scale:    isotropic scale in world units; None keeps the original scales

        Returns: GaussianSet3D — a detached copy
        """
        if not 0.0 < opacity < 1.0:
            raise ValueError(f"opacity must be in (0, 1), got {opacity}")
        if scale is not None and scale <= 0.0:
            raise ValueError(f"scale must be positive, got {scale}")
        with torch.no_grad():
            n   = self.num_gaussians
            ctx = DeviceContext(device=self.means.device, dtype=self.means.dtype)
            col = ctx.tensor(list(color)).expand(n, 3)
            logit_v = math.log(opacity / (1.0 - opacity))
            scales  = (self.scales.data.clone() if scale is None
                       else ctx.full((n, 3), math.log(scale)))
            return GaussianSet3D(
                self.means.data.clone(),
                scales,
                self.rotations.data.clone(),
                ctx.full((n, 1), logit_v),
                rgb_to_sh_dc(col).unsqueeze(1).contiguous(),
                ctx.zeros((n, self.sh_rest_count, 3)),
            )

    def _param_iter(self):
        """Yield (name, parameter) for every optimizable tensor, in a fixed order."""
        yield "means",     self.means
        yield "scales",    self.scales
        yield "rotations", self.rotations
        yield "opacities", self.opacities
        yield "sh_dc",     self.sh_dc
        yield "sh_rest",   self.sh_rest

    def _sample_split_offsets(self, mask: torch.Tensor, phi: float) -> torch.Tensor:
        """Sample the children's displacements (Kerbl et al. §5.2).

        The children are drawn with the ORIGINAL Gaussian as the PDF — only their
        scale is divided by φ — so ``phi`` is deliberately unused here.

        mask:  (N,) bool — the Gaussians being split
        phi:   the split's scale divisor (not used in the sampling)

        Returns: (2M, 3) float32 — world-space offsets
        """
        n    = int(mask.sum().item())
        R2   = self._quaternion_to_rotation_matrix(self.rotations.data[mask]).repeat(2, 1, 1)
        std2 = self.get_scales().detach()[mask].repeat(2, 1)
        u    = self._split_randn(2 * n, 3) * std2
        return (R2 @ u.unsqueeze(-1)).squeeze(-1)

    def _shrink_scales(self, scale_rows: torch.Tensor, phi: float) -> torch.Tensor:
        """Divide the children's scales by φ, in log space: exp(s − ln φ) = exp(s)/φ.

        scale_rows:  (2M, 3) float32 — inherited LOG scales
        phi:         the split's scale divisor

        Returns: (2M, 3) float32 — shrunk LOG scales
        """
        return scale_rows - math.log(phi)

    def _opacity_to_storage(self, value: float) -> float:
        """Opacities are stored as logits, and sigmoid is monotone.

        value:  activated opacity in (0, 1)

        Returns: float — the logit
        """
        return math.log(value / (1.0 - value))

    @staticmethod
    def _quaternion_to_rotation_matrix(q: torch.Tensor) -> torch.Tensor:
        """Convert quaternions to rotation matrices.

        q:  (N, 4) float32 — quaternions (w, x, y, z), normalized internally

        Returns: (N, 3, 3) float32 — rotation matrices
        """
        q = q / q.norm(dim=-1, keepdim=True).clamp(min=EPS_NORM)
        qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        R = torch.stack([
            1 - 2 * (qy ** 2 + qz ** 2), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw),
            2 * (qx * qy + qz * qw), 1 - 2 * (qx ** 2 + qz ** 2), 2 * (qy * qz - qx * qw),
            2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx ** 2 + qy ** 2),
        ], dim=-1).view(-1, 3, 3)
        return R

    def save(self, path: str) -> None:
        """Write the model in the official 3DGS PLY layout.

        path:  destination .ply file

        Returns: None
        """
        with torch.no_grad():
            save_gaussian_ply(
                path,
                means     = self.means.detach().cpu().numpy(),
                scales    = self.scales.detach().cpu().numpy(),
                rotations = self.rotations.detach().cpu().numpy(),
                opacities = self.opacities.detach().cpu().numpy(),
                sh_dc     = self.sh_dc.detach().cpu().numpy(),
                sh_rest   = self.sh_rest.detach().cpu().numpy(),
            )

    @classmethod
    def load(cls, path: str, ctx: DeviceContext) -> "GaussianSet3D":
        """Restore a model from a 3DGS PLY.

        path:  .ply file
        ctx:   device/dtype the parameters are built on

        Returns: GaussianSet3D
        """
        return cls(**load_gaussian_ply(path, ctx))
