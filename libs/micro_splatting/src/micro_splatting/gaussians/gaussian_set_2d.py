from __future__ import annotations

import torch
from torch import nn

from micro_splatting.gaussians.gaussian_set_base import RESET_OPACITY, GaussianSetBase
from micro_splatting.utils.device_context import DeviceContext

__all__ = ["GaussianSet2D", "INIT_OPACITY_2D", "MIN_SCALE_2D", "RESET_OPACITY"]

MIN_SCALE_2D: float = 0.5
INIT_OPACITY_2D: float = 0.5


class GaussianSet2D(GaussianSetBase):
    """Gaussians living in image space — the pedagogical 2D demo.

    Unlike the 3D set, parameters are stored unactivated (raw pixels, raw [0, 1]
    opacities and colours) and kept in range by ``clamp_()``. Densification is
    inherited from GaussianSetBase.
    """

    def __init__(
        self,
        means: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        opacities: torch.Tensor,
        colors: torch.Tensor,
    ) -> None:
        """Wrap the raw parameter tensors.

        means:      (N, 2) float32 — pixel coordinates
        scales:     (N, 2) float32 — axis lengths in pixels
        rotations:  (N,) float32 — radians
        opacities:  (N, 1) float32 in [0, 1]
        colors:     (N, 3) float32 in [0, 1] — flat RGB
        """
        super().__init__()
        self.means = nn.Parameter(means)
        self.scales = nn.Parameter(scales)
        self.rotations = nn.Parameter(rotations)
        self.opacities = nn.Parameter(opacities)
        self.colors = nn.Parameter(colors)

    @classmethod
    def init_random(
        cls,
        num_points: int,
        image_width: int,
        image_height: int,
        ctx: DeviceContext,
    ) -> "GaussianSet2D":
        """Scatter Gaussians uniformly over the canvas with random colours.

        num_points:                 how many Gaussians to create
        image_width, image_height:  canvas size in pixels
        ctx:                        device/dtype context

        Returns: GaussianSet2D
        """
        means = ctx.rand((num_points, 2)) * ctx.tensor([image_width, image_height])
        scales = ctx.ones((num_points, 2)) * 5.0
        rotations = ctx.zeros((num_points,))
        opacities = ctx.ones((num_points, 1)) * INIT_OPACITY_2D
        colors = ctx.rand((num_points, 3))
        return cls(means, scales, rotations, opacities, colors)

    def get_scales(self) -> torch.Tensor:
        """Activated scales.

        Returns: (N, 2) float32 — axis lengths in pixels (stored already activated)
        """
        return self.scales

    def get_opacities(self) -> torch.Tensor:
        """Activated opacities.

        Returns: (N, 1) float32 in [0, 1]
        """
        return self.opacities

    def clamp_(self) -> "GaussianSet2D":
        """Clamp colours, opacities and scales back into their valid ranges in place.

        Returns: self
        """
        with torch.no_grad():
            self.colors.clamp_(0.0, 1.0)
            self.opacities.clamp_(0.0, 1.0)
            self.scales.clamp_(min=MIN_SCALE_2D)
        return self

    def _param_iter(self):
        """Yield (name, parameter) for every optimizable tensor, in a fixed order."""
        yield "means",     self.means
        yield "scales",    self.scales
        yield "rotations", self.rotations
        yield "opacities", self.opacities
        yield "colors",    self.colors

    def _sample_split_offsets(self, mask: torch.Tensor, phi: float) -> torch.Tensor:
        """Sample the children's displacements in the parent's rotated frame.

        mask:  (N,) bool — the Gaussians being split
        phi:   the split's scale divisor; the offsets use the CHILD scale

        Returns: (2M, 2) float32 — pixel-space offsets
        """
        n      = int(mask.sum().item())
        std2   = (self.scales.data[mask] / phi).repeat(2, 1)
        cos_r2 = torch.cos(self.rotations.data[mask]).repeat(2)
        sin_r2 = torch.sin(self.rotations.data[mask]).repeat(2)
        u = self._split_randn(2 * n) * std2[:, 0]
        v = self._split_randn(2 * n) * std2[:, 1]
        return torch.stack([
            u * cos_r2 - v * sin_r2,
            u * sin_r2 + v * cos_r2,
        ], dim=1)

    def _shrink_scales(self, scale_rows: torch.Tensor, phi: float) -> torch.Tensor:
        """Divide the children's scales by φ; 2D scales are stored unactivated.

        scale_rows:  (2M, 2) float32 — inherited pixel scales
        phi:         the split's scale divisor

        Returns: (2M, 2) float32 — shrunk pixel scales
        """
        return scale_rows / phi

    def save(self, path: str) -> None:
        """Persist the raw pixel-space parameters (the 2D set has no PLY format).

        path:  destination .pt file

        Returns: None
        """
        with torch.no_grad():
            torch.save({name: p.detach().cpu() for name, p in self._param_iter()}, path)

    @classmethod
    def load(cls, path: str, ctx: DeviceContext) -> "GaussianSet2D":
        """Restore a set saved by ``save``.

        path:  .pt file
        ctx:   device/dtype the tensors are moved to

        Returns: GaussianSet2D
        """
        tensors = torch.load(path, map_location="cpu")
        return cls(**{k: v.to(ctx.device, ctx.dtype) for k, v in tensors.items()})
