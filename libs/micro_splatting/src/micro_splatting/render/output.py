from dataclasses import dataclass

import torch


@dataclass
class RenderOutput:
    """Everything one rasterizer pass produces.

    image:          (3, H, W) float32 — RGB composite, UNCLAMPED (see docs)
    screen_means:   (N, 2) float32 — projected means; its grad drives densification
    screen_radius:  (N,) float32 — 2D bounding radius, 0 for culled Gaussians
    alpha:          (1, H, W) float32 — accumulated alpha
    depth:          (1, H, W) float32 — alpha-blended expected depth (meters)
    """

    image: torch.Tensor
    screen_means: torch.Tensor | None = None
    screen_radius: torch.Tensor | None = None
    alpha: torch.Tensor | None = None
    depth: torch.Tensor | None = None
