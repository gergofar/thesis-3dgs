from __future__ import annotations

import torch

from micro_splatting.gaussians.gaussian_set_2d import GaussianSet2D
from micro_splatting.render.output import RenderOutput
from micro_splatting.render.tiling import (
    ALPHA_SKIP_MIN,
    GAUSSIAN_RADIUS_SIGMA,
    build_tile_assignment,
    tile_grid,
    tile_ranges_from_bbox,
)
from micro_splatting.utils.device_context import DeviceContext

EPS_SCALE_SQ: float = 1e-6

# Larger than the 3D renderer's 32. Same dispatch-bound tile loop, but the 2D demo
# runs ~1.5k Gaussians over a 640×480 canvas — so few per tile that the per-tile
# kernel launch, not the per-tile arithmetic, dominates. Measured at 1.5k Gaussians:
# 2517 ms/iter at 16, 794 at 32, 501 at 64, 545 at 128. Past ~4k Gaussians the
# optimum shifts back to 32. See docs/performance_mps.md.
TILE_SIZE_2D: int = 64


class Renderer2D:
    """Alpha-compositing rasterizer for the 2D demo.

    Same blend and same tile partitioning as the 3D path, without projection, depth
    or SH: flat per-Gaussian RGB, composited in array order. Pedagogical only — not
    part of the paper.
    """

    def __init__(
        self,
        image_width: int,
        image_height: int,
        ctx: DeviceContext,
        train_chunk_size: int = 256,
        infer_chunk_size: int = 2048,
        tile_size: int = TILE_SIZE_2D,
    ) -> None:
        """Bind the renderer to a canvas size.

        image_width, image_height:  canvas size in pixels
        ctx:                        device/dtype context
        train_chunk_size:           Gaussians per chunk while grad is enabled
        infer_chunk_size:           Gaussians per chunk under no_grad
        tile_size:                  tile edge in pixels
        """
        self.image_width = image_width
        self.image_height = image_height
        self.ctx = ctx
        self.train_chunk_size = train_chunk_size
        self.infer_chunk_size = infer_chunk_size
        self.tile_size = tile_size

    def _tile_assignment(
        self,
        gaussians: GaussianSet2D,
        n_tx: int,
        n_ty: int,
    ) -> tuple[torch.Tensor, list[int]]:
        """Assign each Gaussian to the tiles its 3σ bounding box covers.

        A rotated anisotropic Gaussian has covariance Σ = Rᵀ·diag(sx², sy²)·R, so its
        axis-aligned standard deviations are sqrt(Σ₀₀) and sqrt(Σ₁₁) — tighter than
        bounding it by its major axis in both directions.

        gaussians:   the set to assign
        n_tx, n_ty:  tile-grid size

        Returns: (gauss_sorted, boundaries) — see `build_tile_assignment`
        """
        with torch.no_grad():
            mx, my = gaussians.means[:, 0], gaussians.means[:, 1]
            sx_sq  = (gaussians.scales[:, 0] ** 2).clamp(min=EPS_SCALE_SQ)
            sy_sq  = (gaussians.scales[:, 1] ** 2).clamp(min=EPS_SCALE_SQ)
            cos_sq = torch.cos(gaussians.rotations) ** 2
            sin_sq = 1.0 - cos_sq

            ext_x = GAUSSIAN_RADIUS_SIGMA * torch.sqrt(cos_sq * sx_sq + sin_sq * sy_sq)
            ext_y = GAUSSIAN_RADIUS_SIGMA * torch.sqrt(sin_sq * sx_sq + cos_sq * sy_sq)

            tile_range = tile_ranges_from_bbox(
                mx - ext_x, mx + ext_x, my - ext_y, my + ext_y,
                self.tile_size, n_tx, n_ty,
            )
        return build_tile_assignment(*tile_range, n_tx, n_ty)

    def rasterize(self, gaussians: GaussianSet2D, chunk_size: int | None = None) -> RenderOutput:
        """Composite the 2D Gaussians front-to-back onto the canvas, tile by tile.

        Compositing order is the Gaussian array order; the tile sort is stable, so it
        survives the partitioning.

        gaussians:   GaussianSet2D to render
        chunk_size:  Gaussians per chunk; None picks the train/infer default

        Returns: RenderOutput — image (3, H, W) clamped to [0, 1], and alpha
        """
        if chunk_size is None:
            chunk_size = self.train_chunk_size if torch.is_grad_enabled() else self.infer_chunk_size

        H, W = self.image_height, self.image_width
        T    = self.tile_size
        n_tx, n_ty = tile_grid(H, W, T)

        canvas        = self.ctx.zeros((H, W, 3))
        transmittance = self.ctx.ones((H, W))
        if gaussians.num_gaussians == 0:
            # Zero in VALUE but still a function of the (empty) parameters, mirroring the
            # 3D `_empty_render`: literal zeros detach the render from the graph, and the
            # trainer's `loss.backward()` then raises the moment the densifier prunes the
            # set to nothing. An empty parameter's sum is 0.0 with a grad_fn, which is
            # exactly the render this scene deserves.
            zero = sum(p.sum() for p in gaussians.parameters()) * 0.0
            return RenderOutput(image=canvas.permute(2, 0, 1) + zero,
                                alpha=self.ctx.zeros((1, H, W)) + zero)

        gauss_sorted, boundaries = self._tile_assignment(gaussians, n_tx, n_ty)

        device = self.ctx.device
        xs = torch.linspace(0, W - 1, W, device=device)
        ys = torch.linspace(0, H - 1, H, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        for ty in range(n_ty):
            y0, y1 = ty * T, min(ty * T + T, H)
            for tx in range(n_tx):
                t = ty * n_tx + tx
                s, e = boundaries[t], boundaries[t + 1]
                if e == s:
                    continue
                x0, x1 = tx * T, min(tx * T + T, W)

                tile_local = gauss_sorted[s:e]
                tile_gy = grid_y[y0:y1, x0:x1]
                tile_gx = grid_x[y0:y1, x0:x1]

                tile_canvas = self.ctx.zeros((y1 - y0, x1 - x0, 3))
                tile_T      = self.ctx.ones((y1 - y0, x1 - x0))

                for start in range(0, e - s, chunk_size):
                    idx = tile_local[start:min(start + chunk_size, e - s)]
                    b   = idx.shape[0]

                    means_x    = gaussians.means[idx, 0].view(b, 1, 1)
                    means_y    = gaussians.means[idx, 1].view(b, 1, 1)
                    scale_x_sq = (gaussians.scales[idx, 0] ** 2).clamp(min=EPS_SCALE_SQ).view(b, 1, 1)
                    scale_y_sq = (gaussians.scales[idx, 1] ** 2).clamp(min=EPS_SCALE_SQ).view(b, 1, 1)
                    cos_r      = torch.cos(gaussians.rotations[idx]).view(b, 1, 1)
                    sin_r      = torch.sin(gaussians.rotations[idx]).view(b, 1, 1)

                    dx   = tile_gx.unsqueeze(0) - means_x
                    dy   = tile_gy.unsqueeze(0) - means_y
                    dx_r = dx * cos_r + dy * sin_r
                    dy_r = -dx * sin_r + dy * cos_r

                    activations = torch.exp(
                        -0.5 * (dx_r ** 2 / scale_x_sq + dy_r ** 2 / scale_y_sq)
                    )
                    alpha = (gaussians.opacities[idx].view(b, 1, 1) * activations).clamp(max=1.0)
                    alpha = torch.where(alpha < ALPHA_SKIP_MIN, torch.zeros_like(alpha), alpha)

                    one_minus_alpha = 1.0 - alpha
                    T_local = torch.cumprod(
                        torch.cat([torch.ones_like(one_minus_alpha[:1]), one_minus_alpha[:-1]], dim=0),
                        dim=0,
                    )
                    T_chunk = tile_T.unsqueeze(0) * T_local

                    contribution = (T_chunk * alpha).unsqueeze(-1) * gaussians.colors[idx].view(b, 1, 1, 3)
                    tile_canvas  = tile_canvas + contribution.sum(0)
                    tile_T       = tile_T * one_minus_alpha.prod(0)

                canvas[y0:y1, x0:x1, :]     = tile_canvas
                transmittance[y0:y1, x0:x1] = tile_T

        image     = torch.clamp(canvas, 0.0, 1.0).permute(2, 0, 1)
        alpha_map = (1.0 - transmittance).unsqueeze(0)
        return RenderOutput(image=image, alpha=alpha_map)
