from __future__ import annotations

import torch

from micro_splatting.constants import EPS_DEPTH, EPS_NORM, NEAR_PLANE, SH_DEGREE
from micro_splatting.data.camera import Camera
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.gaussians.spherical_harmonics import eval_sh
from micro_splatting.render.output import RenderOutput
from micro_splatting.render.tiling import (
    ALPHA_SKIP_MIN,
    GAUSSIAN_RADIUS_SIGMA,
    TILE_SIZE,
    build_tile_assignment,
    tile_grid,
    tile_ranges_from_bbox,
)
from micro_splatting.utils.device_context import DeviceContext

EPS_COV_DET: float = 1e-10

# ── Kerbl et al. §4: isotropic low-pass filter added to Σ₂D (antialiasing)
EWA_LOW_PASS: float = 0.3

# ── Kerbl et al. §6: per-pixel early termination threshold
TRANSMITTANCE_TERMINATE: float = 1e-4

# ── Reference `forward.cu`: α is capped so transmittance stays > 0 (gradients
#    survive behind saturated splats). The 1/255 skip that pairs with it lives in
#    `tiling` — it is what makes the render tile-size invariant.
ALPHA_CLAMP_MAX: float = 0.99

# ── Street Gaussians §4.3: expected depth is the α-blended depth normalized by
#    the accumulated alpha, D = Σ wᵢzᵢ / (O + ε)
EPS_ALPHA_NORM: float = 1e-10


class Renderer3D:
    """The differentiable tile rasterizer (Kerbl et al. Alg. 2).

    Cull → project to screen space → sort by depth → assign to tiles → blend
    front-to-back. Pure PyTorch: the paper's CUDA kernel becomes a Python tile
    loop, whose performance characteristics are documented in
    docs/performance_mps.md.
    """

    def __init__(
        self,
        camera: Camera,
        ctx: DeviceContext,
        train_chunk_size: int = 256,
        infer_chunk_size: int = 2048,
        tile_size: int = TILE_SIZE,
        active_sh_degree: int = SH_DEGREE,
    ) -> None:
        """Bind the rasterizer to a camera.

        camera:            the view to render from; reassignable between calls
        ctx:               device/dtype context
        train_chunk_size:  Gaussians per inner blend chunk while grad is enabled.
                           Do NOT raise: the chunk broadcasts to a (chunk, tile,
                           tile) tensor retained for backward, and larger values
                           measured net-slower (see docs/performance_mps.md §3).
        infer_chunk_size:  Gaussians per chunk under no_grad
        tile_size:         tile edge in pixels
        active_sh_degree:  SH band actually evaluated; raised by the trainer
        """
        self.camera = camera
        self.ctx = ctx
        self.train_chunk_size = train_chunk_size
        self.infer_chunk_size = infer_chunk_size
        self.tile_size = tile_size
        self.active_sh_degree = int(active_sh_degree)

    def _screenspace_gaussians(
        self,
        means: torch.Tensor,
        cov3d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor]:
        """Project means and covariances into screen space (Kerbl et al. §4).

        Σ₂D = (J·W)·Σ₃D·(J·W)ᵀ + the EWA low-pass filter.

        On a ROLLING-SHUTTER camera, W is not one matrix for the image: every column was
        photographed from a different pose, so each Gaussian's covariance is projected
        through its own rotation — and each was seen from a different camera CENTRE, which
        the SH colour needs. `Camera.screen_space` returns all three from one solve.

        means:  (N, 3) float32 — world positions
        cov3d:  (N, 3, 3) float32 — world covariances

        Returns:
          means_cam:  (N, 3) float32 — camera-space means
          mu_x, mu_y: (N,) float32 — projected pixel coordinates
          z_cam:      (N,) float32 — camera depth
          cov2d:      (N, 2, 2) float32 — screen-space covariances
          eye:        (3,) or (N, 3) float32 — the camera centre each was seen from
        """
        means_cam, W_rot, eye = self.camera.screen_space(means)
        z_cam     = means_cam[:, 2]
        z_safe    = z_cam.clamp(min=EPS_DEPTH)
        mu_x = self.camera.fx * (means_cam[:, 0] / z_safe) + self.camera.cx
        mu_y = self.camera.fy * (means_cam[:, 1] / z_safe) + self.camera.cy

        # ── J depends on the mean, so ∂L/∂Σ₂D reaches the 3D mean through it. The
        #    reference does this analytically in `computeCov2DCUDA`'s backward
        #    (dL_dtx = −h_x·tz²·dL_dJ02, …); here autograd carries the same term, so
        #    means_cam must NOT be detached.
        #
        #    KNOWN APPROXIMATION, kept deliberately: under a rolling shutter the full
        #    Jacobian of the projection has one more term. The pose itself is a function
        #    of the point — move a Gaussian sideways and it lands in a different column,
        #    which was photographed at a different time — so d(projection)/d(mean) picks
        #    up (∂pose/∂dt)·(∂dt/∂mean) on top of the J·R(dt) computed here. The MEAN is
        #    exact (the fixed-point solve converges, and autograd differentiates through
        #    it); only Σ₂D, the splat's SHAPE, uses the frozen-dt Jacobian. Measured on
        #    the real segment: 0.88 % median / 3.8 % max deviation from the full Jacobian,
        #    2.3 % p95 on the projected principal radii. That sits below the EWA affine
        #    approximation's own error on large splats, it is partially absorbed by the
        #    +0.3 px low-pass, and the learned scales compensate any static bias — while
        #    the implicit-function-theorem correction would put a Rodrigues derivative
        #    into this hot loop for every Gaussian. Documented in docs/experiments.md.
        W_rot = W_rot.to(device=cov3d.device, dtype=cov3d.dtype)
        if W_rot.dim() == 2:
            W_rot = W_rot.unsqueeze(0)          # one pose for the whole image
        J2    = self.camera.compute_jacobian(means_cam)
        T     = J2 @ W_rot
        cov2d = T @ cov3d @ T.transpose(-1, -2)
        cov2d = cov2d + EWA_LOW_PASS * self.ctx.eye(2).unsqueeze(0)

        return means_cam, mu_x, mu_y, z_cam, cov2d, eye

    def _cull_gaussians(
        self,
        mu_x: torch.Tensor,
        mu_y: torch.Tensor,
        z_cam: torch.Tensor,
        radius: torch.Tensor,
        H: int,
        W: int,
    ) -> torch.Tensor:
        """`CullGaussian` of Alg. 2: near plane, plus the EXACT support∩canvas test.

        A Gaussian survives iff its support box — mean ± the 3.329σ radius outside
        which every contribution is below the 1/255 skip — intersects the canvas.
        That is precisely "can it contribute to at least one pixel", the same
        criterion the reference realizes via getRect(): a Gaussian whose rectangle
        covers zero tiles is never instanced and keeps radius 0.

        A fixed 20 %-of-canvas margin stood here instead, and it manufactured
        phantom visibility: a splat fully off-canvas but inside the margin survived,
        was clamped onto an edge tile, contributed exactly nothing (every pixel sits
        outside its support) — yet carried a positive screen_radius, so the
        densifier counted the view in its gradient denominator and could even
        view-space-prune on it. On the real model, 0.26–9.9 % of "visible" Gaussians
        per camera had touched no pixel at all.

        There is deliberately no size cull — like the reference, a screen-filling
        nearby splat must still render, and the support test keeps it: its radius
        covers the canvas, so it intersects. Testing the MEAN alone would not.

        mu_x, mu_y:  (N,) float32 — projected pixel coordinates
        z_cam:       (N,) float32 — camera depth
        radius:      (N,) float32 — screen-space support radius in pixels
        H, W:        canvas size in pixels

        Returns: (N,) bool — True where the Gaussian can touch at least one pixel
        """
        return (
            (z_cam > NEAR_PLANE)
            & (mu_x + radius >= 0) & (mu_x - radius <= W - 1)
            & (mu_y + radius >= 0) & (mu_y - radius <= H - 1)
        )

    def _invert_cov2d(self, cov2d: torch.Tensor) -> torch.Tensor:
        """Invert the 2×2 screen-space covariances analytically.

        cov2d:  (N, 2, 2) float32 — screen-space covariances

        Returns: (N, 2, 2) float32 — inverses, with a determinant floor
        """
        a, b, d = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
        det     = (a * d - b ** 2).clamp(min=EPS_COV_DET)
        inv_det = 1.0 / det
        return torch.stack([
            inv_det * d,
            -inv_det * b,
            -inv_det * b,
            inv_det * a,
        ], dim=-1).view(-1, 2, 2)

    @staticmethod
    def _cov2d_radius(cov2d: torch.Tensor) -> torch.Tensor:
        """Screen-space SUPPORT radius: GAUSSIAN_RADIUS_SIGMA (≈3.329σ) on the major axis.

        This is the raster-support radius — the box outside which every contribution is
        below the 1/255 skip, which is what makes the tile size a pure scheduling knob.
        It is NOT the reference's 3σ `my_radius`; see `_cov2d_radius_3sigma` for why the
        two must stay separate numbers.

        cov2d:  (N, 2, 2) float32 — screen-space covariances

        Returns: (N,) float32 — bounding radius in pixels
        """
        return GAUSSIAN_RADIUS_SIGMA * Renderer3D._cov2d_sigma_max(cov2d)

    @staticmethod
    def _cov2d_radius_3sigma(cov2d: torch.Tensor) -> torch.Tensor:
        """The densifier's screen radius — the reference's `my_radius`, quirks included.

        `forward.cu`:  λ₁ = mid + sqrt(max(0.1, mid² − det));  my_radius = ceil(3·√λ₁).
        Both quirks are load-bearing at the densifier's 20 px prune threshold. The 0.1
        floor pushes λ₁ ABOVE the true eigenvalue for near-isotropic splats and the
        ceil rounds up, so for Σ₂D = diag(44.43, 44.43) the exact 3σ is 19.997 — kept —
        while the reference computes 21 — pruned. This helper returned the exact,
        un-ceiled 3σ until that boundary case was caught; "mathematically cleaner" is
        not a defence when the number's only consumer is a threshold calibrated on the
        quirky one.

        It must not inherit the rasterizer's 3.329σ support radius either: that
        constant exists for tile invariance, and feeding it to the prune silently made
        the prune ~11 % more aggressive than the paper's — 8.3 % of a real model's
        size-pruned Gaussians died only because the wrong radius wore the right name.

        cov2d:  (N, 2, 2) float32 — screen-space covariances

        Returns: (N,) float32 — the reference's radius in pixels
        """
        a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
        det = a * c - b ** 2
        mid = 0.5 * (a + c)
        lambda1 = mid + torch.sqrt((mid * mid - det).clamp(min=0.1))
        return torch.ceil(3.0 * torch.sqrt(lambda1.clamp(min=0.0)))

    @staticmethod
    def _cov2d_sigma_max(cov2d: torch.Tensor) -> torch.Tensor:
        """σ along the major axis — the square root of the larger eigenvalue.

        cov2d:  (N, 2, 2) float32 — screen-space covariances

        Returns: (N,) float32 — pixels
        """
        a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
        mid     = (a + c) * 0.5
        diff    = torch.sqrt(((a - c) * 0.5) ** 2 + b ** 2)
        return torch.sqrt((mid + diff).clamp(min=0.0))

    def rasterize(self, gaussians: GaussianSet3D, chunk_size: int | None = None) -> RenderOutput:
        """Render the scene from the bound camera (Kerbl et al. Alg. 2).

        gaussians:   the scene to render
        chunk_size:  Gaussians per inner blend chunk; None picks the train/infer default

        Returns: RenderOutput — image (RAW, unclamped), alpha, expected depth,
                 and the screen_means / screen_radius densification signals
        """
        if chunk_size is None:
            chunk_size = self.train_chunk_size if torch.is_grad_enabled() else self.infer_chunk_size

        H, W = self.camera.height, self.camera.width
        n_tx, n_ty = tile_grid(H, W, self.tile_size)
        N = gaussians.num_gaussians

        cov3d   = gaussians.compute_covariance()
        visible = self._cull_and_sort(gaussians, cov3d, H, W, n_tx, n_ty)
        if visible is None:
            return self._empty_render(gaussians, H, W, N)
        sorted_idx, gauss_sorted, boundaries, screen_radius = visible

        mu_x_v, mu_y_v, z_v, inv_cov_v, opa_v, col_v, screen_means = \
            self._prepare_blend_inputs(gaussians, cov3d, sorted_idx, N)

        canvas, depth_acc, transmittance = self._blend_tiles(
            gauss_sorted, boundaries,
            mu_x_v, mu_y_v, z_v, inv_cov_v, opa_v, col_v,
            H, W, n_tx, n_ty, chunk_size,
        )

        alpha = 1.0 - transmittance
        depth = depth_acc / (alpha + EPS_ALPHA_NORM)
        return RenderOutput(
            image=canvas.permute(2, 0, 1),
            alpha=alpha.unsqueeze(0),
            depth=depth.unsqueeze(0),
            screen_means=screen_means,
            screen_radius=screen_radius,
        )

    def _empty_render(self, gaussians: GaussianSet3D, H: int, W: int, N: int) -> RenderOutput:
        """The render when nothing survives the cull.

        Zero in VALUE, but still a function of the parameters: literal zeros would
        detach the render from the graph and make the trainer's `loss.backward()`
        raise on a view no Gaussian happens to touch. Adding a zero-weighted sum of
        every parameter keeps the graph intact, so backward runs and each parameter
        gets the gradient it should get here — zero.

        gaussians:  the scene
        H, W:       canvas size in pixels
        N:          total Gaussian count

        Returns: RenderOutput — all-zero, grad-connected
        """
        zero = sum(p.sum() for p in gaussians.parameters()) * 0.0
        return RenderOutput(
            image=self.ctx.zeros((3, H, W)) + zero,
            alpha=self.ctx.zeros((1, H, W)) + zero,
            depth=self.ctx.zeros((1, H, W)) + zero,
            screen_means=self.ctx.zeros((N, 2)) + zero,
            screen_radius=self.ctx.zeros((N,)),
        )

    def _cull_and_sort(self, gaussians, cov3d, H, W, n_tx, n_ty):
        """The gradient-free half of Alg. 2: cull, depth-sort, assign to tiles.

        gaussians:   the scene
        cov3d:       (N, 3, 3) float32 — world covariances
        H, W:        canvas size in pixels
        n_tx, n_ty:  tile-grid size

        Returns: None when nothing survives the cull, else
          sorted_idx:     (V,) int64 — visible Gaussians, sorted front-to-back
          gauss_sorted:   (E,) int64 — (Gaussian, tile) entries sorted by tile
          boundaries:     slice bounds per tile
          screen_radius:  (N,) float32 — the reference's 3σ radius (the densification
                          statistic), 0 for culled rows
        """
        with torch.no_grad():
            _, mx, my, z, cov2d, _ = self._screenspace_gaussians(
                gaussians.means.detach(), cov3d.detach()
            )
            radius = self._cov2d_radius(cov2d)
            valid  = self._cull_gaussians(mx, my, z, radius, H, W)
            if not valid.any():
                return None

            # The DENSIFIER'S radius is the reference's 3σ, not the rasterizer's
            # 3.329σ support radius — the 20 px prune is calibrated for the former.
            screen_radius = self._cov2d_radius_3sigma(cov2d).detach()
            screen_radius[~valid] = 0.0

            valid_idx  = valid.nonzero(as_tuple=True)[0]
            sorted_idx = valid_idx[z[valid_idx].argsort()]

            mx_s, my_s, r_s = mx[sorted_idx], my[sorted_idx], radius[sorted_idx]
            tile_range = tile_ranges_from_bbox(
                mx_s - r_s, mx_s + r_s, my_s - r_s, my_s + r_s,
                self.tile_size, n_tx, n_ty,
            )
            gauss_sorted, boundaries = build_tile_assignment(*tile_range, n_tx, n_ty)
        return sorted_idx, gauss_sorted, boundaries, screen_radius

    def _prepare_blend_inputs(self, gaussians, cov3d, sorted_idx, N):
        """The differentiable per-visible-Gaussian quantities the blend consumes.

        Evaluates the SH colour c(d) = max(SH(d) + 0.5, 0) (Kerbl et al. §5.1). The
        projected means are routed through a full-size zero buffer with
        ``index_copy`` so ``screen_means.grad`` carries the view-space positional
        gradient densification needs — the reference's `means2D` trick.

        gaussians:   the scene
        cov3d:       (N, 3, 3) float32 — world covariances
        sorted_idx:  (V,) int64 — visible Gaussians, front-to-back
        N:           total Gaussian count

        Returns:
          mu_x, mu_y:    (V,) float32 — projected pixel coordinates
          z_v:           (V,) float32 — camera depth
          inv_cov_v:     (V, 2, 2) float32 — inverted screen covariances
          opa_v:         (V, 1) float32 — activated opacities
          col_v:         (V, 3) float32 — SH-evaluated colours
          screen_means:  (N, 2) float32 — full-size, grad-carrying projected means
        """
        means_v = gaussians.means[sorted_idx]
        cov3d_v = cov3d[sorted_idx]
        _, mu_x_v, mu_y_v, z_v, cov2d_v, eye_v = self._screenspace_gaussians(means_v, cov3d_v)
        inv_cov_v = self._invert_cov2d(cov2d_v)
        opa_v     = gaussians.get_opacities()[sorted_idx]

        features_v = gaussians.get_features()[sorted_idx]
        # ── The view direction is a function of the mean, so the view-dependent SH colour
        #    is one of the paths ∂L/∂mean travels along — the reference propagates it in
        #    `computeColorFromSH`'s backward (dL_dmean += dL_ddir · ∂dir/∂mean). Detaching
        #    `means_v` here would silently drop that term for every degree ≥ 1 band.
        #
        #    Under a ROLLING SHUTTER the eye is per-Gaussian too: the camera moved during
        #    the exposure, so a Gaussian in the last column was photographed from ~0.6 m
        #    further down the road than one in the first. Evaluating every colour from the
        #    single nominal centre is a 0.12° median / 1.17° max direction error here.
        #
        #    And the eye is NOT a constant then, so it must not be detached either. It
        #    depends on the capture time, which depends on the column the Gaussian lands
        #    in, which depends on the mean — so ∂L/∂mean has a path through the eye as
        #    well. Detaching it (on the reasoning that "the camera position is a constant",
        #    which is only true of a global shutter) left the positional gradient 0.31 %
        #    off finite differences, which is what caught it.
        cam_pos   = eye_v.to(device=means_v.device, dtype=means_v.dtype)
        view_dirs = means_v - cam_pos
        view_dirs = view_dirs / view_dirs.norm(dim=-1, keepdim=True).clamp(min=EPS_NORM)
        deg   = min(self.active_sh_degree, gaussians.max_sh_degree)
        col_v = (eval_sh(deg, features_v, view_dirs) + 0.5).clamp(min=0.0)

        xy_in        = torch.stack([mu_x_v, mu_y_v], dim=-1)
        screen_means = torch.zeros(
            N, 2, device=xy_in.device, dtype=xy_in.dtype
        ).index_copy(0, sorted_idx, xy_in)
        xy_v = screen_means[sorted_idx]
        return xy_v[:, 0], xy_v[:, 1], z_v, inv_cov_v, opa_v, col_v, screen_means

    def _blend_tiles(
        self,
        gauss_sorted, boundaries,
        mu_x_v, mu_y_v, z_v, inv_cov_v, opa_v, col_v,
        H, W, n_tx, n_ty, chunk_size,
    ):
        """`BlendInOrder` of Alg. 2: per-tile front-to-back alpha compositing.

        Accumulates the α-blended depth Σ wᵢzᵢ alongside the colour, with the same
        weights wᵢ = αᵢTᵢ (Street Gaussians expected depth; the caller normalizes).
        The paper's per-pixel early termination IS implemented — as the `live` mask on
        the running transmittance, with the reference's exact skip-the-crossing-Gaussian
        semantics (see the block comment below); the tile-level break is purely a
        performance exit that fires once every pixel of the tile has terminated.

        gauss_sorted, boundaries:  tile assignment from `build_tile_assignment`
        mu_x_v, mu_y_v:            (V,) float32 — projected pixel coordinates
        z_v:                       (V,) float32 — camera depth
        inv_cov_v:                 (V, 2, 2) float32 — inverted screen covariances
        opa_v:                     (V, 1) float32 — activated opacities
        col_v:                     (V, 3) float32 — SH-evaluated colours
        H, W, n_tx, n_ty:          canvas and tile-grid size
        chunk_size:                Gaussians per inner chunk

        Returns:
          canvas:         (H, W, 3) float32 — RAW colour composite
          depth_acc:      (H, W) float32 — Σ wᵢzᵢ, un-normalized
          transmittance:  (H, W) float32 — final T, so alpha = 1 − T
        """
        dev = self.ctx.device
        T   = self.tile_size
        xs  = torch.linspace(0, W - 1, W, device=dev)
        ys  = torch.linspace(0, H - 1, H, device=dev)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        canvas        = self.ctx.zeros((H, W, 3))
        depth_acc     = self.ctx.zeros((H, W))
        transmittance = self.ctx.ones((H, W))

        for ty in range(n_ty):
            y0 = ty * T
            y1 = min(y0 + T, H)
            for tx in range(n_tx):
                t = ty * n_tx + tx
                s = boundaries[t]
                e = boundaries[t + 1]
                if e == s:
                    continue
                x0 = tx * T
                x1 = min(x0 + T, W)

                tile_local = gauss_sorted[s:e]
                n_tile     = e - s

                tile_gy = grid_y[y0:y1, x0:x1]
                tile_gx = grid_x[y0:y1, x0:x1]
                h_t     = y1 - y0
                w_t     = x1 - x0

                tile_canvas = self.ctx.zeros((h_t, w_t, 3))
                tile_depth  = self.ctx.zeros((h_t, w_t))
                # Two transmittances per pixel, because the reference keeps two truths:
                #   tile_T_full — the product over EVERY Gaussian so far, composited or
                #                 not. Monotone non-increasing; only the termination test
                #                 reads it.
                #   tile_T      — the product over the COMPOSITED ones, i.e. the T the
                #                 reference actually tracks. Frozen at termination; this
                #                 is what the alpha map reports.
                tile_T      = self.ctx.ones((h_t, w_t))
                tile_T_full = self.ctx.ones((h_t, w_t))

                for start in range(0, n_tile, chunk_size):
                    end = min(start + chunk_size, n_tile)
                    idx = tile_local[start:end]
                    b   = end - start

                    dx = tile_gx.unsqueeze(0) - mu_x_v[idx].view(b, 1, 1)
                    dy = tile_gy.unsqueeze(0) - mu_y_v[idx].view(b, 1, 1)

                    A  = inv_cov_v[idx, 0, 0].view(b, 1, 1)
                    Bc = inv_cov_v[idx, 0, 1].view(b, 1, 1)
                    C  = inv_cov_v[idx, 1, 1].view(b, 1, 1)

                    exponent    = -0.5 * (A * dx ** 2 + 2 * Bc * dx * dy + C * dy ** 2)
                    activations = torch.exp(exponent)

                    alpha = (opa_v[idx].view(b, 1, 1) * activations).clamp(max=ALPHA_CLAMP_MAX)
                    alpha = torch.where(alpha < ALPHA_SKIP_MIN, torch.zeros_like(alpha), alpha)

                    one_minus_alpha = 1.0 - alpha
                    T_excl = torch.cumprod(
                        torch.cat([torch.ones_like(one_minus_alpha[:1]), one_minus_alpha[:-1]], dim=0),
                        dim=0,
                    )
                    # Transmittance before / after each Gaussian, over ALL predecessors.
                    T_before = tile_T_full.unsqueeze(0) * T_excl
                    T_after  = T_before * one_minus_alpha

                    # ── PER-PIXEL early termination with the reference's EXACT semantics.
                    #    `forward.cu` tests the transmittance the blend would LEAVE BEHIND:
                    #        test_T = T * (1 - alpha);
                    #        if (test_T < 0.0001f) { done = true; continue; }
                    #    — so the Gaussian that would push T below the threshold is itself
                    #    SKIPPED, not composited. Testing the incoming T instead (as this
                    #    code briefly did) blends exactly one Gaussian more per pixel, and
                    #    that crossing Gaussian is usually the big opaque one: measured
                    #    0.029 max RGB difference and 7 cm p95 depth difference on real
                    #    Waymo geometry, plus a gradient the reference never gives it.
                    #
                    #    The mask reproduces the reference's "first failure ends the pixel"
                    #    rule without tracking a done flag: the test runs on the FULL
                    #    product, which keeps decreasing through skipped Gaussians, so once
                    #    one Gaussian fails, every later one fails too. It is also why the
                    #    result cannot depend on where the chunk boundaries fall.
                    live = (T_after >= TRANSMITTANCE_TERMINATE).to(alpha.dtype)

                    weights = T_before * alpha * live

                    colors_chunk = col_v[idx].view(b, 1, 1, 3)
                    tile_canvas  = tile_canvas + (weights.unsqueeze(-1) * colors_chunk).sum(0)
                    tile_depth   = tile_depth + (weights * z_v[idx].view(b, 1, 1)).sum(0)

                    tile_T_full = tile_T_full * one_minus_alpha.prod(0)
                    # The reference's T: only composited Gaussians update it, so a
                    # terminated pixel keeps the transmittance it terminated AT — and the
                    # alpha map (and the entropy term reading it) cannot depend on the
                    # chunking or on how far past termination the loop happened to run.
                    tile_T = tile_T * torch.where(
                        live.bool(), one_minus_alpha, torch.ones_like(one_minus_alpha)
                    ).prod(0)

                    # Purely a performance break. One Gaussian after a pixel terminates,
                    # the full product sits below the threshold for good, so when that
                    # holds for the whole tile nothing further can composite.
                    if bool((tile_T_full < TRANSMITTANCE_TERMINATE).all().item()):
                        break

                canvas[y0:y1, x0:x1, :] = tile_canvas
                depth_acc[y0:y1, x0:x1] = tile_depth
                transmittance[y0:y1, x0:x1] = tile_T

        return canvas, depth_acc, transmittance
