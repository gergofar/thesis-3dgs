"""Adaptive density control (Kerbl et al. Alg. 1, §5.2).

Owns everything the prune/split/clone decision needs: the running view-space
gradient statistics, the per-Gaussian max screen radius, and the thresholds. The
trainer feeds it one observation per iteration and asks it to refine on schedule.
"""
from __future__ import annotations

import math

import torch

from micro_splatting.render.output import RenderOutput
from micro_splatting.training.config import TrainerConfig


class Densifier:
    """Grows and prunes the Gaussian set to match the reconstruction error.

    Gaussians whose accumulated view-space positional gradient exceeds τ are split
    when they are already large and cloned when they are small; transparent,
    needle-shaped, or oversized ones are removed.
    """

    def __init__(
        self,
        model,
        renderer,
        optimizer,
        config: TrainerConfig,
        scene_extent: float | None = None,
        world_space_prune_from_iter: int | None = None,
    ) -> None:
        """Derive the extent-relative thresholds and start with empty statistics.

        model:                        the Gaussian set being densified
        renderer:                     supplies the current camera, for the NDC scale
        optimizer:                    Adam, resized in step with the parameters
        config:                       the densification hyperparameters
        scene_extent:                 reference extent; τ_S = 0.01 · extent (§5.2)
        world_space_prune_from_iter:  first iteration the world-space size prune may
                                      run (the reference gates it on the first
                                      opacity reset); None disables it
        """
        self.model = model
        self.renderer = renderer
        self.optimizer = optimizer

        # Every extent-scaled threshold (split size, world-space prune) inherits the
        # extent's sign and magnitude, so a negative or non-finite extent condemns
        # or splits everything without a single error message.
        if scene_extent is not None and not (0.0 < float(scene_extent) < math.inf):
            raise ValueError(
                f"scene_extent must be finite and > 0, got {scene_extent}."
            )

        # Kerbl et al. §5.2: split threshold τ_S = 0.01 · scene extent.
        if config.densify_size_threshold is not None:
            self.densify_size_threshold = float(config.densify_size_threshold)
        elif scene_extent is not None:
            self.densify_size_threshold = config.densify_percent_too_big * float(scene_extent)
        else:
            raise ValueError(
                "Densification requires either `scene_extent` (paper-conform) "
                "or an explicit `config.densify_size_threshold` (2D pixel-space override)."
            )

        self.scene_extent = float(scene_extent) if scene_extent is not None else None
        self.densify_grad_threshold   = config.densify_grad_threshold
        self.prune_opacity_threshold  = config.prune_opacity_threshold
        self.max_gaussians            = config.max_gaussians
        self.max_anisotropy_ratio     = config.max_anisotropy_ratio
        self.view_space_radius_max_px = float(config.view_space_radius_max_px)
        self.world_space_prune_frac   = float(config.world_space_prune_frac)
        self.world_space_prune_from_iter = world_space_prune_from_iter
        # None → the same gate as the world-space prune: the reference arms both size
        # prunes on the first opacity reset, and a config that scales one while pinning
        # the other describes a schedule nobody chose. When BOTH are None — resets
        # disabled, no explicit override — neither size prune ever arms. The old
        # fallback here was 0 (armed from the first refinement), which gave the same
        # None opposite meanings for the two prunes: measured on the single-view demo,
        # every splat large enough to cover the near-field road was sheared off at
        # every refinement, spiking the loss ~7× once per densify round.
        if config.view_space_prune_from_iter is not None:
            self.view_space_prune_from_iter: int | None = int(
                config.view_space_prune_from_iter)
        elif world_space_prune_from_iter is not None:
            self.view_space_prune_from_iter = int(world_space_prune_from_iter)
        else:
            self.view_space_prune_from_iter = None

        self._grad_accum: torch.Tensor | None = None
        self._grad_denom: torch.Tensor | None = None
        self._max_screen_radius: torch.Tensor | None = None

    def observe(self, pred: RenderOutput) -> None:
        """Fold one rendered iteration into the densification statistics.

        Must be called AFTER ``backward()``, since it reads ``screen_means.grad``.

        pred:  the RenderOutput of this iteration

        Returns: None
        """
        visible = None
        if pred.screen_radius is not None:
            sr      = pred.screen_radius.detach()
            visible = sr > 0
            if (self._max_screen_radius is None
                    or self._max_screen_radius.shape != sr.shape):
                self._max_screen_radius = sr.clone()
            else:
                self._max_screen_radius = torch.maximum(self._max_screen_radius, sr)

        self._accumulate_grads(screen_means=pred.screen_means, visible=visible)

    def _accumulate_grads(
        self,
        screen_means: torch.Tensor | None = None,
        visible: torch.Tensor | None = None,
    ) -> None:
        """Accumulate the view-space positional gradient that gates densification.

        The reference CUDA backward stores this gradient in NDC units (pixel gradient
        × W/2, H/2 — `ddelx_dx` in backward.cu), and the paper's threshold τ = 2e-4 is
        calibrated for that scale, so the same scaling is applied here. The running
        mean is over the iterations a Gaussian was VISIBLE, as in the reference
        (`denom[update_filter] += 1`). Falls back to the world-space gradient when
        there is no screen-space one — the 2D demo path.

        screen_means:  (N, 2) float32 — projected means whose .grad is read
        visible:       (N,) bool — Gaussians rendered this step

        Returns: None
        """
        if screen_means is not None and screen_means.grad is not None:
            g   = screen_means.grad.detach()
            cam = self.renderer.camera
            mag = torch.stack(
                [g[:, 0] * (0.5 * cam.width), g[:, 1] * (0.5 * cam.height)],
                dim=-1,
            ).norm(dim=-1)
        elif self.model.means.grad is not None:
            mag = self.model.means.grad.detach().norm(dim=-1)
        else:
            return

        if visible is None:
            visible = torch.ones_like(mag, dtype=torch.bool)
        counts = visible.to(mag.dtype)

        if self._grad_accum is None:
            self._grad_accum = mag * counts
            self._grad_denom = counts.clone()
        else:
            self._grad_accum += mag * counts
            self._grad_denom += counts

    def _reset_grad_accum(self) -> None:
        """Drop the statistics — they are indexed by a Gaussian count that changed."""
        self._grad_accum        = None
        self._grad_denom        = None
        self._max_screen_radius = None

    def state_dict(self) -> dict:
        """The running statistics, for a checkpoint.

        Not optional extras: `refine` decides what to split and what to clone from the
        MEAN view-space gradient accumulated since the last topology change. A run
        resumed with these dropped densifies on a few fresh iterations' worth of
        evidence, which is a different decision from the one the run was about to make.

        Returns: dict — CPU tensors or None
        """
        return {
            "grad_accum":        None if self._grad_accum is None else self._grad_accum.cpu(),
            "grad_denom":        None if self._grad_denom is None else self._grad_denom.cpu(),
            "max_screen_radius": (None if self._max_screen_radius is None
                                  else self._max_screen_radius.cpu()),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore the running statistics.

        state:  a dict from ``state_dict``

        Returns: None
        """
        device = self.model.means.device

        def to_dev(t):
            return None if t is None else t.to(device)

        self._grad_accum        = to_dev(state.get("grad_accum"))
        self._grad_denom        = to_dev(state.get("grad_denom"))
        self._max_screen_radius = to_dev(state.get("max_screen_radius"))

    def refine(self, step: int) -> None:
        """One adaptive-density step (Kerbl et al. Alg. 1): CLONE, then SPLIT, then PRUNE.

        The order is the reference's (`densify_and_prune`) and it is not cosmetic. Pruning
        first destroys the very Gaussians densification exists to rescue: a Gaussian that
        is both under-reconstructing (high gradient) and too large in world space is a
        split candidate AND a prune candidate, and whichever stage runs first wins. Pruned
        first, it is simply deleted. Split first, it becomes two children at 1/φ its size —
        which is what the paper asks for, and they then survive the size prune the parent
        would have failed.

        Concretely, at a parent of 0.15 · extent with the prune threshold at 0.1 · extent:
        prune-first leaves nothing, clone/split-first leaves two children of 0.094 · extent.
        That is a different scene, not a different random seed.

        step:  current iteration (1-based, as in the reference loop), gating the size prunes

        Returns: None
        """
        if self._grad_accum is None:
            return

        denom = (self._grad_denom if self._grad_denom is not None
                 else torch.ones_like(self._grad_accum))
        # A Gaussian never rendered has denom 0; the reference divides anyway and then
        # zeroes the NaNs (`grads[grads.isnan()] = 0.0`). Clamping the denominator is the
        # same thing without producing the NaN in the first place, and `nan_to_num` is the
        # backstop for a NaN that arrived in the gradient itself.
        avg_grad = torch.nan_to_num(self._grad_accum / denom.clamp(min=1.0))

        scales_act = self.model.get_scales().detach()
        max_scale  = scales_act.max(dim=-1).values

        # Reference boundaries: clone at `<= percent_dense · extent`, split at `>`.
        candidates = avg_grad >= self.densify_grad_threshold
        clone_mask = candidates & (max_scale <= self.densify_size_threshold)
        split_mask = candidates & (max_scale >  self.densify_size_threshold)

        # A clone adds one Gaussian; a split replaces one by two, so it also adds one.
        # They compete for the same budget, so cap the UNION by need rather than letting
        # whichever runs first take it all.
        budget     = max(self.max_gaussians - self.model.num_gaussians, 0)
        selected   = self._cap_mask(clone_mask | split_mask, budget, avg_grad)
        clone_mask = clone_mask & selected
        split_mask = split_mask & selected

        radius = self._max_screen_radius
        if radius is not None and radius.numel() != avg_grad.numel():
            radius = None

        # Both surgeries append rows, so every per-Gaussian statistic the prune still needs
        # has to be carried across them or it silently addresses the wrong Gaussians.
        n_clone = int(clone_mask.sum().item())
        if n_clone > 0:
            self.model.clone_gaussian(clone_mask, optimizer=self.optimizer)
            avg_grad   = torch.cat([avg_grad,   avg_grad[clone_mask]])
            split_mask = torch.cat([split_mask, split_mask.new_zeros(n_clone)])
            if radius is not None:
                # A clone is its parent, position and scale included, so it has exactly the
                # parent's screen footprint and inherits the evidence for it.
                radius = torch.cat([radius, radius[clone_mask]])

        n_split = int(split_mask.sum().item())
        if n_split > 0:
            keep = ~split_mask
            self.model.split_gaussian(split_mask, optimizer=self.optimizer)
            avg_grad = torch.cat([avg_grad[keep], avg_grad[split_mask].repeat(2)])
            if radius is not None:
                # The children are 1/φ of the parent and have never been rendered, so they
                # have NO screen-radius history: zero, not the parent's. Inheriting it would
                # hand a child the "too big on screen" verdict earned by a Gaussian 1.6×
                # its size and delete it in the prune below — the same iteration it was
                # born, undoing every split. (The reference zeroes `max_radii2D` for the
                # whole set here, which also avoids that, at the cost of forgetting what it
                # measured about the Gaussians that did not change.)
                radius = torch.cat([radius[keep], radius.new_zeros(2 * n_split)])

        self._max_screen_radius = radius
        self._prune(step, avg_grad)

        # The reference rebuilds every parameter as a fresh nn.Parameter at EVERY
        # refinement — grads dropped — even when it selected nothing to clone, split or
        # prune, so the Adam step on a refinement iteration is a no-op no matter what was
        # decided. Here the surgery only runs when the topology changed, so an empty
        # refinement used to leave the gradients standing and Adam stepped on them: an
        # extra update the reference never makes, on exactly the iterations it makes none.
        for _, param in self.model._param_iter():
            param.grad = None

        # ALWAYS, not only when the topology changed. The statistics are a running mean
        # since the last refinement, and the reference clears them at every one
        # (`densification_postfix` re-zeroes xyz_gradient_accum and denom unconditionally).
        # Keeping them after a refinement that happened to find no candidates means the
        # NEXT decision is made from thousands of iterations of history rather than the
        # last hundred — and the older that history gets, the more it describes a scene
        # that no longer exists.
        self._reset_grad_accum()

    def _prune(self, step: int, avg_grad: torch.Tensor) -> None:
        """Remove the Gaussians that cannot be trained into anything (Alg. 1 `IsTooLarge`).

        Runs on the POST-densification set: transparent Gaussians (α < 0.005), needles,
        those too large in world space, and those whose screen footprint exceeds 20 px.

        Both size prunes are gated on ``step >`` their start iteration, strictly, because
        the reference gates them on `iteration > opacity_reset_interval` — with the
        defaults, the first refinement that actually applies them is 3100, not 3000. An
        inclusive bound brings a whole extra refinement cycle of pruning forward.

        step:      current iteration
        avg_grad:  (N,) float — mean view-space gradient, indexed on the CURRENT set

        Returns: None
        """
        opacity    = self.model.get_opacities()[:, 0].detach()
        scales_act = self.model.get_scales().detach()

        remove_mask = (opacity < self.prune_opacity_threshold) \
                    | self._anisotropy_ratio_exceeded(scales_act, self.max_anisotropy_ratio)

        if (self.scene_extent is not None
                and self.world_space_prune_from_iter is not None
                and step > self.world_space_prune_from_iter):
            ws_threshold = self.world_space_prune_frac * self.scene_extent
            remove_mask  = remove_mask | (scales_act.max(dim=-1).values > ws_threshold)

        if (self._max_screen_radius is not None
                and self._max_screen_radius.numel() == self.model.num_gaussians
                and self.view_space_prune_from_iter is not None
                and step > self.view_space_prune_from_iter):
            remove_mask = remove_mask | (self._max_screen_radius
                                         > self.view_space_radius_max_px)

        if remove_mask.all():
            # Every Gaussian is prunable. Deleting them all leaves nothing to train, so
            # keep the single best one — the one whose view-space gradient says it is
            # trying hardest to explain something — and let the next cycles rebuild around
            # it. The old code kept ALL of them instead, which is the opposite: at the one
            # moment the scene is degenerate, it did nothing at all.
            remove_mask = remove_mask.clone()
            remove_mask[int(avg_grad.argmax())] = False

        if remove_mask.any():
            self.model.remove_gaussians(remove_mask, optimizer=self.optimizer)

    @staticmethod
    def _anisotropy_ratio_exceeded(scales: torch.Tensor, max_ratio: float) -> torch.Tensor:
        """Flag needle Gaussians — an off-paper guard against degenerate splats.

        scales:     (N, D) float32 — activated axis lengths
        max_ratio:  largest tolerated longest/shortest axis ratio

        Returns: (N,) bool — True where the Gaussian is a needle
        """
        return scales.max(-1).values / scales.min(-1).values.clamp(min=1e-6) > max_ratio

    @staticmethod
    def _cap_mask(mask: torch.Tensor, limit: int, priority: torch.Tensor) -> torch.Tensor:
        """Truncate a selection mask to the ``limit`` NEEDIEST candidates.

        When the budget cannot take every candidate, which ones it takes is a decision,
        and index order is not one. The old code kept the first `limit` by position —
        which, since the point cloud is spatially ordered, systematically favoured one
        end of the street and starved the other. Rank by the accumulated view-space
        gradient instead: it is the same signal that selected the candidates in the first
        place, and it says which Gaussians are trying hardest to explain something they
        cannot.

        mask:      (N,) bool — the candidates
        limit:     how many may be kept
        priority:  (N,) float — larger is needier; the mean view-space gradient

        Returns: (N,) bool — the ``limit`` candidates with the largest priority
        """
        n_true = int(mask.sum().item())
        if n_true <= limit:
            return mask
        if limit <= 0:
            return torch.zeros_like(mask)

        scores = torch.where(mask, priority, priority.new_full((), float("-inf")))
        keep   = scores.topk(limit).indices

        capped = torch.zeros_like(mask)
        capped[keep] = True
        return capped
