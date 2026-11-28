"""Training hyperparameters (Kerbl et al. §5 / Alg. 1 + Street Gaussians §4.3).

The counterpart of the reference implementation's ``OptimizationParams``: every
default is the published value, so ``TrainerConfig()`` *is* the paper profile.
The only off-paper knobs are ``max_gaussians`` (MPS compute cap) and
``max_anisotropy_ratio`` (defensive needle-Gaussian guard).

Mutable on purpose — experiments and tests tweak single fields on a default
instance. See docs/implementation_notes.md for how the schedule fields scale.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

from micro_splatting.constants import SH_DEGREE


@dataclass
class TrainerConfig:
    """Every knob of a training run, defaulted to the papers' values."""

    # ── Adam learning rates (Kerbl et al. §5; reference `training_setup`).
    #    There is deliberately no `lr_means`: the means' rate IS `position_lr_init` (below),
    #    scaled by the scene extent and then decayed by the schedule, exactly as in the
    #    reference. A separate field existed and was dead — the first train step overwrote
    #    it before Adam ever read it, so it silently reported a rate the run never used.
    lr_sh_dc:     float = 2.5e-3
    lr_sh_rest:   float | None = None   # None → lr_sh_dc / 20 (paper §5)
    lr_scales:    float = 5e-3
    lr_opacities: float = 5e-2
    lr_rotations: float = 1e-3
    adam_eps:     float = 1e-15

    # ── Position-LR exponential decay (Kerbl et al. §5); endpoints are multiplied
    #    by spatial_lr_scale (the scene extent) inside the trainer.
    position_lr_init:      float = 1.6e-4
    position_lr_final:     float = 1.6e-6
    position_lr_max_steps: int   = 30_000

    # ── Densification (Kerbl et al. §5.2 / Alg. 1)
    densify_every:           int          = 100
    densify_from_iter:       int          = 500
    densify_until_iter:      int | None   = None    # None → position_lr_max_steps // 2
    densify_grad_threshold:  float        = 2e-4    # τ_pos, on NDC-scaled view-space grads
    densify_percent_too_big: float        = 0.01    # split above this fraction of the extent
    densify_size_threshold:  float | None = None    # absolute override (2D pixel-space path)

    # ── Pruning (Kerbl et al. Alg. 1 `IsTooLarge` + reference impl)
    prune_opacity_threshold:    float = 0.005
    world_space_prune_frac:     float = 0.1         # of the scene extent, after the first reset
    view_space_radius_max_px:   float = 20.0
    # None → gated on the FIRST OPACITY RESET, exactly like the world-space prune: the
    # reference arms both with one condition (`iteration > opacity_reset_interval`). It
    # used to be a fixed 3000 while everything else scaled with the budget, which made a
    # "scaled" 7k profile secretly hybrid — its world prune armed at 800 and its view
    # prune at 3100, a combination no schedule ever meant. An explicit int overrides.
    # With resets DISABLED (opacity_reset_every = 0) and no explicit value here,
    # neither size prune ever arms — the gate they share never arrives. (The old
    # fallback armed the view prune at 0 while the world prune stayed off, and every
    # near-field-sized splat was sheared off at every refinement.)
    view_space_prune_from_iter: int | None = None
    max_anisotropy_ratio:       float = 100.0       # off-paper needle guard

    # ── Periodic opacity reset (Kerbl et al. §5.2), only inside the densify window.
    #    None → position_lr_max_steps // 10, which is the reference's 3000-of-30000
    #    cadence and stays proportional on a shortened budget. 0 disables.
    opacity_reset_every: int | None = None

    # ── Street-scene depth loss (Street Gaussians, Yan et al. 2024 §4.3), λ₁. Self-
    #    gating: a frame without a LiDAR target contributes nothing.
    lambda_depth:         float = 0.01   # λ₁
    depth_keep_fraction:  float = 0.95

    # ── Alpha-entropy regularizer. OFF by default, and deliberately so: in Street
    #    Gaussians (§4.3) λ₄ = 0.1 applies to the accumulated alpha of the DECOMPOSED
    #    FOREGROUND OBJECTS, to separate each object from the background. This model
    #    has no foreground/background decomposition, so running the term on the whole
    #    scene's alpha map is a different regularizer with a different meaning — a
    #    scene-level opacity/sky heuristic, not the paper's L_reg. It may still help;
    #    it has to earn that with an ablation, not with a citation. Switching it on
    #    starts it at `densify_until_iter`.
    lambda_alpha_entropy: float = 0.0

    # ── Spherical harmonics schedule (Kerbl et al. §5.1)
    max_sh_degree: int = SH_DEGREE
    sh_band_every: int = 1_000

    # ── Capacity (off-paper MPS compute cap)
    max_gaussians: int = 5_000

    def validate(self) -> None:
        """Refuse a configuration that cannot mean what it says.

        Not defensive padding: every check here is a value that produces no error and no
        warning, just a run whose result is quietly wrong.

        - ``position_lr_init = 0`` divides by zero inside the exponential decay's ratio;
        - a NEGATIVE ``position_lr_final`` raises a negative number to a fractional power
          and yields a COMPLEX learning rate;
        - ``depth_keep_fraction = -1`` still keeps one pixel, so the trimmed depth loss
          silently supervises on the single worst outlier in the frame;
        - ``max_sh_degree`` above the renderer's ceiling allocates trainable coefficients
          that are never evaluated — real parameters, real optimizer state, zero effect,
          and a Gaussian count that looks larger than the model it actually is.

        Raises: ValueError, naming the field and what it does

        Returns: None
        """
        # NaN first, because NaN passes every comparison below by failing all of them:
        # `nan <= 0` is False, so a NaN learning rate would sail through the range
        # checks and surface thousands of iterations later as a NaN loss.
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(
                    f"{f.name} is {v}: a non-finite hyperparameter passes every range "
                    f"check (all comparisons with NaN are False) and poisons the run "
                    f"silently."
                )
        # Iteration counts and caps must be genuine ints. A float budget truncates
        # silently inside every schedule derivation (a 3.5-step budget is not a
        # schedule), and a BOOL is an int that says nothing — `max_gaussians=True`
        # is a cap of one Gaussian wearing a flag's clothes.
        for name in ("position_lr_max_steps", "densify_every", "densify_from_iter",
                     "densify_until_iter", "opacity_reset_every",
                     "view_space_prune_from_iter", "max_sh_degree", "sh_band_every",
                     "max_gaussians"):
            v = getattr(self, name)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
                raise ValueError(
                    f"{name} must be an int, got {type(v).__name__} {v!r}."
                )
        for name in ("lr_sh_dc", "lr_scales", "lr_opacities", "lr_rotations"):
            if getattr(self, name) < 0.0:
                raise ValueError(
                    f"{name} must be >= 0, got {getattr(self, name)}: Adam with a "
                    "negative learning rate ASCENDS the loss — no error, just a run "
                    "optimizing for the worst image it can produce."
                )
        if self.lr_sh_rest is not None and self.lr_sh_rest < 0.0:
            raise ValueError(
                f"lr_sh_rest must be >= 0 or None, got {self.lr_sh_rest}: a negative "
                "rate ascends the loss."
            )
        if self.view_space_radius_max_px <= 0.0:
            raise ValueError(
                f"view_space_radius_max_px must be > 0, got "
                f"{self.view_space_radius_max_px}: every rendered Gaussian has a "
                "positive screen radius, so a non-positive threshold prunes the entire "
                "scene at the first armed refinement."
            )
        if self.densify_every < 0:
            raise ValueError(
                f"densify_every must be >= 0, got {self.densify_every}: 0 disables "
                "densification explicitly; a negative value disables it while looking "
                "like a typo'd interval."
            )
        if self.densify_until_iter is not None and self.densify_until_iter < 0:
            raise ValueError(
                f"densify_until_iter must be >= 0 or None, got {self.densify_until_iter}."
            )
        if self.opacity_reset_every is not None and self.opacity_reset_every < 0:
            raise ValueError(
                f"opacity_reset_every must be >= 0 or None, got "
                f"{self.opacity_reset_every}: 0 disables the resets explicitly; a "
                f"negative value disables them while looking like a cadence."
            )
        for name in ("densify_from_iter", "prune_opacity_threshold", "sh_band_every"):
            if getattr(self, name) < 0:
                raise ValueError(
                    f"{name} must be >= 0, got {getattr(self, name)}: negative values "
                    "here do not error, they just describe a schedule or threshold "
                    "nobody meant."
                )
        for name in ("world_space_prune_frac", "densify_percent_too_big"):
            if getattr(self, name) <= 0:
                raise ValueError(
                    f"{name} must be > 0, got {getattr(self, name)}: it multiplies the "
                    "scene extent into a size threshold, and a non-positive threshold "
                    "condemns (or splits) every Gaussian, every refinement."
                )
        if self.max_anisotropy_ratio <= 1.0:
            raise ValueError(
                f"max_anisotropy_ratio must be > 1, got {self.max_anisotropy_ratio}: "
                "every Gaussian's longest/shortest axis ratio is at least 1, so a "
                "bound at or below it prunes the whole scene."
            )
        if self.prune_opacity_threshold >= 1.0:
            raise ValueError(
                f"prune_opacity_threshold must be < 1, got "
                f"{self.prune_opacity_threshold}: opacities are sigmoids, strictly "
                "below 1, so a threshold at or above 1 prunes every Gaussian at every "
                "refinement."
            )
        if self.densify_size_threshold is not None and self.densify_size_threshold <= 0:
            raise ValueError(
                f"densify_size_threshold must be > 0 or None, got "
                f"{self.densify_size_threshold}: it is the split-vs-clone boundary, "
                "and a non-positive one sends every selected Gaussian down the split "
                "arm regardless of its size."
            )
        if (self.view_space_prune_from_iter is not None
                and self.view_space_prune_from_iter < 0):
            raise ValueError(
                f"view_space_prune_from_iter must be >= 0 or None, got "
                f"{self.view_space_prune_from_iter}: a negative gate arms the "
                "view-space prune before the first iteration while reading like a "
                "warmup."
            )
        if self.position_lr_init <= 0.0:
            raise ValueError(
                f"position_lr_init must be > 0, got {self.position_lr_init}: the "
                "exponential decay divides by it."
            )
        if self.position_lr_final <= 0.0:
            raise ValueError(
                f"position_lr_final must be > 0, got {self.position_lr_final}: the decay "
                "raises the init/final ratio to a fractional power, and a negative base "
                "there produces a complex learning rate rather than an error."
            )
        if self.position_lr_max_steps <= 0:
            raise ValueError(
                f"position_lr_max_steps must be > 0, got {self.position_lr_max_steps}.")
        if not 0.0 < self.depth_keep_fraction <= 1.0:
            raise ValueError(
                f"depth_keep_fraction must be in (0, 1], got {self.depth_keep_fraction}: "
                "it is the fraction of depth residuals the trimmed L1 keeps, and outside "
                "that range it still keeps one pixel — the loss then supervises on a "
                "single outlier instead of raising."
            )
        if not 0 <= self.max_sh_degree <= SH_DEGREE:
            raise ValueError(
                f"max_sh_degree must be in [0, {SH_DEGREE}], got {self.max_sh_degree}: "
                f"the SH evaluation is implemented to degree {SH_DEGREE}, so higher bands "
                "would be allocated and optimized but never rendered."
            )
        if self.max_gaussians <= 0:
            raise ValueError(f"max_gaussians must be > 0, got {self.max_gaussians}.")
        if self.densify_grad_threshold < 0.0:
            raise ValueError(
                f"densify_grad_threshold must be >= 0, got "
                f"{self.densify_grad_threshold}: it is compared against a gradient NORM, "
                "so a negative threshold selects every Gaussian, every time.")
        if self.lambda_depth < 0.0 or self.lambda_alpha_entropy < 0.0:
            raise ValueError(
                "loss weights must be >= 0; a negative one rewards the model for getting "
                f"that term wrong (lambda_depth={self.lambda_depth}, "
                f"lambda_alpha_entropy={self.lambda_alpha_entropy}).")
        if self.adam_eps <= 0.0:
            raise ValueError(f"adam_eps must be > 0, got {self.adam_eps}.")
