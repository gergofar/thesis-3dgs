"""Everything the training budget derives (Kerbl et al. §5 and §5.2).

The paper's schedule is defined against a 30 000-iteration budget: densification
runs for the first half, opacity resets fire every 3 000 (a tenth of it), and the
position LR decays over the whole run. Keeping those derivations in one value
object is what stops a shortened run from silently getting an out-of-proportion
schedule — which is exactly how a fixed 3 000-iteration reset once landed 500
iterations before densification ended, with no window left to recover in.
"""
from __future__ import annotations

from dataclasses import dataclass

from micro_splatting.training.config import TrainerConfig

DENSIFY_FRACTION_OF_BUDGET: int = 2    # densification runs for budget // 2
RESET_FRACTION_OF_BUDGET: int = 10     # a reset every budget // 10


@dataclass
class TrainingSchedule:
    """When each phase of training happens, and at what learning rate.

    spatial_lr_scale:       scene extent the position LR was scaled by
    position_lr_init:       LR at step 0, already extent-scaled
    position_lr_final:      LR at the end of the budget, already extent-scaled
    position_lr_max_steps:  the budget every other phase is derived from
    densify_every:          iterations between refinements; 0 disables
    densify_from_iter:      first iteration densification may run
    densify_until_iter:     last iteration densification may run
    opacity_reset_every:    iterations between opacity resets; 0 disables
    sh_band_every:          iterations between SH band activations
    max_sh_degree:          highest SH band ever activated
    """

    spatial_lr_scale: float
    position_lr_init: float
    position_lr_final: float
    position_lr_max_steps: int
    densify_every: int
    densify_from_iter: int
    densify_until_iter: int
    opacity_reset_every: int
    sh_band_every: int
    max_sh_degree: int

    @classmethod
    def from_config(
        cls,
        config: TrainerConfig,
        spatial_lr_scale: float = 1.0,
    ) -> "TrainingSchedule":
        """Derive the schedule from the config and the scene extent.

        The reference multiplies the whole position-LR schedule by the scene extent,
        so the paper's 1.6e-4 → 1.6e-6 endpoints are defined in that
        extent-normalized space. The densify window and the reset cadence default to
        fractions of the budget, reproducing the reference's 15 000 / 3 000 at
        30 000 and staying proportional on a shorter run.

        config:            the hyperparameters
        spatial_lr_scale:  scene extent the position LR is scaled by

        Returns: TrainingSchedule
        """
        budget = max(1, config.position_lr_max_steps)
        densify_until = (int(config.densify_until_iter)
                         if config.densify_until_iter is not None
                         else max(1, budget // DENSIFY_FRACTION_OF_BUDGET))
        reset_every = (int(config.opacity_reset_every)
                       if config.opacity_reset_every is not None
                       else max(1, budget // RESET_FRACTION_OF_BUDGET))
        return cls(
            spatial_lr_scale=float(spatial_lr_scale),
            position_lr_init=config.position_lr_init * float(spatial_lr_scale),
            position_lr_final=config.position_lr_final * float(spatial_lr_scale),
            position_lr_max_steps=budget,
            densify_every=int(config.densify_every),
            densify_from_iter=max(0, int(config.densify_from_iter)),
            densify_until_iter=densify_until,
            opacity_reset_every=reset_every,
            sh_band_every=max(0, int(config.sh_band_every)),
            max_sh_degree=max(0, int(config.max_sh_degree)),
        )

    def position_lr(self, step: int) -> float:
        """Exponentially decaying position learning rate (Kerbl et al. §5).

        step:  iteration index

        Returns: float — the extent-scaled learning rate
        """
        t = min(1.0, step / self.position_lr_max_steps)
        return self.position_lr_init * (self.position_lr_final / self.position_lr_init) ** t

    def sh_degree(self, step: int) -> int:
        """SH band available at this step — one more per ``sh_band_every`` (§5.1).

        step:  iteration index

        Returns: int — active SH degree, capped at max_sh_degree
        """
        if self.sh_band_every <= 0:
            return self.max_sh_degree
        return min(self.max_sh_degree, step // self.sh_band_every)

    def should_densify(self, step: int) -> bool:
        """Whether ``step`` is a refinement iteration inside the densify window.

        The bounds are STRICT, as the reference's are:

            if iteration < densify_until_iter:
                if iteration > densify_from_iter and iteration % interval == 0:

        so at the defaults the window runs 600 … 14 900 — 144 events, not the 146 that
        inclusive bounds give by also firing at 500 and 15 000. Small, but the endpoints
        are where it matters: an inclusive upper bound densifies on the very iteration the
        window closes, adding Gaussians that the adaptive-control phase never gets to
        prune.

        step:  1-based iteration count

        Returns: bool
        """
        return (self.densify_every > 0
                and step % self.densify_every == 0
                and self.densify_from_iter < step < self.densify_until_iter)

    def should_reset_opacity(self, step: int) -> bool:
        """Whether ``step`` is an opacity reset (Kerbl et al. §5.2).

        Resets fire only INSIDE the densification window — strictly, again as the
        reference does, since its reset lives inside the same `iteration <
        densify_until_iter` block. At the defaults that is 3000, 6000, 9000, 12000.

        The inclusive version also fired at 15 000, dropping every opacity to near zero on
        the last iteration of the densify window — with no prune/densify cycle left to
        recover from it, and 15 000 iterations of photometric loss to claw it back.

        step:  1-based iteration count

        Returns: bool
        """
        return (self.opacity_reset_every > 0
                and step % self.opacity_reset_every == 0
                and step < self.densify_until_iter)
