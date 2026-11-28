"""Composition of the training objective.

L = L_color + λ₁·L_depth + λ₄·L_reg — the paper's photometric loss (Kerbl et al. §5)
plus the Street Gaussians street-scene terms (Yan et al. 2024 §4.3). Both extra
terms are self-gating, and this class owns that gating policy so the training loop
does not have to.
"""
from __future__ import annotations

import torch

from micro_splatting.render.output import RenderOutput
from micro_splatting.training.config import TrainerConfig
from micro_splatting.training.loss_functions import (
    alpha_entropy_loss,
    depth_loss,
    reconstruction_loss,
)
from micro_splatting.training.schedule import TrainingSchedule


class SplatLoss:
    """Builds the total loss for one iteration and reports its active terms."""

    def __init__(self, config: TrainerConfig, schedule: TrainingSchedule) -> None:
        """Bind the loss weights, and the schedule that gates the entropy term.

        The schedule is held rather than copied from: Street Gaussians add the
        entropy "after the adaptive control process", so the gate IS the end of the
        densification window and must not go stale if that window moves.

        config:    supplies λ₁, λ₄ and the depth-trim fraction
        schedule:  supplies the iteration the entropy term starts at
        """
        self.lambda_depth         = float(config.lambda_depth)
        self.depth_keep_fraction  = float(config.depth_keep_fraction)
        self.lambda_alpha_entropy = float(config.lambda_alpha_entropy)
        self.schedule             = schedule

    @property
    def entropy_from_iter(self) -> int:
        """First iteration the alpha-entropy term is added — the end of densification."""
        return self.schedule.densify_until_iter

    def __call__(
        self,
        pred: RenderOutput,
        target_image: torch.Tensor,
        target_depth: torch.Tensor | None,
        step: int,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compose the objective for one rendered iteration.

        The depth term is added only on frames that carry a LiDAR target; the
        entropy term only from ``entropy_from_iter`` on. A depth-free run that stops
        inside the densify window is therefore the plain Kerbl profile.

        ``mask`` excludes the pixels the model is not supposed to explain — the
        dynamic objects the extractor identified. It gates the photometric and depth
        terms, but NOT the alpha-entropy term: that one is a property of the whole
        rendered alpha map, and the masked region still has to end up transparent
        rather than filled with floaters.

        pred:          this iteration's render
        target_image:  (3, H, W) float32 — the training view
        target_depth:  (1, H, W) float32 — LiDAR depth, 0 where unsupervised; or None
        step:          current iteration, which gates the entropy term
        mask:          (1, H, W) float32 in {0, 1} — 1 where the pixel counts; or None

        Returns:
          loss:     scalar float32 — the total objective
          metrics:  dict — the value of every term that was active
        """
        loss    = reconstruction_loss(pred.image, target_image, mask=mask)
        metrics: dict[str, float] = {}

        if (self.lambda_depth > 0.0
                and target_depth is not None
                and pred.depth is not None):
            l_depth = depth_loss(pred.depth, target_depth, self.depth_keep_fraction,
                                 mask=mask)
            loss    = loss + self.lambda_depth * l_depth
            metrics["loss_depth"] = float(l_depth.item())

        if (self.lambda_alpha_entropy > 0.0
                and pred.alpha is not None
                and step >= self.entropy_from_iter):
            l_entropy = alpha_entropy_loss(pred.alpha)
            loss      = loss + self.lambda_alpha_entropy * l_entropy
            metrics["loss_alpha_entropy"] = float(l_entropy.item())

        return loss, metrics
