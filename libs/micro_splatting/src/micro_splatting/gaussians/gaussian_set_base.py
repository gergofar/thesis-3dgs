"""Densification mechanics shared by every Gaussian set (Kerbl et al. §5.2).

Prune, clone, split and opacity reset are the same algorithm in 2D and in 3D once
the parameters can be enumerated. Subclasses supply ``_param_iter`` plus three
hooks for the parts that genuinely differ: how a split samples its children, how
scales shrink, and which space opacity is stored in.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from micro_splatting.gaussians.adam_state import resize_adam_state

# ── Kerbl et al. §5.2 / reference: reset target, above TrainerConfig's 0.005 prune
#    threshold, so recovered Gaussians survive and unrecovered ones die.
RESET_OPACITY: float = 0.01

SPLIT_PHI: float = 1.6

# Seed of the split RNG when nobody sets one. The trainer overrides it with the run's seed.
SPLIT_SEED: int = 0


class GaussianSetBase(nn.Module, ABC):
    """Parameter bookkeeping and adaptive density control, independent of dimension.

    Every operation here edits the parameter rows and Adam's moments together, so a
    Gaussian never inherits another's momentum.

    Each of them also drops ``param.grad``. The gradient is indexed by the row count that
    just changed, so it no longer describes these parameters — and because the reference
    runs adaptive density control BEFORE the Adam step, a stale gradient here is not a
    dormant bug but one Adam reads on the very next line. The reference achieves the same
    thing implicitly, by rebuilding each tensor as a fresh ``nn.Parameter`` (whose ``grad``
    is None); the consequence either way is that the Adam step on a densification
    iteration is a no-op, and that iteration's gradient survives only in the densifier's
    statistics.
    """

    def __init__(self) -> None:
        super().__init__()
        # A split draws its children from the parent as a PDF, so densification is a
        # STOCHASTIC operation — and it used to draw from the GLOBAL torch RNG, which no
        # checkpoint saves. Two consequences, both silent: a resumed run drew different
        # children from the run it claimed to continue (measured: 0.84 m maximum mean
        # displacement, on an otherwise bit-identical device), and the trainer's `seed`
        # never reproduced a run, because it only ever seeded the view sampler.
        #
        # The generator is on the CPU on purpose, and the samples are moved to the
        # parameters' device afterwards. Torch's per-device RNGs do not agree with one
        # another given the same seed, so drawing on the device would make a run
        # reproducible only on the device that trained it — and this repository's tests run
        # on the CPU while its results are produced on MPS.
        self._split_rng = torch.Generator(device="cpu").manual_seed(SPLIT_SEED)

    def seed_split_rng(self, seed: int) -> None:
        """Reseed the split RNG. The trainer calls this with the run's seed.

        seed:  the run's seed

        Returns: None
        """
        self._split_rng.manual_seed(int(seed))

    def split_rng_state(self) -> torch.Tensor:
        """The split RNG's state, for a checkpoint."""
        return self._split_rng.get_state()

    def load_split_rng_state(self, state: torch.Tensor) -> None:
        """Restore the split RNG's state from a checkpoint.

        state:  the tensor returned by ``split_rng_state``

        Returns: None
        """
        self._split_rng.set_state(state)

    def _split_randn(self, *shape: int) -> torch.Tensor:
        """Standard normals for a split, drawn from the checkpointed split RNG.

        shape:  the sample shape

        Returns: float tensor on the parameters' device and dtype
        """
        z = torch.randn(*shape, generator=self._split_rng, dtype=torch.float32)
        return z.to(device=self.means.device, dtype=self.means.dtype)

    @abstractmethod
    def _param_iter(self):
        """Yield (name, parameter) for every optimizable tensor, in a fixed order.

        Must include the names "means", "scales" and "opacities", which the
        densification templates address directly.
        """

    @abstractmethod
    def _sample_split_offsets(self, mask: torch.Tensor, phi: float) -> torch.Tensor:
        """Displacements for the two children of each split Gaussian.

        mask:  (N,) bool — the Gaussians being split
        phi:   the split's scale divisor

        Returns: (2M, D) float32 — offsets, in the order the children are appended
        """

    @abstractmethod
    def _shrink_scales(self, scale_rows: torch.Tensor, phi: float) -> torch.Tensor:
        """Divide the children's scales by ``phi``, in whatever space scales are stored.

        scale_rows:  (2M, D) — the children's inherited scale rows
        phi:         the split's scale divisor

        Returns: (2M, D) — the shrunk scale rows
        """

    def _opacity_to_storage(self, value: float) -> float:
        """Convert an activated opacity into the space ``self.opacities`` is stored in.

        value:  activated opacity in (0, 1)

        Returns: float — the stored value (identity unless overridden)
        """
        return value

    @staticmethod
    def _repeat_rows(rows: torch.Tensor, times: int) -> torch.Tensor:
        """Repeat a tensor along dim 0, whatever its rank.

        rows:   (M, ...) tensor
        times:  repetition count

        Returns: (times·M, ...) tensor
        """
        return rows.repeat(times, *([1] * (rows.dim() - 1)))

    @property
    def num_gaussians(self) -> int:
        """Number of Gaussians currently in the set."""
        return int(self.means.shape[0])

    def remove_gaussians(self, remove_mask: torch.Tensor, optimizer=None) -> None:
        """Delete the masked Gaussians, keeping the Adam state aligned.

        remove_mask:  (N,) bool — True where the Gaussian is dropped
        optimizer:    Adam whose per-row state is resized alongside

        Returns: None
        """
        keep_mask = ~remove_mask
        for _, param in self._param_iter():
            resize_adam_state(param, optimizer, keep_mask=keep_mask)
            param.data = param.data[keep_mask].contiguous()
            param.grad = None

    def clone_gaussian(
        self,
        mask: torch.Tensor,
        offset: torch.Tensor | None = None,
        optimizer=None,
    ) -> None:
        """Duplicate the masked Gaussians in place (Kerbl et al. §5.2).

        The copy is identical to its parent, as in the reference `densify_and_clone`:
        the paper's "move along the positional gradient" is realized by the following
        Adam steps, not by an explicit offset.

        mask:       (N,) bool — True where the Gaussian is copied
        offset:     (M, D) float32 — optional shift applied to the copies
        optimizer:  Adam whose per-row state is extended alongside

        Returns: None
        """
        with torch.no_grad():
            rows = {name: param.data[mask].clone() for name, param in self._param_iter()}
            if offset is not None:
                rows["means"] = rows["means"] + offset

        for name, param in self._param_iter():
            resize_adam_state(param, optimizer, append_zeros_like=rows[name])
            param.data = torch.cat([param.data, rows[name]], dim=0)
            param.grad = None

    def split_gaussian(
        self,
        mask: torch.Tensor,
        phi: float = SPLIT_PHI,
        optimizer=None,
    ) -> None:
        """Replace each masked Gaussian by two smaller children (Kerbl et al. §5.2).

        mask:       (N,) bool — True where the Gaussian is split
        phi:        scale divisor for the children (paper: φ = 1.6)
        optimizer:  Adam whose per-row state is rebuilt alongside

        Returns: None
        """
        with torch.no_grad():
            offsets = self._sample_split_offsets(mask, phi)
            rows = {name: self._repeat_rows(param.data[mask], 2)
                    for name, param in self._param_iter()}
            rows["means"]  = rows["means"] + offsets
            rows["scales"] = self._shrink_scales(rows["scales"], phi)
            keep = ~mask

        for name, param in self._param_iter():
            resize_adam_state(param, optimizer,
                              keep_mask=keep, append_zeros_like=rows[name])
            param.data = torch.cat([param.data[keep], rows[name]], dim=0)
            param.grad = None

    def reset_opacities(self, value: float = RESET_OPACITY, optimizer=None) -> None:
        """Set α ← min(α, value) and wipe its momentum (Kerbl et al. §5.2).

        Gaussians already below the target keep their lower opacity and die at the
        next prune. The activation is monotone, so the min is taken in storage space.

        value:      activated opacity ceiling after the reset
        optimizer:  Adam whose opacity momentum is zeroed

        Returns: None
        """
        with torch.no_grad():
            self.opacities.data.clamp_(max=self._opacity_to_storage(value))
        resize_adam_state(self.opacities, optimizer, reset_to_zero=True)
        # The pending gradient was computed at the opacity this reset just discarded.
        # Stepping on it would spend the reset immediately, undoing the one thing it is
        # for: forcing every Gaussian to re-earn its opacity from the loss.
        self.opacities.grad = None
