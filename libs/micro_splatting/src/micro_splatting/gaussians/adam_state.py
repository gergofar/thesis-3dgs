"""Adam moment-buffer surgery for a parameter whose row count changed.

Densification adds and removes Gaussians, i.e. rows of every parameter tensor.
Adam's ``exp_avg`` / ``exp_avg_sq`` are row-indexed, so they have to be edited in
lockstep or one Gaussian inherits another's momentum. Mirrors the reference impl's
``_prune_optimizer`` / ``cat_tensors_to_optimizer`` / ``replace_tensor_to_optimizer``.
"""
from __future__ import annotations

import torch
from torch import nn


def resize_adam_state(
    param: nn.Parameter,
    optimizer,
    *,
    keep_mask: torch.Tensor | None = None,
    append_zeros_like: torch.Tensor | None = None,
    reset_to_zero: bool = False,
) -> None:
    """Apply the same row edit to Adam's moments that was applied to the parameter.

    The three edits compose in this order: drop rows, append zeroed rows, wipe.

    param:              the parameter whose rows changed
    optimizer:          Adam holding its state; None is a no-op
    keep_mask:          (N,) bool — rows to retain
    append_zeros_like:  (M, ...) tensor — shape of the rows appended with zero moments
    reset_to_zero:      wipe the moments entirely (the value they tracked is gone)

    Returns: None
    """
    if optimizer is None:
        return
    st = optimizer.state.get(param, None)
    if st is None:
        return
    # `max_exp_avg_sq` is AMSGrad's running maximum of the second moment. It is row-indexed
    # exactly like the other two, and Adam(amsgrad=True) reads it every step — leave it at
    # the old row count and the first step after a densification either raises a shape
    # error or, worse, broadcasts one Gaussian's variance onto another.
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        if key not in st:
            continue
        buf = st[key]
        if keep_mask is not None:
            buf = buf[keep_mask]
        if append_zeros_like is not None:
            buf = torch.cat([buf, torch.zeros_like(append_zeros_like)], dim=0)
        if reset_to_zero:
            buf = torch.zeros_like(buf)
        st[key] = buf
