import torch
import torch.nn.functional as F

# ── Photometric loss (Kerbl et al. §5): L = (1−λ)·L1 + λ·L_D-SSIM, λ = 0.2.
#    SSIM stability constants are the standard K1 = 0.01 / K2 = 0.03 (Wang et al. 2004).
LAMBDA_DSSIM: float = 0.2
SSIM_C1: float = 0.01 ** 2
SSIM_C2: float = 0.03 ** 2

# ── LiDAR depth loss (Street Gaussians, Yan et al. 2024, §4.3): keep the 95 % of
#    supervised pixels with the smallest error, discarding noisy returns.
DEPTH_KEEP_FRACTION: float = 0.95

# ── Masked (normalized-convolution) SSIM.
#    EPS_MASK_WEIGHT keeps the division finite where a window sees no valid pixel at all.
#    MIN_WINDOW_WEIGHT then drops those windows from the score: a pixel whose 11×11
#    neighbourhood is more than three-quarters masked-out car is not a measurement of the
#    scene, and scoring it would reintroduce through the denominator exactly what the mask
#    was there to remove.
EPS_MASK_WEIGHT: float = 1e-6
MIN_WINDOW_WEIGHT: float = 0.25


def _gaussian_kernel(size: int, sigma: float, device, dtype) -> torch.Tensor:
    """Separable 2D Gaussian window for SSIM.

    size:   window edge in pixels
    sigma:  standard deviation in pixels
    device: torch device
    dtype:  floating dtype

    Returns: (size, size) float — normalized kernel
    """
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return g.outer(g)


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Structural similarity between two images, averaged over pixels and channels.

    With a ``mask``, this is a NORMALIZED-CONVOLUTION SSIM: every local statistic — μ, σ²,
    σ_pt — is computed over the valid pixels inside the window and divided by the weight
    that actually landed on them, so a masked pixel does not enter the statistics at all.

    Masking only the final average, as an earlier version did, does not work. The 11×11
    window is 5 pixels wide either side of a valid pixel; the moving car it is supposed to
    exclude sits well inside that reach, and it was measured leaking straight through:
    every masked pixel still received gradient, changing only the masked region of the
    target still moved the loss, and — the giveaway — an all-zero mask produced a constant
    loss of 0.2 rather than a no-op. The mask has to enter the convolution, not the mean.

    pred:         (C, H, W) float32 — rendered image
    target:       (C, H, W) float32 — reference image
    window_size:  Gaussian window edge in pixels
    mask:         (1, H, W) float32 in {0, 1} — 1 where the pixel counts; None = all

    Returns: scalar float32 — SSIM in [−1, 1]; 1 when the images match. Zero when the mask
             excludes everything: nothing was asked, so nothing was answered wrongly.
    """
    C1 = SSIM_C1
    C2 = SSIM_C2
    C = pred.shape[0]

    kernel = _gaussian_kernel(window_size, sigma=1.5, device=pred.device, dtype=pred.dtype)
    kernel = kernel.view(1, 1, window_size, window_size).expand(C, 1, -1, -1)
    pad = window_size // 2

    p = pred.unsqueeze(0)
    t = target.unsqueeze(0)

    if mask is None:
        def local(x):
            return F.conv2d(x, kernel, padding=pad, groups=C)
        valid = None
    else:
        m = mask.unsqueeze(0)
        if float(m.sum()) == 0.0:
            # Zero in VALUE but attached to the graph, so `backward()` on a frame with
            # nothing to supervise gives zero gradients instead of raising.
            return pred.sum() * 0.0

        # The weight that actually landed on valid pixels, per window. Multiplying the
        # image by the mask BEFORE the convolution is what keeps a masked pixel's value
        # (and its gradient) out of every statistic it would otherwise contaminate.
        #
        # The `1 - k_in` term restores the weight the ZERO PADDING outside the image would
        # have carried. Without it, normalized convolution would also undo the reference
        # SSIM's border darkening — an improvement, but an unrequested one that would make
        # an all-ones mask score differently from no mask at all. Padding stays "valid and
        # zero", exactly as in the unmasked path, so mask=ones is bit-identical to
        # mask=None and only genuinely masked pixels are excluded.
        ones = torch.ones_like(m)
        k_in = F.conv2d(ones, kernel[:1], padding=pad)
        w = (F.conv2d(m, kernel[:1], padding=pad) + (1.0 - k_in)).clamp(min=EPS_MASK_WEIGHT)
        p, t = p * m, t * m

        def local(x):
            return F.conv2d(x, kernel, padding=pad, groups=C) / w

        # Only score pixels whose window saw enough valid signal to mean anything. A pixel
        # ringed by masked-out car is not a measurement of the scene.
        valid = (w > MIN_WINDOW_WEIGHT).to(p.dtype) * mask.unsqueeze(0)

    mu_p = local(p)
    mu_t = local(t)
    mu_p2, mu_t2, mu_pt = mu_p ** 2, mu_t ** 2, mu_p * mu_t

    sigma_p2 = local(p * p) - mu_p2
    sigma_t2 = local(t * t) - mu_t2
    sigma_pt = local(p * t) - mu_pt

    numerator   = (2 * mu_pt + C1) * (2 * sigma_pt + C2)
    denominator = (mu_p2 + mu_t2 + C1) * (sigma_p2 + sigma_t2 + C2)
    ssim_map    = numerator / denominator

    if valid is None:
        return ssim_map.mean()
    total = (valid.sum() * C).clamp(min=1.0)
    return (ssim_map * valid).sum() / total


def reconstruction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    lambda_dssim: float = LAMBDA_DSSIM,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Photometric loss of the paper: (1−λ)·L1 + λ·D-SSIM (Kerbl et al. §5).

    D-SSIM is 1 − SSIM, matching the reference `train.py`. The other convention in
    circulation, (1 − SSIM)/2, would halve the effective weight of the structural
    term and make λ = 0.2 mean something different from what the paper reports.

    With a ``mask``, both terms see only the valid pixels — the model is static-scene-only,
    so asking it to reproduce a car that has driven away is asking it to be wrong. Masked
    pixels contribute no gradient, through the L1 term OR the SSIM windows (see ``ssim``).

    pred:          (3, H, W) float32 — rendered image
    target:        (3, H, W) float32 — training image
    lambda_dssim:  weight of the D-SSIM term
    mask:          (1, H, W) float32 in {0, 1} — 1 where the pixel counts; None = all

    Returns: scalar float32. Zero when the mask excludes every pixel — a frame with
             nothing to supervise contributes zero loss and zero gradient, not a constant
             λ of loss the optimizer can never reduce. (It used to be exactly that: an
             all-zero mask returned 0.2.) Zero GRADIENT is not zero UPDATE, though: Adam's
             momentum still nudges the parameters on such a step — ordinary optimizer
             semantics, recorded in implementation_notes §6.
    """
    if mask is None:
        l1 = F.l1_loss(pred, target)
    elif float(mask.sum()) == 0.0:
        return pred.sum() * 0.0        # zero, but still attached to the graph
    else:
        l1 = ((pred - target).abs() * mask).sum() / (mask.sum() * pred.shape[0]).clamp(min=1.0)

    d_ssim = 1.0 - ssim(pred, target, mask=mask)
    return (1.0 - lambda_dssim) * l1 + lambda_dssim * d_ssim


def depth_loss(
    pred_depth: torch.Tensor,
    target_depth: torch.Tensor,
    keep_fraction: float = DEPTH_KEEP_FRACTION,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Trimmed L1 between rendered and LiDAR depth (Street Gaussians §4.3).

    Only supervised pixels count (``target_depth > 0``, and inside ``mask`` when given);
    of those, the ``keep_fraction`` with the smallest error are averaged, so noisy
    returns are discarded.

    The trim is a robustness measure, not a segmentation: it drops the worst 5 % of
    errors, which is no defence against a target built from a cloud full of moving
    cars. Excluding those is the mask's job, and the extractor now produces one.

    pred_depth:     (1, H, W) float32 — rendered expected depth, meters
    target_depth:   (1, H, W) float32 — LiDAR depth, 0 where unsupervised
    keep_fraction:  share of smallest per-pixel errors to keep
    mask:           (1, H, W) float32 in {0, 1} — 1 where the pixel counts; None = all

    Returns: scalar float32 — 0 when no pixel carries a usable LiDAR return
    """
    valid = target_depth > 0
    if mask is not None:
        valid = valid & (mask > 0)
    if not bool(valid.any()):
        return pred_depth.new_zeros(())
    err = (pred_depth - target_depth).abs()[valid]
    k = max(1, int(keep_fraction * err.numel()))
    if k < err.numel():
        err = err.topk(k, largest=False).values
    return err.mean()


def alpha_entropy_loss(alpha: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Binary entropy of the accumulated alpha map (Street Gaussians §4.3, L_reg).

    Pushes every pixel toward opaque-or-empty, dissolving semi-transparent
    floaters. The reference applies it only after adaptive control ends; the
    trainer owns that gate.

    alpha:  (1, H, W) float32 — accumulated alpha in [0, 1]
    eps:    clamp keeping log finite at α ∈ {0, 1}

    Returns: scalar float32 — mean −(α·log α + (1−α)·log(1−α))
    """
    a = alpha.clamp(min=eps, max=1.0 - eps)
    return (-(a * torch.log(a) + (1.0 - a) * torch.log(1.0 - a))).mean()
