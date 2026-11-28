"""Tile partitioning, shared by both rasterizers.

`DuplicateWithKeys` + `IdentifyTileRanges` of Kerbl et al. Alg. 2. A Gaussian only
affects the pixels near it, so both renderers explode each Gaussian over the tiles
its bounding box covers and blend one tile at a time. Without this the cost is
O(N · H · W) — every Gaussian evaluated against every pixel, which for typical
splats is >99 % wasted work.
"""
from __future__ import annotations

import math

import torch

# ── Reference `forward.cu`: contributions the 8-bit blend cannot represent are
#    skipped outright.
ALPHA_SKIP_MIN: float = 1.0 / 255.0

# ── Gaussian support radius, in σ along the major axis.
#
#    The bounding box decides which TILES a Gaussian is evaluated on, and every pixel
#    of a touched tile receives the full contribution — including pixels outside the
#    box. So the render is independent of TILE_SIZE only if every pixel outside the
#    box is one the blend would drop anyway: α = o·exp(−½·r²) with o ≤ 1 must fall
#    below ALPHA_SKIP_MIN there. That fixes the radius at
#
#        r = √(2·ln 255) ≈ 3.329
#
#    and any pixel outside the box sits at Mahalanobis distance ≥ r — its Euclidean
#    distance from the mean is at least the box half-width, and no direction carries
#    variance above λ_max — so it is skipped whichever tile it lands in.
#
#    Derived from the threshold rather than written out, because the two constants are
#    one statement: change the threshold alone and the invariance silently breaks. The
#    reference's 3.0σ leaves exp(−4.5) ≈ 0.011 > 1/255 alive outside the box, so its
#    output *does* depend on the tile size — it simply pins the tile at 16 and never
#    has to notice.
#
#    The ε lifts the boundary off the exact equality, where float rounding of exp()
#    can land a hair above the threshold and un-skip the pixel.
GAUSSIAN_RADIUS_SIGMA: float = math.sqrt(2.0 * math.log(1.0 / ALPHA_SKIP_MIN)) * (1.0 + 1e-6)

# Tile edge in pixels. The paper/reference use 16 on CUDA; the pure-PyTorch MPS tile
# loop is dispatch-bound (render time tracks the TILE COUNT, not the pixel count), so
# 32 is measured faster at every training stage. See docs/performance_mps.md.
TILE_SIZE: int = 32

# The measured cost is ~114 bytes per (Gaussian, tile) entry — five int64 index tensors
# plus the stable sort's workspace — not the ~40 a naive count of the tensors suggests.
# Measured ON MPS, which is what the guard protects; a CPU-resident run's RSS comes out
# nearer 140 B/entry, so read the GB figures below as unified-memory estimates.
# On MPS's unified memory an overrun presents as a machine freeze, not an OOM exception,
# so there are two lines: a WARNING at ~1 GB (the multiview config's theoretical worst case,
# 22.5 M entries, lands above it on purpose — that regime deserves a heads-up), and a
# hard ERROR at ~7 GB, where the freeze is otherwise certain and a dead run with a live
# checkpoint beats a dead machine. See the note in `build_tile_assignment`.
TILE_ENTRY_BYTES: int = 114
TILE_ENTRY_WARN_THRESHOLD:  int = 9_000_000
TILE_ENTRY_ERROR_THRESHOLD: int = 60_000_000
_tile_entry_warned: bool = False


def tile_grid(height: int, width: int, tile_size: int) -> tuple[int, int]:
    """Tile-grid dimensions covering a canvas.

    height, width:  canvas size in pixels
    tile_size:      tile edge in pixels

    Returns: (n_tx, n_ty) — tile columns and rows
    """
    return (width + tile_size - 1) // tile_size, (height + tile_size - 1) // tile_size


def tile_ranges_from_bbox(
    min_x: torch.Tensor,
    max_x: torch.Tensor,
    min_y: torch.Tensor,
    max_y: torch.Tensor,
    tile_size: int,
    n_tx: int,
    n_ty: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pixel-space bounding boxes → inclusive tile-index ranges, clamped to the grid.

    The caller (`Renderer3D._cull_gaussians`) guarantees every box it sends here
    INTERSECTS the canvas — its support reaches at least one pixel above the 1/255
    skip — so the clamp is pure bbox→grid arithmetic on the part that hangs off the
    edge. It used to carry more weight: a fixed cull margin let fully-off-canvas
    Gaussians through, and the clamp then parked them on an edge tile where they
    contributed nothing yet counted as "visible" to the densifier (a positive
    screen_radius from a view they never touched). The exact support∩canvas cull
    removed that population; a Gaussian partially off-canvas still receives gradient
    exactly as long as its tail reaches the canvas, and one fully past it is dead
    weight until the opacity prune collects it — the same fate the reference gives
    its frustum-culled ones.

    min_x, max_x:  (N,) float — bbox in pixels
    min_y, max_y:  (N,) float — bbox in pixels
    tile_size:     tile edge in pixels
    n_tx, n_ty:    tile-grid size

    Returns: (tx_min, tx_max, ty_min, ty_max) — each (N,) int64, inclusive
    """
    tx_min = (min_x / tile_size).floor().long().clamp(0, n_tx - 1)
    tx_max = (max_x / tile_size).floor().long().clamp(0, n_tx - 1)
    ty_min = (min_y / tile_size).floor().long().clamp(0, n_ty - 1)
    ty_max = (max_y / tile_size).floor().long().clamp(0, n_ty - 1)
    return tx_min, tx_max, ty_min, ty_max


def build_tile_assignment(
    tx_min: torch.Tensor,
    tx_max: torch.Tensor,
    ty_min: torch.Tensor,
    ty_max: torch.Tensor,
    n_tx: int,
    n_ty: int,
) -> tuple[torch.Tensor, list[int]]:
    """`DuplicateWithKeys` + `IdentifyTileRanges` of Alg. 2.

    Explodes each Gaussian over the tiles its bounding box covers, then sorts by tile
    id. The sort is **stable**, so whatever order the Gaussians arrive in is preserved
    within each tile — the caller supplies the blend order (depth for 3D, array order
    for 2D) and gets the paper's composite (tile, order) key for free.

    tx_min, tx_max:  (N,) int64 — inclusive tile-column range per Gaussian
    ty_min, ty_max:  (N,) int64 — inclusive tile-row range per Gaussian
    n_tx, n_ty:      tile-grid size

    Returns:
      gauss_sorted:  (E,) int64 — Gaussian index per (Gaussian, tile) entry
      boundaries:    list of n_tiles+1 ints — slice bounds into gauss_sorted per tile
    """
    ngauss  = tx_min.shape[0]
    n_tiles = n_ty * n_tx
    dev     = tx_min.device

    if ngauss == 0:
        return torch.empty(0, dtype=torch.long, device=dev), [0] * (n_tiles + 1)

    nx_per_g = (tx_max - tx_min + 1).to(torch.long)
    ny_per_g = (ty_max - ty_min + 1).to(torch.long)
    n_per    = nx_per_g * ny_per_g

    # The entry count is Σ tiles-touched, and nothing upstream hard-bounds it: the cap on
    # the GAUSSIAN count does not cap their FOOTPRINTS, so a population of huge splats —
    # early training from an oversized init, or a run with the view-space prune disabled —
    # can push this toward N × n_tiles. Two lines of defence: a one-time warning where the
    # cost turns serious, and a hard error where the machine would otherwise freeze — a
    # raise kills the run, but the checkpoint survives it, and neither survives a hard
    # reboot.
    n_entries = int(n_per.sum().item())
    if n_entries > TILE_ENTRY_ERROR_THRESHOLD:
        raise RuntimeError(
            f"tile assignment would need {n_entries / 1e6:.0f} M (Gaussian, tile) "
            f"entries (~{n_entries * TILE_ENTRY_BYTES / 1e9:.1f} GB at the measured "
            f"{TILE_ENTRY_BYTES} B/entry) — on unified memory this freezes the machine "
            f"rather than raising. Huge screen-space footprints are the usual cause; "
            f"view_space_radius_max_px and the anisotropy guard bound them."
        )
    if n_entries > TILE_ENTRY_WARN_THRESHOLD:
        global _tile_entry_warned
        if not _tile_entry_warned:
            _tile_entry_warned = True
            import warnings
            warnings.warn(
                f"tile assignment has {n_entries / 1e6:.1f} M (Gaussian, tile) entries "
                f"(~{n_entries * TILE_ENTRY_BYTES / 1e9:.1f} GB; {ngauss} Gaussians on "
                f"a {n_tx}x{n_ty} grid, mean {n_entries / ngauss:.0f} tiles each) — "
                f"memory scales with this product, not with the Gaussian count. Huge "
                f"screen-space footprints are the usual cause; the view-space prune "
                f"(view_space_radius_max_px) and the anisotropy guard bound them.",
                RuntimeWarning,
                stacklevel=2,
            )

    gauss_per_entry = torch.repeat_interleave(torch.arange(ngauss, device=dev), n_per)
    if gauss_per_entry.numel() == 0:
        return gauss_per_entry, [0] * (n_tiles + 1)

    seg_start = (n_per.cumsum(0) - n_per).repeat_interleave(n_per)
    within    = torch.arange(gauss_per_entry.numel(), device=dev) - seg_start

    nx_per_e = nx_per_g.repeat_interleave(n_per)
    ty_min_e = ty_min.repeat_interleave(n_per)
    tx_min_e = tx_min.repeat_interleave(n_per)

    dy = within // nx_per_e
    dx = within %  nx_per_e
    tile_id = (ty_min_e + dy) * n_tx + (tx_min_e + dx)

    order          = torch.argsort(tile_id, stable=True)
    tile_id_sorted = tile_id[order]
    gauss_sorted   = gauss_per_entry[order]

    counts = torch.bincount(tile_id_sorted, minlength=n_tiles)
    boundaries = torch.cat([
        torch.zeros(1, dtype=counts.dtype, device=counts.device),
        counts.cumsum(0),
    ]).cpu().tolist()

    return gauss_sorted, boundaries
