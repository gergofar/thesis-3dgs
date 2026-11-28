# Performance on Apple Silicon (MPS)

The project targets a Mac Studio (M2 Max) with **no CUDA fallback**. The rasterizer
is a pure-PyTorch tile loop, and its performance behaves nothing like the paper's
CUDA kernel. This file records the measured model, the constants that follow from
it, and the traps.

---

## 1. The core finding: dispatch-bound, not compute-bound

`Renderer3D._blend_tiles` walks the tile grid in a **Python loop**, issuing a
handful of small MPS kernels per tile. The GPU is therefore starved: it spends its
time waiting for the single Python thread to hand it the next tiny kernel.

Measured on a real `train_step` (480×320, forward + backward):

| Config | Tiles | Time |
|---|---|---|
| 240×160, tile 16 | 150 | 0.54 s |
| 480×320, tile 32 | 150 | 0.63 s |
| 480×320, tile 16 | 600 | 1.87 s |
| 960×640, tile 16 | 2400 | 7.08 s |

**Render time tracks the tile count, not the pixel count.** 240×160 with 150 tiles
costs the same as 480×320 with 150 tiles — four times the pixels for free. That is
the signature of dispatch-boundedness.

**Corollary: more CPU cores do not help.** MPS has a single command stream and the
GIL serializes the dispatch loop. The lever is *fewer, bigger kernels* — not more
threads.

---

## 1b. The 2D renderer confirms the model — and had no tiling at all

The 2D demo's rasterizer originally evaluated **every Gaussian against every pixel**:
no tiling, no bounding box, cost O(N · H · W). At its notebook config (1 500
Gaussians, 640×480) the 3σ support of a Gaussian averages 900 px² of a 307 200 px
canvas — so **99.7 % of the Gaussian-pixel pairs it evaluated were `exp(−large) ≈ 0`**.
It was slower than the 3D path despite having 40× fewer Gaussians.

It now shares `render/tiling.py` with the 3D renderer. Two lessons came out of the fix:

- **Discarding 99.7 % of the arithmetic bought only ~3×, not ~100×** — because the
  tile loop is dispatch-bound, so the Python-side tile iteration immediately became
  the new ceiling. This is the strongest confirmation of §1: the arithmetic was never
  what we were paying for.
- **The 2D optimum is `TILE_SIZE_2D = 64`, not 32.** Same dispatch-bound curve, but
  with only ~1.5 k Gaussians on the canvas there is so little per-tile work that
  launch overhead dominates for longer, pushing the minimum one step right:

  | tile | tiles | 1.5 k Gaussians | 4 k Gaussians |
  |---|---|---|---|
  | 16 | 1200 | 2517 ms | 2693 ms |
  | 32 | 300 | 794 ms | **805 ms** |
  | 64 | 80 | **501 ms** | 886 ms |
  | 128 | 20 | 545 ms | 1132 ms |

  The 2D run lives at 1.1–1.5 k Gaussians (its densification net-prunes), so 64 wins.
  Past ~4 k the optimum shifts back to 32 — **the tile size is not a universal
  constant, it is a function of Gaussians-per-tile.**

Beware one measurement trap here: benchmarked against the untiled version *under
memory pressure*, tiling looked like an 8× win. It is ~3× on a quiet machine. The
untiled path retains ~3 GB of `(chunk, H, W)` intermediates for backward and starts
swapping when anything else touches the GPU; the extra 5× was swap, not compute.

---

## 2. `TILE_SIZE = 32` (paper/reference use 16)

Quartering the tile count is the cheapest available speed-up. Measured on the real
`train_step` at two representative states, because the optimum depends on Gaussian
footprint (see §4):

| State | tile 16 | tile 32 | speed-up |
|---|---|---|---|
| Init, 50 k large Gaussians (worst case) | 4.30 s/iter | 3.70 s/iter | 1.16× |
| Trained, 121 k small Gaussians | 2.30 s/iter | 0.95 s/iter | 2.42× |
| End-to-end 7 k run (init-state rate) | 4.30 s/iter | 2.42 s/iter | 1.8× |

It is **never slower**, and the win grows as the Gaussians refine — i.e. over most
of a run.

**Tile size is a pure performance knob.** Tile partitioning is exact: every pixel
still sees every Gaussian whose bounding box covers it, in the same global
front-to-back depth order — and since the 3.329σ support radius and the per-pixel
termination landed, the render is invariant to the tile and chunk sizes to float
noise. Measured on the real 66 k-Gaussian model across tile/chunk settings: RGB max
6.6e-7, alpha max 2.4e-7, depth max 3.3e-6 m, gradient max 1.5e-8, pinned by
`test_tile_invariance.py`. (An earlier revision of this paragraph reported ≤1e-2
RGB and ~2.5 m far-point depth differences — that was measured BEFORE those two
fixes, on the 3.0σ radius whose output genuinely depended on the tile size.)

---

## 3. `train_chunk_size` must stay 256 — do NOT raise it

This is the trap. The inner blend broadcasts a chunk of Gaussians against the tile:
a `(chunk, tile, tile)` tensor, **retained by autograd for the backward pass**.
Raising the chunk explodes that tensor.

| Config | Init state (large Gaussians) | Trained state (small) |
|---|---|---|
| tile 32, chunk 256 | **3.70 s** | **0.95 s** |
| tile 32, chunk 512 | 5.27 s | 1.46 s |
| tile 32, chunk 1024 | 7.47 s | 2.24 s |

A 1024 chunk is **~2× slower than the baseline** on the early-training state. The
intuition "bigger chunks = fewer per-chunk `.item()` syncs = faster" is wrong here:
the memory traffic of the retained backward tensors dominates the sync savings.

And it is now ONLY a performance knob, which was not always true. Early termination
used to fire between chunks, so a larger chunk blended further past the point where a
pixel was already opaque — 1.3e-4 RGB between chunk 1 and 50 on a saturated scene,
and, worse, a *different set of Gaussians receiving gradient*. Termination is
per-pixel now (as in the reference `forward.cu`), the result is chunk-invariant to
float64 reassociation, and `test_tile_invariance.py` pins that on a scene tuned to
make the old behaviour fail.

---

## 4. Benchmarking methodology (learned the hard way)

An early benchmark measured `rasterize` **in isolation on a converged 121 k model**
and concluded that `tile 32 + chunk 1024` was 3.6× faster. Applied to the real
training loop, it turned out **1.7× slower**.

The reason: a converged model has small, tightly-packed Gaussians. Real training
*starts* with large, heavily overlapping ones (from the voxel-downsampled LiDAR
init), where each tile carries far more Gaussians and the big-chunk tensors hurt
most. The isolated benchmark simply never visited that regime.

**Rule: benchmark on the real `train_step`, at two states — the large-Gaussian init
state and a trained small-Gaussian state — and pick the config that is good at
both.**

---

## 5. Other measured facts

- **Pool size is free.** `fit_multiview` samples **one** frame per iteration, so the
  number of training frames does not change the per-iteration cost. Measured:
  2.37 s/iter with a 41-frame pool vs 2.48 s/iter with 5 frames. Only the one-time
  setup grows (≈0.5 s per camera for the LiDAR depth map: ~3 s at 5 frames, ~23 s at
  41) and the pool memory (12 MB → 101 MB). Denser supervision is essentially free.
- **The depth render costs ~20–25 %** per iteration (an extra accumulation with the
  same blend weights).
- **The exact EWA-Jacobian gradient is free.** Propagating ∂L/∂Σ₂D into the 3D mean
  through J (no `.detach()` in `_screenspace_gaussians` — see
  `implementation_notes.md` §5) adds a handful of elementwise backward ops to a
  dispatch-bound loop, so it disappears into the noise: measured on a real
  `train_step` at 480×320, 2.60 → 2.39 s/iter on the 50 k init state and 2.71 → 2.69
  s/iter on the 66 k trained state (both within run-to-run variance), for +0.03 GiB.
  A correctness fix that costs nothing is not a trade-off — do not "optimize" it back.
- **Full-resolution inference**: 1920×1280 takes ~50 s with 27 k Gaussians, ~17 s
  with 121 k (fewer, smaller splats per tile at higher resolution), and 30.6 s with
  the Run 3 baseline's 18 k (measured in the held-out evaluation run). Training at
  480×320 and rendering at full resolution is a supported, cheap workflow — the
  representation is continuous, only the intrinsics rescale.
- **`voxel_downsample` on the full 31 M cloud takes ~27 s.** One-time, in the
  notebook's setup cell. Everything else in the init pipeline is fast (visibility
  filter ~0.2 s, depth maps ~0.5 s/camera).
- **`torch.compile` was rejected**: an `aot_eager` compile of the rasterizer measured
  0.95× (i.e. slower) — the early-out `.item()` forces a graph break that negates any
  gain.

---

## 6. Explicit GPU↔CPU synchronizations

Four sync SITES, all deliberate — and a site is not an event:

1. `if not valid.any():` in `Renderer3D._cull_and_sort` — one event per render (the
   empty-cull early exit needs a host-side answer).
2. `int(n_per.sum().item())` in `build_tile_assignment` — one event per render (the
   tile-entry memory guard compares against host-side thresholds).
3. `boundaries.cpu().tolist()` in `build_tile_assignment` — one event per render,
   replacing the per-tile `.any()`/`.item()` syncs of an earlier design.
4. `(tile_T_full < 1e-4).all().item()` in the inner loop — one event PER CHUNK of
   every occupied tile. On the real 66 k-Gaussian model at the training chunk size
   that is ~786 events per render; each buys the chance to break out of a saturated
   tile early.

(Two earlier revisions of this section undercounted: first "two per render" counting
sites as events, then listing only two of the four sites.)

The paper's per-*pixel* early termination IS implemented — as a mask on the running
transmittance product, with the reference's exact skip-the-crossing-Gaussian
semantics (see `paper_mapping.md`). What the mask cannot do is stop the *work* per
pixel; the tile-level break above is the performance exit, and it only fires once
every pixel of the tile has terminated.

---

## 7. The macOS GPU watchdog (`ImpactingInteractivity`)

A long run can print:

```
Error: command buffer exited with error status.
    The Metal Performance Shaders operations encoded on it may not have completed.
    Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)
```

This is **macOS aborting a GPU command buffer that ran too long** while the system
wanted the GPU for the UI. It is not OOM, not a bug in this code, and not disk
corruption.

**It is not harmless.** This section used to say it was, on the evidence of one abort
in a 7 k run after which the loss continued unbroken. An aborted command buffer leaves
the step with whatever its kernels had written by then: finite garbage, so the
non-finite guard does not catch it, and the optimizer steps on it. On the first 14869
baseline (2026-11-25) about 220 aborts matched the loss spikes between steps 1300 and
3000 one for one, and two more hit the evaluation, turning frames 4 and 14 into
~12 dB / ~10 m outliers. That run was discarded (`experiments.md`, segment 14869).

**What triggers it.** Not only someone using the machine. The aborts clustered in the
evening and almost vanished at night with nobody at the keyboard. A display that stays
on (VS Code, Mail, notifications) plus memory pressure was enough: the training process
at a ~49 GB footprint of 64 GB, swap full, a Docker VM and a browser beside it.
`caffeinate -d`/`-u` keeps the display on and declares the user active all night;
`caffeinate -ims` keeps the system awake and lets the display sleep. Synchronizing after
every tile in the backward pass did not prevent it (A/B).

**How to detect it.** Not from the loss: a corrupted step can be finite and look like an
ordinary spike, or like nothing. Not reliably from stderr either: PyTorch prints the
message above for some aborts only (one 500-step stretch had 7 aborts and no stderr
line). Metal logs every one in the unified log, attributed to the process:

```
log stream --style compact --predicate \
  'processIdentifier == <pid> AND eventMessage CONTAINS "kIOGPUCommandBufferCallbackErrorImpactingInteractivity"'
```

The entry arrives ~10 ms after the abort; `log show --start …` with the same predicate
works afterwards. The unified log is kept for days, not months, so the 2026-10 runs on
15868 can no longer be checked.

**What the main runs did.** A local driver (not in this repository) ran the training
notebook in 25-step chunks: checkpoint, run the chunk, count the process's watchdog
entries since the chunk began; any entry → reload the checkpoint and run the chunk again.
The resume is bit-exact (`experiments.md`, long runs), so the repeated chunk is exactly
the one that should have happened. A self-test that injected a fake log entry ended with
identical tensors (29/29) and loss history. The clean 14869 baseline handled 48 aborts
this way, the depth ablation 123. Every 500 steps the kernel was restarted, and the
segment was checked once more against `log show` for that process.

**Reducing the odds:** let the display sleep, don't use the machine, keep memory
pressure down (quit Docker and heavy browser tabs). Bigger tiles make individual
kernels longer; backing `TILE_SIZE` down to 24 or 16 trades speed for shorter kernels,
untested as a remedy.

**The allocator cap.** The main runs capped PyTorch's MPS allocator at
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.9` (46.66 GiB on this machine; PyTorch's default is
1.7) to keep memory pressure down. The 14869 depth ablation needed more near step 3495
(40.5 GiB live, OOM) and ran at 1.0 from its step-3000 checkpoint on, at a ~57 GB
footprint. The cap changes the allocator only: the chunk losses after the restart match
the failed attempt bit for bit.

Periodic checkpointing (`fit_multiview(checkpoint_path=…, checkpoint_every=…)`, a
bit-exact resumable snapshot — see `training/checkpoint.py`) is what makes the rollback
possible. The non-finite guard (the trainer skips the optimizer step AND the densifier
statistics on any non-finite gradient; `trainer.skipped_steps` counts them) exists too,
but it does not see these aborts.
