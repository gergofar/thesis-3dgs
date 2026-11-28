# Attribution and third-party terms

## This repository's code

Copyright 2026 Gergő Fár. Licensed under the
[PolyForm Noncommercial License 1.0.0](LICENSE): free to use, modify and share for any
noncommercial purpose, including research, teaching and personal study. The licence
matches the noncommercial terms of the dataset the code was developed with (below).

## Waymo Open Dataset

This software was made using the Waymo Open Dataset, provided by Waymo LLC under the
Waymo Dataset License Agreement for Non-Commercial Use, available at
[waymo.com/open/terms](https://waymo.com/open/terms), and your access and use of such
work are governed by the terms and conditions therein.

> Sun et al., "Scalability in Perception for Autonomous Driving: Waymo Open Dataset",
> CVPR 2020.

That attribution is required by Section 1 of the agreement (March 2025 version), which
counts software developed using the dataset as Derivative IP. Using this code on Waymo
data means using the dataset, which the agreement allows for noncommercial purposes only.

**What this repository does not contain**, because the agreement lets the dataset
itself be redistributed only to registered users (Section 2(b)):

- **No dataset content.** `data/` is git-ignored; obtain the segments from
  [waymo.com/open](https://waymo.com/open) under Waymo's terms and extract them
  locally (see the README).
- **No imagery.** The notebooks are published with their outputs cleared: executed, they
  show dataset frames and reconstructions of them. Run them on your own copy of the data.
- **No LiDAR excerpt.** The rolling-shutter test is pinned against 6 000 real LiDAR points
  and Waymo's own projections of them. That fixture is dataset content, so it is not
  included, and the test skips without it.
- **No trained models.** A Gaussian model reconstructs the scene it was trained on, and
  the agreement treats trained models as Derivative IP with conditions of their own
  (Section 2(c)). The `.ply` files and checkpoints are git-ignored.

**What it does contain:** the run reports under `models/*.json`. They hold the
configuration, the train/test split as frame indices, segment identifiers, hashes, and
the evaluation metrics (PSNR, SSIM, depth error per frame). They hold no imagery and no
point data.

This is not legal advice. Waymo's terms are the authority; this file records that they
exist and where they apply.

## 3D Gaussian Splatting (Kerbl et al.)

The rasterizer in `libs/micro_splatting` is an independent implementation of the method
in Kerbl, Kopanas, Leimkühler & Drettakis, *3D Gaussian Splatting for Real-Time Radiance
Field Rendering* (SIGGRAPH 2023). No code is copied from the authors' reference
implementation; `docs/paper_mapping.md` records where this implementation follows it,
where it deviates, and why.

The reference implementation itself is released under a **non-commercial research
licence** (Inria / MPII). Anyone porting code *from* it — rather than reimplementing, as
here — inherits those terms.

## Street Gaussians (Yan et al.)

The street-scene recipe (LiDAR initialization, LiDAR depth supervision) follows Yan, Lin,
Zhou, Wang, Sun, Zhan, Lang, Zhou & Peng, *Street Gaussians: Modeling Dynamic Urban Scenes
with Gaussian Splatting* (arXiv:2401.01339). Independently implemented;
`docs/paper_mapping.md` records exactly which parts, at which weights, and which of the
paper's components are deliberately absent.

## Papers

The PDFs of the papers above are not redistributed; `docs/papers/README.md` links to the
exact arXiv versions the documentation cites.
