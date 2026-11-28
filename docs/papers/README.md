# Papers

The sources this implementation is built on. The PDFs are not redistributed here (they
are their authors' and publishers' work); the links below go to the exact arXiv versions
the docs cite. To keep local copies, download them into this folder; `*.pdf` here is
git-ignored.

| Paper | What this repo takes from it |
|---|---|
| [arXiv:2308.04079v1](https://arxiv.org/abs/2308.04079v1) — **Kerbl, Kopanas, Leimkühler, Drettakis — "3D Gaussian Splatting for Real-Time Radiance Field Rendering"** (SIGGRAPH 2023) | The method itself: Algorithm 1 (optimization + adaptive density control) and Algorithm 2 (the differentiable tile rasterizer), the parameterization, the SH colour model, and every default in `TrainerConfig`. Mapped step by step in [`../paper_mapping.md`](../paper_mapping.md). |
| [arXiv:2401.01339v3](https://arxiv.org/abs/2401.01339v3) — **Yan, Lin, Zhou, Wang, Sun, Zhan, Lang, Zhou, Peng — "Street Gaussians: Modeling Dynamic Urban Scenes with Gaussian Splatting"** (ECCV 2024) | The street-scene recipe, from its *static background* model only: the LiDAR depth loss (λ₁ = 0.01, trimmed to the 95 % smallest errors), the LiDAR initialization (0.15 m voxel downsample + visibility filter), and the held-out evaluation protocol. Its alpha-entropy regularizer is implemented but ships OFF by default — in the paper it acts on the decomposed foreground objects' alpha, which this model does not have, so scene-wide it is a different regularizer (see [`../paper_mapping.md`](../paper_mapping.md)). The dynamic-object machinery, sky cubemap and semantic head are deliberately out of scope. |
| [arXiv:2402.07181v2](https://arxiv.org/abs/2402.07181v2) — **Fei, Xu, Zhang, Zhou, Yang, He — "3D Gaussian as a New Era: A Survey"** (IEEE TVCG 2024) | Context rather than code: the taxonomy of the field, the autonomous-driving line of work, and the documented failure modes (floaters from sparse initialization, sparse-view overfitting) that the limitations discussion leans on. |

Section references throughout the docs (e.g. "Kerbl et al. §5.2", "Street Gaussians
§4.3") point into these versions.
