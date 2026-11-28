import torch

from micro_splatting.training.config import TrainerConfig


def build_2d_optimizer(
    model,
    lr_means: float = 1.0,
    lr_colors: float = 0.05,
    lr_scales: float = 0.5,
    lr_opacities: float = 0.05,
    lr_rotations: float = 0.01,
) -> torch.optim.Adam:
    """Adam for the 2D demo, with pixel-space learning rates.

    Groups are deliberately UNNAMED: the trainer's position-LR schedule only
    drives a group called "means", so leaving them nameless keeps the 2D rates
    (a world-space schedule is meaningless in pixel space).

    model:         GaussianSet2D
    lr_*:          per-attribute learning rates in pixel space

    Returns: torch.optim.Adam
    """
    return torch.optim.Adam([
        {"params": [model.means],     "lr": lr_means},
        {"params": [model.colors],    "lr": lr_colors},
        {"params": [model.scales],    "lr": lr_scales},
        {"params": [model.opacities], "lr": lr_opacities},
        {"params": [model.rotations], "lr": lr_rotations},
    ])


def build_3d_optimizer(
    model,
    config: TrainerConfig | None = None,
    spatial_lr_scale: float = 1.0,
) -> torch.optim.Adam:
    """Adam for the 3D model, one named group per attribute (Kerbl et al. §5).

    The means group's rate is `position_lr_init * spatial_lr_scale`, exactly as in the
    reference impl — and it is the SAME knob the schedule then decays, not a second one.
    It used to come from a separate `lr_means` field, which was dead: the first train step
    overwrote it with `position_lr(1)` before Adam ever saw it, so setting it changed
    nothing and reading it told you the wrong learning rate. All other rates are absolute.
    Groups carry names so the trainer's LR schedule finds "means" by name, not by index.

    model:             GaussianSet3D
    config:            hyperparameters; None → paper defaults
    spatial_lr_scale:  scene extent the position LR is scaled by

    Returns: torch.optim.Adam
    """
    cfg = config if config is not None else TrainerConfig()
    cfg.validate()
    lr_sh_rest = cfg.lr_sh_rest if cfg.lr_sh_rest is not None else cfg.lr_sh_dc / 20.0
    return torch.optim.Adam([
        {"params": [model.means],
         "lr": cfg.position_lr_init * spatial_lr_scale, "name": "means"},
        {"params": [model.sh_dc],     "lr": cfg.lr_sh_dc,                    "name": "sh_dc"},
        {"params": [model.sh_rest],   "lr": lr_sh_rest,                      "name": "sh_rest"},
        {"params": [model.scales],    "lr": cfg.lr_scales,                   "name": "scales"},
        {"params": [model.opacities], "lr": cfg.lr_opacities,                "name": "opacities"},
        {"params": [model.rotations], "lr": cfg.lr_rotations,                "name": "rotations"},
    ], eps=cfg.adam_eps)
