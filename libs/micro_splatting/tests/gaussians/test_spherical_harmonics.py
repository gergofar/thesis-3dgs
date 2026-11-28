from __future__ import annotations

import torch

from micro_splatting.gaussians.spherical_harmonics import SH_C0, eval_sh, rgb_to_sh_dc


def test_degree_zero_recovers_dc_only():
    """At deg=0 the higher-order coefficients must not contribute."""
    coeffs = torch.randn(5, 16, 3)
    dirs   = torch.tensor([[1.0, 0.0, 0.0]]).expand(5, 3)
    out    = eval_sh(0, coeffs, dirs)
    expected = SH_C0 * coeffs[:, 0]
    assert torch.allclose(out, expected, atol=1e-7)


def test_rgb_round_trip_is_view_independent():
    """``c(d) = SH_C0 * sh_dc + 0.5`` with rest=0 recovers RGB for any direction."""
    rgb    = torch.tensor([[0.2, 0.5, 0.9]])
    sh_dc  = rgb_to_sh_dc(rgb).unsqueeze(1)         # (1, 1, 3)
    rest   = torch.zeros(1, 15, 3)
    coeffs = torch.cat([sh_dc, rest], dim=1)        # (1, 16, 3)

    for d in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.6, -0.8, 0.0)]:
        dirs = torch.tensor([d])
        c    = eval_sh(3, coeffs, dirs) + 0.5
        assert torch.allclose(c, rgb, atol=1e-6)


def test_higher_bands_make_color_view_dependent():
    """Non-zero higher-order coefficients break view-independence."""
    coeffs = torch.zeros(1, 16, 3)
    coeffs[0, 0]  = 1.0       # arbitrary DC
    coeffs[0, 3]  = 0.5       # degree-1 x-band
    c1 = eval_sh(3, coeffs, torch.tensor([[ 1.0, 0.0, 0.0]]))
    c2 = eval_sh(3, coeffs, torch.tensor([[-1.0, 0.0, 0.0]]))
    assert not torch.allclose(c1, c2)
