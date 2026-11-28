from __future__ import annotations

import torch

from micro_splatting.utils.device_context import DeviceContext


def test_from_value_cpu():
    ctx = DeviceContext.from_value("cpu")
    assert ctx.device == torch.device("cpu")
    assert ctx.dtype == torch.float32


def test_from_value_none_falls_back_to_auto_select():
    """``device=None`` routes through ``auto_select`` (paper-irrelevant
    convenience path used by GaussianSet3D.from_point_cloud)."""
    ctx = DeviceContext.from_value(None)
    assert ctx.device.type in {"cpu", "mps", "cuda"}


def test_from_value_dtype_override():
    ctx = DeviceContext.from_value("cpu", dtype=torch.float64)
    assert ctx.dtype == torch.float64


def test_auto_select_returns_some_device():
    ctx = DeviceContext.auto_select()
    assert isinstance(ctx.device, torch.device)


def test_zeros_uses_context_device_and_dtype(cpu_ctx):
    t = cpu_ctx.zeros((3, 4))
    assert t.shape == (3, 4)
    assert t.device == cpu_ctx.device
    assert t.dtype == cpu_ctx.dtype
    assert torch.all(t == 0)


def test_ones_uses_context_device_and_dtype(cpu_ctx):
    t = cpu_ctx.ones((2,))
    assert t.shape == (2,)
    assert torch.all(t == 1)


def test_eye_returns_identity(cpu_ctx):
    I = cpu_ctx.eye(3)
    assert I.shape == (3, 3)
    assert torch.allclose(I, torch.eye(3))


def test_full_fills_with_value(cpu_ctx):
    t = cpu_ctx.full((5,), 0.25)
    assert t.shape == (5,)
    assert torch.all(t == 0.25)


def test_randn_zero_mean_finite(cpu_ctx):
    torch.manual_seed(0)
    t = cpu_ctx.randn(10_000)
    assert torch.isfinite(t).all()
    # Loose check — sample mean of N(0,1) with N=10k should be within ~0.05
    assert abs(t.mean().item()) < 0.1


def test_dtype_override(cpu_ctx):
    """dtype= kwarg overrides the context's default."""
    t = cpu_ctx.zeros((2, 2), dtype=torch.float64)
    assert t.dtype == torch.float64
