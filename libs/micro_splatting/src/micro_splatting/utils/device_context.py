from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DeviceContext:
    """Device + dtype pair, with tensor factories bound to both.

    device:  torch device every tensor is allocated on
    dtype:   default floating dtype
    """

    device: torch.device
    dtype: torch.dtype = torch.float32

    @classmethod
    def auto_select(cls) -> "DeviceContext":
        """Pick the best available accelerator (CUDA > MPS > CPU).

        Returns: DeviceContext — on MPS, unsupported ops raise instead of
                 silently falling back to the CPU
        """
        if torch.cuda.is_available():
            return cls(device=torch.device("cuda"))
        elif torch.backends.mps.is_available():
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
            return cls(device=torch.device("mps"))

        return cls(device=torch.device("cpu"))

    @classmethod
    def from_value(
        cls,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> "DeviceContext":
        """Build a context from an explicit device, or auto-select when None.

        device:  torch device, its name, or None to auto-select
        dtype:   default floating dtype

        Returns: DeviceContext
        """
        if device is None:
            return cls.auto_select()

        return cls(device=torch.device(device), dtype=dtype)

    def zeros(self, *shape: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Zero tensor on this context.

        shape:  tensor shape
        dtype:  overrides the context dtype

        Returns: (*shape) tensor
        """
        return torch.zeros(*shape, device=self.device, dtype=dtype or self.dtype)

    def ones(self, *shape: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Ones tensor on this context.

        shape:  tensor shape
        dtype:  overrides the context dtype

        Returns: (*shape) tensor
        """
        return torch.ones(*shape, device=self.device, dtype=dtype or self.dtype)

    def rand(self, *shape: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Uniform [0, 1) tensor on this context.

        shape:  tensor shape
        dtype:  overrides the context dtype

        Returns: (*shape) tensor
        """
        return torch.rand(*shape, device=self.device, dtype=dtype or self.dtype)

    def randn(self, *shape: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Standard-normal tensor on this context.

        shape:  tensor shape
        dtype:  overrides the context dtype

        Returns: (*shape) tensor
        """
        return torch.randn(*shape, device=self.device, dtype=dtype or self.dtype)

    def full(
        self,
        shape: tuple[int, ...] | list[int],
        fill_value,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Constant-filled tensor on this context.

        shape:       tensor shape
        fill_value:  value written into every element
        dtype:       overrides the context dtype

        Returns: (*shape) tensor
        """
        return torch.full(shape, fill_value, device=self.device, dtype=dtype or self.dtype)

    def eye(self, n: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Identity matrix on this context.

        n:      matrix size
        dtype:  overrides the context dtype

        Returns: (n, n) tensor
        """
        return torch.eye(n, device=self.device, dtype=dtype or self.dtype)

    def tensor(self, data, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Tensor built from existing data on this context.

        data:   array-like source
        dtype:  overrides the context dtype

        Returns: tensor with the shape of ``data``
        """
        return torch.tensor(data, device=self.device, dtype=dtype or self.dtype)
