"""Identity-rule activations whose forward is the stock kernel, bit for bit.

The recipe's identity rule rewrites an activation as ``z * gate(z).detach()``, equal
to the stock kernel only up to rounding. These autograd functions run the stock
kernel forward and return ``grad * gate(z)`` backward: the same gradient, and a
forward that is bit-exact. Gemma 2/3 and Llama use them (see ``gemma.py``,
``llama.py``), so a fit on those families keeps the model's own forward values.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


class _ExactGeluTanh(torch.autograd.Function):
    """``F.gelu(z, approximate="tanh")`` forward; the identity rule's ``grad * gate(z)`` backward."""

    @staticmethod
    def forward(ctx, z):  # type: ignore[override]
        ctx.save_for_backward(z)
        return torch.nn.functional.gelu(z, approximate="tanh")

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        (z,) = ctx.saved_tensors
        zf = z.float()
        gate = 0.5 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (zf + 0.044715 * zf.pow(3))))
        return grad * gate.to(z.dtype)


class _ExactSilu(torch.autograd.Function):
    """``F.silu(z)`` forward; the identity rule's ``grad * sigmoid(z)`` backward."""

    @staticmethod
    def forward(ctx, z):  # type: ignore[override]
        ctx.save_for_backward(z)
        return torch.nn.functional.silu(z)

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        (z,) = ctx.saved_tensors
        return grad * z.sigmoid()


def exact_gelu_tanh(z: Tensor) -> Tensor:
    return _ExactGeluTanh.apply(z)


def exact_silu(z: Tensor) -> Tensor:
    return _ExactSilu.apply(z)
