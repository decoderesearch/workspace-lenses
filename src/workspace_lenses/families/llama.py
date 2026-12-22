"""Llama for the RelP rules.

- ``LlamaRMSNorm``: ``w * (x_f * rsqrt(...)).to(dtype)`` with ``variance_epsilon``: the
  Qwen2 forward, byte for byte (transformers 5.25.1).
- ``LlamaMLP``: ``down(act(gate(x)) * up(x))`` with SiLU. The identity rule uses
  :func:`~workspace_lenses.families.exact_activations.exact_silu`, so the patched
  forward is bit-exact with the stock one.

From the J++ Lens family registration in OpenAudit (``jpp_families.py``) and the
upstream jpp_lens change that adds these classes; the same registration was used for
the Llama 3.1 8B Instruct J++ Lenses.
"""

from __future__ import annotations

from workspace_lenses.families.exact_activations import exact_silu
from workspace_lenses.families.lrp import _qwen2_rmsnorm_lrp_forward
from workspace_lenses.families.registry import ModelFamily, register_family

LLAMA = register_family(
    ModelFamily(
        name="llama",
        model_types=frozenset({"llama"}),
        rmsnorm_forwards={"LlamaRMSNorm": _qwen2_rmsnorm_lrp_forward},
        gated_mlps=("LlamaMLP",),
        mlp_activations={"LlamaMLP": exact_silu},
    )
)
