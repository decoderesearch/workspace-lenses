"""Gemma 2 and Gemma 3 for the RelP rules.

- ``Gemma2RMSNorm`` / ``Gemma3RMSNorm``: ``(x_f * rsqrt(mean(x_f^2) + eps)) * (1 + w_f)``,
  then ``type_as(x)``: the Qwen3.5 forward line for line (transformers 5.25.1).
- ``Gemma2MLP`` / ``Gemma3MLP``: ``down(act(gate(x)) * up(x))`` with GELU-tanh. The
  identity rule uses :func:`~workspace_lenses.families.exact_activations.exact_gelu_tanh`,
  so the patched forward is bit-exact with the stock one.

Gemma 3's ``multi_modal_projector`` (a ``Gemma3RMSNorm`` only the image path runs) is
skipped with the other multimodal towers in ``lrp.py``. Gemma 4 is in the core tables.

From the J++ Lens family registration in OpenAudit (``jpp_families.py``) and the
upstream jpp_lens change that adds these classes; the same registration was used for
the Gemma 3 12B J++ Lenses (bubskee/gemma-3-12b-pt-r-jpp-lenses).
"""

from __future__ import annotations

from workspace_lenses.families.exact_activations import exact_gelu_tanh
from workspace_lenses.families.lrp import _qwen3_5_rmsnorm_lrp_forward
from workspace_lenses.families.registry import ModelFamily, register_family

GEMMA = register_family(
    ModelFamily(
        name="gemma",
        model_types=frozenset({"gemma2", "gemma3", "gemma3_text"}),
        rmsnorm_forwards={
            "Gemma2RMSNorm": _qwen3_5_rmsnorm_lrp_forward,
            "Gemma3RMSNorm": _qwen3_5_rmsnorm_lrp_forward,
        },
        gated_mlps=("Gemma2MLP", "Gemma3MLP"),
        mlp_activations={"Gemma2MLP": exact_gelu_tanh, "Gemma3MLP": exact_gelu_tanh},
    )
)
