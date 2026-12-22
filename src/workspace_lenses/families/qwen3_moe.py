"""Qwen3-MoE for the RelP rules (preset ``r+moe-noshared``).

Every decoder layer of Qwen3-MoE is a sparse MoE block with no shared expert and no
dense MLP (``decoder_sparse_step`` 1, no ``mlp_only_layers``), so its rules act inside
the routed experts:

- ``Qwen3MoeRMSNorm`` is in the core LN-rule table.
- ``Qwen3MoeExperts``: the core fused-experts patcher, with the identity rule's SiLU
  from :func:`~workspace_lenses.families.exact_activations.exact_silu`, so the patched
  loop is bit-exact with the stock eager one (transformers 5.25.1).
"""

from __future__ import annotations

from workspace_lenses.families.exact_activations import exact_silu
from workspace_lenses.families.registry import ModelFamily, register_family

QWEN3_MOE = register_family(
    ModelFamily(
        name="qwen3_moe",
        model_types=frozenset({"qwen3_moe"}),
        mlp_activations={"Qwen3MoeExperts": exact_silu},
    )
)
