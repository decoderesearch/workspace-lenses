"""The family registry: lookups by model_type and module, and the tiny-model self-test."""

from __future__ import annotations

import pytest

from workspace_lenses.families import (
    families,
    family_for_model_type,
    lrp,
    registry,
)
from workspace_lenses.families.selftest import selftest


def test_every_family_is_registered() -> None:
    assert {f.name for f in families()} >= {"gemma", "llama", "inkling"}


@pytest.mark.parametrize(
    ("model_type", "name"),
    [
        ("gemma2", "gemma"),
        ("gemma3_text", "gemma"),
        ("llama", "llama"),
        ("inkling2_loop", "inkling"),
    ],
)
def test_family_for_model_type(model_type: str, name: str) -> None:
    family = family_for_model_type(model_type)
    assert family is not None and family.name == name


def test_core_tables_do_not_list_registered_families() -> None:
    """Gemma 2/3 and Llama come from the registry only, so their exact activations apply."""
    for cls in ("Gemma2MLP", "Gemma3MLP", "LlamaMLP"):
        assert cls not in lrp._KNOWN_GATED_MLPS
        assert registry.is_registered_gated_mlp(cls)
        assert registry.mlp_activation_for(cls) is not None
    for cls in ("Gemma2RMSNorm", "Gemma3RMSNorm", "LlamaRMSNorm"):
        assert cls not in lrp._RMSNORM_LRP_FORWARDS
        assert registry.rmsnorm_forward_for(cls) is not None


def test_selftest_is_bit_exact_on_tiny_models() -> None:
    lines = selftest()
    assert len(lines) == 8
    assert all(line.startswith("ok ") for line in lines)
