"""Model families for the RelP rule surgery, registered by name.

The core tables in :mod:`workspace_lenses.families.lrp` cover the architectures the
J++ recipe ships with (Qwen 2/3/3.5, OLMo 3, Gemma 4, DeepSeek-V4). A family module
(:mod:`~workspace_lenses.families.gemma`, :mod:`~workspace_lenses.families.llama`,
:mod:`~workspace_lenses.families.inkling`) adds its classes with
:func:`register_family`, and :func:`~workspace_lenses.families.lrp.apply_lrp_rules`
consults the registry for every module it walks. A fit therefore picks its rules by
the classes its model is built from; nothing global changes for a model of another
family. Importing :mod:`workspace_lenses.families` registers every family here.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any

from torch import Tensor, nn

__all__ = [
    "ModelFamily",
    "families",
    "family_for_model",
    "family_for_model_type",
    "hf_model_type",
    "mlp_activation_for",
    "register_family",
    "rmsnorm_forward_for",
    "is_registered_gated_mlp",
]


@dataclass(frozen=True)
class ModelFamily:
    """The RelP rules one model family adds to the core tables.

    Attributes:
        name: Short name, e.g. ``"gemma"``.
        model_types: The ``model_type`` values (config.json, or its ``text_config``)
            of this family's checkpoints.
        rmsnorm_forwards: RMSNorm class name -> value-exact LN-rule forward.
        gated_mlps: Gated-MLP class names whose forward is ``down(act(gate(x)) * up(x))``.
        mlp_activations: Gated-MLP class name -> identity-rule activation to use for
            that class, in place of the shared detached-gate rewrite of its activation.
        detect: Optional test on the HF module; when it returns true, ``apply_rules``
            replaces the generic walker for the whole model.
        apply_rules: Context manager ``(model, lrp_config) -> report`` for families
            whose surgery is not the generic walk (Inkling 2's looped trunk).
    """

    name: str
    model_types: frozenset[str]
    rmsnorm_forwards: Mapping[str, Callable[..., Tensor]] = field(default_factory=dict)
    gated_mlps: tuple[str, ...] = ()
    mlp_activations: Mapping[str, Callable[[Tensor], Tensor]] = field(default_factory=dict)
    detect: Callable[[nn.Module], bool] | None = None
    apply_rules: Callable[[nn.Module, Any], AbstractContextManager[Any]] | None = None


_FAMILIES: dict[str, ModelFamily] = {}


def register_family(family: ModelFamily) -> ModelFamily:
    """Add ``family`` to the registry (replacing one of the same name)."""
    _FAMILIES[family.name] = family
    return family


def families() -> Iterator[ModelFamily]:
    return iter(_FAMILIES.values())


def rmsnorm_forward_for(class_name: str) -> Callable[..., Tensor] | None:
    for family in _FAMILIES.values():
        forward = family.rmsnorm_forwards.get(class_name)
        if forward is not None:
            return forward
    return None


def is_registered_gated_mlp(class_name: str) -> bool:
    return any(class_name in family.gated_mlps for family in _FAMILIES.values())


def mlp_activation_for(class_name: str) -> Callable[[Tensor], Tensor] | None:
    for family in _FAMILIES.values():
        activation = family.mlp_activations.get(class_name)
        if activation is not None:
            return activation
    return None


def family_for_model(model: nn.Module) -> ModelFamily | None:
    """The registered family whose ``detect`` claims ``model``, if any."""
    for family in _FAMILIES.values():
        if family.detect is not None and family.detect(model):
            return family
    return None


def family_for_model_type(model_type: str) -> ModelFamily | None:
    for family in _FAMILIES.values():
        if model_type in family.model_types:
            return family
    return None


def hf_model_type(hf_model_name: str) -> str:
    """The text decoder's ``model_type`` from a Hub checkpoint's config.json."""
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(hf_model_name, "config.json")) as f:
        cfg = json.load(f)
    return str((cfg.get("text_config") or cfg).get("model_type") or cfg.get("model_type"))
