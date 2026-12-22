"""Model families and their LRP/RelP rules: detach-edited module forwards so that
ordinary autograd over the recorded graph computes RelP propagation coefficients.

The rule surgery is in ``lrp.py``; ``registry.py`` holds the families that extend it,
and importing this package registers them all: Gemma 2/3 (``gemma.py``), Llama
(``llama.py``), Qwen3-MoE's experts (``qwen3_moe.py``) and Inkling 2's looped trunk
(``inkling.py``). The fitter picks a
family's rules by the module classes of the model it is handed.
"""

from workspace_lenses.families import gemma, inkling, llama, qwen3_moe  # noqa: F401  (registration)
from workspace_lenses.families.lrp import (
    LrpPatchReport,
    LrpRuleConfig,
    apply_lrp_rules,
    apply_lrp_rules_for_mode,
    lrp_rule_config_for_mode,
)
from workspace_lenses.families.registry import (
    ModelFamily,
    families,
    family_for_model,
    family_for_model_type,
    hf_model_type,
    register_family,
)
from workspace_lenses.families.types import LRP_MODES, LrpMode

__all__ = [
    "LRP_MODES",
    "LrpMode",
    "LrpPatchReport",
    "LrpRuleConfig",
    "ModelFamily",
    "apply_lrp_rules",
    "apply_lrp_rules_for_mode",
    "families",
    "family_for_model",
    "family_for_model_type",
    "hf_model_type",
    "lrp_rule_config_for_mode",
    "register_family",
]
