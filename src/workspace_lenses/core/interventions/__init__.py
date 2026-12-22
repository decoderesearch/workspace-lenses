"""Residual-stream interventions built from J-lens vectors.

Public surface of the ``workspace_lenses.core.interventions`` package; implementations
live in the submodules (``base``, ``hooks``, ``interventions``).
"""

from workspace_lenses.core.interventions.base import Intervention
from workspace_lenses.core.interventions.hooks import InterventionHooks
from workspace_lenses.core.interventions.interventions import Clamp

__all__ = [
    "Clamp",
    "Intervention",
    "InterventionHooks",
]
