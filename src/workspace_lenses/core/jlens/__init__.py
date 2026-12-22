# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Modified by Kola Ayonrinde, 2026.
"""Jacobian lens: model-loading and hook utilities.

Fitting and applying lenses lives in :mod:`workspace_lenses` (see
:class:`workspace_lenses.fit.LensTrainer` and
:mod:`workspace_lenses.core.lenses`)."""

from workspace_lenses.core.jlens._logging import configure_logging
from workspace_lenses.core.jlens.hf import HFLensModel, Layout, from_hf
from workspace_lenses.core.jlens.hooks import ActivationRecorder
from workspace_lenses.core.jlens.protocol import LensModel

__all__ = [
    "ActivationRecorder",
    "HFLensModel",
    "Layout",
    "LensModel",
    "configure_logging",
    "from_hf",
]
