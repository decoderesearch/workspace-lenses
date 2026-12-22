"""Plain Jacobian lens fitting (no routing, no LRP), from Neuronpedia's copy of the
upstream ``jlens`` fitter: per-prompt convergence tracking (``FitProgress``), the CLI
that writes the lens, its ``config.yaml`` and ``*_convergence.csv`` (``run.py``), and the
batch runner over a model map (``run_all.py``).

It is typed against the same :class:`~workspace_lenses.core.jlens.protocol.LensModel`
as the rest of the package, so ``from_hf`` and the hooks are the vendored ones.
"""

from workspace_lenses.core.jlens._logging import configure_logging
from workspace_lenses.core.jlens.hf import HFLensModel, Layout, from_hf
from workspace_lenses.core.jlens.hooks import ActivationRecorder
from workspace_lenses.core.jlens.protocol import LensModel
from workspace_lenses.fit.jlens.fitting import FitProgress, fit, jacobian_for_prompt
from workspace_lenses.fit.jlens.lens import JacobianLens

__all__ = [
    "ActivationRecorder",
    "FitProgress",
    "HFLensModel",
    "JacobianLens",
    "Layout",
    "LensModel",
    "configure_logging",
    "fit",
    "from_hf",
    "jacobian_for_prompt",
]
