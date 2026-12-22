"""``workspace-lenses``: one entry point for fitting, exporting, mirroring and running lenses.

    workspace-lenses jpp <stage> ...           J++ / R-Lens recipe stages (fit-router, fit-shard,
                                               merge-experts, pooled-lens, fit-weights, evaluate,
                                               probe-swap); scripts/jpp_cli.py is the same
    workspace-lenses jlens fit|fit-all ...     plain Jacobian lens fit with convergence logging
    workspace-lenses quickstart ...            read out one prompt with a published lens
    workspace-lenses families selftest         RelP rules bit-exact on tiny Gemma/Llama models
    workspace-lenses export jpp|external|backfill|check ...
    workspace-lenses eval grade|probe-swap|readout-samples|readout-prompt|summarize ...
    workspace-lenses mirror hf|add-local|warm|purge ...
    workspace-lenses runpod gpus|list|get|create|exec|stop|start|restart|delete ...
    workspace-lenses bench-rows ...            time --jacobian-rows-per-pass on one GPU
    workspace-lenses dequant-mlx <base> <mlx> <out>

Each command is a module with ``main(argv)``; ``workspace-lenses <command> -h`` shows its flags.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence

#: (group, command) -> module whose ``main(argv)`` runs it. A group with a single
#: command maps to ``None`` as its command.
COMMANDS: dict[tuple[str, str | None], str] = {
    ("jpp", None): "workspace_lenses.jpp_cli",
    ("jlens", "fit"): "workspace_lenses.fit.jlens.run",
    ("jlens", "fit-all"): "workspace_lenses.fit.jlens.run_all",
    ("quickstart", None): "workspace_lenses.quickstart",
    ("families", "selftest"): "workspace_lenses.families.selftest",
    ("export", "jpp"): "workspace_lenses.export.interp_engine",
    ("export", "external"): "workspace_lenses.export.external",
    ("export", "backfill"): "workspace_lenses.export.backfill",
    ("export", "check"): "workspace_lenses.export.check",
    ("eval", "grade"): "workspace_lenses.evals.grade",
    ("eval", "probe-swap"): "workspace_lenses.evals.probe_swap_controls",
    ("eval", "readout-samples"): "workspace_lenses.evals.readout_samples",
    ("eval", "readout-prompt"): "workspace_lenses.evals.readout_prompt",
    ("eval", "summarize"): "workspace_lenses.evals.summarize",
    ("mirror", "hf"): "workspace_lenses.mirror.hf_mirror",
    ("mirror", "add-local"): "workspace_lenses.mirror.local",
    ("mirror", "warm"): "workspace_lenses.mirror.warm",
    ("mirror", "purge"): "workspace_lenses.mirror.purge",
    ("runpod", None): "workspace_lenses.jobs.runpod",
    ("bench-rows", None): "workspace_lenses.jobs.bench_rows",
    ("dequant-mlx", None): "workspace_lenses.core.dequant_mlx",
}

#: Groups that run torch work: their CPU threads are capped to the container's quota.
TORCH_GROUPS = {"jpp", "jlens", "quickstart", "families", "export", "eval", "bench-rows"}


def resolve(argv: Sequence[str]) -> tuple[str, list[str]]:
    """The module for ``argv`` and the arguments left for its ``main``."""
    if not argv:
        raise SystemExit(__doc__)
    group, rest = argv[0], list(argv[1:])
    if (group, None) in COMMANDS:
        return COMMANDS[(group, None)], rest
    names = sorted(command for g, command in COMMANDS if g == group and command)
    if not names:
        raise SystemExit(f"unknown command {group!r}\n\n{__doc__}")
    if not rest or rest[0] not in names:
        raise SystemExit(f"usage: workspace-lenses {group} {{{','.join(names)}}} ...")
    return COMMANDS[(group, rest[0])], rest[1:]


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    module_name, rest = resolve(argv)
    if argv[0] == "jpp" and rest[:1] == ["fit-shard"]:
        # The RelP surgery needs transformers' torch GatedDeltaNet path, not fla's kernels.
        sys.modules.setdefault("fla", None)  # type: ignore[arg-type]
    if argv[0] in TORCH_GROUPS:
        from workspace_lenses.core.cpu_threads import cap_torch_threads

        cap_torch_threads()
    result = importlib.import_module(module_name).main(rest)
    return int(result or 0)


if __name__ == "__main__":
    sys.exit(main())
