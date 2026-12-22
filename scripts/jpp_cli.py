"""Shim: the J++ recipe CLI now lives in ``workspace_lenses.jpp_cli``.

    python scripts/jpp_cli.py fit-router --hf-model-name ...

is the same as ``workspace-lenses jpp fit-router ...``.
"""

import sys

from workspace_lenses.jpp_cli import main

if __name__ == "__main__":
    sys.exit(main())
