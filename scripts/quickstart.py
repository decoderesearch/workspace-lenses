"""Shim: the quickstart now lives in ``workspace_lenses.quickstart``
(``workspace-lenses quickstart``)."""

import sys

from workspace_lenses.quickstart import *  # noqa: F403
from workspace_lenses.quickstart import main

if __name__ == "__main__":
    sys.exit(main())
