"""Where the model mirror lives: settings from flags or the environment, never built in.

==================== ============================================================
``MIRROR_BUCKET``    the S3/R2 bucket the mirror writes (``--bucket``)
``MIRROR_BASE_URL``  the public CDN URL of the mirror's ``models/hf`` prefix, e.g.
                     ``https://cdn.example.com/models/hf`` (``--base``)
``MIRROR_ENV_FILE``  a ``.env`` file to read the R2 keys and the settings above from
                     (``--env``); variables already set win
==================== ============================================================

The R2 credentials themselves are ``R2_S3_ENDPOINT``, ``R2_ACCESS_KEY_ID`` and
``R2_SECRET_ACCESS_KEY``, from the environment or that file.
"""

from __future__ import annotations

import os
from pathlib import Path

BUCKET_ENV = "MIRROR_BUCKET"
BASE_URL_ENV = "MIRROR_BASE_URL"
ENV_FILE_ENV = "MIRROR_ENV_FILE"

__all__ = [
    "BASE_URL_ENV",
    "BUCKET_ENV",
    "ENV_FILE_ENV",
    "base_url",
    "bucket_name",
    "env_file",
    "load_env",
]


def load_env(path: Path) -> None:
    """Set each ``KEY=value`` of a ``.env`` file that is not set already."""
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def env_file(flag: Path | None = None) -> Path | None:
    """The ``.env`` file to read: ``--env``, else ``MIRROR_ENV_FILE``, else none."""
    if flag is not None:
        return flag
    value = os.environ.get(ENV_FILE_ENV)
    return Path(value).expanduser() if value else None


def _required(flag: str | None, env: str, what: str, option: str) -> str:
    value = flag or os.environ.get(env)
    if not value:
        raise SystemExit(f"no mirror {what}: pass {option} or set {env}")
    return value


def bucket_name(flag: str | None = None) -> str:
    return _required(flag, BUCKET_ENV, "bucket", "--bucket")


def base_url(flag: str | None = None) -> str:
    return _required(flag, BASE_URL_ENV, "base URL", "--base").rstrip("/")
