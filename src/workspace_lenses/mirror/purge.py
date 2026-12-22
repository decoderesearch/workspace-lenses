"""Purge URLs from the Cloudflare cache of the model mirror.

The mirror (``hf_mirror.py``, ``local.py``) writes ``refs/main`` and ``_manifest.json``
with a short CDN TTL; after a publish that must be seen at once, purge them:

    workspace-lenses mirror purge --repo neuronpedia/jacobian-lens --sha <sha>
    workspace-lenses mirror purge https://cdn.example.com/models/hf/<repo>/refs/main

``--repo`` builds the URLs from the mirror's base URL: ``--base``, else ``$MIRROR_BASE_URL``.

Credentials come from the environment only: ``CLOUDFLARE_API_TOKEN`` (a token with the
zone's Cache Purge permission) and ``CLOUDFLARE_ZONE_ID``. They are never printed or
logged; errors report the HTTP status and Cloudflare's error codes and messages only.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterable, Sequence

import httpx

from workspace_lenses.mirror import settings

API = "https://api.cloudflare.com/client/v4"
TOKEN_ENV = "CLOUDFLARE_API_TOKEN"
ZONE_ENV = "CLOUDFLARE_ZONE_ID"
#: Cloudflare accepts at most this many URLs in one purge-by-URL request.
MAX_URLS_PER_REQUEST = 30

__all__ = ["PurgeError", "mirror_index_urls", "purge_urls", "main"]


class PurgeError(RuntimeError):
    pass


def mirror_index_urls(repo: str, sha: str | None = None, base: str | None = None) -> list[str]:
    """The mirror objects that change on a publish: ``refs/main``, and the manifest at ``sha``.

    ``base`` defaults to ``$MIRROR_BASE_URL``."""
    base = settings.base_url(base)
    urls = [f"{base}/{repo}/refs/main"]
    if sha:
        urls.append(f"{base}/{repo}/{sha}/_manifest.json")
    return urls


def _batches(urls: Sequence[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(urls), size):
        yield list(urls[start : start + size])


def purge_urls(
    urls: Sequence[str],
    *,
    token: str | None = None,
    zone_id: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> int:
    """Purge ``urls`` (batches of 30). Returns how many were purged. Raises
    :class:`PurgeError` without the token in the message."""
    token = token or os.environ.get(TOKEN_ENV)
    zone_id = zone_id or os.environ.get(ZONE_ENV)
    if not token or not zone_id:
        raise PurgeError(f"set {TOKEN_ENV} and {ZONE_ENV} to purge the cache")
    urls = list(dict.fromkeys(urls))
    for url in urls:
        if not url.startswith(("https://", "http://")):
            raise PurgeError(f"not a URL: {url!r}")
    with httpx.Client(
        base_url=API,
        headers={"Authorization": f"Bearer {token}"},
        timeout=30,
        transport=transport,
    ) as client:
        for batch in _batches(urls, MAX_URLS_PER_REQUEST):
            response = client.post(f"/zones/{zone_id}/purge_cache", json={"files": batch})
            try:
                body = response.json()
            except ValueError:
                body = {}
            if response.status_code >= 400 or not body.get("success", False):
                errors = "; ".join(
                    f"{e.get('code')}: {e.get('message')}" for e in body.get("errors", [])
                )
                raise PurgeError(f"purge failed (HTTP {response.status_code}) {errors}".strip())
    return len(urls)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="workspace-lenses mirror purge",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("urls", nargs="*", help="Full URLs to purge.")
    parser.add_argument(
        "--repo", help="Purge this mirrored repo's refs/main (and manifest with --sha)."
    )
    parser.add_argument("--sha", help="The mirrored sha whose _manifest.json to purge too.")
    parser.add_argument("--base", help="Mirror base URL (default: $MIRROR_BASE_URL).")
    parser.add_argument("--dry-run", action="store_true", help="Print the URLs only.")
    args = parser.parse_args(argv)
    urls = list(args.urls)
    if args.repo:
        urls += mirror_index_urls(args.repo, args.sha, args.base)
    if not urls:
        parser.error("give URLs or --repo")
    for url in urls:
        print(url)
    if args.dry_run:
        return 0
    print(f"purged {purge_urls(urls)} URLs")
    return 0
