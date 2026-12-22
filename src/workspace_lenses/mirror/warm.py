"""Fetches every object of mirrored repos through the CDN, so the cache holds them; counts the
cache status each object had.

    workspace-lenses mirror warm --base https://cdn.example.com/models/hf \\
        Qwen/Qwen3.5-0.8B neuronpedia/jacobian-lens:qwen3.5-0.8b/*

``--base`` defaults to ``$MIRROR_BASE_URL``.
"""

import argparse
import fnmatch
import json
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from workspace_lenses.mirror import settings

# Cloudflare's browser check refuses Python's default user agent (error 1010).
HEADERS = {"User-Agent": "neuronpedia-mirror-warm/1"}


def fetch(url: str, timeout: int = 60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout)


def get(url: str) -> tuple[str, int]:
    with fetch(url, timeout=300) as r:
        n = 0
        while chunk := r.read(8 << 20):
            n += len(chunk)
        return r.headers.get("cf-cache-status", "?"), n


def objects(repo: str, patterns: list[str], base: str) -> list[str]:
    sha = fetch(f"{base}/{repo}/refs/main").read().decode().strip()
    manifest = json.loads(fetch(f"{base}/{repo}/{sha}/_manifest.json").read())
    urls = []
    for path, f in manifest["files"].items():
        if patterns and not any(fnmatch.fnmatch(path, p) for p in patterns):
            continue
        url = f"{base}/{repo}/{sha}/{path}"
        urls += [f"{url}.part-{i:04d}" for i in range(f["parts"])] if f["parts"] else [url]
    return urls


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="workspace-lenses mirror warm")
    parser.add_argument("jobs", nargs="+", help="repo, or repo:pattern[,pattern]")
    parser.add_argument("--base", help="the mirror's public base URL (default: $MIRROR_BASE_URL)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    base = settings.base_url(args.base)
    for job in args.jobs:
        repo, _, pats = job.partition(":")
        urls = objects(repo, pats.split(",") if pats else [], base)
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(get, urls))
        status = Counter(s for s, _ in results)
        print(
            f"{job}: {len(urls)} objects, {sum(n for _, n in results) / 1e9:.2f} GB, {dict(status)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
