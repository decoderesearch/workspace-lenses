"""Copies Hugging Face repos, at pinned commits, to the public R2 mirror the app reads first.

Layout under `models/hf/<repo>/`:
    <sha>/<path>                 a file of at most PART_SIZE bytes, as on the Hub
    <sha>/<path>.part-NNNN       a larger file in PART_SIZE pieces, so each one fits the CDN cache
    <sha>/_manifest.json         every mirrored file: path, size and part count
    refs/main                    the sha the app takes

A run with patterns adds their files to the manifest at that sha; files there already are skipped.
HF_TOKEN reads gated repos; HF_TOKEN_NP_ORG, when set, reads the private neuronpedia-org repos.

The bucket and the R2 keys are settings (see ``workspace_lenses.mirror.settings``):

    workspace-lenses mirror hf --env path/to/.env --bucket <bucket> mlx-community/Qwen3.5-2B-4bit
    ... neuronpedia/jacobian-lens:qwen3.5-2b/*        # only the files under one folder
    ... --queue jobs.json                             # [{"repo": ..., "patterns": [...]}, ...] in order
"""

import argparse
import fnmatch
import json
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config
from huggingface_hub import HfApi, hf_hub_download

from workspace_lenses.mirror import settings

#: The bucket in use, set by :func:`use_bucket` (``--bucket`` or ``MIRROR_BUCKET``).
BUCKET: str | None = None
PREFIX = "models/hf"
PART_SIZE = 256 << 20
IMMUTABLE = "public, max-age=31536000, immutable"
# Refs and manifests change as files are added; the CDN keeps them 5 minutes.
MOVES = "public, max-age=300"
CHECKPOINT = ["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"]
# One upload stream to R2 is slow far from the bucket, so many run at once. Each part in flight
# is held in memory: PUTS_AT_ONCE x PART_SIZE bytes at most.
REPOS_AT_ONCE = 2
FILES_AT_ONCE = 6
PUTS_AT_ONCE = 48
puts = threading.BoundedSemaphore(PUTS_AT_ONCE)
parts_pool = ThreadPoolExecutor(PUTS_AT_ONCE)


load_env = settings.load_env


def use_bucket(flag: str | None = None) -> str:
    """Choose the bucket every read and write below goes to."""
    global BUCKET
    BUCKET = settings.bucket_name(flag)
    return BUCKET


def current_bucket() -> str:
    return BUCKET if BUCKET is not None else use_bucket()


def bucket():
    return boto3.client(
        "s3",
        endpoint_url=os.environ["R2_S3_ENDPOINT"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(max_pool_connections=PUTS_AT_ONCE + REPOS_AT_ONCE * FILES_AT_ONCE + 4,
                      retries={"max_attempts": 8}),
    )


def token(repo: str) -> str | None:
    if repo.startswith("neuronpedia-org/") and os.environ.get("HF_TOKEN_NP_ORG"):
        return os.environ["HF_TOKEN_NP_ORG"]
    return os.environ.get("HF_TOKEN")


def read_json(s3, key: str):
    try:
        return json.loads(s3.get_object(Bucket=current_bucket(), Key=key)["Body"].read())
    except s3.exceptions.NoSuchKey:
        return None


def put(s3, key: str, body: bytes, content_type: str, cache: str = IMMUTABLE) -> None:
    s3.put_object(Bucket=current_bucket(), Key=key, Body=body, ContentType=content_type, CacheControl=cache)


def upload(s3, local: Path, key: str, size: int) -> int:
    """Upload `local` to `key`, in parts when it is over PART_SIZE; the part count, 0 for one object."""
    parts = 0 if size <= PART_SIZE else (size + PART_SIZE - 1) // PART_SIZE

    def one(i: int) -> None:
        with puts, local.open("rb") as f:
            f.seek(i * PART_SIZE)
            put(s3, key if parts == 0 else f"{key}.part-{i:04d}", f.read(PART_SIZE), "application/octet-stream")

    list(parts_pool.map(one, range(max(parts, 1))))
    return parts


class Manifests:
    """Each repo's manifest at its sha, shared by the jobs on that repo, so none drops another's files."""

    def __init__(self, s3):
        self.s3 = s3
        self.lock = threading.Lock()
        self.held: dict[str, tuple[dict, threading.Lock]] = {}

    def get(self, repo: str, sha: str) -> tuple[dict, threading.Lock]:
        with self.lock:
            if repo not in self.held:
                manifest = read_json(self.s3, f"{PREFIX}/{repo}/{sha}/_manifest.json") or {
                    "repo": repo, "sha": sha, "part_size": PART_SIZE, "files": {}}
                self.held[repo] = (manifest, threading.Lock())
            return self.held[repo]


def mirror(s3, api: HfApi, manifests: Manifests, repo: str, patterns: list[str], copy: bool) -> None:
    info = api.model_info(repo, files_metadata=True, token=token(repo))
    sha = info.sha
    files = {s.rfilename: s.size or 0 for s in info.siblings}
    wanted = sorted(p for p in files if any(fnmatch.fnmatch(p, pat) for pat in patterns))
    base = f"{PREFIX}/{repo}/{sha}"
    manifest, lock = manifests.get(repo, sha)
    with lock:
        todo = sorted((p for p in wanted if p not in manifest["files"]), key=lambda p: -files[p])
    total = sum(files[p] for p in todo)
    print(f"{repo}@{sha[:10]}: {len(wanted)} files match, {len(todo)} to copy, {total / 1e9:.2f} GB", flush=True)
    if not copy:
        return
    start = time.time()
    done = [0]

    def save() -> None:
        put(s3, f"{base}/_manifest.json", json.dumps(manifest, indent=1).encode(), "application/json", MOVES)

    with tempfile.TemporaryDirectory(dir=os.environ.get("MIRROR_TMP")) as tmp:

        def copy_one(path: str) -> None:
            local = Path(hf_hub_download(repo, path, revision=sha, local_dir=tmp, token=token(repo)))
            size = local.stat().st_size
            parts = upload(s3, local, f"{base}/{path}", size)
            local.unlink()
            with lock:
                manifest["files"][path] = {"size": size, "parts": parts}
                # Written after each file, so a stopped run keeps what it copied.
                save()
                done[0] += size
                rate = done[0] / max(time.time() - start, 1e-3) / 1e6
                print(f"  {repo} {path} ({size / 1e6:.0f} MB) {done[0] / 1e9:.1f}/{total / 1e9:.1f} GB, "
                      f"{rate:.0f} MB/s", flush=True)

        with ThreadPoolExecutor(FILES_AT_ONCE) as files_pool:
            list(files_pool.map(copy_one, todo))
    if not todo:
        with lock:
            save()
    put(s3, f"{PREFIX}/{repo}/refs/main", sha.encode(), "text/plain", MOVES)
    print(f"COPIED {repo} ({total / 1e9:.2f} GB in {time.time() - start:.0f} s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="*", help="repo, or repo:pattern[,pattern]; a bare repo takes the checkpoint files")
    parser.add_argument("--queue", type=Path, help='a JSON list of {"repo", "patterns"}, copied in order')
    parser.add_argument("--env", type=Path, help="a .env file with the R2 keys (default: $MIRROR_ENV_FILE)")
    parser.add_argument("--bucket", help="the mirror bucket (default: $MIRROR_BUCKET)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if env := settings.env_file(args.env):
        load_env(env)
    use_bucket(args.bucket)
    jobs = []
    for job in args.jobs:
        repo, _, pats = job.partition(":")
        jobs.append((repo, pats.split(",") if pats else CHECKPOINT))
    if args.queue:
        jobs += [(j["repo"], j.get("patterns") or CHECKPOINT) for j in json.loads(args.queue.read_text())]
    s3, api = bucket(), HfApi()
    manifests = Manifests(s3)
    failed = []

    def run(job: tuple[str, list[str]]) -> None:
        repo, patterns = job
        try:
            mirror(s3, api, manifests, repo, patterns, copy=not args.dry_run)
        except Exception as e:  # One repo's failure does not stop the queue.
            print(f"FAILED {repo}: {type(e).__name__}: {e}", flush=True)
            failed.append(repo)

    # Jobs start in queue order, REPOS_AT_ONCE at a time.
    with ThreadPoolExecutor(REPOS_AT_ONCE) as pool:
        list(pool.map(run, jobs))
    parts_pool.shutdown()
    print(f"DONE: {len(jobs) - len(failed)} of {len(jobs)} repos" + (f"; failed: {failed}" if failed else ""), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
