"""Adds local files to a repo already on the R2 mirror, at the sha its `refs/main` names.

For files that exist only on this machine and on the mirror, never on Hugging Face: the J++ lenses
Neuronpedia fits for `neuronpedia/jacobian-lens`, for one. They are written under the mirror's
current sha and added to its `_manifest.json`; `refs/main` is not changed. A later
`mirror_models.py` run that moves the repo to a newer Hub sha starts a new manifest without them,
so run this again after it.

`root` is laid out as the repo: `root/<np_id>/jpp/Salesforce-wikitext/<file>` lands at
`<np_id>/jpp/Salesforce-wikitext/<file>`. Dotfiles are skipped, and so is a file the manifest
already lists at the same size, unless --replace.

    workspace-lenses mirror add-local --env path/to/.env --bucket <bucket> \\
        neuronpedia/jacobian-lens ~/jpp-exports/lenses
"""

import argparse
import json
import sys
import time
from pathlib import Path

from workspace_lenses.mirror import hf_mirror as mirror_models
from workspace_lenses.mirror import settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", help="a repo the mirror holds, as neuronpedia/jacobian-lens")
    parser.add_argument("root", type=Path, help="the local folder laid out as the repo")
    parser.add_argument("--env", type=Path, help="a .env file with the R2 keys (default: $MIRROR_ENV_FILE)")
    parser.add_argument("--bucket", help="the mirror bucket (default: $MIRROR_BUCKET)")
    parser.add_argument("--replace", action="store_true", help="upload files the manifest lists at the same size too")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if env := settings.env_file(args.env):
        settings.load_env(env)
    mirror_models.use_bucket(args.bucket)
    s3 = mirror_models.bucket()
    prefix = f"{mirror_models.PREFIX}/{args.repo}"
    try:
        sha = s3.get_object(Bucket=mirror_models.current_bucket(), Key=f"{prefix}/refs/main")["Body"].read().decode().strip()
    except s3.exceptions.NoSuchKey:
        print(f"{args.repo} is not on the mirror (no refs/main)", flush=True)
        return 1
    base = f"{prefix}/{sha}"
    manifest = mirror_models.read_json(s3, f"{base}/_manifest.json")
    if manifest is None:
        print(f"{base}/_manifest.json is missing; refusing to start a manifest here", flush=True)
        return 1

    root = args.root.expanduser().resolve()
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )
    todo = []
    for local in files:
        path = local.relative_to(root).as_posix()
        size = local.stat().st_size
        listed = manifest["files"].get(path)
        if listed and listed["size"] == size and not args.replace:
            continue
        todo.append((local, path, size))
    total = sum(size for _, _, size in todo)
    print(f"{args.repo}@{sha[:10]}: {len(files)} local files, {len(todo)} to upload, {total / 1e9:.2f} GB", flush=True)
    if args.dry_run:
        for _, path, size in todo:
            print(f"  {path} ({size / 1e6:.1f} MB)", flush=True)
        return 0

    start = time.time()
    done = 0
    for local, path, size in todo:
        parts = mirror_models.upload(s3, local, f"{base}/{path}", size)
        manifest["files"][path] = {"size": size, "parts": parts}
        # Written after each file, so a stopped run keeps what it uploaded.
        mirror_models.put(
            s3, f"{base}/_manifest.json", json.dumps(manifest, indent=1).encode(), "application/json",
            mirror_models.MOVES,
        )
        done += size
        rate = done / max(time.time() - start, 1e-3) / 1e6
        print(f"  {path} ({size / 1e6:.0f} MB) {done / 1e9:.1f}/{total / 1e9:.1f} GB, {rate:.0f} MB/s", flush=True)
    mirror_models.parts_pool.shutdown()
    print(f"UPLOADED {len(todo)} files to {args.repo}@{sha[:10]} ({total / 1e9:.2f} GB in {time.time() - start:.0f} s)",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
