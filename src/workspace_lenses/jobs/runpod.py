"""A small RunPod REST API v2 client (``https://api.runpod.io/v2``) on httpx.

Reads the API key from ``RUNPOD_API_KEY`` and never prints or logs it. Covers what a
lens fit needs: the GPU catalog, pod create / get / list / stop / start / delete, and
``exec`` (one command in a running pod, up to 25 s; start long work detached and poll
its log). Pod create places one GPU type and does not fall back:
:meth:`RunPod.create_pod_first_available` tries candidates in order, retrying only the
failures the API documents as retryable.

    workspace-lenses runpod gpus --min-memory 80
    workspace-lenses runpod create --name rlens-shard0 --gpu "NVIDIA H200" \\
        --image runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04 --disk 200
    workspace-lenses runpod exec <pod-id> -- nvidia-smi -L
    workspace-lenses runpod delete <pod-id>

Creating a pod spends money: the CLI prints the hourly price of the GPU first and asks
for ``--yes`` before it creates anything.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Iterator, Sequence
from typing import Any

import httpx

BASE_URL = "https://api.runpod.io/v2"
API_KEY_ENV = "RUNPOD_API_KEY"

__all__ = ["BASE_URL", "RunPod", "RunPodError", "main"]


class RunPodError(RuntimeError):
    """A non-2xx answer. ``status`` is the HTTP status, ``detail`` the API's message."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"RunPod API {status}: {detail}")
        self.status = status
        self.detail = detail


class RunPod:
    """REST v2 client. ``api_key`` defaults to ``$RUNPOD_API_KEY``."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = BASE_URL,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        key = api_key or os.environ.get(API_KEY_ENV)
        if not key:
            raise RuntimeError(f"set {API_KEY_ENV} to use the RunPod API")
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {key}", "User-Agent": "workspace-lenses"},
            timeout=timeout,
            transport=transport,
        )

    def __enter__(self) -> RunPod:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _request(self, method: str, path: str, *, retries: int = 4, **kwargs: Any) -> Any:
        """One call, retried with backoff on 429 and 5xx (``Retry-After`` honoured)."""
        for attempt in range(retries + 1):
            response = self._client.request(method, path, **kwargs)
            retryable = response.status_code == 429 or response.status_code >= 500
            if retryable and attempt < retries:
                wait = response.headers.get("Retry-After")
                time.sleep(
                    float(wait) if wait and wait.replace(".", "", 1).isdigit() else 2**attempt
                )
                continue
            if response.status_code >= 400:
                raise RunPodError(response.status_code, _detail(response))
            if response.status_code == 204 or not response.content:
                return None
            return response.json()
        raise AssertionError("unreachable")

    def _paged(self, path: str, params: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        params = dict(params or {})
        while True:
            page = self._request("GET", path, params=params)
            if isinstance(page, list):
                yield from page
                return
            yield from page.get("data", [])
            cursor = (page.get("pagination") or {}).get("nextCursor")
            if not cursor:
                return
            params["cursor"] = cursor

    # catalog
    def gpu_types(self, *, availability: bool = True) -> list[dict[str, Any]]:
        params = {"include": "AVAILABILITY", "product": "POD"} if availability else {}
        return list(self._paged("/catalog/gpus", params))

    # pods
    def list_pods(self) -> list[dict[str, Any]]:
        return list(self._paged("/pods"))

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        return self._request("GET", f"/pods/{pod_id}")

    def create_pod(self, body: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/pods", json=body, retries=2)

    def create_pod_first_available(
        self, body: dict[str, Any], gpu_ids: Sequence[str]
    ) -> dict[str, Any]:
        """Create ``body`` on the first GPU type of ``gpu_ids`` that places. 400 (no
        capacity, or a rule this body breaks) and 403 (pool not open to the account)
        move to the next candidate; 402 and 422 stop at once."""
        last: RunPodError | None = None
        for gpu_id in gpu_ids:
            candidate = {**body, "gpu": {**body.get("gpu", {}), "id": gpu_id}}
            try:
                return self.create_pod(candidate)
            except RunPodError as error:
                if error.status in (400, 403):
                    last = error
                    continue
                raise
        raise last or RunPodError(400, "no GPU candidates given")

    def pod_action(self, pod_id: str, action: str) -> Any:
        if action not in ("start", "stop", "restart"):
            raise ValueError(f"unknown pod action {action!r}")
        return self._request("POST", f"/pods/{pod_id}/action", json={"action": action})

    def delete_pod(self, pod_id: str) -> None:
        self._request("DELETE", f"/pods/{pod_id}")

    def wait_until_running(
        self, pod_id: str, *, timeout: float = 1800, poll: float = 10
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            pod = self.get_pod(pod_id)
            if pod.get("status") == "RUNNING":
                return pod
            if time.monotonic() > deadline:
                raise TimeoutError(f"pod {pod_id} is {pod.get('status')} after {timeout:.0f}s")
            time.sleep(poll)

    def exec(
        self,
        pod_id: str,
        command: Sequence[str],
        *,
        timeout_seconds: int = 20,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Run ``command`` (an argv list, no shell) in the pod. Returns ``stdout``,
        ``stderr``, ``exitCode``, ``timedOut``, ``truncated``. A 409 while the
        container starts is retried."""
        body: dict[str, Any] = {"command": list(command), "timeoutSeconds": timeout_seconds}
        if cwd:
            body["cwd"] = cwd
        if env:
            body["env"] = env
        for _ in range(30):
            try:
                return self._request(
                    "POST", f"/pods/{pod_id}/exec", json=body, timeout=timeout_seconds + 30
                )
            except RunPodError as error:
                if error.status != 409:
                    raise
                time.sleep(10)
        raise TimeoutError(f"pod {pod_id}: container not up for exec")

    def exec_detached(self, pod_id: str, shell_command: str, log_path: str) -> dict[str, Any]:
        """Start ``shell_command`` with nohup, output to ``log_path``, and return at once."""
        return self.exec(
            pod_id, ["sh", "-c", f"nohup sh -c {_quote(shell_command)} > {_quote(log_path)} 2>&1 &"]
        )


def _quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500]
    if isinstance(body, dict):
        errors = body.get("errors")
        detail = body.get("detail") or body.get("title") or body.get("error") or ""
        return f"{detail} {json.dumps(errors)}" if errors else str(detail)
    return str(body)[:500]


def gpu_price(gpu: dict[str, Any], cloud: str) -> float | None:
    return (gpu.get("price") or {}).get(cloud.lower())


def build_pod_body(args: argparse.Namespace) -> dict[str, Any]:
    body: dict[str, Any] = {
        "name": args.name,
        "image": args.image,
        "cloud": args.cloud,
        "gpu": {"id": args.gpu[0], "count": args.gpu_count},
        "disk": args.disk,
        "startSsh": args.ssh,
    }
    if args.min_cuda:
        body["gpu"]["minCudaVersion"] = args.min_cuda
    if args.volume_id:
        body["mounts"] = {"network": [{"volumeId": args.volume_id, "path": args.volume_path}]}
    if args.data_center:
        body["dataCenterIds"] = args.data_center
    if args.env:
        body["env"] = dict(item.split("=", 1) for item in args.env)
    if args.cmd:
        body["cmd"] = ["bash", "-c", args.cmd]
    return body


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="workspace-lenses runpod",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="action", required=True)
    gpus = sub.add_parser("gpus", help="GPU types with price and pod availability")
    gpus.add_argument("--min-memory", type=int, default=0, help="Minimum VRAM in GB.")
    gpus.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY"])
    sub.add_parser("list", help="Your pods")
    for name in ("get", "stop", "start", "restart", "delete"):
        sub.add_parser(name).add_argument("pod_id")
    create = sub.add_parser("create", help="Create a GPU pod (asks for --yes)")
    create.add_argument("--name", required=True)
    create.add_argument(
        "--gpu", required=True, action="append", help="GPU type id; repeat to try several in order."
    )
    create.add_argument("--gpu-count", type=int, default=1)
    create.add_argument("--image", required=True)
    create.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY"])
    create.add_argument("--disk", type=int, default=100, help="Container disk, GB.")
    create.add_argument("--volume-id", help="Network volume to mount.")
    create.add_argument("--volume-path", default="/workspace")
    create.add_argument("--data-center", action="append")
    create.add_argument("--min-cuda")
    create.add_argument("--env", action="append", help="KEY=VALUE; repeatable.")
    create.add_argument("--cmd", help="Start command, run with bash -c.")
    create.add_argument("--ssh", action="store_true", help="Set up SSH with your account keys.")
    create.add_argument("--wait", action="store_true", help="Wait until the pod is RUNNING.")
    create.add_argument(
        "--yes", action="store_true", help="Create it (otherwise only the plan and price)."
    )
    run = sub.add_parser("exec", help="Run one command in a pod (no shell; up to 25 s)")
    run.add_argument("pod_id")
    run.add_argument("--timeout", type=int, default=20)
    run.add_argument("--cwd")
    run.add_argument("--detach-log", help="Start detached with nohup, output to this file.")
    run.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with RunPod() as api:
        if args.action == "gpus":
            for gpu in sorted(api.gpu_types(), key=lambda g: gpu_price(g, args.cloud) or 1e9):
                if (gpu.get("memory") or 0) < args.min_memory or not gpu.get(
                    args.cloud.lower(), True
                ):
                    continue
                price = gpu_price(gpu, args.cloud)
                print(
                    f"{gpu['id']:<40} {gpu.get('memory', '?'):>4} GB  "
                    f"${price if price is not None else float('nan'):.2f}/h  {gpu.get('availability', '')}"
                )
        elif args.action == "list":
            for pod in api.list_pods():
                print(f"{pod.get('id')}  {pod.get('status'):<12} {pod.get('name')}")
        elif args.action == "get":
            _print(api.get_pod(args.pod_id))
        elif args.action in ("stop", "start", "restart"):
            _print(api.pod_action(args.pod_id, args.action))
        elif args.action == "delete":
            api.delete_pod(args.pod_id)
            print(f"deleted {args.pod_id}")
        elif args.action == "create":
            body = build_pod_body(args)
            prices = {g["id"]: gpu_price(g, args.cloud) for g in api.gpu_types(availability=False)}
            for gpu_id in args.gpu:
                price = prices.get(gpu_id)
                cost = f"${price * args.gpu_count:.2f}/h" if price is not None else "unknown price"
                print(
                    f"plan: {args.gpu_count} x {gpu_id} ({args.cloud}) at {cost}, disk {args.disk} GB"
                )
            if not args.yes:
                print("not created: pass --yes to create it")
                return 1
            pod = api.create_pod_first_available(body, args.gpu)
            print(f"created pod {pod['id']} ({pod.get('status')})")
            if args.wait:
                pod = api.wait_until_running(pod["id"])
                print(f"pod {pod['id']} is RUNNING")
        elif args.action == "exec":
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            if not command:
                raise SystemExit("give the command after --")
            if args.detach_log:
                api.exec_detached(
                    args.pod_id, " ".join(_quote(c) for c in command), args.detach_log
                )
                print(f"started; output in {args.detach_log}")
                return 0
            result = api.exec(args.pod_id, command, timeout_seconds=args.timeout, cwd=args.cwd)
            sys.stdout.write(result.get("stdout", ""))
            sys.stderr.write(result.get("stderr", ""))
            if result.get("timedOut"):
                print("(timed out; output so far)", file=sys.stderr)
            return int(result.get("exitCode") or 0)
    return 0
