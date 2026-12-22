"""The RunPod client and the Cloudflare purge against mocked HTTP."""

from __future__ import annotations

import json

import httpx
import pytest

from workspace_lenses.jobs.runpod import RunPod, RunPodError
from workspace_lenses.mirror import purge

SECRET = "sk-test-not-a-real-key"


def _runpod(handler) -> RunPod:
    return RunPod(SECRET, transport=httpx.MockTransport(handler))


def test_runpod_sends_bearer_and_paginates() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.headers["Authorization"] == f"Bearer {SECRET}"
        if request.url.params.get("cursor") == "c2":
            return httpx.Response(200, json={"data": [{"id": "b"}], "pagination": {}})
        return httpx.Response(200, json={"data": [{"id": "a"}], "pagination": {"nextCursor": "c2"}})

    with _runpod(handler) as api:
        assert [p["id"] for p in api.list_pods()] == ["a", "b"]
    assert seen[0].url.path == "/v2/pods"


def test_runpod_create_falls_through_capacity_errors() -> None:
    tried = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        tried.append(body["gpu"]["id"])
        if body["gpu"]["id"] == "H200":
            return httpx.Response(400, json={"detail": "no capacity"})
        return httpx.Response(201, json={"id": "pod1", "status": "PROVISIONING"})

    with _runpod(handler) as api:
        pod = api.create_pod_first_available(
            {"name": "x", "image": "i", "gpu": {"count": 1}}, ["H200", "H100"]
        )
    assert pod["id"] == "pod1" and tried == ["H200", "H100"]


def test_runpod_stops_on_balance_error_and_hides_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"detail": "insufficient balance"})

    with _runpod(handler) as api, pytest.raises(RunPodError) as info:
        api.create_pod_first_available({"name": "x", "image": "i"}, ["H200", "H100"])
    assert info.value.status == 402 and SECRET not in str(info.value)


def test_runpod_exec_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/pods/p1/exec"
        assert json.loads(request.content) == {"command": ["nvidia-smi", "-L"], "timeoutSeconds": 5}
        return httpx.Response(
            200, json={"stdout": "GPU 0", "stderr": "", "exitCode": 0, "timedOut": False}
        )

    with _runpod(handler) as api:
        assert api.exec("p1", ["nvidia-smi", "-L"], timeout_seconds=5)["stdout"] == "GPU 0"


def test_runpod_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="RUNPOD_API_KEY"):
        RunPod()


def test_purge_batches_and_hides_token() -> None:
    batches = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/client/v4/zones/zone1/purge_cache"
        assert request.headers["Authorization"] == f"Bearer {SECRET}"
        batches.append(json.loads(request.content)["files"])
        return httpx.Response(200, json={"success": True, "errors": []})

    urls = [f"https://models.example.com/x/{i}" for i in range(65)]
    n = purge.purge_urls(
        urls, token=SECRET, zone_id="zone1", transport=httpx.MockTransport(handler)
    )
    assert n == 65 and [len(b) for b in batches] == [30, 30, 5]

    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={"success": False, "errors": [{"code": 10000, "message": "Authentication error"}]},
        )

    with pytest.raises(purge.PurgeError) as info:
        purge.purge_urls(
            urls[:1], token=SECRET, zone_id="zone1", transport=httpx.MockTransport(failing)
        )
    assert "10000" in str(info.value) and SECRET not in str(info.value)


def test_purge_needs_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(purge.TOKEN_ENV, raising=False)
    monkeypatch.delenv(purge.ZONE_ENV, raising=False)
    with pytest.raises(purge.PurgeError, match="CLOUDFLARE_API_TOKEN"):
        purge.purge_urls(["https://a.example/x"])


def test_mirror_index_urls() -> None:
    assert purge.mirror_index_urls("org/repo", "abc", base="https://m/models/hf") == [
        "https://m/models/hf/org/repo/refs/main",
        "https://m/models/hf/org/repo/abc/_manifest.json",
    ]
