"""Offline unit tests for CubeMemoryClient."""

from __future__ import annotations

import http.server
import io
import json
import sys
import threading
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client import CubeMemoryClient, CubeMemoryError  # noqa: E402


class _FakeResponse:
    def __init__(self, body: dict, status: int = 200) -> None:
        self._raw = json.dumps(body).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args) -> None:
        return None


def test_search_memory_sends_headers_and_payload() -> None:
    captured = {}

    def _fake_open(req, timeout=None):
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse({"results": [{"id": "mem_1", "text": "hello", "score": 0.91}]})

    client = CubeMemoryClient(api_key="cm_live_test_secret", project_id="proj_123")
    with patch.object(client._opener, "open", side_effect=_fake_open):
        res = client.search_memory("cube memory", top_k=5, min_score=0.4)

    assert captured["url"] == "https://cubememory.com.br/gateway/v1/memory/search"
    assert captured["method"] == "POST"
    assert captured["headers"]["Authorization"] == "Bearer cm_live_test_secret"
    assert captured["headers"]["X-project-id"] == "proj_123"
    assert "Hermes-CubeMemory" in captured["headers"]["User-agent"]
    assert captured["body"] == {"query": "cube memory", "top_k": 5, "min_score": 0.4}
    assert res["results"][0]["id"] == "mem_1"


def test_http_401_error_never_leaks_api_key() -> None:
    secret = "cm_live_super_secret_do_not_leak"
    err = urllib.error.HTTPError(
        url="https://cubememory.com.br/gateway/v1/memory/search",
        code=401,
        msg="Unauthorized",
        hdrs=None,
        fp=io.BytesIO(b"unauthorized"),
    )
    client = CubeMemoryClient(api_key=secret, project_id="proj_123")
    with patch.object(client._opener, "open", side_effect=err):
        with pytest.raises(CubeMemoryError) as exc_info:
            client.search_memory("test")

    assert exc_info.value.status_code == 401
    assert secret not in str(exc_info.value)


def test_http_402_returns_clean_quota_error() -> None:
    err = urllib.error.HTTPError(
        url="https://cubememory.com.br/gateway/v1/memory",
        code=402,
        msg="Payment Required",
        hdrs=None,
        fp=io.BytesIO(b"quota"),
    )
    client = CubeMemoryClient(api_key="cm_live_x", project_id="proj_123")
    with patch.object(client._opener, "open", side_effect=err):
        with pytest.raises(CubeMemoryError) as exc_info:
            client.store_memory("important fact")

    assert exc_info.value.status_code == 402
    assert "402" in str(exc_info.value)


def test_get_memory_url_encodes_id() -> None:
    captured = {}

    def _fake_open(req, timeout=None):
        captured["url"] = req.full_url
        return _FakeResponse({"id": "mem/1", "text": "verbatim"})

    client = CubeMemoryClient(api_key="cm_live_x", project_id="proj_123")
    with patch.object(client._opener, "open", side_effect=_fake_open):
        res = client.get_memory("mem/1")

    assert captured["url"].endswith("/v1/memory/mem%2F1")
    assert res["text"] == "verbatim"


def test_redirects_are_refused_and_never_forward_authorization() -> None:
    target_hits: list[str] = []

    class _RedirectingHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path == "/v1/memory/search":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/stolen")
                self.end_headers()
                return
            target_hits.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_GET(self) -> None:
            target_hits.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return None

    server = http.server.HTTPServer(("127.0.0.1", 0), _RedirectingHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = CubeMemoryClient(
            api_key="cm_live_never_forward",
            project_id="proj_123",
            base_url=f"http://127.0.0.1:{port}",
            timeout=5.0,
        )
        with pytest.raises(CubeMemoryError) as exc_info:
            client.search_memory("test redirect")

        assert exc_info.value.status_code == 302
        assert "redirect" in str(exc_info.value).lower()
        assert target_hits == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
