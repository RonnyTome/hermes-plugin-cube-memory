"""Offline contract tests for CubeMemoryProvider."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_plugin_module():
    spec = importlib.util.spec_from_file_location(
        "cube_memory_plugin_test",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


plugin_mod = _load_plugin_module()
CubeMemoryProvider = plugin_mod.CubeMemoryProvider


class _FakeClient:
    def __init__(self, api_key: str, project_id: str, base_url: str) -> None:
        self.api_key = api_key
        self.project_id = project_id
        self.base_url = base_url
        self.calls: list[tuple[str, Any]] = []

    def search_memory(self, query: str, top_k: int = 6, min_score=None, timeout=None):
        self.calls.append(("search", query, top_k, min_score))
        return {
            "results": [
                {"id": "mem_42", "text": "User prefers Brazilian Portuguese responses.", "score": 0.88}
            ]
        }

    def store_memory(self, text: str, layer: str = "long-term", metadata=None):
        self.calls.append(("store", text, layer, metadata))
        return {"status": "ok", "id": "mem_99"}

    def get_memory(self, memory_id: str):
        self.calls.append(("get", memory_id))
        return {"id": memory_id, "text": "Full verbatim record."}

    def list_memories(self, limit: int = 20, offset: int = 0):
        self.calls.append(("list", limit, offset))
        return {"memories": [{"id": "mem_42"}], "total": 1}


def test_unavailable_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUBE_MEMORY_API_KEY", raising=False)
    monkeypatch.delenv("CUBE_MEMORY_PROJECT_ID", raising=False)

    provider = CubeMemoryProvider(client_factory=_FakeClient)
    assert provider.name == "cube-memory"
    assert provider.is_available() is False
    assert "CUBE_MEMORY_API_KEY" in provider.unavailable_reason()
    assert "CUBE_MEMORY_PROJECT_ID" in provider.unavailable_reason()


def test_read_secret_propagates_unscoped_error_instead_of_env_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUBE_MEMORY_API_KEY", "cm_live_launch_profile_leak")

    def _fail_closed(key: str, default=None):
        raise RuntimeError(f"no profile bound for {key}")

    monkeypatch.setattr(plugin_mod, "get_secret", _fail_closed)

    provider = CubeMemoryProvider(client_factory=_FakeClient)
    with pytest.raises(RuntimeError, match="no profile bound"):
        provider.is_available()


def test_plugin_config_takes_precedence_and_ignores_raw_env_knobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUBE_MEMORY_API_KEY", "cm_live_test")
    monkeypatch.setenv("CUBE_MEMORY_PROJECT_ID", "proj_test")
    monkeypatch.setenv("CUBE_MEMORY_BASE_URL", "https://env.example.invalid")
    monkeypatch.setenv("CUBE_MEMORY_PREFETCH_TOP_K", "14")
    monkeypatch.setenv("CUBE_MEMORY_MIN_SCORE", "0.99")

    monkeypatch.setattr(
        plugin_mod,
        "_load_plugin_config",
        lambda: {
            "base_url": "https://config.example.com/gateway",
            "prefetch_top_k": 3,
            "min_score": 0.42,
        },
    )

    provider = CubeMemoryProvider(client_factory=_FakeClient)
    provider.initialize("sess_cfg")
    assert provider._client is not None
    assert provider._client.base_url == "https://config.example.com/gateway"
    assert provider._prefetch_top_k == 3
    assert provider._min_score == 0.42
    provider.shutdown()


def test_base_url_uses_get_secret_when_not_in_plugin_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scoped = {
        "CUBE_MEMORY_API_KEY": "cm_live_scoped",
        "CUBE_MEMORY_PROJECT_ID": "proj_scoped",
        "CUBE_MEMORY_BASE_URL": "https://scoped.example.com/gateway",
    }
    monkeypatch.setattr(plugin_mod, "get_secret", lambda k, default=None: scoped.get(k, default))
    monkeypatch.setattr(plugin_mod, "_load_plugin_config", lambda: {})

    provider = CubeMemoryProvider(client_factory=_FakeClient)
    provider.initialize("sess_scoped")
    assert provider._client is not None
    assert provider._client.base_url == "https://scoped.example.com/gateway"
    provider.shutdown()


def test_prefetch_skips_trivial_and_recalls_substantive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUBE_MEMORY_API_KEY", "cm_live_test")
    monkeypatch.setenv("CUBE_MEMORY_PROJECT_ID", "proj_test")

    provider = CubeMemoryProvider(client_factory=_FakeClient)
    assert provider.is_available() is True
    provider.initialize("sess_1")

    assert provider.prefetch("thanks!") == ""
    assert provider.recall_status() is None

    block = provider.prefetch("What language does the user prefer?", session_id="sess_1")
    assert "mem_42" in block
    assert "Brazilian Portuguese" in block
    status = provider.recall_status()
    assert status is not None
    assert status.provider_label == "Cube Memory"
    assert status.count == 1
    provider.shutdown()


def test_queue_prefetch_prunes_finished_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUBE_MEMORY_API_KEY", "cm_live_test")
    monkeypatch.setenv("CUBE_MEMORY_PROJECT_ID", "proj_test")

    provider = CubeMemoryProvider(client_factory=_FakeClient)
    provider.initialize("sess_prune")

    for i in range(6):
        provider.queue_prefetch(f"Substantive query number {i}", session_id="sess_prune")
        # Wait for the most recently spawned thread to finish before queueing the next turn.
        provider._prefetch_threads[-1].join(timeout=2.0)

    assert len(provider._prefetch_threads) == 1
    provider.shutdown()
    assert provider._prefetch_threads == []


def test_tool_schemas_match_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUBE_MEMORY_API_KEY", "cm_live_test")
    monkeypatch.setenv("CUBE_MEMORY_PROJECT_ID", "proj_test")

    provider = CubeMemoryProvider(client_factory=_FakeClient)
    provider.initialize("sess_2")

    names = [s["name"] for s in provider.get_tool_schemas()]
    assert names == [
        "cube_search_memory",
        "cube_store_memory",
        "cube_get_memory",
        "cube_list_memories",
    ]

    r_search = json.loads(provider.handle_tool_call("cube_search_memory", {"query": "test"}))
    assert r_search["results"][0]["id"] == "mem_42"

    r_store = json.loads(provider.handle_tool_call("cube_store_memory", {"text": "Decision A"}))
    assert r_store["id"] == "mem_99"

    r_get = json.loads(provider.handle_tool_call("cube_get_memory", {"memory_id": "mem_42"}))
    assert r_get["text"] == "Full verbatim record."

    r_list = json.loads(provider.handle_tool_call("cube_list_memories", {"limit": 5}))
    assert r_list["total"] == 1

    r_err = json.loads(provider.handle_tool_call("cube_search_memory", {"query": ""}))
    assert "error" in r_err
    provider.shutdown()


def test_register_hooks_into_context() -> None:
    registered = []

    class _FakeCtx:
        def register_memory_provider(self, prov) -> None:
            registered.append(prov)

    plugin_mod.register(_FakeCtx())
    assert len(registered) == 1
    assert registered[0].name == "cube-memory"
