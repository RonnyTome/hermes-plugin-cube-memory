"""Stdlib HTTP client for the Cube Memory Gateway API.

Zero third-party dependencies. Never logs or exposes API keys in error messages.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

DEFAULT_BASE_URL = "https://cubememory.com.br/gateway"
DEFAULT_USER_AGENT = "Hermes-CubeMemory/1.0.1"


class CubeMemoryError(RuntimeError):
    """Sanitized API error raised by CubeMemoryClient (never contains secrets)."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP redirects so Authorization headers are never forwarded."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Optional[urllib.request.Request]:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) refused by CubeMemoryClient",
            headers,
            fp,
        )


class CubeMemoryClient:
    """Thin HTTPS client for Cube Memory `/v1/memory` endpoints."""

    def __init__(
        self,
        api_key: str,
        project_id: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 12.0,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        self._api_key = api_key.strip()
        self._project_id = project_id.strip()
        self._base_url = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
        self._timeout = float(timeout)
        self._user_agent = user_agent
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "X-Project-Id": self._project_id,
            "User-Agent": self._user_agent,
            "Accept": "application/json",
        }
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        payload: Optional[dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        url = f"{self._base_url}{path}"
        data: Optional[bytes] = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(json_body=data is not None),
            method=method,
        )
        try:
            with self._opener.open(req, timeout=timeout or self._timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            code = exc.code
            if 300 <= code < 400:
                raise CubeMemoryError(
                    f"Cube Memory gateway returned an unexpected HTTP redirect ({code}); redirects are disabled.",
                    status_code=code,
                ) from None
            if code == 401:
                raise CubeMemoryError(
                    "Authentication failed (401). Check CUBE_MEMORY_API_KEY and CUBE_MEMORY_PROJECT_ID.",
                    status_code=401,
                ) from None
            if code == 402:
                raise CubeMemoryError(
                    "Plan quota reached or billing required (402). Check your Cube Memory plan.",
                    status_code=402,
                ) from None
            if code == 404:
                raise CubeMemoryError(
                    "Requested memory or endpoint was not found (404).",
                    status_code=404,
                ) from None
            raise CubeMemoryError(
                f"Cube Memory gateway returned HTTP {code}.",
                status_code=code,
            ) from None
        except urllib.error.URLError as exc:
            raise CubeMemoryError(f"Network error contacting Cube Memory gateway: {exc.reason}") from None
        except TimeoutError:
            raise CubeMemoryError("Timed out contacting Cube Memory gateway.") from None
        except json.JSONDecodeError:
            raise CubeMemoryError("Invalid JSON response from Cube Memory gateway.") from None

    def search_memory(
        self,
        query: str,
        top_k: int = 6,
        min_score: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "top_k": max(1, min(int(top_k), 25)),
        }
        if min_score is not None:
            payload["min_score"] = float(min_score)
        return self._request("POST", "/v1/memory/search", payload=payload, timeout=timeout)

    def store_memory(
        self,
        text: str,
        layer: str = "long-term",
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        valid_layers = {"short-term", "mid-term", "long-term"}
        chosen_layer = layer if layer in valid_layers else "long-term"
        payload: dict[str, Any] = {
            "text": text,
            "layer": chosen_layer,
        }
        if metadata:
            payload["metadata"] = metadata
        return self._request("POST", "/v1/memory", payload=payload)

    def get_memory(self, memory_id: str) -> dict[str, Any]:
        safe_id = urllib.parse.quote(memory_id.strip(), safe="")
        return self._request("GET", f"/v1/memory/{safe_id}")

    def list_memories(self, limit: int = 20, offset: int = 0) -> Any:
        qs = urllib.parse.urlencode({
            "limit": max(1, min(int(limit), 100)),
            "offset": max(0, int(offset)),
        })
        return self._request("GET", f"/v1/memory?{qs}")
