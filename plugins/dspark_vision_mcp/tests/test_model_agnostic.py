"""Tests for ds4f-vision MCP: model-agnostic resolution + consistent ports.

Run from the plugin dir (deps come from pyproject + pytest via uv):
    uv run --with pytest pytest tests/ -q
"""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dspark_vision_mcp import server


def _reset_cache():
    server._model_cache.clear()


# ---------------------------------------------------------------------------
# Model-agnostic resolution vs a fake sidecar /v1/models
# ---------------------------------------------------------------------------


class _FakeSidecar:
    """In-process HTTP sidecar stub: serves /v1/models and /v1/chat/completions."""

    def __init__(self, model_ids: list[str]):
        self.model_ids = model_ids
        self.served_model = None
        httpd = HTTPServer(("127.0.0.1", 0), self._HandlerFactory())
        self.port = httpd.server_address[1]
        self._httpd = httpd
        self._thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _HandlerFactory(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 (http.server API)
                if self.path.startswith("/v1/models"):
                    body = json.dumps(
                        {"object": "list", "data": [{"id": m} for m in owner.model_ids]}
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                owner.served_model = payload["model"]
                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }
                        ]
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):  # noqa: D102
                pass

        return Handler

    def close(self):
        self._httpd.shutdown()
        self._thread.join(timeout=2)
        self._httpd.server_close()


@pytest.fixture
def sidecar_2b():
    """Sidecar serving qwen3-vl-2b only (the current deployment shape)."""
    s = _FakeSidecar(["qwen3-vl-2b"])
    yield s
    s.close()


@pytest.fixture
def sidecar_other():
    """Sidecar serving a model the preferred default does NOT match."""
    s = _FakeSidecar(["some-other-vl-model"])
    yield s
    s.close()


def test_default_base_url_is_18889_not_8889(monkeypatch):
    """Regression: the plugin must default to the current sidecar port."""
    _reset_cache()
    for k in ("DSPARK_VL_BASE_URL", "DSPARK_VL_MODEL"):
        monkeypatch.delenv(k, raising=False)
    base, model, _ = server._cfg()
    assert base == "http://127.0.0.1:18889"
    assert model == "qwen3-vl-2b"


def test_cfg_honors_env_override(monkeypatch):
    monkeypatch.setenv("DSPARK_VL_BASE_URL", "http://127.0.0.1:99999")
    monkeypatch.setenv("DSPARK_VL_MODEL", "custom-vl")
    base, model, _ = server._cfg()
    assert base == "http://127.0.0.1:99999"
    assert model == "custom-vl"


def test_resolve_uses_preferred_when_present(sidecar_2b):
    _reset_cache()
    got = server._resolve_model(sidecar_2b.base, "qwen3-vl-2b")
    assert got == "qwen3-vl-2b"


def test_resolve_falls_back_to_any_served_model(sidecar_other):
    """Preferred (2b) absent -> must pick the first model the sidecar serves."""
    _reset_cache()
    got = server._resolve_model(sidecar_other.base, "qwen3-vl-2b")
    assert got == "some-other-vl-model"


def test_resolve_no_models_raises():
    s = _FakeSidecar([])
    _reset_cache()
    try:
        with pytest.raises(server.VisionToolError):
            server._resolve_model(s.base, "qwen3-vl-2b")
    finally:
        s.close()


def test_resolve_is_cached_within_ttl(sidecar_other):
    """Second call within TTL should not re-hit /v1/models (use cache)."""
    _reset_cache()
    server._resolve_model(sidecar_other.base, "qwen3-vl-2b")
    sidecar_other.model_ids = ["changed-model"]
    got = server._resolve_model(sidecar_other.base, "qwen3-vl-2b")
    assert got == "some-other-vl-model"  # still the cached id, not re-queried


def test_sidecar_chat_posts_resolved_model(sidecar_other, monkeypatch):
    """_sidecar_chat must send the *resolved* (fallback) model to the sidecar."""
    _reset_cache()
    monkeypatch.setenv("DSPARK_VL_BASE_URL", sidecar_other.base)
    monkeypatch.setenv("DSPARK_VL_MODEL", "qwen3-vl-2b")
    text = server._sidecar_chat([{"type": "text", "text": "hello"}])
    assert text == "ok"
    # preferred 2b not served -> sidecar should have received the fallback
    assert sidecar_other.served_model == "some-other-vl-model"
