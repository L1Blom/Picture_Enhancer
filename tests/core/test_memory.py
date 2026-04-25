"""Tests for core/memory.py — Ollama unload, image-data release, GC helper."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import httpx

from picture_enhancer.core.memory import force_gc, release_image_data, unload_ollama_model
from picture_enhancer.core.models import ImageData, PipelineContext

# ── unload_ollama_model ────────────────────────────────────────────────────────


class TestUnloadOllamaModel:
    def test_returns_true_on_successful_unload(self, respx_mock):
        respx_mock.post("http://localhost:11434/api/generate").mock(
            return_value=httpx.Response(200, json={"done_reason": "unload", "done": True})
        )
        result = unload_ollama_model("http://localhost:11434", "llama3.2-vision:11b")
        assert result is True

    def test_returns_true_when_model_not_loaded(self, respx_mock):
        respx_mock.post("http://localhost:11434/api/generate").mock(
            return_value=httpx.Response(404)
        )
        result = unload_ollama_model("http://localhost:11434", "llama3.2-vision:11b")
        assert result is True

    def test_returns_false_on_http_error(self, respx_mock):
        respx_mock.post("http://localhost:11434/api/generate").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        result = unload_ollama_model("http://localhost:11434", "llama3.2-vision:11b")
        assert result is False

    def test_returns_false_on_unexpected_response(self, respx_mock):
        respx_mock.post("http://localhost:11434/api/generate").mock(
            return_value=httpx.Response(200, json={"done": False, "done_reason": "other"})
        )
        result = unload_ollama_model("http://localhost:11434", "llama3.2-vision:11b")
        assert result is False

    def test_strips_trailing_slash_from_host(self, respx_mock):
        respx_mock.post("http://localhost:11434/api/generate").mock(
            return_value=httpx.Response(200, json={"done_reason": "unload", "done": True})
        )
        # Should not raise even with trailing slash
        result = unload_ollama_model("http://localhost:11434/", "some-model")
        assert result is True

    def test_sends_keep_alive_zero(self, respx_mock):
        captured: list[dict] = []

        def capture_request(request):
            import json
            captured.append(json.loads(request.content))
            return httpx.Response(200, json={"done_reason": "unload", "done": True})

        respx_mock.post("http://localhost:11434/api/generate").mock(side_effect=capture_request)
        unload_ollama_model("http://localhost:11434", "my-model")
        assert captured[0]["keep_alive"] == 0
        assert captured[0]["model"] == "my-model"


# ── release_image_data ─────────────────────────────────────────────────────────


class TestReleaseImageData:
    def _make_ctx(self, tmp_path: Path, base64_data: str = "abc123") -> PipelineContext:
        return PipelineContext(
            image_path=tmp_path / "img.jpg",
            output_dir=tmp_path,
            image_data=ImageData(
                path=tmp_path / "img.jpg",
                mime_type="image/jpeg",
                base64_data=base64_data,
            ),
        )

    def test_clears_base64_data(self, tmp_path):
        ctx = self._make_ctx(tmp_path)
        result = release_image_data(ctx)
        assert result.image_data is not None
        assert result.image_data.base64_data == ""

    def test_returns_same_ctx(self, tmp_path):
        ctx = self._make_ctx(tmp_path)
        result = release_image_data(ctx)
        assert result is ctx

    def test_noop_when_no_image_data(self, tmp_path):
        ctx = PipelineContext(image_path=tmp_path / "img.jpg", output_dir=tmp_path)
        result = release_image_data(ctx)
        assert result.image_data is None

    def test_noop_when_base64_already_empty(self, tmp_path):
        ctx = self._make_ctx(tmp_path, base64_data="")
        result = release_image_data(ctx)
        assert result.image_data is not None
        assert result.image_data.base64_data == ""


# ── force_gc ───────────────────────────────────────────────────────────────────


class TestForceGc:
    def test_runs_without_error(self):
        force_gc()  # should not raise

    def test_calls_gc_collect(self):
        with patch("picture_enhancer.core.memory.gc.collect", return_value=0) as mock_collect:
            force_gc()
            mock_collect.assert_called_once()
