"""Tests for analyzers/ollama_analyzer.py."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from picture_enhancer.analyzers.ollama_analyzer import _OOM_RETRIES, OllamaAnalyzer
from picture_enhancer.core.models import AnalysisContext, AnalysisResult, ImageData


def _make_client(response_json: dict | None = None) -> MagicMock:
    """Return a mock ollama.Client that returns a given JSON dict."""
    if response_json is None:
        response_json = {"metadata": {"scene_type": "forest"}}

    content = json.dumps(response_json)

    message = MagicMock()
    message.content = content

    response = MagicMock()
    response.message = message
    response.prompt_eval_count = 50
    response.eval_count = 120
    response.eval_duration = 1_000_000_000

    client = MagicMock()
    client.chat.return_value = response
    return client


def _image(tmp_path: Path) -> ImageData:
    p = tmp_path / "img.jpg"
    p.write_bytes(b"\xff\xd8\xff" + b"\x00" * 10)
    return ImageData(path=p, mime_type="image/jpeg")


class TestOllamaAnalyzerAnalyze:
    def test_returns_analysis_result(self, tmp_path):
        analyzer = OllamaAnalyzer(client=_make_client())
        result = analyzer.analyze(_image(tmp_path), AnalysisContext())
        assert isinstance(result, AnalysisResult)

    def test_calls_client_chat_with_correct_model(self, tmp_path):
        client = _make_client()
        analyzer = OllamaAnalyzer(client=client, model="llava:7b")
        analyzer.analyze(_image(tmp_path), AnalysisContext())

        _, kwargs = client.chat.call_args
        assert kwargs["model"] == "llava:7b"

    def test_passes_keep_alive(self, tmp_path):
        client = _make_client()
        analyzer = OllamaAnalyzer(client=client, keep_alive=0)
        analyzer.analyze(_image(tmp_path), AnalysisContext())

        _, kwargs = client.chat.call_args
        assert kwargs["keep_alive"] == 0

    def test_requests_json_format(self, tmp_path):
        client = _make_client()
        analyzer = OllamaAnalyzer(client=client)
        analyzer.analyze(_image(tmp_path), AnalysisContext())

        _, kwargs = client.chat.call_args
        assert kwargs["format"] == "json"

    def test_records_last_call_stats(self, tmp_path):
        analyzer = OllamaAnalyzer(client=_make_client())
        analyzer.analyze(_image(tmp_path), AnalysisContext())
        assert analyzer._last_call_stats["prompt_tokens"] == 50
        assert analyzer._last_call_stats["output_tokens"] == 120

    def test_populates_title_from_scene_type(self, tmp_path):
        client = _make_client({"metadata": {"scene_type": "harbour"}})
        analyzer = OllamaAnalyzer(client=client)
        result = analyzer.analyze(_image(tmp_path), AnalysisContext())
        assert result.title == "harbour"

    def test_unload_not_called_by_default(self, tmp_path):
        analyzer = OllamaAnalyzer(client=_make_client(), unload_after_use=False)
        _patch = "picture_enhancer.analyzers.ollama_analyzer.OllamaAnalyzer._unload"
        with patch(_patch) as mock_unload:
            analyzer.analyze(_image(tmp_path), AnalysisContext())
            mock_unload.assert_not_called()

    def test_unload_called_when_enabled(self, tmp_path):
        analyzer = OllamaAnalyzer(
            client=_make_client(),
            unload_after_use=True,
            ollama_host="http://localhost:11434",
        )
        _patch = "picture_enhancer.analyzers.ollama_analyzer.OllamaAnalyzer._unload"
        with patch(_patch) as mock_unload:
            analyzer.analyze(_image(tmp_path), AnalysisContext())
            mock_unload.assert_called_once()


class TestOllamaAnalyzerOomRetry:
    def test_retries_on_oom_error(self, tmp_path):
        import ollama

        client = MagicMock()
        oom = ollama.ResponseError("system memory error")
        good = _make_client().chat.return_value

        # Fail twice, succeed on third attempt
        client.chat.side_effect = [oom, oom, good]

        analyzer = OllamaAnalyzer(client=client)
        with patch("picture_enhancer.analyzers.ollama_analyzer.time.sleep"):
            result = analyzer.analyze(_image(tmp_path), AnalysisContext())

        assert client.chat.call_count == 3
        assert isinstance(result, AnalysisResult)

    def test_raises_after_max_retries(self, tmp_path):
        import ollama

        client = MagicMock()
        oom = ollama.ResponseError("system memory error")
        client.chat.side_effect = [oom] * _OOM_RETRIES

        analyzer = OllamaAnalyzer(client=client)
        with (
            patch("picture_enhancer.analyzers.ollama_analyzer.time.sleep"),
            pytest.raises(ollama.ResponseError),
        ):
            analyzer.analyze(_image(tmp_path), AnalysisContext())

    def test_non_oom_error_raises_immediately(self, tmp_path):
        import ollama

        client = MagicMock()
        client.chat.side_effect = ollama.ResponseError("some other error")

        analyzer = OllamaAnalyzer(client=client)
        with pytest.raises(ollama.ResponseError):
            analyzer.analyze(_image(tmp_path), AnalysisContext())

        assert client.chat.call_count == 1


class TestOllamaAnalyzerAnalyzeSection:
    def test_returns_analysis_result(self, tmp_path):
        analyzer = OllamaAnalyzer(client=_make_client())
        result = analyzer.analyze_section(_image(tmp_path), AnalysisContext(), ["metadata"])
        assert isinstance(result, AnalysisResult)

    def test_enforces_location_from_description(self, tmp_path):
        """When sections include 'location', description.txt location overrides model output."""
        client = _make_client({
            "metadata": {},
            "location_detection": {"city_or_area": "wrong_city", "confidence": 20},
        })
        analyzer = OllamaAnalyzer(client=client)
        ctx = AnalysisContext(description_text="Location: Groningen, Groningen, Netherlands")
        result = analyzer.analyze_section(_image(tmp_path), ctx, ["location"])
        assert result.location is not None
        assert result.location.city == "Groningen"
        assert result.location.confidence == 100

    def test_skips_location_enforcement_for_non_location_sections(self, tmp_path):
        client = _make_client({
            "metadata": {},
            "location_detection": {"city_or_area": "kept", "confidence": 20},
        })
        analyzer = OllamaAnalyzer(client=client)
        ctx = AnalysisContext(description_text="Location: Override, Region, Country")
        result = analyzer.analyze_section(_image(tmp_path), ctx, ["metadata"])
        # location enforcement skipped — original model output preserved
        assert result.location is not None
        assert result.location.city == "kept"
