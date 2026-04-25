"""Tests for analyzers/openai_analyzer.py."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from picture_enhancer.analyzers.openai_analyzer import OpenAIAnalyzer
from picture_enhancer.analyzers.prompt_builder import PromptBuilder
from picture_enhancer.core.models import AnalysisContext, AnalysisResult, ImageData


def _make_client(response_json: dict | None = None) -> MagicMock:
    """Return a mock openai.OpenAI client that returns a given JSON dict."""
    if response_json is None:
        response_json = {"metadata": {"scene_type": "forest"}}

    content = json.dumps(response_json)
    msg = MagicMock()
    msg.content = content

    choice = MagicMock()
    choice.message = msg

    usage = MagicMock()
    usage.prompt_tokens = 100
    usage.completion_tokens = 200

    completion = MagicMock()
    completion.choices = [choice]
    completion.usage = usage

    client = MagicMock()
    client.chat.completions.create.return_value = completion
    return client


def _image(tmp_path: Path) -> ImageData:
    p = tmp_path / "img.jpg"
    p.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)  # minimal JPEG header
    return ImageData(path=p, mime_type="image/jpeg")


class TestOpenAIAnalyzerAnalyze:
    def test_returns_analysis_result(self, tmp_path):
        analyzer = OpenAIAnalyzer(client=_make_client())
        ctx = AnalysisContext(language="en")
        result = analyzer.analyze(_image(tmp_path), ctx)
        assert isinstance(result, AnalysisResult)

    def test_calls_client_with_model(self, tmp_path):
        client = _make_client()
        analyzer = OpenAIAnalyzer(client=client, model="gpt-4o")
        ctx = AnalysisContext()
        analyzer.analyze(_image(tmp_path), ctx)

        _, kwargs = client.chat.completions.create.call_args
        assert kwargs["model"] == "gpt-4o"

    def test_sends_max_tokens(self, tmp_path):
        client = _make_client()
        analyzer = OpenAIAnalyzer(client=client, max_tokens=512)
        analyzer.analyze(_image(tmp_path), AnalysisContext())

        _, kwargs = client.chat.completions.create.call_args
        assert kwargs["max_tokens"] == 512

    def test_populates_title_from_scene_type(self, tmp_path):
        client = _make_client({"metadata": {"scene_type": "snowy mountain"}})
        analyzer = OpenAIAnalyzer(client=client)
        result = analyzer.analyze(_image(tmp_path), AnalysisContext())
        assert result.title == "snowy mountain"

    def test_records_last_call_stats(self, tmp_path):
        analyzer = OpenAIAnalyzer(client=_make_client())
        analyzer.analyze(_image(tmp_path), AnalysisContext())
        assert analyzer._last_call_stats["prompt_tokens"] == 100
        assert analyzer._last_call_stats["output_tokens"] == 200

    def test_encodes_base64_when_absent(self, tmp_path):
        """analyze() should read and encode the file when base64_data is empty."""
        client = _make_client()
        analyzer = OpenAIAnalyzer(client=client)
        image = _image(tmp_path)
        assert not image.base64_data  # no pre-encoded data
        analyzer.analyze(image, AnalysisContext())
        # The API was called — encoding happened without error
        client.chat.completions.create.assert_called_once()

    def test_uses_preencoded_base64_when_present(self, tmp_path):
        """_ensure_base64 should return the same object when base64_data is set."""
        analyzer = OpenAIAnalyzer(client=_make_client())
        p = tmp_path / "img.jpg"
        p.write_bytes(b"data")
        image = ImageData(path=p, mime_type="image/jpeg", base64_data="already_encoded")
        result = analyzer._ensure_base64(image)
        assert result is image  # no copy, no file I/O


class TestOpenAIAnalyzerAnalyzeSection:
    def test_passes_sections_to_prompt_builder(self, tmp_path):
        builder = MagicMock(spec=PromptBuilder)
        builder.build_user_prompt.return_value = "PROMPT"
        builder.build_system_message.return_value = "SYSTEM"

        client = _make_client()
        analyzer = OpenAIAnalyzer(client=client, prompt_builder=builder)
        analyzer.analyze_section(_image(tmp_path), AnalysisContext(), sections=["metadata"])

        builder.build_user_prompt.assert_called_once()
        _, kwargs = builder.build_user_prompt.call_args
        assert kwargs["sections"] == ["metadata"]

    def test_returns_analysis_result(self, tmp_path):
        analyzer = OpenAIAnalyzer(client=_make_client())
        result = analyzer.analyze_section(_image(tmp_path), AnalysisContext(), ["metadata"])
        assert isinstance(result, AnalysisResult)
