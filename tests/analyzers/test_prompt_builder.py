"""Tests for analyzers/prompt_builder.py."""

from __future__ import annotations

from unittest.mock import MagicMock

from picture_enhancer.analyzers.prompt_builder import PromptBuilder
from picture_enhancer.core.models import AnalysisContext


class TestBuildUserPrompt:
    def test_calls_combined_with_language(self):
        loader = MagicMock()
        loader.combined.return_value = "PROMPT"
        builder = PromptBuilder(loader=loader)

        ctx = AnalysisContext(language="nl")
        result = builder.build_user_prompt(ctx)

        loader.combined.assert_called_once_with(sections=None, language="nl")
        assert result == "PROMPT"

    def test_uses_default_language_when_none(self):
        loader = MagicMock()
        loader.combined.return_value = "PROMPT"
        builder = PromptBuilder(loader=loader)

        ctx = AnalysisContext()  # no language set
        builder.build_user_prompt(ctx)

        _, kwargs = loader.combined.call_args
        assert kwargs["language"] == "en"

    def test_passes_sections(self):
        loader = MagicMock()
        loader.combined.return_value = "PROMPT"
        builder = PromptBuilder(loader=loader)

        ctx = AnalysisContext(language="en")
        builder.build_user_prompt(ctx, sections=["metadata"])

        loader.combined.assert_called_once_with(sections=["metadata"], language="en")

    def test_injects_description_when_present(self):
        loader = MagicMock()
        loader.combined.return_value = "BASE"
        builder = PromptBuilder(loader=loader)

        ctx = AnalysisContext(description_text="Location: Amsterdam\nDate: 1975")
        result = builder.build_user_prompt(ctx)

        assert "CONTEXT FROM DESCRIPTION.TXT" in result
        assert "Amsterdam" in result

    def test_description_strips_people_lines(self):
        loader = MagicMock()
        loader.combined.return_value = "BASE"
        builder = PromptBuilder(loader=loader)

        ctx = AnalysisContext(description_text="People: Jan en Marie\nLocation: Utrecht")
        result = builder.build_user_prompt(ctx)

        # People line stripped, Location kept
        assert "Jan en Marie" not in result
        assert "Utrecht" in result

    def test_no_description_injection_when_absent(self):
        loader = MagicMock()
        loader.combined.return_value = "BASE"
        builder = PromptBuilder(loader=loader)

        ctx = AnalysisContext()
        result = builder.build_user_prompt(ctx)

        assert "CONTEXT FROM DESCRIPTION.TXT" not in result


class TestBuildSystemMessage:
    def test_contains_language_name(self):
        builder = PromptBuilder()
        ctx = AnalysisContext(language="nl")
        msg = builder.build_system_message(ctx)
        assert "Dutch" in msg

    def test_contains_english_for_default(self):
        builder = PromptBuilder()
        ctx = AnalysisContext()
        msg = builder.build_system_message(ctx)
        assert "English" in msg

    def test_instructs_metadata_in_language(self):
        builder = PromptBuilder()
        ctx = AnalysisContext(language="fr")
        msg = builder.build_system_message(ctx)
        assert "French" in msg
        assert "metadata" in msg.lower()

    def test_instructs_technical_in_english(self):
        builder = PromptBuilder()
        ctx = AnalysisContext(language="de")
        msg = builder.build_system_message(ctx)
        assert "English" in msg
