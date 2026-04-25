"""Prompt construction for AI image analysis.

``PromptBuilder`` is the single place that turns an ``AnalysisContext`` into
the text strings sent to a vision model.  It delegates template loading to
``PromptLoader`` and handles:

- Language resolution (``context.language`` → ``PromptLoader`` kwarg)
- Section selection (full prompt vs. focused single-section prompt)
- Description-text injection (appending description.txt context to the prompt)
- System-message generation (language + role instructions)
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from ..config.defaults import DEFAULT_METADATA_LANGUAGE, LANGUAGE_NAMES
from ..data.prompt_loader import PromptLoader

if TYPE_CHECKING:
    from ..core.models import AnalysisContext

logger = logging.getLogger(__name__)


class PromptBuilder:
    """Builds user and system prompts for vision model API calls.

    Args:
        loader: A ``PromptLoader`` instance.  If *None*, a default instance
            (pointing to the package's built-in templates) is created.
    """

    def __init__(self, loader: PromptLoader | None = None) -> None:
        self._loader = loader or PromptLoader()

    # ── Public API ─────────────────────────────────────────────────────────────

    def build_user_prompt(
        self,
        context: AnalysisContext,
        sections: list[str] | None = None,
    ) -> str:
        """Return the user-turn prompt for a vision model call.

        Args:
            context: Current pipeline analysis context (language, description
                text, etc.).
            sections: Restrict to these template sections.  *None* = full
                analysis prompt.

        Returns:
            Combined prompt string, with description context appended when
            ``context.description_text`` is set.
        """
        lang = context.language or DEFAULT_METADATA_LANGUAGE
        prompt = self._loader.combined(sections=sections, language=lang)
        if context.description_text:
            prompt = self._inject_description(prompt, context.description_text, lang)
        return prompt

    def build_system_message(self, context: AnalysisContext) -> str:
        """Return the system message that sets the model's language and role.

        Args:
            context: Current pipeline analysis context.

        Returns:
            A system message string.
        """
        lang = context.language or DEFAULT_METADATA_LANGUAGE
        lang_name = LANGUAGE_NAMES.get(lang, lang)
        return (
            f"You are an image analysis assistant. "
            f"All user-facing metadata fields (objects, persons, weather, mood, scene type, "
            f"location setting, activity, photography style, composition quality) MUST be "
            f"written in {lang_name} ({lang}). "
            "Technical enhancement fields (lighting_quality, color_analysis, sharpness_clarity, "
            "contrast_level, composition_issues, recommended_enhancements, overall_priority) "
            "MUST remain in English. "
            "Location field values (country, region, city_or_area) should use the local language "
            "name as given in the description context when provided. "
            "ALWAYS write every string value in full. NEVER abbreviate, truncate, or end any "
            "value with '…', '...', or '-'."
        )

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _inject_description(prompt: str, description_text: str, lang: str) -> str:
        """Append description.txt context to the analysis prompt.

        Fields that often cause models to copy text verbatim instead of
        performing visual analysis (people, activity, notes) are stripped
        from the description before appending.
        """
        lang_name = LANGUAGE_NAMES.get(lang, lang)

        # Strip lines that lead to copy-paste hallucination
        cleaned = re.sub(
            r"(?im)^(people|personen|notes|opmerkingen|activiteit|activity)\s*:.*\n?",
            "",
            description_text,
        ).strip()

        return (
            prompt
            + f"\n\n=== CONTEXT FROM DESCRIPTION.TXT ===\n"
            f"Use this context as follows:\n"
            f"- GROUND TRUTH (use exactly as given): Location (city, region, country) and Date.\n"
            f"- VISUAL CONFIRMATION REQUIRED: Activity, Weather, Mood — only include if\n"
            f"  you can confirm it. If the image contradicts the description, trust the image.\n"
            f"- OBJECTS: list ONLY objects physically visible in the image.\n"
            f"- PERSONS: describe ONLY people physically visible in the image.\n"
            f"- SCENE TYPE: determine from visual evidence only.\n"
            f"This text is written in {lang_name} ({lang}):\n"
            f"{cleaned}\n"
        )
