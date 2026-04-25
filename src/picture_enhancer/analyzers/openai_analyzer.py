"""OpenAI Vision API analyzer implementation.

Implements the ``Analyzer`` protocol using OpenAI's vision-capable models
(``gpt-4o``, ``gpt-4o-mini``, etc.) to return structured ``AnalysisResult``
instances.

Design:
    - Receives an ``openai.OpenAI`` client via constructor injection — never
      reads environment variables or instantiates its own client.
    - All prompt construction is delegated to ``PromptBuilder``.
    - All response parsing is delegated to ``response_parser``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from openai import OpenAI

from ..config.defaults import DEFAULT_MAX_TOKENS, DEFAULT_OPENAI_MODEL
from ..core.models import AnalysisContext, AnalysisResult, ImageData
from . import response_parser as rp
from .prompt_builder import PromptBuilder

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class OpenAIAnalyzer:
    """Analyzes images using the OpenAI Vision API.

    Satisfies the ``Analyzer`` protocol::

        client = openai.OpenAI(api_key="sk-...")
        analyzer = OpenAIAnalyzer(client=client)
        result = analyzer.analyze(image_data, context)

    Args:
        client:       Pre-configured ``openai.OpenAI`` instance.
        model:        Vision model name (e.g. ``"gpt-4o-mini"``).
        max_tokens:   Maximum response token count.
        prompt_builder: ``PromptBuilder`` instance.  A default is created when
                      omitted.
    """

    def __init__(
        self,
        client: OpenAI,
        model: str = DEFAULT_OPENAI_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self._client = client
        self.model = model
        self.max_tokens = max_tokens
        self._builder = prompt_builder or PromptBuilder()
        self._last_call_stats: dict = {}

    # ── Analyzer Protocol ──────────────────────────────────────────────────────

    def analyze(self, image: ImageData, context: AnalysisContext) -> AnalysisResult:
        """Analyze an image and return a structured ``AnalysisResult``.

        Args:
            image:   Image data.  Base64 is encoded on-demand when absent.
            context: Language, description text, and other pipeline context.

        Returns:
            A fully populated ``AnalysisResult``.
        """
        image = self._ensure_base64(image)
        raw_text = self._call_api(image, context)
        raw_dict = rp.parse_json_response(raw_text)
        return rp.to_analysis_result(raw_dict, image, self.model)

    def analyze_section(
        self,
        image: ImageData,
        context: AnalysisContext,
        sections: list[str],
    ) -> AnalysisResult:
        """Analyze an image using only the specified prompt sections.

        Used by pipeline steps that need focused prompts (e.g. metadata only,
        or location only) instead of the full monolithic analysis.

        Args:
            image:    Image data.
            context:  Analysis context.
            sections: Template section names, e.g. ``["metadata"]``.

        Returns:
            ``AnalysisResult`` populated from those sections.
        """
        image = self._ensure_base64(image)
        raw_text = self._call_api(image, context, sections=sections)
        raw_dict = rp.parse_json_response(raw_text)
        return rp.to_analysis_result(raw_dict, image, self.model)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _ensure_base64(self, image: ImageData) -> ImageData:
        if image.base64_data:
            return image
        import base64
        with image.path.open("rb") as fh:
            b64 = base64.b64encode(fh.read()).decode("utf-8")
        return image.model_copy(update={"base64_data": b64})

    def _call_api(
        self,
        image: ImageData,
        context: AnalysisContext,
        sections: list[str] | None = None,
    ) -> str:
        import time as _time

        system_msg = self._builder.build_system_message(context)
        user_msg = self._builder.build_user_prompt(context, sections=sections)

        t0 = _time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system_msg},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_msg},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{image.mime_type};base64,{image.base64_data}",
                            },
                        },
                    ],
                },
            ],
        )
        elapsed_ns = int((_time.perf_counter() - t0) * 1e9)

        usage = response.usage
        self._last_call_stats = {
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "output_tokens": usage.completion_tokens if usage else None,
            "eval_duration_ns": elapsed_ns,
        }

        text = response.choices[0].message.content or ""
        logger.debug(
            "OpenAI %s: %d prompt / %d output tokens in %.1fs",
            self.model,
            self._last_call_stats.get("prompt_tokens") or 0,
            self._last_call_stats.get("output_tokens") or 0,
            elapsed_ns / 1e9,
        )
        return text
