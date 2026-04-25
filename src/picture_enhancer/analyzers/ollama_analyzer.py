"""Ollama Vision analyzer implementation.

Implements the ``Analyzer`` protocol using locally-hosted Ollama models
(e.g. ``llama3.2-vision:11b``) to return structured ``AnalysisResult``
instances.

Design:
    - Receives an ``ollama.Client`` via constructor injection — never reads
      environment variables or instantiates its own client.
    - ``keep_alive`` is forwarded per-request to control how long the model
      stays in VRAM between requests.
    - OOM retry: up to ``_OOM_RETRIES`` attempts when Ollama reports system
      memory pressure, with a configurable backoff delay.
    - After the API call the raw ``messages`` list and ``response`` object are
      deleted immediately to release the base64 image bytes.
    - When ``unload_after_use=True`` the model is explicitly evicted from RAM
      via ``core.memory.unload_ollama_model`` after each ``analyze()`` call.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import ollama

from ..config.defaults import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_KEEP_ALIVE,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_NUM_CTX,
)
from ..core.models import AnalysisContext, AnalysisResult, ImageData
from . import response_parser as rp
from .prompt_builder import PromptBuilder

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_OOM_RETRIES = 3
_OOM_WAIT_SECONDS = 30


class OllamaAnalyzer:
    """Analyzes images using a local Ollama vision model.

    Satisfies the ``Analyzer`` protocol::

        client = ollama.Client(host="http://127.0.0.1:11434", timeout=1200)
        analyzer = OllamaAnalyzer(client=client, model="llama3.2-vision:11b")
        result = analyzer.analyze(image_data, context)

    Args:
        client:          Pre-configured ``ollama.Client`` instance.
        model:           Model name as shown by ``ollama list``.
        max_tokens:      ``num_predict`` passed to Ollama options.
        num_ctx:         Context window size in tokens (``num_ctx`` option).
        keep_alive:      Seconds to keep model in memory after this request.
                         ``0`` = unload immediately; ``-1`` = keep forever.
        unload_after_use: When *True* the model is explicitly unloaded via the
                         Ollama management API after every ``analyze()`` call.
                         Requires *ollama_host* to be set correctly.
        ollama_host:     Base URL of the Ollama daemon.  Only used when
                         *unload_after_use* is *True*.
        prompt_builder:  ``PromptBuilder`` instance.  A default is created when
                         omitted.
    """

    def __init__(
        self,
        client: ollama.Client,
        model: str = DEFAULT_OLLAMA_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        num_ctx: int = DEFAULT_OLLAMA_NUM_CTX,
        keep_alive: int = DEFAULT_OLLAMA_KEEP_ALIVE,
        unload_after_use: bool = False,
        ollama_host: str = DEFAULT_OLLAMA_HOST,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self._client = client
        self.model = model
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.unload_after_use = unload_after_use
        self.ollama_host = ollama_host
        self._builder = prompt_builder or PromptBuilder()
        self._last_call_stats: dict = {}

    # ── Analyzer Protocol ──────────────────────────────────────────────────────

    def analyze(self, image: ImageData, context: AnalysisContext) -> AnalysisResult:
        """Analyze an image and return a structured ``AnalysisResult``.

        After the API call:
        1. The ``messages`` list (which holds the base64 image bytes) is
           deleted immediately.
        2. If ``unload_after_use=True``, ``unload_ollama_model()`` is called.

        Args:
            image:   Image data.  Base64 is encoded on-demand when absent.
            context: Language, description text, and other pipeline context.

        Returns:
            A fully populated ``AnalysisResult``.
        """
        image = self._ensure_base64(image)
        raw_text = self._call_api(image, context)
        raw_dict = rp.parse_json_response(raw_text)
        result = rp.to_analysis_result(raw_dict, image, self.model)
        if self.unload_after_use:
            self._unload()
        return result

    def analyze_section(
        self,
        image: ImageData,
        context: AnalysisContext,
        sections: list[str],
    ) -> AnalysisResult:
        """Analyze an image using only the specified prompt sections.

        In addition to the section-focused prompt, location values mentioned
        in ``context.description_text`` are enforced as ground-truth after
        parsing (overriding model output which may be hallucinated).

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
        if context.description_text and "location" in sections:
            raw_dict = rp.enforce_location_from_description(
                raw_dict, context.description_text
            )
        result = rp.to_analysis_result(raw_dict, image, self.model)
        if self.unload_after_use:
            self._unload()
        return result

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
        system_msg = self._builder.build_system_message(context)
        user_msg = self._builder.build_user_prompt(context, sections=sections)

        options: dict[str, Any] = {
            "num_predict": self.max_tokens,
            "num_ctx": self.num_ctx,
            "repeat_penalty": 1.3,
        }

        messages = [
            {"role": "system", "content": system_msg},
            {
                "role": "user",
                "content": user_msg,
                "images": [image.base64_data],
            },
        ]

        response = self._call_with_oom_retry(messages, options)
        del messages  # release base64 image bytes immediately

        text = self._extract_text(response)
        self._record_stats(response)
        del response

        logger.debug(
            "Ollama %s: prompt=%s output=%s tokens",
            self.model,
            self._last_call_stats.get("prompt_tokens"),
            self._last_call_stats.get("output_tokens"),
        )
        return text

    def _call_with_oom_retry(
        self,
        messages: list[dict],
        options: dict[str, Any],
    ) -> Any:
        """Call ollama.Client.chat with OOM retry logic."""
        for attempt in range(1, _OOM_RETRIES + 1):
            try:
                return self._client.chat(
                    model=self.model,
                    format="json",
                    options=options,
                    keep_alive=self.keep_alive,
                    messages=messages,
                )
            except ollama.ResponseError as exc:
                if "system memory" in str(exc).lower() and attempt < _OOM_RETRIES:
                    logger.warning(
                        "Ollama OOM (attempt %d/%d): %s — retrying in %ds",
                        attempt, _OOM_RETRIES, exc, _OOM_WAIT_SECONDS,
                    )
                    time.sleep(_OOM_WAIT_SECONDS)
                else:
                    raise
        raise RuntimeError("unreachable")  # pragma: no cover

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Extract the message content from an ollama response object."""
        if hasattr(response, "message") and hasattr(response.message, "content"):
            return response.message.content or ""
        if isinstance(response, dict):
            msg = response.get("message", {})
            if isinstance(msg, dict):
                return msg.get("content", "")
        return ""

    def _record_stats(self, response: Any) -> None:
        self._last_call_stats = {
            "prompt_tokens": getattr(response, "prompt_eval_count", None),
            "output_tokens": getattr(response, "eval_count", None),
            "eval_duration_ns": getattr(response, "eval_duration", None),
        }

    def _unload(self) -> None:
        from ..core.memory import unload_ollama_model
        unload_ollama_model(self.ollama_host, self.model)
