"""Configuration package for picture-enhancer.

Public API::

    from picture_enhancer.config import Settings, get_settings

    s = get_settings()
    print(s.analyzer_provider)   # "ollama"
    print(s.openai.model)        # "gpt-4o-mini"
    print(s.geo.confidence_threshold)  # 80

Environment variable convention (``PA_`` prefix, ``__`` for nesting)::

    PA_ANALYZER_PROVIDER=openai
    PA_OPENAI__MODEL=gpt-4o
    PA_GEO__CONFIDENCE_THRESHOLD=70
    PA_METADATA__LANGUAGE=nl
"""

from __future__ import annotations

from .settings import (
    EnhancementConfig,
    GeoConfig,
    MetadataConfig,
    OllamaConfig,
    OpenAIConfig,
    OutputConfig,
    PipelineConfig,
    PromptConfig,
    ReportConfig,
    Settings,
    SlideRestorationConfig,
    StepConfig,
    WebConfig,
)

__all__ = [
    "Settings",
    "get_settings",
    "OpenAIConfig",
    "OllamaConfig",
    "GeoConfig",
    "MetadataConfig",
    "EnhancementConfig",
    "SlideRestorationConfig",
    "OutputConfig",
    "WebConfig",
    "ReportConfig",
    "PromptConfig",
    "StepConfig",
    "PipelineConfig",
]

_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the singleton Settings instance, creating it on first call."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Reset the singleton — intended for tests only."""
    global _settings
    _settings = None
