"""Tests for config.Settings and sub-config models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from picture_enhancer.config import (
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
    get_settings,
    reset_settings,
)
from picture_enhancer.config import defaults as d

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _reset_settings_singleton():
    """Reset the Settings singleton before every test."""
    reset_settings()
    yield
    reset_settings()


# ── Defaults ──────────────────────────────────────────────────────────────────


def test_settings_defaults():
    s = Settings()
    assert s.analyzer_provider == d.DEFAULT_ANALYZER_PROVIDER
    assert s.openai.model == d.DEFAULT_OPENAI_MODEL
    assert s.ollama.model == d.DEFAULT_OLLAMA_MODEL
    assert s.ollama.host == d.DEFAULT_OLLAMA_HOST
    assert s.geo.confidence_threshold == d.DEFAULT_GEO_CONFIDENCE_THRESHOLD
    assert s.metadata.language == d.DEFAULT_METADATA_LANGUAGE
    assert s.metadata.jpeg_quality == d.DEFAULT_JPEG_QUALITY
    assert s.enhancement.enabled is True
    assert s.web.port == d.DEFAULT_WEB_PORT
    assert s.report.format == d.DEFAULT_REPORT_FORMAT
    assert s.pipeline.mode == d.DEFAULT_PIPELINE_MODE
    assert s.pipeline.batch_size == d.DEFAULT_BATCH_SIZE


def test_sub_config_defaults():
    assert GeoConfig().confidence_threshold == 80
    assert GeoConfig().cache_enabled is True
    assert MetadataConfig().write_exif is True
    assert MetadataConfig().write_xmp is True
    assert MetadataConfig().write_gps is True
    assert OllamaConfig().timeout == d.DEFAULT_OLLAMA_TIMEOUT
    assert OpenAIConfig().detail == "auto"
    assert SlideRestorationConfig().auto_detect is True
    assert OutputConfig().cleanup_temp is True
    assert WebConfig().thumbnail_format == "JPEG"
    assert ReportConfig().include_thumbnails is True
    assert PromptConfig().detect_slide_profiles is True
    assert PromptConfig().detect_era is True
    assert StepConfig().enabled is True
    assert StepConfig().provider is None


# ── Environment variable overrides ────────────────────────────────────────────


def test_env_override_top_level(monkeypatch):
    monkeypatch.setenv("PA_ANALYZER_PROVIDER", "openai")
    s = Settings()
    assert s.analyzer_provider == "openai"


def test_env_override_nested_openai(monkeypatch):
    monkeypatch.setenv("PA_OPENAI__MODEL", "gpt-4o")
    s = Settings()
    assert s.openai.model == "gpt-4o"


def test_env_override_nested_geo(monkeypatch):
    monkeypatch.setenv("PA_GEO__CONFIDENCE_THRESHOLD", "55")
    s = Settings()
    assert s.geo.confidence_threshold == 55


def test_env_override_nested_metadata_language(monkeypatch):
    monkeypatch.setenv("PA_METADATA__LANGUAGE", "nl")
    s = Settings()
    assert s.metadata.language == "nl"


def test_env_override_web_port(monkeypatch):
    monkeypatch.setenv("PA_WEB__PORT", "8080")
    s = Settings()
    assert s.web.port == 8080


def test_env_override_pipeline_batch_size(monkeypatch):
    monkeypatch.setenv("PA_PIPELINE__BATCH_SIZE", "10")
    s = Settings()
    assert s.pipeline.batch_size == 10


# ── Validation ────────────────────────────────────────────────────────────────


def test_analyzer_provider_invalid():
    with pytest.raises(ValidationError):
        Settings(analyzer_provider="anthropic")


def test_web_config_port_bounds():
    with pytest.raises(ValidationError):
        WebConfig(port=0)
    with pytest.raises(ValidationError):
        WebConfig(port=99999)


def test_geo_config_confidence_bounds():
    with pytest.raises(ValidationError):
        GeoConfig(confidence_threshold=-1)
    with pytest.raises(ValidationError):
        GeoConfig(confidence_threshold=101)


def test_metadata_jpeg_quality_bounds():
    with pytest.raises(ValidationError):
        MetadataConfig(jpeg_quality=0)
    with pytest.raises(ValidationError):
        MetadataConfig(jpeg_quality=101)


def test_openai_detail_invalid():
    with pytest.raises(ValidationError):
        OpenAIConfig(detail="ultra")


def test_report_format_invalid():
    with pytest.raises(ValidationError):
        ReportConfig(format="pdf")


def test_pipeline_mode_invalid():
    with pytest.raises(ValidationError):
        PipelineConfig(mode="parallel")


def test_slide_restoration_denoise_radius_bounds():
    with pytest.raises(ValidationError):
        SlideRestorationConfig(denoise_radius=-0.1)
    with pytest.raises(ValidationError):
        SlideRestorationConfig(denoise_radius=5.1)


# ── Singleton ─────────────────────────────────────────────────────────────────


def test_get_settings_returns_singleton():
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2


def test_reset_settings_clears_singleton():
    s1 = get_settings()
    reset_settings()
    s2 = get_settings()
    assert s1 is not s2


# ── Nested path fields ────────────────────────────────────────────────────────


def test_output_directory_is_path():
    from pathlib import Path

    s = Settings()
    assert isinstance(s.output.directory, Path)


def test_geo_cache_path_is_path():
    from pathlib import Path

    s = Settings()
    assert isinstance(s.geo.cache_path, Path)


# ── StepConfig optional overrides ────────────────────────────────────────────


def test_step_config_with_overrides():
    step = StepConfig(enabled=True, provider="openai", model="gpt-4o", max_tokens=512)
    assert step.provider == "openai"
    assert step.model == "gpt-4o"
    assert step.max_tokens == 512


def test_step_config_max_tokens_bounds():
    with pytest.raises(ValidationError):
        StepConfig(max_tokens=0)
    with pytest.raises(ValidationError):
        StepConfig(max_tokens=99999)
