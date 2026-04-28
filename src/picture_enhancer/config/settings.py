"""Layered configuration using Pydantic Settings.

Configuration priority (highest wins):
    1. Environment variables   (PA_OPENAI__MODEL=gpt-4o)
    2. .env file               (loaded from cwd or project root)
    3. config.yaml             (optional — cwd or ~/.config/picture-enhancer/)
    4. Defaults                (from defaults.py)

Environment variable naming:
    - Top-level:  PA_ANALYZER_PROVIDER=ollama
    - Nested:     PA_OPENAI__MODEL=gpt-4o-mini  (double underscore = nesting)
    - PA_GEO__CONFIDENCE_THRESHOLD=70
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from . import defaults as d

# ── Nested config models ──────────────────────────────────────────────────────


class OpenAIConfig(BaseModel):
    """OpenAI API configuration."""

    api_key: SecretStr = Field(default=SecretStr(""), description="OpenAI API key")
    model: str = Field(default=d.DEFAULT_OPENAI_MODEL, description="Vision model name")
    max_tokens: int = Field(default=d.DEFAULT_MAX_TOKENS, ge=1, le=16384)
    detail: str = Field(default=d.DEFAULT_DETAIL_LEVEL, pattern="^(auto|low|high)$")


class OllamaConfig(BaseModel):
    """Ollama API configuration."""

    model: str = Field(default=d.DEFAULT_OLLAMA_MODEL, description="Vision model name")
    host: str = Field(default=d.DEFAULT_OLLAMA_HOST, description="Ollama host URL")
    timeout: int = Field(default=d.DEFAULT_OLLAMA_TIMEOUT, ge=10, le=3600)
    num_ctx: int = Field(default=d.DEFAULT_OLLAMA_NUM_CTX, ge=512)
    keep_alive: int = Field(
        default=d.DEFAULT_OLLAMA_KEEP_ALIVE,
        ge=0,
        description="Seconds to keep model loaded after each request (0 = unload immediately)",
    )
    unload_after_batch: bool = Field(
        default=d.DEFAULT_OLLAMA_UNLOAD_AFTER_BATCH,
        description="Explicitly unload model when all pipeline steps are done",
    )


class GeoConfig(BaseModel):
    """Geocoding configuration."""

    provider: str = Field(default=d.DEFAULT_GEO_PROVIDER)
    cache_path: Path = Field(default=Path(d.DEFAULT_GEO_CACHE_PATH))
    cache_enabled: bool = True
    confidence_threshold: int = Field(default=d.DEFAULT_GEO_CONFIDENCE_THRESHOLD, ge=0, le=100)
    user_agent: str = Field(default=d.DEFAULT_GEO_USER_AGENT)
    timeout_seconds: int = Field(default=d.DEFAULT_GEO_TIMEOUT, ge=1, le=60)
    max_results: int = Field(default=d.DEFAULT_GEO_MAX_RESULTS, ge=1)


class MetadataConfig(BaseModel):
    """Metadata writing configuration."""

    language: str = Field(default=d.DEFAULT_METADATA_LANGUAGE, min_length=2, max_length=5)
    write_exif: bool = d.DEFAULT_WRITE_EXIF
    write_xmp: bool = d.DEFAULT_WRITE_XMP
    write_gps: bool = d.DEFAULT_WRITE_GPS
    jpeg_quality: int = Field(default=d.DEFAULT_JPEG_QUALITY, ge=1, le=100)
    description_max_length: int = Field(default=d.DEFAULT_DESCRIPTION_MAX_LENGTH, ge=100)


class EnhancementConfig(BaseModel):
    """AI-guided image enhancement configuration."""

    enabled: bool = True
    jpeg_quality: int = Field(default=d.DEFAULT_JPEG_QUALITY, ge=1, le=100)
    color_temperature_baseline: int = Field(
        default=d.DEFAULT_COLOR_TEMP_BASELINE,
        ge=d.DEFAULT_KELVIN_RANGE[0],
        le=d.DEFAULT_KELVIN_RANGE[1],
    )


class SlideRestorationConfig(BaseModel):
    """Slide/dia restoration configuration."""

    enabled: bool = True
    profiles_dir: Path | None = Field(default=None, description="Dir for custom YAML profiles")
    auto_detect: bool = True
    confidence_threshold: int = Field(
        default=d.DEFAULT_PROFILE_CONFIDENCE_THRESHOLD, ge=0, le=100
    )
    jpeg_quality: int = Field(default=d.DEFAULT_JPEG_QUALITY, ge=1, le=100)
    denoise_radius: float = Field(default=d.DEFAULT_DENOISE_RADIUS, ge=0.0, le=5.0)


class OutputConfig(BaseModel):
    """Output file and directory configuration."""

    directory: Path = Field(default=Path(d.DEFAULT_OUTPUT_DIR))
    relative_to_input: bool = d.DEFAULT_OUTPUT_RELATIVE_TO_INPUT
    sibling_dir: str = Field(default=d.DEFAULT_OUTPUT_SIBLING_DIR)
    temp_directory: Path = Field(default=Path(d.DEFAULT_TEMP_DIR))
    naming_pattern: str = Field(default=d.DEFAULT_NAMING_PATTERN)
    enhanced_pattern: str = Field(default=d.DEFAULT_ENHANCED_PATTERN)
    restored_pattern: str = Field(default=d.DEFAULT_RESTORED_PATTERN)
    thumbnails_dir: str = Field(default=d.DEFAULT_THUMBNAILS_DIR)
    thumbnail_size: int = Field(default=d.DEFAULT_THUMBNAIL_SIZE, ge=16, le=1024)
    thumbnail_quality: int = Field(default=d.DEFAULT_THUMBNAIL_QUALITY, ge=1, le=100)
    cleanup_temp: bool = d.DEFAULT_CLEANUP_TEMP


class WebConfig(BaseModel):
    """Description editor web UI configuration."""

    host: str = Field(default=d.DEFAULT_WEB_HOST)
    port: int = Field(default=d.DEFAULT_WEB_PORT, ge=1, le=65535)
    debug: bool = d.DEFAULT_WEB_DEBUG
    thumbnail_size: int = Field(default=d.DEFAULT_WEB_THUMBNAIL_SIZE, ge=16, le=2048)
    thumbnail_format: str = Field(
        default=d.DEFAULT_WEB_THUMBNAIL_FORMAT, pattern="^(PNG|JPEG|WEBP)$"
    )
    photos_dir: Path = Field(default=Path(d.DEFAULT_WEB_PHOTOS_DIR))


class ReportConfig(BaseModel):
    """Report generation configuration."""

    format: str = Field(default=d.DEFAULT_REPORT_FORMAT, pattern="^(markdown|html)$")
    template: str = Field(default=d.DEFAULT_REPORT_TEMPLATE)
    include_thumbnails: bool = d.DEFAULT_REPORT_INCLUDE_THUMBNAILS
    thumbnail_max_size: int = Field(default=d.DEFAULT_REPORT_THUMBNAIL_MAX_SIZE, ge=16, le=2048)
    base64_thumbnails: bool = d.DEFAULT_REPORT_BASE64_THUMBNAILS
    report_filename: str = Field(default=d.DEFAULT_REPORT_FILENAME)
    gallery_filename: str = Field(default=d.DEFAULT_GALLERY_FILENAME)


class PromptConfig(BaseModel):
    """Controls which sections the AI analysis prompt includes."""

    detect_slide_profiles: bool = d.DEFAULT_DETECT_SLIDE_PROFILES
    recommend_enhancements: bool = d.DEFAULT_RECOMMEND_ENHANCEMENTS
    detect_location: bool = d.DEFAULT_DETECT_LOCATION
    detect_people: bool = d.DEFAULT_DETECT_PEOPLE
    detect_era: bool = d.DEFAULT_DETECT_ERA
    custom_instructions: str | None = Field(
        default=None, description="Extra instructions appended to the analysis prompt"
    )


class StepConfig(BaseModel):
    """Per-step model/provider overrides.

    Omitting a field means the step inherits from the matching global
    provider config (``openai`` or ``ollama``).
    """

    enabled: bool = True
    provider: str | None = None       # "openai" | "ollama"
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=16384)
    prompt_template: str | None = None


class PipelineConfig(BaseModel):
    """Pipeline execution and per-step configuration."""

    mode: str = Field(default=d.DEFAULT_PIPELINE_MODE, pattern="^(single|stepped)$")
    batch_size: int = Field(default=d.DEFAULT_BATCH_SIZE, ge=1)
    metadata: StepConfig = Field(default_factory=StepConfig)
    location: StepConfig = Field(default_factory=StepConfig)
    enhancement: StepConfig = Field(default_factory=StepConfig)
    slide_profiles: StepConfig = Field(default_factory=StepConfig)


# ── YAML settings source ──────────────────────────────────────────────────────


class _YamlSettingsSource(PydanticBaseSettingsSource):
    """Optional config.yaml support — silently skipped if PyYAML is absent."""

    def get_field_value(self, field: Any, field_name: str) -> Any:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        try:
            import yaml
        except ImportError:
            return {}

        for candidate in (
            Path.cwd() / "config.yaml",
            Path.home() / ".config" / "picture-enhancer" / "config.yaml",
        ):
            if candidate.is_file():
                try:
                    data = yaml.safe_load(candidate.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return data
                except Exception:
                    pass
        return {}


# ── Root Settings class ───────────────────────────────────────────────────────


class Settings(BaseSettings):
    """Root configuration — aggregates all sub-configs.

    Environment variables use ``PA_`` prefix and ``__`` for nesting::

        PA_ANALYZER_PROVIDER=ollama
        PA_OPENAI__MODEL=gpt-4o
        PA_GEO__CONFIDENCE_THRESHOLD=70
        PA_METADATA__LANGUAGE=nl
    """

    model_config = SettingsConfigDict(
        env_prefix="PA_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _YamlSettingsSource(settings_cls),
        )

    # Sub-configurations
    analyzer_provider: str = Field(
        default=d.DEFAULT_ANALYZER_PROVIDER, pattern="^(openai|ollama)$"
    )
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    geo: GeoConfig = Field(default_factory=GeoConfig)
    metadata: MetadataConfig = Field(default_factory=MetadataConfig)
    enhancement: EnhancementConfig = Field(default_factory=EnhancementConfig)
    slide_restoration: SlideRestorationConfig = Field(default_factory=SlideRestorationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    prompt: PromptConfig = Field(default_factory=PromptConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
