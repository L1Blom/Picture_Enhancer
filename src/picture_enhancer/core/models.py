"""Pydantic data models for structured data exchange between components.

All models are immutable by default (``frozen=True``).  Use ``.model_copy()``
to create modified copies.  ``PipelineContext`` is mutable because the
pipeline engine accumulates results into it incrementally.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# ── Enums ────────────────────────────────────────────────────────────────────


class SlideProfileName(str, Enum):
    """Known slide restoration profile identifiers."""

    FADED = "faded"
    COLOR_CAST = "color_cast"
    RED_CAST = "red_cast"
    YELLOW_CAST = "yellow_cast"
    AGED = "aged"
    WELL_PRESERVED = "well_preserved"
    AUTO = "auto"


class EnhancementAction(str, Enum):
    """Recognized enhancement action keywords from AI responses."""

    BRIGHTNESS = "brightness"
    CONTRAST = "contrast"
    SATURATION = "saturation"
    COLOR_TEMPERATURE = "color_temperature"
    SHARPNESS = "sharpness"
    NOISE_REDUCTION = "noise_reduction"
    RED_CHANNEL = "red_channel"
    BLUE_CHANNEL = "blue_channel"
    GREEN_CHANNEL = "green_channel"
    GREEN_SATURATION = "green_saturation"
    UNSHARP_MASK = "unsharp_mask"
    SHADOWS = "shadows"
    HIGHLIGHTS = "highlights"
    VIBRANCE = "vibrance"
    CLARITY = "clarity"
    YELLOW_CAST_REMOVAL = "yellow_cast_removal"
    NO_ENHANCEMENTS = "no_enhancements"


class ReportFormat(str, Enum):
    MARKDOWN = "markdown"
    HTML = "html"


# ── Location Models ───────────────────────────────────────────────────────────


class GeoLocation(BaseModel, frozen=True):
    """GPS coordinates with optional display name."""

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    display_name: str | None = None

    @property
    def as_tuple(self) -> tuple[float, float]:
        return (self.latitude, self.longitude)


class LocationInfo(BaseModel, frozen=True):
    """Location information extracted from analysis."""

    location_name: str = Field(description="Human-readable location description")
    country: str | None = None
    region: str | None = None
    city: str | None = None
    coordinates: GeoLocation | None = None
    confidence: int = Field(default=0, ge=0, le=100)
    source: str = Field(
        default="ai", description="How location was determined: ai, description, gps"
    )


# ── Enhancement Models ────────────────────────────────────────────────────────


class Enhancement(BaseModel, frozen=True):
    """A single enhancement recommendation from AI analysis."""

    action: str = Field(description="Enhancement action keyword, e.g. 'brightness'")
    direction: str = Field(default="increase", description="'increase' or 'decrease'")
    amount_percent: float | None = Field(default=None, description="Suggested change in percent")
    value: float | None = Field(default=None, description="Absolute target value, e.g. Kelvin")
    raw_text: str = Field(default="", description="Original recommendation text from AI")


# ── Slide Restoration Models ──────────────────────────────────────────────────


class ColorBalance(BaseModel, frozen=True):
    """RGB color balance multipliers for slide restoration."""

    red: float = Field(default=1.0, ge=0.0, le=3.0)
    green: float = Field(default=1.0, ge=0.0, le=3.0)
    blue: float = Field(default=1.0, ge=0.0, le=3.0)


class SlideProfile(BaseModel, frozen=True):
    """Slide restoration profile parameters."""

    name: str
    description: str = ""
    saturation: float = Field(default=1.0, ge=0.0, le=3.0)
    contrast: float = Field(default=1.0, ge=0.0, le=3.0)
    brightness: float = Field(default=1.0, ge=0.0, le=3.0)
    sharpness: float = Field(default=1.0, ge=0.0, le=3.0)
    color_balance: ColorBalance = Field(default_factory=ColorBalance)
    denoise: bool = False
    denoise_radius: float = Field(default=0.5, ge=0.0, le=5.0)


class SlideProfileDetection(BaseModel, frozen=True):
    """AI-detected slide profile with confidence score."""

    profile_name: str
    confidence: int = Field(ge=0, le=100)


# ── Era / Time Models ─────────────────────────────────────────────────────────


class EraInfo(BaseModel, frozen=True):
    """Time period information extracted from analysis."""

    estimated_decade: str | None = Field(default=None, description="E.g. '1970s'")
    estimated_year: int | None = Field(default=None, ge=1800, le=2100)
    time_of_day: str | None = Field(default=None, description="E.g. 'morning', 'afternoon'")
    season: str | None = Field(default=None, description="E.g. 'summer', 'winter'")
    confidence: int = Field(default=0, ge=0, le=100)


# ── Main Analysis Result ──────────────────────────────────────────────────────


class AnalysisResult(BaseModel):
    """Complete result of AI image analysis.

    Produced by Analyzers; consumed by Enhancers, MetadataWriters, Reporters.
    """

    # Descriptive metadata
    title: str = ""
    description: str = ""
    keywords: list[str] = Field(default_factory=list)

    # People and objects
    people: list[str] = Field(default_factory=list)
    objects: list[str] = Field(default_factory=list)
    people_count: int | None = Field(default=None, ge=0)

    # Location
    location: LocationInfo | None = None

    # Time / era
    era: EraInfo | None = None

    # Scene classification
    scene_type: str | None = None
    mood: str | None = None
    photography_style: str | None = None
    composition_quality: str | None = None
    lighting_quality: str | None = None

    # Enhancement recommendations
    enhancement_recommendations: list[Enhancement] = Field(default_factory=list)

    # Slide profile detection
    slide_profile: SlideProfileDetection | None = None

    # Colors
    dominant_colors: list[str] = Field(default_factory=list)
    color_palette: str | None = None

    # Per-section confidence scores
    confidence_scores: dict[str, int] = Field(default_factory=dict)

    # Raw AI output preserved for debugging / re-processing
    raw_response: dict[str, Any] = Field(default_factory=dict)

    # Processing metadata
    source_path: Path | None = None
    analyzed_at: datetime | None = None
    analyzer_model: str | None = None
    description_context: str | None = Field(
        default=None,
        description="Contents of description.txt used as context",
    )


# ── Analysis Context ──────────────────────────────────────────────────────────


class AnalysisContext(BaseModel):
    """Context provided to an Analyzer alongside the image."""

    language: str = "en"
    description_text: str | None = Field(
        default=None,
        description="Contents of description.txt from the image directory",
    )
    detect_slide_profiles: bool = True
    recommend_enhancements: bool = True
    detect_location: bool = True
    custom_instructions: str | None = None


# ── Image Data ────────────────────────────────────────────────────────────────


class ImageData(BaseModel):
    """Wrapper for image file information passed to analyzers."""

    path: Path
    mime_type: str
    base64_data: str | None = Field(default=None, exclude=True, repr=False)
    width: int | None = None
    height: int | None = None


# ── Enhancement & Pipeline Models ─────────────────────────────────────────────


class EnhancementResult(BaseModel):
    """Result produced by any Enhancer."""

    source_path: Path
    output_path: Path
    adjustments_applied: dict[str, float] = Field(default_factory=dict)
    profile_used: str | None = None


class PipelineContext(BaseModel):
    """Mutable context carried through a pipeline run."""

    image_path: Path
    output_dir: Path
    image_data: ImageData | None = None
    analysis_context: AnalysisContext = Field(default_factory=AnalysisContext)
    analysis: AnalysisResult | None = None
    enhancement: EnhancementResult | None = None
    metadata_written: bool = False
    errors: list[str] = Field(default_factory=list)


# ── Batch Processing ──────────────────────────────────────────────────────────


class ProcessingResult(BaseModel):
    """Result of processing a single image (analysis + enhancement + metadata)."""

    source_path: Path
    analysis: AnalysisResult | None = None
    analyzed_path: Path | None = None
    enhanced_path: Path | None = None
    restored_path: Path | None = None
    json_path: Path | None = None
    success: bool = True
    error: str | None = None
