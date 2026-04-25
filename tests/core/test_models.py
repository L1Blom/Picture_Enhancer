"""Tests for core/models.py — constructing, validating and copying Pydantic models."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from picture_enhancer.core.models import (
    AnalysisContext,
    AnalysisResult,
    ColorBalance,
    EnhancementAction,
    EraInfo,
    GeoLocation,
    ImageData,
    LocationInfo,
    PipelineContext,
    ProcessingResult,
    SlideProfile,
    SlideProfileName,
)

# ── GeoLocation ───────────────────────────────────────────────────────────────

class TestGeoLocation:
    def test_as_tuple(self):
        loc = GeoLocation(latitude=51.5, longitude=4.3)
        assert loc.as_tuple == (51.5, 4.3)

    def test_latitude_bounds(self):
        with pytest.raises(ValidationError):
            GeoLocation(latitude=91.0, longitude=0.0)

    def test_longitude_bounds(self):
        with pytest.raises(ValidationError):
            GeoLocation(latitude=0.0, longitude=181.0)

    def test_frozen(self):
        loc = GeoLocation(latitude=0.0, longitude=0.0)
        with pytest.raises(ValidationError):
            loc.latitude = 10.0  # type: ignore[misc]


# ── LocationInfo ──────────────────────────────────────────────────────────────

class TestLocationInfo:
    def test_defaults(self):
        info = LocationInfo(location_name="Oostkapelle, Nederland")
        assert info.confidence == 0
        assert info.source == "ai"
        assert info.coordinates is None

    def test_with_coordinates(self):
        geo = GeoLocation(latitude=51.5, longitude=3.5)
        info = LocationInfo(location_name="Zeeland", coordinates=geo, confidence=85)
        assert info.coordinates.as_tuple == (51.5, 3.5)
        assert info.confidence == 85


# ── SlideProfile ──────────────────────────────────────────────────────────────

class TestSlideProfile:
    def test_defaults(self):
        p = SlideProfile(name="faded")
        assert p.saturation == 1.0
        assert p.color_balance.red == 1.0
        assert p.denoise is False

    def test_color_balance_bounds(self):
        with pytest.raises(ValidationError):
            ColorBalance(red=4.0)  # > 3.0

    def test_profile_name_enum(self):
        assert SlideProfileName.FADED.value == "faded"
        assert SlideProfileName.AUTO.value == "auto"


# ── EraInfo ───────────────────────────────────────────────────────────────────

class TestEraInfo:
    def test_defaults(self):
        era = EraInfo()
        assert era.confidence == 0
        assert era.estimated_year is None

    def test_year_bounds(self):
        with pytest.raises(ValidationError):
            EraInfo(estimated_year=1700)


# ── AnalysisResult ────────────────────────────────────────────────────────────

class TestAnalysisResult:
    def test_empty_defaults(self):
        r = AnalysisResult()
        assert r.description == ""
        assert r.keywords == []
        assert r.enhancement_recommendations == []
        assert r.slide_profile is None

    def test_with_location(self):
        geo = GeoLocation(latitude=51.5, longitude=3.5)
        loc = LocationInfo(location_name="Test", coordinates=geo, confidence=90)
        r = AnalysisResult(location=loc)
        assert r.location.confidence == 90

    def test_model_copy(self):
        r = AnalysisResult(title="Original")
        r2 = r.model_copy(update={"title": "Updated"})
        assert r.title == "Original"
        assert r2.title == "Updated"


# ── AnalysisContext ───────────────────────────────────────────────────────────

class TestAnalysisContext:
    def test_defaults(self):
        ctx = AnalysisContext()
        assert ctx.language == "en"
        assert ctx.detect_location is True
        assert ctx.detect_slide_profiles is True


# ── ImageData ─────────────────────────────────────────────────────────────────

class TestImageData:
    def test_basic(self):
        img = ImageData(path=Path("photo.jpg"), mime_type="image/jpeg")
        assert img.mime_type == "image/jpeg"
        assert img.base64_data is None


# ── PipelineContext ───────────────────────────────────────────────────────────

class TestPipelineContext:
    def test_defaults(self, tmp_path):
        ctx = PipelineContext(image_path=tmp_path / "img.jpg", output_dir=tmp_path)
        assert ctx.analysis is None
        assert ctx.metadata_written is False
        assert ctx.errors == []
        assert ctx.analysis_context.language == "en"

    def test_append_error(self, tmp_path):
        ctx = PipelineContext(image_path=tmp_path / "img.jpg", output_dir=tmp_path)
        ctx.errors.append("something failed")
        assert len(ctx.errors) == 1


# ── ProcessingResult ──────────────────────────────────────────────────────────

class TestProcessingResult:
    def test_success_defaults(self, tmp_path):
        r = ProcessingResult(source_path=tmp_path / "img.jpg")
        assert r.success is True
        assert r.error is None

    def test_failure(self, tmp_path):
        r = ProcessingResult(source_path=tmp_path / "img.jpg", success=False, error="boom")
        assert r.success is False
        assert r.error == "boom"


# ── EnhancementAction enum ────────────────────────────────────────────────────

class TestEnhancementAction:
    def test_values(self):
        assert EnhancementAction.BRIGHTNESS.value == "brightness"
        assert EnhancementAction.NO_ENHANCEMENTS.value == "no_enhancements"
