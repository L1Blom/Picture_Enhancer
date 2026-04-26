"""Tests for enhancers/profile_restorer.py (SlideRestorer)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from picture_enhancer.core.models import (
    AnalysisResult,
    ColorBalance,
    EnhancementResult,
    PipelineContext,
    SlideProfile,
    SlideProfileDetection,
)
from picture_enhancer.enhancers.profile_restorer import SlideRestorer


def _make_profile(**kwargs) -> SlideProfile:
    defaults = {
        "name": "test",
        "description": "Test profile",
        "brightness": 1.1,
        "contrast": 1.2,
        "saturation": 1.3,
        "sharpness": 1.1,
        "color_balance": ColorBalance(),
        "denoise": False,
        "denoise_radius": 0.5,
    }
    defaults.update(kwargs)
    return SlideProfile(**defaults)


def _tiny_image() -> Image.Image:
    return Image.new("RGB", (4, 4), color=(120, 100, 80))


def _make_ctx(tmp_path: Path, profile_name: str | None = None) -> PipelineContext:
    src = tmp_path / "photo.jpg"
    _tiny_image().save(str(src), "JPEG")

    analysis = None
    if profile_name:
        analysis = AnalysisResult(
            slide_profile=SlideProfileDetection(
                profile_name=profile_name,
                confidence=90,
            )
        )

    return PipelineContext(
        image_path=src,
        output_dir=tmp_path / "out",
        analysis=analysis,
    )


# ── Unit tests ────────────────────────────────────────────────────────────────


class TestSlideRestorerAvailableProfiles:
    def test_has_builtin_profiles(self):
        restorer = SlideRestorer()
        assert len(restorer.available_profiles) > 0

    def test_custom_profiles_override(self):
        custom = {"myprofile": _make_profile(name="myprofile")}
        restorer = SlideRestorer(profiles=custom)
        assert restorer.available_profiles == ["myprofile"]

    def test_add_profile(self):
        restorer = SlideRestorer()
        profile = _make_profile(name="extra")
        restorer.add_profile("extra", profile)
        assert "extra" in restorer.available_profiles

    def test_get_profile_returns_none_for_unknown(self):
        restorer = SlideRestorer()
        assert restorer.get_profile("nonexistent") is None


class TestSlideRestorerRestore:
    def test_restore_returns_path(self, tmp_path):
        src = tmp_path / "slide.jpg"
        _tiny_image().save(str(src), "JPEG")
        profile = _make_profile(name="faded")
        restorer = SlideRestorer(profiles={"faded": profile})
        result = restorer.restore(src, "faded", tmp_path / "out.jpg")
        assert result == tmp_path / "out.jpg"
        assert (tmp_path / "out.jpg").exists()

    def test_restore_unknown_profile_falls_back_to_aged(self, tmp_path):
        src = tmp_path / "slide.jpg"
        _tiny_image().save(str(src), "JPEG")
        aged = _make_profile(name="aged")
        restorer = SlideRestorer(profiles={"aged": aged})
        result = restorer.restore(src, "nonexistent", tmp_path / "out.jpg")
        assert result is not None

    def test_restore_returns_none_on_bad_path(self):
        restorer = SlideRestorer()
        result = restorer.restore("/nonexistent/path.jpg", "aged")
        assert result is None

    def test_restore_creates_output_dir(self, tmp_path):
        src = tmp_path / "slide.jpg"
        _tiny_image().save(str(src), "JPEG")
        deep_out = tmp_path / "a" / "b" / "out.jpg"
        restorer = SlideRestorer()
        restorer.restore(src, "aged", deep_out)
        assert deep_out.exists()


class TestSlideRestorerAutoRestore:
    def test_auto_restore_uses_analysis_profile(self, tmp_path):
        src = tmp_path / "slide.jpg"
        _tiny_image().save(str(src), "JPEG")
        profile = _make_profile(name="red_cast")
        restorer = SlideRestorer(profiles={"aged": _make_profile(name="aged"), "red_cast": profile})
        analysis = AnalysisResult(
            slide_profile=SlideProfileDetection(profile_name="red_cast", confidence=85)
        )
        out = tmp_path / "out.jpg"
        result = restorer.auto_restore(src, analysis_result=analysis, output_path=out)
        assert result is not None

    def test_auto_restore_defaults_to_aged(self, tmp_path):
        src = tmp_path / "slide.jpg"
        _tiny_image().save(str(src), "JPEG")
        restorer = SlideRestorer()
        result = restorer.auto_restore(src, output_path=tmp_path / "out.jpg")
        assert result is not None


class TestSlideRestorerEnhance:
    def test_enhance_returns_enhancement_result(self, tmp_path):
        ctx = _make_ctx(tmp_path)
        restorer = SlideRestorer()
        result = restorer.enhance(ctx)
        assert isinstance(result, EnhancementResult)
        assert result.source_path == ctx.image_path

    def test_enhance_output_saved(self, tmp_path):
        ctx = _make_ctx(tmp_path)
        restorer = SlideRestorer()
        result = restorer.enhance(ctx)
        assert result.output_path.exists()

    def test_enhance_uses_profile_from_analysis(self, tmp_path):
        profile = _make_profile(name="faded")
        restorer = SlideRestorer(profiles={"aged": _make_profile(name="aged"), "faded": profile})
        ctx = _make_ctx(tmp_path, profile_name="faded")
        result = restorer.enhance(ctx)
        assert result.profile_used == "faded"

    def test_enhance_defaults_to_aged_when_no_analysis(self, tmp_path):
        restorer = SlideRestorer()
        ctx = _make_ctx(tmp_path)
        result = restorer.enhance(ctx)
        assert result.profile_used == "aged"

    def test_enhance_adjustments_applied_recorded(self, tmp_path):
        restorer = SlideRestorer()
        ctx = _make_ctx(tmp_path)
        result = restorer.enhance(ctx)
        assert "brightness" in result.adjustments_applied
        assert "contrast" in result.adjustments_applied


class TestSlideRestorerColorBalance:
    def test_non_unity_color_balance_recorded(self, tmp_path):
        cb = ColorBalance(red=1.2, green=0.9, blue=0.8)
        profile = _make_profile(name="aged", color_balance=cb)
        restorer = SlideRestorer(profiles={"aged": profile})
        src = tmp_path / "slide.jpg"
        _tiny_image().save(str(src), "JPEG")
        result = restorer.restore(src, "aged", tmp_path / "out.jpg")
        assert result is not None
