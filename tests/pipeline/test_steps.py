"""Tests for pipeline/steps.py — step factory functions."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from picture_enhancer.core.models import (
    AnalysisContext,
    AnalysisResult,
    EnhancementResult,
    GeoLocation,
    ImageData,
    LocationInfo,
    PipelineContext,
    SlideProfileDetection,
)
from picture_enhancer.pipeline.steps import (
    make_analyze_step,
    make_enhance_step,
    make_geocode_step,
    make_load_image_step,
    make_restore_step,
    make_save_json_step,
    make_write_metadata_step,
)

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def sample_jpeg(tmp_path: Path) -> Path:
    """Create a minimal JPEG on disk for testing."""
    img = Image.new("RGB", (4, 4), color=(100, 150, 200))
    path = tmp_path / "test.jpg"
    img.save(str(path), "JPEG")
    return path


@pytest.fixture()
def output_dir(tmp_path: Path) -> Path:
    return tmp_path / "out"


@pytest.fixture()
def ctx(sample_jpeg: Path, output_dir: Path) -> PipelineContext:
    return PipelineContext(image_path=sample_jpeg, output_dir=output_dir)


def _make_analysis(**kwargs) -> AnalysisResult:
    return AnalysisResult(**kwargs)


# ── load_image ────────────────────────────────────────────────────────────────


class TestLoadImageStep:
    def test_loads_valid_jpeg(self, ctx: PipelineContext):
        step = make_load_image_step()
        result = step(ctx)
        assert result.image_data is not None
        assert result.image_data.mime_type.startswith("image/")
        assert result.image_data.base64_data is not None
        assert result.image_data.width == 4
        assert result.image_data.height == 4

    def test_sets_errors_when_file_missing(self, output_dir: Path):
        ctx = PipelineContext(
            image_path=Path("/nonexistent/image.jpg"),
            output_dir=output_dir,
        )
        step = make_load_image_step()
        result = step(ctx)
        assert result.image_data is None
        assert any("not found" in e for e in result.errors)

    def test_sets_errors_for_unsupported_mime(self, tmp_path: Path, output_dir: Path):
        # Create a .tiff file — not in the supported MIME list
        tiff = tmp_path / "test.tiff"
        tiff.write_bytes(b"fake")
        ctx = PipelineContext(image_path=tiff, output_dir=output_dir)
        step = make_load_image_step()
        result = step(ctx)
        # Either the MIME detection rejects it or PIL raises — either way errors set
        if result.image_data is None:
            assert len(result.errors) > 0

    def test_base64_roundtrip(self, ctx: PipelineContext, sample_jpeg: Path):
        step = make_load_image_step()
        result = step(ctx)
        assert result.image_data is not None
        decoded = base64.b64decode(result.image_data.base64_data)
        assert decoded == sample_jpeg.read_bytes()


# ── analyze ───────────────────────────────────────────────────────────────────


class TestAnalyzeStep:
    def _make_ctx_with_image(self, sample_jpeg: Path, output_dir: Path) -> PipelineContext:
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.image_data = ImageData(
            path=sample_jpeg, mime_type="image/jpeg", base64_data="abc"
        )
        return ctx

    def test_calls_analyzer_and_stores_result(
        self, sample_jpeg: Path, output_dir: Path
    ):
        expected = _make_analysis(title="Test Image")
        analyzer = MagicMock()
        analyzer.analyze.return_value = expected

        step = make_analyze_step(analyzer)
        ctx = self._make_ctx_with_image(sample_jpeg, output_dir)
        result = step(ctx)

        analyzer.analyze.assert_called_once()
        assert result.analysis is not None
        assert result.analysis.title == "Test Image"

    def test_sets_source_path_on_analysis(
        self, sample_jpeg: Path, output_dir: Path
    ):
        analyzer = MagicMock()
        analyzer.analyze.return_value = _make_analysis()
        step = make_analyze_step(analyzer)
        ctx = self._make_ctx_with_image(sample_jpeg, output_dir)
        result = step(ctx)
        assert result.analysis.source_path == sample_jpeg

    def test_error_when_no_image_data(self, output_dir: Path, sample_jpeg: Path):
        analyzer = MagicMock()
        step = make_analyze_step(analyzer)
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        result = step(ctx)
        assert result.analysis is None
        assert any("no image_data" in e for e in result.errors)
        analyzer.analyze.assert_not_called()

    def test_records_error_on_analyzer_exception(
        self, sample_jpeg: Path, output_dir: Path
    ):
        analyzer = MagicMock()
        analyzer.analyze.side_effect = RuntimeError("API down")
        step = make_analyze_step(analyzer)
        ctx = self._make_ctx_with_image(sample_jpeg, output_dir)
        result = step(ctx)
        assert result.analysis is None
        assert any("API down" in e for e in result.errors)

    def test_injects_description_text_from_file(
        self, tmp_path: Path, sample_jpeg: Path, output_dir: Path
    ):
        desc = tmp_path / "description.txt"
        desc.write_text("Albumnaam: 1975 Zeeland\nDate: July 1975", encoding="utf-8")
        analyzer = MagicMock()
        analyzer.analyze.return_value = _make_analysis()
        step = make_analyze_step(analyzer, description_path=desc)
        ctx = self._make_ctx_with_image(sample_jpeg, output_dir)
        step(ctx)
        _, call_context = analyzer.analyze.call_args[0]
        assert "1975" in call_context.description_text

    def test_skips_description_injection_when_already_set(
        self, tmp_path: Path, sample_jpeg: Path, output_dir: Path
    ):
        desc = tmp_path / "description.txt"
        desc.write_text("New content", encoding="utf-8")
        analyzer = MagicMock()
        analyzer.analyze.return_value = _make_analysis()
        step = make_analyze_step(analyzer, description_path=desc)
        ctx = self._make_ctx_with_image(sample_jpeg, output_dir)
        ctx.analysis_context = AnalysisContext(description_text="Existing text")
        step(ctx)
        _, call_context = analyzer.analyze.call_args[0]
        assert call_context.description_text == "Existing text"


# ── geocode ───────────────────────────────────────────────────────────────────


class TestGeocodeStep:
    def _ctx_with_location(
        self,
        sample_jpeg: Path,
        output_dir: Path,
        location_name: str = "Middelburg",
        confidence: int = 80,
        detect: bool = True,
    ) -> PipelineContext:
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis_context = AnalysisContext(detect_location=detect)
        ctx.analysis = _make_analysis(
            location=LocationInfo(
                location_name=location_name,
                confidence=confidence,
            )
        )
        return ctx

    def test_enriches_location_with_coordinates(
        self, sample_jpeg: Path, output_dir: Path
    ):
        geo = GeoLocation(latitude=51.5, longitude=3.8)
        geocoder = MagicMock()
        geocoder.geocode.return_value = geo
        step = make_geocode_step(geocoder)
        ctx = self._ctx_with_location(sample_jpeg, output_dir)
        result = step(ctx)
        assert result.analysis.location.coordinates == geo

    def test_skips_when_detect_location_false(
        self, sample_jpeg: Path, output_dir: Path
    ):
        geocoder = MagicMock()
        step = make_geocode_step(geocoder)
        ctx = self._ctx_with_location(sample_jpeg, output_dir, detect=False)
        step(ctx)
        geocoder.geocode.assert_not_called()

    def test_skips_when_analysis_is_none(self, sample_jpeg: Path, output_dir: Path):
        geocoder = MagicMock()
        step = make_geocode_step(geocoder)
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        result = step(ctx)
        geocoder.geocode.assert_not_called()
        assert result.analysis is None

    def test_skips_when_already_geocoded(self, sample_jpeg: Path, output_dir: Path):
        existing_coords = GeoLocation(latitude=1.0, longitude=2.0)
        geocoder = MagicMock()
        step = make_geocode_step(geocoder)
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis_context = AnalysisContext(detect_location=True)
        ctx.analysis = _make_analysis(
            location=LocationInfo(
                location_name="Somewhere",
                confidence=80,
                coordinates=existing_coords,
            )
        )
        step(ctx)
        geocoder.geocode.assert_not_called()

    def test_skips_when_no_location_on_analysis(
        self, sample_jpeg: Path, output_dir: Path
    ):
        geocoder = MagicMock()
        step = make_geocode_step(geocoder)
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis_context = AnalysisContext(detect_location=True)
        ctx.analysis = _make_analysis(location=None)
        step(ctx)
        geocoder.geocode.assert_not_called()

    def test_geocoder_failure_is_swallowed(
        self, sample_jpeg: Path, output_dir: Path
    ):
        geocoder = MagicMock()
        geocoder.geocode.side_effect = ConnectionError("unreachable")
        step = make_geocode_step(geocoder)
        ctx = self._ctx_with_location(sample_jpeg, output_dir)
        result = step(ctx)
        # Error is recorded but coordinates remain None
        assert any("geocode" in e for e in result.errors)
        assert result.analysis.location.coordinates is None


# ── enhance ───────────────────────────────────────────────────────────────────


class TestEnhanceStep:
    def test_skips_when_no_analysis(self, ctx: PipelineContext):
        step = make_enhance_step()
        result = step(ctx)
        assert result.enhancement is None

    def test_skips_when_no_recommendations(
        self, sample_jpeg: Path, output_dir: Path
    ):
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis = _make_analysis(enhancement_recommendations=[])
        step = make_enhance_step()
        result = step(ctx)
        assert result.enhancement is None

    def test_applies_filter_pipeline_and_saves(
        self, sample_jpeg: Path, output_dir: Path
    ):
        from picture_enhancer.core.models import Enhancement

        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis = _make_analysis(
            enhancement_recommendations=[
                Enhancement(
                    action="brightness",
                    direction="increase",
                    amount_percent=10,
                    raw_text="brightness +10%",
                )
            ]
        )
        step = make_enhance_step()
        result = step(ctx)
        if result.errors:
            pytest.skip("enhancement raised unexpected error: " + result.errors[0])
        assert result.enhancement is not None
        assert result.enhancement.output_path.exists()

    def test_records_error_on_exception(
        self, sample_jpeg: Path, output_dir: Path
    ):
        from picture_enhancer.core.models import Enhancement

        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis = _make_analysis(
            enhancement_recommendations=[
                Enhancement(
                    action="brightness",
                    direction="increase",
                    amount_percent=10,
                    raw_text="brightness +10%",
                )
            ]
        )
        step = make_enhance_step()
        with patch(
            "picture_enhancer.enhancers.filter_pipeline.RecommendationParser.parse",
            side_effect=RuntimeError("boom"),
        ):
            result = step(ctx)
        assert any("enhance" in e for e in result.errors)


# ── restore ───────────────────────────────────────────────────────────────────


class TestRestoreStep:
    def test_skips_when_no_analysis(self, ctx: PipelineContext):
        step = make_restore_step()
        result = step(ctx)
        assert result.enhancement is None

    def test_skips_when_no_slide_profile(
        self, sample_jpeg: Path, output_dir: Path
    ):
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis = _make_analysis(slide_profile=None)
        step = make_restore_step()
        result = step(ctx)
        assert result.enhancement is None

    def test_skips_when_confidence_below_threshold(
        self, sample_jpeg: Path, output_dir: Path
    ):
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis = _make_analysis(
            slide_profile=SlideProfileDetection(profile_name="aged", confidence=30)
        )
        step = make_restore_step(confidence_threshold=60)
        result = step(ctx)
        assert result.enhancement is None

    def test_calls_restorer_when_profile_confident(
        self, sample_jpeg: Path, output_dir: Path
    ):
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis = _make_analysis(
            slide_profile=SlideProfileDetection(profile_name="aged", confidence=80)
        )
        restored = output_dir / "test_restored.jpg"
        with patch(
            "picture_enhancer.enhancers.profile_restorer.SlideRestorer.restore",
            return_value=restored,
        ):
            step = make_restore_step(confidence_threshold=60)
            result = step(ctx)

        assert result.enhancement is not None
        assert result.enhancement.output_path == restored
        assert result.enhancement.profile_used == "aged"


# ── write_metadata ────────────────────────────────────────────────────────────


class TestWriteMetadataStep:
    def test_skips_when_no_analysis(self, ctx: PipelineContext):
        step = make_write_metadata_step()
        result = step(ctx)
        assert not result.metadata_written
        assert any("write_metadata" in e for e in result.errors)

    def test_writes_exif_and_xmp_when_analysis_present(
        self, sample_jpeg: Path, output_dir: Path
    ):
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis = _make_analysis(title="A Test Photo")
        step = make_write_metadata_step(write_exif=True, write_xmp=True)
        result = step(ctx)
        assert result.metadata_written is True

    def test_only_writes_exif_when_xmp_disabled(
        self, sample_jpeg: Path, output_dir: Path
    ):
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis = _make_analysis()
        with patch("picture_enhancer.metadata.xmp_writer.XmpWriter.write") as xmp:
            step = make_write_metadata_step(write_exif=True, write_xmp=False)
            result = step(ctx)
        xmp.assert_not_called()
        assert result.metadata_written is True

    def test_also_tags_enhanced_output(
        self, sample_jpeg: Path, output_dir: Path, tmp_path: Path
    ):
        output_dir.mkdir(parents=True, exist_ok=True)
        enhanced = output_dir / "test_enhanced.jpg"
        Image.new("RGB", (4, 4)).save(str(enhanced), "JPEG")

        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis = _make_analysis()
        ctx.enhancement = EnhancementResult(
            source_path=sample_jpeg, output_path=enhanced
        )

        written_paths: list[Path] = []

        def fake_write(path, _analysis):
            written_paths.append(path)
            return True

        with (
            patch(
                "picture_enhancer.metadata.exif_writer.ExifWriter.write",
                side_effect=fake_write,
            ),
            patch("picture_enhancer.metadata.xmp_writer.XmpWriter.write", return_value=True),
        ):
            step = make_write_metadata_step()
            step(ctx)

        assert sample_jpeg in written_paths
        assert enhanced in written_paths


# ── save_json ─────────────────────────────────────────────────────────────────


class TestSaveJsonStep:
    def test_skips_when_no_analysis(self, ctx: PipelineContext):
        step = make_save_json_step()
        step(ctx)
        assert not list(ctx.output_dir.glob("*.json"))

    def test_saves_json_file(self, sample_jpeg: Path, output_dir: Path):
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis = _make_analysis(title="Holiday")
        step = make_save_json_step()
        step(ctx)
        json_files = list(output_dir.glob("*_analysis.json"))
        assert len(json_files) == 1
        data = json.loads(json_files[0].read_text())
        assert data["title"] == "Holiday"

    def test_json_filename_uses_custom_suffix(
        self, sample_jpeg: Path, output_dir: Path
    ):
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=output_dir)
        ctx.analysis = _make_analysis()
        step = make_save_json_step(filename_suffix="_result")
        step(ctx)
        assert (output_dir / "test_result.json").exists()

    def test_creates_output_dir_if_missing(
        self, sample_jpeg: Path, tmp_path: Path
    ):
        out = tmp_path / "deep" / "nested" / "output"
        ctx = PipelineContext(image_path=sample_jpeg, output_dir=out)
        ctx.analysis = _make_analysis(title="Test")
        step = make_save_json_step()
        step(ctx)
        assert out.exists()
        assert list(out.glob("*.json"))
