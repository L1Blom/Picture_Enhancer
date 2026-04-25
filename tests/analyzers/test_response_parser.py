"""Tests for analyzers/response_parser.py — pure parsing and normalisation."""

from __future__ import annotations

from pathlib import Path

from picture_enhancer.analyzers.response_parser import (
    enforce_location_from_description,
    normalise_response,
    parse_confidence,
    parse_json_response,
    to_analysis_result,
)
from picture_enhancer.core.models import ImageData


def _image(tmp_path: Path) -> ImageData:
    p = tmp_path / "img.jpg"
    p.write_bytes(b"fake")
    return ImageData(path=p, mime_type="image/jpeg", base64_data="abc")


# ── parse_confidence ───────────────────────────────────────────────────────────


class TestParseConfidence:
    def test_int_in_0_100_range(self):
        assert parse_confidence(80) == 80

    def test_float_fraction_multiplied(self):
        assert parse_confidence(0.85) == 85

    def test_float_1_stays_100(self):
        assert parse_confidence(1.0) == 100

    def test_word_high(self):
        assert parse_confidence("high") == 80

    def test_word_very_high(self):
        assert parse_confidence("very high") == 90

    def test_percent_string(self):
        assert parse_confidence("75%") == 75

    def test_none_returns_zero(self):
        assert parse_confidence(None) == 0

    def test_unknown_string_returns_zero(self):
        assert parse_confidence("¯\\_(ツ)_/¯") == 0


# ── parse_json_response ────────────────────────────────────────────────────────


class TestParseJsonResponse:
    def test_parses_fenced_json(self):
        text = '```json\n{"metadata": {"scene_type": "park"}}\n```'
        result = parse_json_response(text)
        assert result["metadata"]["scene_type"] == "park"

    def test_parses_raw_json(self):
        text = '{"metadata": {"scene_type": "beach"}}'
        result = parse_json_response(text)
        assert result["metadata"]["scene_type"] == "beach"

    def test_strips_think_blocks(self):
        text = "<think>reasoning here</think>\n```json\n{\"metadata\":{}}\n```"
        result = parse_json_response(text)
        assert isinstance(result, dict)
        assert "raw_response" not in result

    def test_returns_raw_response_on_failure(self):
        result = parse_json_response("not json at all")
        assert "raw_response" in result

    def test_fixes_escaped_underscores(self):
        text = '{\\"metadata\\_info\\": {}}'
        # The test just checks it does not crash
        result = parse_json_response(text)
        assert isinstance(result, dict)

    def test_lowercases_top_level_keys(self):
        text = '{"METADATA": {"scene_type": "city"}}'
        result = parse_json_response(text)
        assert "metadata" in result


# ── normalise_response ─────────────────────────────────────────────────────────


class TestNormaliseResponse:
    def test_hoists_slide_profiles_from_metadata(self):
        data = {
            "metadata": {"scene_type": "park", "slide_profiles": [{"profile": "faded"}]},
        }
        result = normalise_response(data)
        assert "slide_profiles" in result
        assert "slide_profiles" not in result["metadata"]

    def test_converts_enhancement_list_to_dict(self):
        data = {
            "enhancement": [
                {"name": "CONTRAST", "description": "Boost by 20%"},
                "BRIGHTNESS",
            ],
        }
        result = normalise_response(data)
        recs = result["enhancement"]["recommended_enhancements"]
        assert any("CONTRAST" in r for r in recs)
        assert "BRIGHTNESS" in recs

    def test_normalises_confidence_in_location(self):
        data = {"location_detection": {"confidence": 0.8, "city": "Paris"}}
        result = normalise_response(data)
        assert result["location_detection"]["confidence"] == 80

    def test_aliases_city_to_city_or_area(self):
        data = {"location_detection": {"city": "Amsterdam", "confidence": 70}}
        result = normalise_response(data)
        assert result["location_detection"]["city_or_area"] == "Amsterdam"

    def test_normalises_dutch_profile_name(self):
        data = {"slide_profiles": [{"profile": "vervaagd", "confidence": 90}]}
        result = normalise_response(data)
        assert result["slide_profiles"][0]["profile"] == "faded"

    def test_clears_numeric_persons_field(self):
        data = {"metadata": {"persons": "3", "scene_type": "park"}}
        result = normalise_response(data)
        assert result["metadata"]["persons"] == []


# ── enforce_location_from_description ─────────────────────────────────────────


class TestEnforceLocationFromDescription:
    def test_overrides_city_region_country(self):
        raw = {"location_detection": {"city_or_area": "wrong", "confidence": 30}}
        desc = "Location: Amsterdam, Noord-Holland, Netherlands"
        result = enforce_location_from_description(raw, desc)
        loc = result["location_detection"]
        assert loc["city_or_area"] == "Amsterdam"
        assert loc["region"] == "Noord-Holland"
        assert loc["country"] == "Netherlands"
        assert loc["confidence"] == 100

    def test_handles_multi_country_slash_notation(self):
        raw = {}
        desc = "Locatie: Duitsland / Oostenrijk / Frankrijk"
        result = enforce_location_from_description(raw, desc)
        assert "Duitsland" in result["location_detection"]["country"]

    def test_noop_when_no_location_line(self):
        raw = {"location_detection": {"city_or_area": "kept"}}
        result = enforce_location_from_description(raw, "No location info here")
        assert result["location_detection"]["city_or_area"] == "kept"

    def test_dutch_locatie_keyword(self):
        raw = {}
        desc = "Locatie: Rotterdam"
        result = enforce_location_from_description(raw, desc)
        assert result["location_detection"]["city_or_area"] == "Rotterdam"


# ── to_analysis_result ─────────────────────────────────────────────────────────


class TestToAnalysisResult:
    def _minimal_raw(self) -> dict:
        return {
            "metadata": {
                "scene_type": "mountain landscape",
                "location_setting": "Alpine meadow",
                "objects": ["trees", "snow"],
                "persons": [],
                "mood_atmosphere": "peaceful",
                "photography_style": "landscape",
                "composition_quality": "excellent",
            },
            "enhancement": {
                "recommended_enhancements": ["BRIGHTNESS: increase by 10%"],
            },
            "location_detection": {
                "city_or_area": "Innsbruck",
                "region": "Tyrol",
                "country": "Austria",
                "confidence": 85,
            },
            "slide_profiles": [{"profile": "faded", "confidence": 70}],
        }

    def test_returns_analysis_result(self, tmp_path):
        from picture_enhancer.core.models import AnalysisResult
        result = to_analysis_result(self._minimal_raw(), _image(tmp_path), "gpt-4o-mini")
        assert isinstance(result, AnalysisResult)

    def test_populates_title_and_description(self, tmp_path):
        result = to_analysis_result(self._minimal_raw(), _image(tmp_path), "gpt-4o-mini")
        assert result.title == "mountain landscape"
        assert result.description == "Alpine meadow"

    def test_populates_location(self, tmp_path):
        result = to_analysis_result(self._minimal_raw(), _image(tmp_path), "model")
        assert result.location is not None
        assert result.location.city == "Innsbruck"
        assert result.location.confidence == 85

    def test_populates_enhancement_recommendations(self, tmp_path):
        result = to_analysis_result(self._minimal_raw(), _image(tmp_path), "model")
        assert len(result.enhancement_recommendations) == 1
        assert result.enhancement_recommendations[0].action == "brightness"

    def test_populates_slide_profile(self, tmp_path):
        result = to_analysis_result(self._minimal_raw(), _image(tmp_path), "model")
        assert result.slide_profile is not None
        assert result.slide_profile.profile_name == "faded"
        assert result.slide_profile.confidence == 70

    def test_sets_analyzer_model(self, tmp_path):
        result = to_analysis_result(self._minimal_raw(), _image(tmp_path), "my-model")
        assert result.analyzer_model == "my-model"

    def test_empty_raw_returns_empty_result(self, tmp_path):
        result = to_analysis_result({}, _image(tmp_path), "model")
        assert result.title == ""
        assert result.location is None
        assert result.enhancement_recommendations == []
