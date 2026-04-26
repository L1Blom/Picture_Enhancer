"""Tests for enhancers/filter_pipeline.py."""

from __future__ import annotations

from PIL import Image

from picture_enhancer.enhancers.filter_pipeline import FilterPipeline, RecommendationParser
from picture_enhancer.enhancers.filters.basic import BrightnessFilter, ContrastFilter


def _rgb_image(size: tuple = (4, 4)) -> Image.Image:
    return Image.new("RGB", size, color=(128, 128, 128))


# ── FilterPipeline ────────────────────────────────────────────────────────────


class TestFilterPipeline:
    def test_empty_pipeline_returns_original_mode(self):
        img = _rgb_image()
        result = FilterPipeline().run(img)
        assert result.mode == "RGB"

    def test_add_returns_self(self):
        p = FilterPipeline()
        assert p.add(BrightnessFilter()) is p

    def test_filters_property(self):
        p = FilterPipeline([BrightnessFilter(1.2), ContrastFilter(1.1)])
        assert len(p.filters) == 2

    def test_len(self):
        p = FilterPipeline([BrightnessFilter()])
        assert len(p) == 1

    def test_run_applies_filters_in_order(self):
        calls = []

        class TrackingFilter:
            name = "Tracker"

            def apply(self, img):
                calls.append("tracker")
                return img

        class AnotherFilter:
            name = "Another"

            def apply(self, img):
                calls.append("another")
                return img

        FilterPipeline([TrackingFilter(), AnotherFilter()]).run(_rgb_image())
        assert calls == ["tracker", "another"]

    def test_run_converts_non_rgb(self):
        img = Image.new("L", (4, 4), 128)
        result = FilterPipeline().run(img)
        assert result.mode == "RGB"

    def test_repr(self):
        p = FilterPipeline([BrightnessFilter(), ContrastFilter()])
        r = repr(p)
        assert "Brightness" in r
        assert "Contrast" in r


# ── RecommendationParser ──────────────────────────────────────────────────────


class TestRecommendationParser:
    def _parse(self, recs: list) -> FilterPipeline:
        return RecommendationParser().parse(recs)

    def test_empty_list_returns_empty_pipeline(self):
        assert len(self._parse([])) == 0

    def test_no_op_strings_skipped(self):
        assert len(self._parse(["no enhancements needed"])) == 0

    def test_no_number_skipped(self):
        assert len(self._parse(["adjust brightness nicely"])) == 0

    def test_brightness_recommendation(self):
        p = self._parse(["BRIGHTNESS: increase by 25%"])
        assert len(p) == 1
        assert p.filters[0].name == "Brightness"
        assert abs(p.filters[0].factor - 1.25) < 0.01

    def test_contrast_recommendation(self):
        p = self._parse(["CONTRAST: boost by 15%"])
        assert p.filters[0].name == "Contrast"

    def test_saturation_recommendation(self):
        p = self._parse(["SATURATION: increase by 30%"])
        assert p.filters[0].name == "Saturation"

    def test_sharpness_recommendation(self):
        p = self._parse(["SHARPNESS: increase by 20%"])
        assert p.filters[0].name == "Sharpness"

    def test_color_temperature_warm(self):
        p = self._parse(["COLOR_TEMPERATURE: warm by 800K"])
        assert p.filters[0].name == "ColorTemperature"
        assert p.filters[0].kelvin > 6500

    def test_color_temperature_cool(self):
        p = self._parse(["COLOR_TEMPERATURE: cool by 500K"])
        assert p.filters[0].name == "ColorTemperature"
        # kelvin should be lower than baseline
        kelvin = p.filters[0].kelvin
        assert kelvin < 6500

    def test_unsharp_mask(self):
        p = self._parse(["UNSHARP_MASK: radius=1.5, strength=80%, threshold=0"])
        assert p.filters[0].name == "UnsharpMask"

    def test_yellow_cast_removal(self):
        p = self._parse(["yellow_cast_removal"])
        assert len(p) == 2  # blue channel boost + red channel reduction

    def test_red_cast_removal(self):
        p = self._parse(["red_cast_removal"])
        assert len(p) == 1
        assert p.filters[0].name == "RedChannel"

    def test_dict_recommendation_action_key(self):
        p = self._parse([{"action": "BRIGHTNESS: increase by 10%"}])
        assert p.filters[0].name == "Brightness"

    def test_basic_filters_applied_before_advanced(self):
        p = self._parse([
            "UNSHARP_MASK: radius=1, strength=50%, threshold=0",
            "BRIGHTNESS: increase by 20%",
        ])
        names = [f.name for f in p.filters]
        assert names.index("Brightness") < names.index("UnsharpMask")

    def test_parse_from_analysis(self):
        from picture_enhancer.core.models import AnalysisResult

        analysis = AnalysisResult(
            raw_response={
                "enhancement": {
                    "recommended_enhancements": ["BRIGHTNESS: increase by 20%"]
                }
            }
        )
        p = RecommendationParser().parse_from_analysis(analysis)
        assert p.filters[0].name == "Brightness"
