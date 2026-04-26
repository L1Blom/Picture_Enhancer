"""Tests for enhancers/filters/basic.py and enhancers/filters/advanced.py."""

from __future__ import annotations

from PIL import Image

from picture_enhancer.enhancers.filters.advanced import (
    ClarityFilter,
    ColorChannelFilter,
    ColorTemperatureFilter,
    ShadowsHighlightsFilter,
    UnsharpMaskFilter,
    VibranceFilter,
)
from picture_enhancer.enhancers.filters.basic import (
    BrightnessFilter,
    ContrastFilter,
    SaturationFilter,
    SharpnessFilter,
)


def _rgb_image(r: int = 128, g: int = 128, b: int = 128, size: tuple = (4, 4)) -> Image.Image:
    """Create a tiny solid-colour RGB image for testing."""
    return Image.new("RGB", size, color=(r, g, b))


# ── Basic filters ─────────────────────────────────────────────────────────────


class TestBrightnessFilter:
    def test_name(self):
        assert BrightnessFilter().name == "Brightness"

    def test_apply_returns_image(self):
        img = _rgb_image()
        result = BrightnessFilter(1.2).apply(img)
        assert isinstance(result, Image.Image)

    def test_brighter_increases_pixel_value(self):
        img = _rgb_image(100, 100, 100)
        result = BrightnessFilter(2.0).apply(img)
        r, g, b = result.getpixel((0, 0))
        assert r > 100

    def test_repr(self):
        assert "1.5" in repr(BrightnessFilter(1.5))


class TestContrastFilter:
    def test_name(self):
        assert ContrastFilter().name == "Contrast"

    def test_apply_returns_image(self):
        assert isinstance(ContrastFilter(1.3).apply(_rgb_image()), Image.Image)


class TestSaturationFilter:
    def test_name(self):
        assert SaturationFilter().name == "Saturation"

    def test_zero_saturation_is_gray(self):
        img = _rgb_image(200, 50, 50)
        result = SaturationFilter(0.0).apply(img)
        r, g, b = result.getpixel((0, 0))
        # Desaturated → R == G == B
        assert r == g == b


class TestSharpnessFilter:
    def test_name(self):
        assert SharpnessFilter().name == "Sharpness"

    def test_apply_returns_image(self):
        assert isinstance(SharpnessFilter(2.0).apply(_rgb_image()), Image.Image)


# ── Advanced filters ──────────────────────────────────────────────────────────


class TestUnsharpMaskFilter:
    def test_name(self):
        assert UnsharpMaskFilter().name == "UnsharpMask"

    def test_apply_returns_image(self):
        assert isinstance(UnsharpMaskFilter().apply(_rgb_image()), Image.Image)

    def test_repr_includes_radius(self):
        assert "radius=1.5" in repr(UnsharpMaskFilter(radius=1.5))


class TestColorTemperatureFilter:
    def test_name(self):
        assert ColorTemperatureFilter().name == "ColorTemperature"

    def test_warm_shift_raises_red(self):
        img = _rgb_image(100, 100, 100)
        warm = ColorTemperatureFilter(kelvin=9000).apply(img)
        r, _, _ = warm.getpixel((0, 0))
        assert r > 100  # red channel amplified

    def test_cool_shift_lowers_red(self):
        img = _rgb_image(100, 100, 100)
        cool = ColorTemperatureFilter(kelvin=3000).apply(img)
        r, _, _ = cool.getpixel((0, 0))
        assert r < 100  # red channel dampened

    def test_converts_non_rgb(self):
        img = Image.new("L", (4, 4), 128)  # grayscale
        result = ColorTemperatureFilter().apply(img)
        assert result.mode == "RGB"


class TestShadowsHighlightsFilter:
    def test_name(self):
        assert ShadowsHighlightsFilter().name == "ShadowsHighlights"

    def test_shadow_boost_brightens_dark_pixel(self):
        dark = _rgb_image(30, 30, 30)  # luminance < 0.5
        result = ShadowsHighlightsFilter(shadow_adjust=50).apply(dark)
        r, _, _ = result.getpixel((0, 0))
        assert r > 30

    def test_highlight_reduce_darkens_bright_pixel(self):
        bright = _rgb_image(220, 220, 220)  # luminance > 0.5
        result = ShadowsHighlightsFilter(highlight_adjust=-30).apply(bright)
        r, _, _ = result.getpixel((0, 0))
        assert r < 220


class TestClarityFilter:
    def test_name(self):
        assert ClarityFilter().name == "Clarity"

    def test_apply_returns_image(self):
        assert isinstance(ClarityFilter(30).apply(_rgb_image()), Image.Image)


class TestVibranceFilter:
    def test_name(self):
        assert VibranceFilter().name == "Vibrance"

    def test_apply_returns_image(self):
        assert isinstance(VibranceFilter(1.2).apply(_rgb_image(200, 50, 50)), Image.Image)


class TestColorChannelFilter:
    def test_name_red(self):
        assert ColorChannelFilter("red").name == "RedChannel"

    def test_name_blue(self):
        assert ColorChannelFilter("blue").name == "BlueChannel"

    def test_red_boost(self):
        img = _rgb_image(100, 100, 100)
        result = ColorChannelFilter("red", factor=1.5).apply(img)
        r, g, _ = result.getpixel((0, 0))
        assert r > g  # red boosted, green unchanged

    def test_factor_clamped_by_defaults(self):
        # Factor well above range should still produce a valid image
        f = ColorChannelFilter("red", factor=5.0)
        result = f.apply(_rgb_image(50, 50, 50))
        assert isinstance(result, Image.Image)

    def test_non_rgb_converted(self):
        img = Image.new("L", (4, 4), 128)
        result = ColorChannelFilter("green", 1.2).apply(img)
        assert result.mode == "RGB"
