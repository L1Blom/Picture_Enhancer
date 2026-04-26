"""Advanced image filters for color grading and per-pixel adjustments.

All filters implement the ``ImageFilter`` protocol from ``core/interfaces.py``.
Each operates on in-memory PIL ``Image`` objects so they compose cleanly
inside a ``FilterPipeline``.

Note on performance: the per-pixel loops in ``ColorTemperatureFilter``,
``ShadowsHighlightsFilter``, ``VibranceFilter``, and ``ColorChannelFilter``
are intentionally pure-PIL to avoid a hard NumPy dependency.  For large
images consider the numpy extra (``pip install picture-enhancer[numpy]``).
"""

from __future__ import annotations

import colorsys

from PIL import Image
from PIL import ImageFilter as PILFilter

from ...config.defaults import (
    DEFAULT_CHANNEL_FACTOR_RANGE,
    DEFAULT_COLOR_TEMP_BASELINE,
    LUMINANCE_BLUE,
    LUMINANCE_GREEN,
    LUMINANCE_RED,
)


class UnsharpMaskFilter:
    """Apply Unsharp Mask for sharpening and local contrast enhancement.

    Args:
        radius:    Blur radius (typical: 1.0–3.0).
        percent:   Sharpening strength as a percentage (typical: 50–150).
        threshold: Edge-detection threshold (typical: 0–10).
    """

    def __init__(
        self,
        radius: float = 1.5,
        percent: int = 80,
        threshold: int = 0,
    ) -> None:
        self.radius = radius
        self.percent = percent
        self.threshold = threshold

    @property
    def name(self) -> str:
        return "UnsharpMask"

    def apply(self, image: Image.Image) -> Image.Image:
        return image.filter(
            PILFilter.UnsharpMask(
                radius=self.radius,
                percent=self.percent,
                threshold=self.threshold,
            )
        )

    def __repr__(self) -> str:
        return (
            f"UnsharpMaskFilter(radius={self.radius}, "
            f"percent={self.percent}, threshold={self.threshold})"
        )


class ColorTemperatureFilter:
    """Shift image color temperature (warm ↔ cool).

    Args:
        kelvin: Target color temperature in Kelvin.
                1 500 = candlelight, 6 500 = daylight (default), 10 000 = sky.
    """

    def __init__(self, kelvin: float = DEFAULT_COLOR_TEMP_BASELINE) -> None:
        self.kelvin = kelvin

    @property
    def name(self) -> str:
        return "ColorTemperature"

    def apply(self, image: Image.Image) -> Image.Image:
        if image.mode != "RGB":
            image = image.convert("RGB")

        ratio = self.kelvin / DEFAULT_COLOR_TEMP_BASELINE
        out = Image.new("RGB", image.size)
        src_px = image.load()
        out_px = out.load()
        width, height = image.size

        for y in range(height):
            for x in range(width):
                r, g, b = src_px[x, y][:3]
                out_px[x, y] = (
                    int(min(255, r * ratio)),
                    g,
                    int(min(255, b / ratio)),
                )
        return out

    def __repr__(self) -> str:
        return f"ColorTemperatureFilter(kelvin={self.kelvin})"


class ShadowsHighlightsFilter:
    """Selectively adjust shadows and highlights.

    Args:
        shadow_adjust:    Shadow brightness change in the range -100 to +100.
        highlight_adjust: Highlight brightness change in the range -100 to +100.
    """

    def __init__(
        self,
        shadow_adjust: float = 0.0,
        highlight_adjust: float = 0.0,
    ) -> None:
        self.shadow_adjust = shadow_adjust
        self.highlight_adjust = highlight_adjust

    @property
    def name(self) -> str:
        return "ShadowsHighlights"

    def apply(self, image: Image.Image) -> Image.Image:
        if image.mode != "RGB":
            image = image.convert("RGB")

        shadow_factor = 1.0 + (self.shadow_adjust / 100.0)
        highlight_factor = 1.0 + (self.highlight_adjust / 100.0)
        out = Image.new("RGB", image.size)
        src_px = image.load()
        out_px = out.load()
        width, height = image.size

        for y in range(height):
            for x in range(width):
                r, g, b = src_px[x, y][:3]
                luminance = (LUMINANCE_RED * r + LUMINANCE_GREEN * g + LUMINANCE_BLUE * b) / 255.0

                if luminance < 0.5:
                    r = int(min(255, max(0, r * shadow_factor)))
                    g = int(min(255, max(0, g * shadow_factor)))
                    b = int(min(255, max(0, b * shadow_factor)))
                elif luminance > 0.5:
                    r = int(min(255, max(0, r * highlight_factor)))
                    g = int(min(255, max(0, g * highlight_factor)))
                    b = int(min(255, max(0, b * highlight_factor)))

                out_px[x, y] = (r, g, b)
        return out

    def __repr__(self) -> str:
        return (
            f"ShadowsHighlightsFilter("
            f"shadow_adjust={self.shadow_adjust}, "
            f"highlight_adjust={self.highlight_adjust})"
        )


class ClarityFilter:
    """Mid-tone contrast enhancement via Unsharp Mask.

    Args:
        strength: Clarity strength in the range 0–100 (typical: 20–40).
    """

    def __init__(self, strength: float = 20.0) -> None:
        self.strength = strength

    @property
    def name(self) -> str:
        return "Clarity"

    def apply(self, image: Image.Image) -> Image.Image:
        factor = 1.0 + (self.strength / 100.0)
        return image.filter(
            PILFilter.UnsharpMask(radius=2.0, percent=int(factor * 100), threshold=3)
        )

    def __repr__(self) -> str:
        return f"ClarityFilter(strength={self.strength})"


class VibranceFilter:
    """Selective saturation boost — less-saturated colors are boosted more.

    Args:
        factor: 0.5 = half vibrance, 1.0 = unchanged, 1.5 = 50 % more.
    """

    def __init__(self, factor: float = 1.0) -> None:
        self.factor = factor

    @property
    def name(self) -> str:
        return "Vibrance"

    def apply(self, image: Image.Image) -> Image.Image:
        if image.mode != "RGB":
            image = image.convert("RGB")

        out = Image.new("RGB", image.size)
        src_px = image.load()
        out_px = out.load()
        width, height = image.size

        for y in range(height):
            for x in range(width):
                r, g, b = [c / 255.0 for c in src_px[x, y][:3]]
                h, s, v = colorsys.rgb_to_hsv(r, g, b)
                s = min(1.0, s * self.factor)
                r, g, b = colorsys.hsv_to_rgb(h, s, v)
                out_px[x, y] = (int(r * 255), int(g * 255), int(b * 255))
        return out

    def __repr__(self) -> str:
        return f"VibranceFilter(factor={self.factor})"


class ColorChannelFilter:
    """Adjust a single RGB channel by a multiplicative factor.

    Args:
        channel: ``'red'``, ``'green'``, or ``'blue'``.
        factor:  Multiplier (>1 = increase, <1 = decrease).
    """

    _CHANNEL_INDEX: dict[str, int] = {"red": 0, "green": 1, "blue": 2}

    def __init__(self, channel: str = "red", factor: float = 1.0) -> None:
        self.channel = channel.lower()
        self.factor = max(
            DEFAULT_CHANNEL_FACTOR_RANGE[0],
            min(DEFAULT_CHANNEL_FACTOR_RANGE[1], factor),
        )

    @property
    def name(self) -> str:
        return f"{self.channel.capitalize()}Channel"

    def apply(self, image: Image.Image) -> Image.Image:
        if image.mode != "RGB":
            image = image.convert("RGB")

        idx = self._CHANNEL_INDEX.get(self.channel, 0)
        out = image.copy()
        out_px = out.load()
        src_px = image.load()
        width, height = image.size

        for y in range(height):
            for x in range(width):
                channels = list(src_px[x, y][:3])
                channels[idx] = int(min(255, channels[idx] * self.factor))
                out_px[x, y] = tuple(channels)
        return out

    def __repr__(self) -> str:
        return f"ColorChannelFilter(channel='{self.channel}', factor={self.factor})"
