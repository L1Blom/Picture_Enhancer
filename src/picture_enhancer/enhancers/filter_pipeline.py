"""Filter pipeline compositor and AI-recommendation parser.

Provides two public classes:

``FilterPipeline``
    Composes a sequence of ``ImageFilter`` instances and applies them in
    order to a PIL ``Image``.

``RecommendationParser``
    Converts the list of AI text recommendations stored in an
    ``AnalysisResult`` into a ready-to-run ``FilterPipeline``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from ..config.defaults import (
    DEFAULT_CHANNEL_FACTOR_RANGE,
    DEFAULT_COLOR_TEMP_BASELINE,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_KELVIN_RANGE,
)
from ..core.models import AnalysisResult, EnhancementResult
from .filters.advanced import (
    ClarityFilter,
    ColorChannelFilter,
    ColorTemperatureFilter,
    ShadowsHighlightsFilter,
    UnsharpMaskFilter,
    VibranceFilter,
)
from .filters.basic import BrightnessFilter, ContrastFilter, SaturationFilter, SharpnessFilter

logger = logging.getLogger(__name__)

# Recommendation strings that mean "do nothing"
_NO_OP_TEXTS = frozenset({
    "no enhancements needed",
    "no_enhancements: maintain current quality",
    "none needed",
    "maintain",
    "normalize",
    "no_enhancements",
})

# Recommendation keywords that are valid even without a numeric value
_KNOWN_NUMBERLESS = frozenset({
    "yellow_cast_removal",
    "remove_yellow_cast",
    "red_cast_removal",
    "remove_red_cast",
})


class FilterPipeline:
    """Composes and runs a sequence of ``ImageFilter`` instances.

    Usage::

        pipeline = FilterPipeline()
        pipeline.add(BrightnessFilter(1.2))
        pipeline.add(ContrastFilter(1.15))
        result = pipeline.run(Image.open("photo.jpg"))
        result.save("enhanced.jpg", quality=95)

    Args:
        filters: Optional initial list of filter instances.
    """

    def __init__(self, filters: Sequence | None = None) -> None:
        self._filters: list = list(filters or [])

    def add(self, f: Any) -> FilterPipeline:
        """Append *f* to the pipeline and return *self* for chaining."""
        self._filters.append(f)
        return self

    def run(self, image: Image.Image) -> Image.Image:
        """Apply all filters in order and return the resulting image."""
        result = image
        if result.mode not in ("RGB", "RGBA"):
            result = result.convert("RGB")
        for f in self._filters:
            logger.debug("Applying filter: %s", f.name)
            result = f.apply(result)
        return result

    @property
    def filters(self) -> list:
        return list(self._filters)

    def __len__(self) -> int:
        return len(self._filters)

    def __repr__(self) -> str:
        return f"FilterPipeline([{', '.join(f.name for f in self._filters)}])"


class RecommendationParser:
    """Converts AI enhancement recommendation strings into a ``FilterPipeline``.

    The parser understands the format produced by the analysis prompt::

        "BRIGHTNESS: increase by 25%"
        "COLOR_TEMPERATURE: cool by 800K"
        "UNSHARP_MASK: radius=1.5px, strength=80%, threshold=0"
    """

    def parse(self, recommendations: list[str | dict]) -> FilterPipeline:
        """Convert a list of AI recommendation strings or dicts into a pipeline.

        Recommendations without a numeric value are skipped unless they are
        known named operations (e.g. ``yellow_cast_removal``).

        Args:
            recommendations: List of recommendation strings or dicts.

        Returns:
            A ``FilterPipeline`` ready to apply to an image.
        """
        basic: dict[str, Any] = {}
        advanced: list = []

        for rec in recommendations:
            text = self._to_text(rec)
            if not text:
                continue
            text_lower = text.lower().strip()
            if text_lower in _NO_OP_TEXTS:
                continue
            has_number = bool(re.search(r"\d+", text))
            is_named = any(kw in text_lower for kw in _KNOWN_NUMBERLESS)
            if not has_number and not is_named:
                continue
            self._parse_one(text, text_lower, basic, advanced)

        pipeline = FilterPipeline()
        for key in ("brightness", "contrast", "saturation", "sharpness"):
            if key in basic:
                pipeline.add(basic[key])
        for f in advanced:
            pipeline.add(f)
        return pipeline

    def parse_from_analysis(self, analysis: AnalysisResult) -> FilterPipeline:
        """Build a ``FilterPipeline`` directly from an ``AnalysisResult``."""
        raw = analysis.raw_response or {}
        enhancement = raw.get("enhancement", {})
        recs: list = enhancement.get("recommended_enhancements", [])
        if isinstance(recs, str):
            recs = [r.strip() for r in recs.split("\n") if r.strip()]
        elif isinstance(recs, dict):
            recs = [recs]
        return self.parse(recs or [])

    # ── helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _to_text(rec: str | dict) -> str:
        if isinstance(rec, dict):
            for key in ("action", "text", "description", "recommendation"):
                if key in rec and isinstance(rec[key], str):
                    return rec[key]
            return next((v for v in rec.values() if isinstance(v, str)), str(rec))
        return rec if isinstance(rec, str) else ""

    def _parse_one(
        self,
        text: str,
        text_lower: str,
        basic: dict[str, Any],
        advanced: list,
    ) -> None:
        if "brightness" in text_lower:
            m = re.search(r"([+-]?\d+)\s*%", text_lower)
            if m:
                pct = int(m.group(1))
                basic["brightness"] = BrightnessFilter(factor=1.0 + pct / 100.0)

        elif "contrast" in text_lower:
            m = re.search(r"([+-]?\d+)\s*%", text_lower)
            if m:
                pct = int(m.group(1))
                basic["contrast"] = ContrastFilter(factor=1.0 + pct / 100.0)

        elif "saturation" in text_lower or "green_saturation" in text_lower:
            m = re.search(r"([+-]?\d+)\s*%", text_lower)
            if m:
                pct = int(m.group(1))
                if "decrease" in text_lower or "reduce" in text_lower:
                    pct = -abs(pct)
                basic["saturation"] = SaturationFilter(factor=1.0 + pct / 100.0)

        elif "sharpness" in text_lower:
            m = re.search(r"([+-]?\d+)\s*%", text_lower)
            if m:
                pct = int(m.group(1))
                basic["sharpness"] = SharpnessFilter(factor=1.0 + pct / 100.0)

        elif "color_temperature" in text_lower or "temperature" in text_lower:
            m = re.search(r"([+-]?\d+)\s*k(?:elvin)?", text_lower)
            if m:
                shift = int(m.group(1))
                if "cool" in text_lower:
                    shift = -abs(shift)
                elif "warm" in text_lower:
                    shift = abs(shift)
                target = max(
                    DEFAULT_KELVIN_RANGE[0],
                    min(DEFAULT_KELVIN_RANGE[1], DEFAULT_COLOR_TEMP_BASELINE + shift),
                )
                advanced.append(ColorTemperatureFilter(kelvin=target))

        elif any(ch in text_lower for ch in ("red_channel", "blue_channel", "green_channel")):
            channel = next(
                (ch for ch in ("red", "blue", "green") if f"{ch}_channel" in text_lower),
                None,
            )
            m = re.search(r"([+-]?\d+)\s*%", text_lower)
            if m and channel:
                pct = int(m.group(1))
                if "reduce" in text_lower or "decrease" in text_lower:
                    pct = -abs(pct)
                factor = max(
                    DEFAULT_CHANNEL_FACTOR_RANGE[0],
                    min(DEFAULT_CHANNEL_FACTOR_RANGE[1], 1.0 + pct / 100.0),
                )
                advanced.append(ColorChannelFilter(channel=channel, factor=factor))

        elif "unsharp_mask" in text_lower or "unsharp mask" in text_lower:
            radius, percent, threshold = 1.5, 80, 0
            m = re.search(r"radius\s*[=:]\s*([\d.]+)", text_lower)
            if m:
                radius = float(m.group(1))
            m = re.search(r"(?:strength|percent|amount)\s*[=:]\s*(\d+)\s*%?", text_lower)
            if m:
                percent = int(m.group(1))
            m = re.search(r"threshold\s*[=:]\s*(\d+)", text_lower)
            if m:
                threshold = int(m.group(1))
            advanced.append(UnsharpMaskFilter(radius=radius, percent=percent, threshold=threshold))

        elif "shadows" in text_lower or "highlights" in text_lower:
            shadow = 0.0
            highlight = 0.0
            m = re.search(r"shadow.*?([+-]?\d+)\s*%", text_lower)
            if m:
                shadow = float(m.group(1))
            m = re.search(r"highlight.*?([+-]?\d+)\s*%", text_lower)
            if m:
                highlight = float(m.group(1))
            if shadow or highlight:
                advanced.append(ShadowsHighlightsFilter(shadow, highlight))

        elif "clarity" in text_lower:
            m = re.search(r"([+-]?\d+)\s*%?", text_lower)
            strength = float(m.group(1)) if m else 20.0
            advanced.append(ClarityFilter(strength=abs(strength)))

        elif "vibrance" in text_lower:
            m = re.search(r"([+-]?\d+)\s*%", text_lower)
            if m:
                pct = int(m.group(1))
                advanced.append(VibranceFilter(factor=1.0 + pct / 100.0))

        elif "yellow_cast_removal" in text_lower or "remove_yellow_cast" in text_lower:
            advanced.append(ColorChannelFilter(channel="blue", factor=1.15))
            advanced.append(ColorChannelFilter(channel="red", factor=0.95))

        elif "red_cast_removal" in text_lower or "remove_red_cast" in text_lower:
            advanced.append(ColorChannelFilter(channel="red", factor=0.85))


def apply_and_save(
    image_path: Path,
    pipeline: FilterPipeline,
    output_path: Path,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> EnhancementResult:
    """Apply *pipeline* to *image_path* and save to *output_path*.

    Args:
        image_path:   Source image file.
        pipeline:     Configured ``FilterPipeline``.
        output_path:  Destination path for the enhanced image.
        jpeg_quality: JPEG quality (1-100).

    Returns:
        An ``EnhancementResult`` describing the outcome.
    """
    from ..core.models import EnhancementResult

    image = Image.open(image_path)
    enhanced = pipeline.run(image)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enhanced.save(str(output_path), "JPEG", quality=jpeg_quality)
    logger.info("Enhanced image saved to %s", output_path)
    return EnhancementResult(
        source_path=image_path,
        output_path=output_path,
        adjustments_applied={f.name: 1.0 for f in pipeline.filters},
    )
