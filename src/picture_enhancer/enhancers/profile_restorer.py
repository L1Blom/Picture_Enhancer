"""Profile-based slide/dia restoration.

``SlideRestorer`` implements ``EnhancerProtocol`` and restores scanned slides
by applying the ``SlideProfile`` selected or detected by the AI analysis step.

When used inside a pipeline the caller should pass ``denoise`` and
``despeckle`` preferences via the ``AnalysisContext`` metadata dict, e.g.::

    ctx.analysis_context.metadata["denoise"] = False

Otherwise the profile's own ``denoise`` flag is used.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image, ImageEnhance
from PIL import ImageFilter as PILFilter

from ..config.defaults import DEFAULT_JPEG_QUALITY
from ..core.models import (
    AnalysisResult,
    EnhancementResult,
    PipelineContext,
    SlideProfile,
)
from ..data.prompt_loader import load_slide_profiles

logger = logging.getLogger(__name__)

# Module-level cache loaded once at import time.
_BUILTIN_PROFILES: dict[str, SlideProfile] = load_slide_profiles()


class SlideRestorer:
    """Restore scanned slides using typed ``SlideProfile`` models.

    Implements ``EnhancerProtocol`` so it can be dropped into any pipeline
    step expecting that interface.

    Args:
        profiles:      Override the built-in profile registry.
        profiles_dir:  Path to a directory of custom YAML profile files.
        jpeg_quality:  JPEG quality for saved output (1-100).
    """

    def __init__(
        self,
        profiles: dict[str, SlideProfile] | None = None,
        profiles_dir: str | Path | None = None,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ) -> None:
        if profiles is not None:
            self._profiles = profiles
        elif profiles_dir is not None:
            self._profiles = load_slide_profiles(custom_dir=Path(profiles_dir))
        else:
            self._profiles = dict(_BUILTIN_PROFILES)
        self.jpeg_quality = jpeg_quality

    # ── EnhancerProtocol ─────────────────────────────────────────────────────

    def enhance(self, ctx: PipelineContext) -> EnhancementResult:
        """Apply slide restoration inside a pipeline step.

        Reads the profile name from ``ctx.analysis.slide_profile`` when
        available, then falls back to ``"aged"``.  The restored image is
        placed in ``ctx.output_dir`` with the same filename.

        Args:
            ctx: Current pipeline context.

        Returns:
            ``EnhancementResult`` describing what was applied.
        """
        profile_name = self._select_profile(ctx.analysis)
        output_path = ctx.output_dir / ctx.image_path.name

        denoise: bool = True
        despeckle: bool = True

        image = self._load_image(ctx.image_path)
        image, adjustments = self._apply_profile(
            image,
            self._profiles.get(profile_name, self._profiles.get("aged")),
            profile_name=profile_name,
            denoise=denoise,
            despeckle=despeckle,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(str(output_path), "JPEG", quality=self.jpeg_quality)
        logger.info("Slide restored → %s", output_path)

        return EnhancementResult(
            source_path=ctx.image_path,
            output_path=output_path,
            adjustments_applied=adjustments,
            profile_used=profile_name,
        )

    # ── Standalone restore helpers ────────────────────────────────────────────

    def restore(
        self,
        image_path: str | Path,
        profile_name: str = "aged",
        output_path: str | Path | None = None,
        *,
        denoise: bool = True,
        despeckle: bool = True,
    ) -> Path | None:
        """Apply a named restoration profile to a scanned slide.

        Args:
            image_path:   Source image path.
            profile_name: Name of the restoration profile.
            output_path:  Destination path; defaults to overwriting the source.
            denoise:      Whether to apply Gaussian noise reduction.
            despeckle:    Whether to apply a median dust/speckle filter.

        Returns:
            Path to the restored image, or ``None`` on failure.
        """
        profile = self._profiles.get(profile_name)
        if profile is None:
            logger.warning("Unknown profile %r — falling back to 'aged'", profile_name)
            profile = self._profiles.get("aged")
            profile_name = "aged"

        try:
            image = self._load_image(Path(image_path))
            image, _ = self._apply_profile(
                image,
                profile,
                profile_name=profile_name,
                denoise=denoise,
                despeckle=despeckle,
            )
            out = Path(output_path) if output_path else Path(image_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            image.save(str(out), "JPEG", quality=self.jpeg_quality)
            logger.info("Slide restored → %s", out)
            return out
        except Exception:
            logger.exception("Slide restoration failed for %s", image_path)
            return None

    def auto_restore(
        self,
        image_path: str | Path,
        analysis_result: AnalysisResult | None = None,
        output_path: str | Path | None = None,
    ) -> Path | None:
        """Auto-detect the best profile from *analysis_result* and restore.

        Args:
            image_path:      Source image path.
            analysis_result: Typed ``AnalysisResult`` from the analysis step.
            output_path:     Destination path.

        Returns:
            Path to the restored image, or ``None`` on failure.
        """
        profile_name = self._select_profile(analysis_result)
        return self.restore(image_path, profile_name, output_path)

    # ── Profile registry helpers ──────────────────────────────────────────────

    @property
    def available_profiles(self) -> list[str]:
        return sorted(self._profiles.keys())

    def get_profile(self, name: str) -> SlideProfile | None:
        return self._profiles.get(name)

    def add_profile(self, name: str, profile: SlideProfile) -> None:
        self._profiles[name] = profile

    # ── Internal ─────────────────────────────────────────────────────────────

    @staticmethod
    def _load_image(path: Path) -> Image.Image:
        image = Image.open(str(path))
        return image.convert("RGB") if image.mode != "RGB" else image

    def _select_profile(self, analysis: AnalysisResult | None) -> str:
        if analysis and analysis.slide_profile:
            return analysis.slide_profile.profile_name or "aged"
        return "aged"

    @staticmethod
    def _apply_profile(
        image: Image.Image,
        profile: SlideProfile | None,
        profile_name: str,
        *,
        denoise: bool,
        despeckle: bool,
    ) -> tuple[Image.Image, dict[str, float]]:
        """Apply all restoration steps defined by *profile* and return (image, adjustments)."""
        if profile is None:
            return image, {}

        adjustments: dict[str, float] = {}

        if despeckle:
            image = image.filter(PILFilter.MedianFilter(size=3))
            adjustments["despeckle"] = 1.0

        cb = profile.color_balance
        if (cb.red, cb.green, cb.blue) != (1.0, 1.0, 1.0):
            r, g, b = image.split()
            r = ImageEnhance.Brightness(r).enhance(cb.red)
            g = ImageEnhance.Brightness(g).enhance(cb.green)
            b = ImageEnhance.Brightness(b).enhance(cb.blue)
            image = Image.merge("RGB", (r, g, b))
            adjustments["color_balance_red"] = cb.red
            adjustments["color_balance_green"] = cb.green
            adjustments["color_balance_blue"] = cb.blue

        image = ImageEnhance.Brightness(image).enhance(profile.brightness)
        adjustments["brightness"] = profile.brightness

        image = ImageEnhance.Contrast(image).enhance(profile.contrast)
        adjustments["contrast"] = profile.contrast

        image = ImageEnhance.Color(image).enhance(profile.saturation)
        adjustments["saturation"] = profile.saturation

        if denoise and profile.denoise:
            image = image.filter(PILFilter.GaussianBlur(radius=profile.denoise_radius))
            adjustments["denoise_radius"] = profile.denoise_radius

        image = ImageEnhance.Sharpness(image).enhance(profile.sharpness)
        adjustments["sharpness"] = profile.sharpness

        logger.debug("Applied profile %r: %s", profile_name, adjustments)
        return image, adjustments
