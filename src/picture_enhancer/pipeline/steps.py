"""Concrete pipeline step functions for the picture-enhancer workflow.

Each function has the signature ``(PipelineContext) -> PipelineContext``
and is directly usable as a ``PipelineStep.fn`` in the ``Pipeline`` engine
from ``core/pipeline.py``.

Canonical step order (see ``builder.py``)::

    load_image   → analyze → geocode → enhance → restore → write_metadata → save_json

All steps are *pure* with respect to the context: they return a (possibly new)
``PipelineContext`` instance rather than mutating the passed object.  The
single exception is the ``errors`` list which may be extended in-place.
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
from pathlib import Path

from ..core.models import (
    EnhancementResult,
    ImageData,
    PipelineContext,
)

logger = logging.getLogger(__name__)

# MIME types accepted as input images
_SUPPORTED_MIME_PREFIXES = ("image/jpeg", "image/png", "image/webp", "image/gif")


# ── Step 1: load_image ────────────────────────────────────────────────────────


def make_load_image_step():
    """Return a step that reads the image from disk into ``ctx.image_data``."""

    def load_image(ctx: PipelineContext) -> PipelineContext:
        """Read image bytes and attach base64-encoded ``ImageData`` to context."""
        path = ctx.image_path
        if not path.exists():
            ctx.errors.append(f"load_image: file not found: {path}")
            return ctx

        mime, _ = mimetypes.guess_type(str(path))
        if not mime:
            mime = "image/jpeg"  # safe default for JPEG files without extension
        if not any(mime.startswith(p) for p in _SUPPORTED_MIME_PREFIXES):
            ctx.errors.append(f"load_image: unsupported mime type '{mime}' for {path}")
            return ctx

        try:
            from PIL import Image as PILImage

            with PILImage.open(path) as img:
                width, height = img.size

            raw = path.read_bytes()
            b64 = base64.b64encode(raw).decode("ascii")
        except Exception as exc:
            ctx.errors.append(f"load_image: {exc}")
            return ctx

        image_data = ImageData(
            path=path,
            mime_type=mime,
            base64_data=b64,
            width=width,
            height=height,
        )
        ctx.image_data = image_data
        logger.debug("load_image: loaded %s (%dx%d)", path.name, width, height)
        return ctx

    return load_image


# ── Step 2: analyze ───────────────────────────────────────────────────────────


def make_analyze_step(analyzer, *, description_path: Path | None = None):
    """Return a step that runs ``analyzer.analyze(image_data, context)``.

    Args:
        analyzer:         An object satisfying the ``Analyzer`` protocol.
        description_path: Optional path to a ``description.txt`` file whose
                          content is injected into ``AnalysisContext.description_text``.
    """

    def analyze(ctx: PipelineContext) -> PipelineContext:
        if ctx.image_data is None:
            ctx.errors.append("analyze: no image_data — did load_image step fail?")
            return ctx

        context = ctx.analysis_context

        # Inject description text if a file was supplied and not already set
        if (
            description_path is not None
            and not context.description_text
            and description_path.exists()
        ):
            text = description_path.read_text(encoding="utf-8").strip()
            if text:
                context = context.model_copy(update={"description_text": text})

        try:
            result = analyzer.analyze(ctx.image_data, context)
        except Exception as exc:
            ctx.errors.append(f"analyze: {exc}")
            logger.exception("analyze step failed for %s", ctx.image_path)
            return ctx

        # Record which image was analyzed
        result = result.model_copy(update={"source_path": ctx.image_path})
        ctx.analysis = result
        logger.debug("analyze: completed for %s", ctx.image_path.name)
        return ctx

    return analyze


# ── Step 3: geocode ───────────────────────────────────────────────────────────


def make_geocode_step(geocoder):
    """Return a step that enriches ``ctx.analysis.location`` with GPS coords.

    Args:
        geocoder: An object satisfying the ``Geocoder`` protocol (e.g.
                  ``NominatimGeocoder``).
    """

    def geocode(ctx: PipelineContext) -> PipelineContext:
        if ctx.analysis is None:
            return ctx
        if not ctx.analysis_context.detect_location:
            return ctx

        location = ctx.analysis.location
        if location is None:
            return ctx
        if location.coordinates is not None:
            return ctx  # already geocoded

        if not location.location_name or not location.location_name.strip():
            return ctx

        try:
            coords = geocoder.geocode(location.location_name)
            if coords is None:
                logger.debug("geocode: no result for '%s'", location.location_name)
                return ctx
            updated_location = location.model_copy(update={"coordinates": coords})
            ctx.analysis = ctx.analysis.model_copy(update={"location": updated_location})
            logger.debug(
                "geocode: resolved '%s' → (%.4f, %.4f)",
                location.location_name,
                coords.latitude,
                coords.longitude,
            )
        except Exception as exc:
            ctx.errors.append(f"geocode: {exc}")
            logger.exception("geocode step failed for %s", ctx.image_path)

        return ctx

    return geocode


# ── Step 4: enhance ───────────────────────────────────────────────────────────


def make_enhance_step(
    *,
    output_suffix: str = "_enhanced",
    jpeg_quality: int = 92,
):
    """Return a step that applies AI-guided enhancements via ``FilterPipeline``.

    The enhanced image is saved to ``ctx.output_dir / <stem><suffix>.jpg``.
    """

    def enhance(ctx: PipelineContext) -> PipelineContext:
        if ctx.analysis is None or not ctx.analysis.enhancement_recommendations:
            logger.debug("enhance: no recommendations — skipping %s", ctx.image_path.name)
            return ctx

        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = ctx.output_dir / f"{ctx.image_path.stem}{output_suffix}.jpg"

        try:
            from ..enhancers.filter_pipeline import RecommendationParser, apply_and_save

            # Build text representations from the typed Enhancement objects so the
            # text-based parser can create the correct filters.
            recs: list[str] = []
            for e in ctx.analysis.enhancement_recommendations:
                if e.raw_text:
                    recs.append(e.raw_text)
                elif e.amount_percent is not None:
                    sign = "+" if e.direction == "increase" else "-"
                    recs.append(f"{e.action} {sign}{int(e.amount_percent)}%")
                else:
                    recs.append(e.action)

            filter_pipeline = RecommendationParser().parse(recs)
            if not filter_pipeline:
                logger.debug("enhance: empty filter pipeline — skipping")
                return ctx

            result = apply_and_save(
                ctx.image_path, filter_pipeline, output_path, jpeg_quality=jpeg_quality
            )
            ctx.enhancement = result
            logger.debug("enhance: saved to %s", output_path)
        except Exception as exc:
            ctx.errors.append(f"enhance: {exc}")
            logger.exception("enhance step failed for %s", ctx.image_path)

        return ctx

    return enhance


# ── Step 5: restore ───────────────────────────────────────────────────────────


def make_restore_step(
    *,
    profiles_dir: Path | None = None,
    confidence_threshold: int = 60,
    output_suffix: str = "_restored",
    jpeg_quality: int = 92,
):
    """Return a step that applies slide profile restoration when the AI detected one.

    Args:
        profiles_dir:         Directory of custom YAML slide profiles.
        confidence_threshold: Minimum AI confidence to trigger restoration.
        output_suffix:        Stem suffix for the restored output file.
        jpeg_quality:         JPEG quality for the output file.
    """

    def restore(ctx: PipelineContext) -> PipelineContext:
        if ctx.analysis is None:
            return ctx

        sp = ctx.analysis.slide_profile
        if sp is None or sp.confidence < confidence_threshold:
            logger.debug(
                "restore: slide profile confidence %d < %d — skipping %s",
                sp.confidence if sp else 0,
                confidence_threshold,
                ctx.image_path.name,
            )
            return ctx

        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = ctx.output_dir / f"{ctx.image_path.stem}{output_suffix}.jpg"

        try:
            from ..enhancers.profile_restorer import SlideRestorer

            restorer = SlideRestorer(
                profiles_dir=profiles_dir,
                jpeg_quality=jpeg_quality,
            )
            restored_path = restorer.restore(
                ctx.image_path,
                profile_name=sp.profile_name,
                output_path=output_path,
            )
            if restored_path is not None:
                ctx.enhancement = EnhancementResult(
                    source_path=ctx.image_path,
                    output_path=restored_path,
                    profile_used=sp.profile_name,
                )
            logger.debug("restore: saved to %s", output_path)
        except Exception as exc:
            ctx.errors.append(f"restore: {exc}")
            logger.exception("restore step failed for %s", ctx.image_path)

        return ctx

    return restore


# ── Step 6: write_metadata ────────────────────────────────────────────────────


def make_write_metadata_step(
    *,
    write_exif: bool = True,
    write_xmp: bool = True,
    language: str = "en",
    jpeg_quality: int = 92,
):
    """Return a step that writes EXIF and/or XMP metadata to the source image.

    Metadata is always written to the original ``ctx.image_path``.  It is also
    propagated to the enhanced/restored output when one exists.
    """

    def write_metadata(ctx: PipelineContext) -> PipelineContext:
        if ctx.analysis is None:
            ctx.errors.append("write_metadata: no analysis result — skipping")
            return ctx

        paths_to_tag: list[Path] = [ctx.image_path]
        if ctx.enhancement is not None and ctx.enhancement.output_path.exists():
            paths_to_tag.append(ctx.enhancement.output_path)

        try:
            from ..metadata.exif_writer import ExifWriter
            from ..metadata.xmp_writer import XmpWriter

            exif_writer = ExifWriter(language=language, jpeg_quality=jpeg_quality)
            xmp_writer = XmpWriter()

            ok = True
            for p in paths_to_tag:
                if write_exif and not exif_writer.write(p, ctx.analysis):
                    logger.warning("write_metadata: EXIF write failed for %s", p)
                    ok = False
                if write_xmp and not xmp_writer.write(p, ctx.analysis):
                    logger.warning("write_metadata: XMP write failed for %s", p)
                    ok = False

            ctx.metadata_written = ok
            logger.debug(
                "write_metadata: tagged %d path(s) for %s",
                len(paths_to_tag),
                ctx.image_path.name,
            )
        except Exception as exc:
            ctx.errors.append(f"write_metadata: {exc}")
            logger.exception("write_metadata step failed for %s", ctx.image_path)

        return ctx

    return write_metadata


# ── Step 7: save_json ─────────────────────────────────────────────────────────


def make_save_json_step(*, filename_suffix: str = "_analysis"):
    """Return a step that saves ``ctx.analysis`` as a JSON file to ``ctx.output_dir``.

    The file is named ``<image_stem><suffix>.json``.
    """

    def save_json(ctx: PipelineContext) -> PipelineContext:
        if ctx.analysis is None:
            return ctx

        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = ctx.output_dir / f"{ctx.image_path.stem}{filename_suffix}.json"

        try:
            data = ctx.analysis.model_dump(mode="json")
            json_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            logger.debug("save_json: wrote %s", json_path)
        except Exception as exc:
            ctx.errors.append(f"save_json: {exc}")
            logger.exception("save_json step failed for %s", ctx.image_path)

        return ctx

    return save_json
