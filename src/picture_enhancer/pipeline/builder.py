"""Pipeline factory — assembles a ready-to-run ``Pipeline`` from ``Settings``.

Usage::

    from picture_enhancer.config import get_settings
    from picture_enhancer.pipeline import build_pipeline

    pipeline = build_pipeline(get_settings())
    ctx = pipeline.run(image_path=Path("photo.jpg"), output_dir=Path("out/"))
"""

from __future__ import annotations

import logging

import ollama

from ..config.settings import Settings
from ..core.memory import force_gc, unload_ollama_model
from ..core.pipeline import Pipeline, PipelineStep
from .steps import (
    make_analyze_step,
    make_enhance_step,
    make_geocode_step,
    make_load_image_step,
    make_restore_step,
    make_save_json_step,
    make_write_metadata_step,
)

logger = logging.getLogger(__name__)


def build_pipeline(settings: Settings, *, description_path=None) -> Pipeline:
    """Assemble a full processing ``Pipeline`` from *settings*.

    The pipeline performs these steps in order:

    1. **load_image**     — read image bytes → ``ImageData``
    2. **analyze**        — AI vision analysis → ``AnalysisResult``
    3. **geocode**        — Nominatim GPS lookup (when location detected)
    4. **enhance**        — AI-guided filter pipeline (when recommendations present)
    5. **restore**        — slide profile restoration (when profile detected)
    6. **write_metadata** — EXIF + XMP tagging
    7. **save_json**      — persist ``AnalysisResult`` as JSON

    Steps 4 and 5 are skipped when their config flags are ``False``.

    Args:
        settings:         Root ``Settings`` instance.
        description_path: Optional ``description.txt`` path injected into
                          the analysis context.  Pass ``None`` to let the
                          caller manage context directly.

    Returns:
        Configured :class:`~picture_enhancer.core.pipeline.Pipeline`.
    """
    provider = settings.analyzer_provider.lower()
    analyzer = _create_analyzer(settings, provider)

    from ..geo.nominatim import NominatimGeocoder

    geocoder = NominatimGeocoder(
        cache_path=settings.geo.cache_path,
        confidence_threshold=settings.geo.confidence_threshold,
        user_agent=settings.geo.user_agent,
        timeout=settings.geo.timeout_seconds,
        max_results=settings.geo.max_results,
    )

    enh_cfg = settings.enhancement
    slide_cfg = settings.slide_restoration
    meta_cfg = settings.metadata

    pipeline = Pipeline()

    pipeline.add(PipelineStep(name="load_image", fn=make_load_image_step()))
    pipeline.add(PipelineStep(
        name="analyze",
        fn=make_analyze_step(analyzer, description_path=description_path),
        skip_on_error=False,
    ))
    pipeline.add(PipelineStep(
        name="geocode",
        fn=make_geocode_step(geocoder),
        skip_on_error=True,
    ))

    if enh_cfg.enabled:
        pipeline.add(PipelineStep(
            name="enhance",
            fn=make_enhance_step(jpeg_quality=enh_cfg.jpeg_quality),
            skip_on_error=True,
        ))

    if slide_cfg.enabled:
        pipeline.add(PipelineStep(
            name="restore",
            fn=make_restore_step(
                profiles_dir=slide_cfg.profiles_dir,
                confidence_threshold=slide_cfg.confidence_threshold,
                jpeg_quality=slide_cfg.jpeg_quality,
            ),
            skip_on_error=True,
        ))

    pipeline.add(PipelineStep(
        name="write_metadata",
        fn=make_write_metadata_step(
            write_exif=meta_cfg.write_exif,
            write_xmp=meta_cfg.write_xmp,
            language=meta_cfg.language,
            jpeg_quality=meta_cfg.jpeg_quality,
        ),
        skip_on_error=True,
    ))
    pipeline.add(PipelineStep(
        name="save_json",
        fn=make_save_json_step(),
        skip_on_error=True,
    ))

    # Teardown: release Ollama model from VRAM after the full run
    if provider == "ollama" and settings.ollama.unload_after_batch:
        host = settings.ollama.host
        model = settings.ollama.model

        def _ollama_teardown() -> None:
            logger.info("build_pipeline: unloading Ollama model '%s'", model)
            unload_ollama_model(host, model)
            force_gc()

        pipeline.teardown = _ollama_teardown
    else:
        pipeline.teardown = force_gc

    return pipeline


# ── Analyzer factory ──────────────────────────────────────────────────────────


def _create_analyzer(settings: Settings, provider: str):
    """Instantiate the configured analyzer.

    Raises:
        ValueError: If the provider is not ``"openai"`` or ``"ollama"``.
    """
    if provider == "openai":
        from ..analyzers.openai_analyzer import OpenAIAnalyzer

        return OpenAIAnalyzer(
            api_key=settings.openai.api_key.get_secret_value(),
            model=settings.openai.model,
            max_tokens=settings.openai.max_tokens,
        )

    if provider == "ollama":
        from ..analyzers.ollama_analyzer import OllamaAnalyzer

        client = ollama.Client(
            host=settings.ollama.host,
            timeout=settings.ollama.timeout,
        )
        return OllamaAnalyzer(
            client=client,
            model=settings.ollama.model,
            max_tokens=settings.openai.max_tokens,
            num_ctx=settings.ollama.num_ctx,
            keep_alive=settings.ollama.keep_alive,
            unload_after_use=settings.ollama.unload_after_batch,
            ollama_host=settings.ollama.host,
        )

    raise ValueError(f"Unknown analyzer provider: {provider!r}")
