"""Protocol definitions (interfaces) for all pluggable components.

Python structural subtyping — any class that implements the required methods
is automatically compatible; no inheritance needed.

Provider categories:
    Analyzer         — AI image analysis  (OpenAI, Ollama, …)
    Geocoder         — Location → GPS     (Nominatim, Google, …)
    MetadataWriter   — Embed metadata     (EXIF, XMP, IPTC, …)
    MetadataReader   — Read metadata      (EXIF, …)
    ImageFilter      — Transform image    (brightness, contrast, …)
    EnhancerProtocol — High-level enhancement orchestration
    Reporter         — Generate reports   (Markdown, HTML, …)
    ProgressCallback — Batch progress events
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from PIL import Image

from .models import (
    AnalysisContext,
    AnalysisResult,
    EnhancementResult,
    GeoLocation,
    ImageData,
    PipelineContext,
)


@runtime_checkable
class Analyzer(Protocol):
    """Analyzes an image and returns structured metadata."""

    def analyze(self, image: ImageData, context: AnalysisContext) -> AnalysisResult: ...


@runtime_checkable
class Geocoder(Protocol):
    """Converts location names to GPS coordinates."""

    def geocode(self, location: str) -> GeoLocation | None: ...


@runtime_checkable
class GeocoderWithCache(Geocoder, Protocol):
    """Geocoder that additionally exposes cache operations."""

    def clear_cache(self) -> None: ...

    def cache_size(self) -> int: ...


@runtime_checkable
class MetadataWriter(Protocol):
    """Writes metadata into an image file."""

    def write(self, image_path: Path, analysis: AnalysisResult) -> bool: ...


@runtime_checkable
class MetadataReader(Protocol):
    """Reads metadata from an image file."""

    def read(self, image_path: Path) -> dict: ...


@runtime_checkable
class ImageFilter(Protocol):
    """Applies a single pixel-level transformation to a PIL image.

    Filters are composed into a FilterPipeline for sequential application.
    """

    @property
    def name(self) -> str:
        """Human-readable filter name, e.g. 'Brightness'."""
        ...

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply this filter and return the (possibly new) PIL image."""
        ...


@runtime_checkable
class EnhancerProtocol(Protocol):
    """High-level enhancer — receives a PipelineContext, saves output, returns result."""

    def enhance(self, ctx: PipelineContext) -> EnhancementResult: ...


@runtime_checkable
class Reporter(Protocol):
    """Generates a report from a list of analysis results."""

    def generate(self, results: list[AnalysisResult], output_path: Path) -> Path: ...


@runtime_checkable
class ProgressCallback(Protocol):
    """Callback interface for reporting progress during batch operations."""

    def on_start(self, total: int) -> None: ...

    def on_progress(self, current: int, total: int, message: str = "") -> None: ...

    def on_complete(self, succeeded: int, failed: int) -> None: ...

    def on_error(self, item: str, error: str) -> None: ...
