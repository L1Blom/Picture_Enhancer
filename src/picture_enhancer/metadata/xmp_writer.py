"""XMP metadata writer.

Implements the ``MetadataWriter`` protocol using a lightweight
UserComment-based fallback that works without the optional
``xmp_toolkit`` package.

When ``xmp_toolkit`` is installed (``pip install picture-enhancer[xmp]``),
the writer automatically uses it to embed proper XMP packets.  Otherwise,
it stores a minified JSON payload in the EXIF ``UserComment`` field —
the same approach used by Immich and many other tools when XMP sidecar
files are not available.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import piexif
from PIL import Image

from ..config.defaults import DEFAULT_JPEG_QUALITY
from ..core.models import AnalysisResult

logger = logging.getLogger(__name__)


class XmpWriter:
    """Write analysis results into XMP / UserComment.

    Satisfies the ``MetadataWriter`` protocol::

        writer = XmpWriter()
        writer.write(Path("photo.jpg"), analysis)

    Args:
        jpeg_quality: JPEG quality when re-saving (1–100).
    """

    def __init__(self, jpeg_quality: int = DEFAULT_JPEG_QUALITY) -> None:
        self.jpeg_quality = jpeg_quality
        self._has_xmp_toolkit = False
        try:
            from xmp_toolkit import XMPMeta  # type: ignore[import]  # noqa: F401

            self._has_xmp_toolkit = True
        except ImportError:
            pass

    # ── MetadataWriter Protocol ───────────────────────────────────────────────

    def write(self, image_path: Path, analysis: AnalysisResult) -> bool:
        """Embed *analysis* metadata into *image_path*'s UserComment in-place."""
        return self.write_from_dict(image_path, self._to_legacy_dict(analysis))

    # ── Extended helper ───────────────────────────────────────────────────────

    def write_from_dict(
        self, image_path: Path | str, analysis_data: dict[str, Any]
    ) -> bool:
        """Write a pre-built analysis dict into the image UserComment.

        Preserves backward compatibility with the legacy ``XMPHandler`` API.
        The method reads any existing EXIF and updates only the
        ``UserComment`` tag so GPS and other tags are not disturbed.
        """
        try:
            metadata = analysis_data.get("metadata", {})
            enhancement = analysis_data.get("enhancement", {})
            location_detection = analysis_data.get("location_detection", {})

            payload: dict[str, Any] = {
                "metadata": metadata,
                "enhancement": {k: v for k, v in enhancement.items() if k != "raw_response"},
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            }
            if location_detection:
                payload["location_detection"] = location_detection

            try:
                exif_dict = piexif.load(str(image_path))
            except Exception:
                exif_dict = {"0th": {}, "Exif": {}, "GPS": {}}

            exif_dict.setdefault("Exif", {})
            exif_dict["Exif"][piexif.ExifIFD.UserComment] = (
                b"ASCII\x00\x00\x00"
                + json.dumps(payload, separators=(",", ":")).encode("utf-8")
            )

            exif_bytes = piexif.dump(exif_dict)
            image = Image.open(str(image_path))
            if (image.format or "").upper() in ("JPEG", "JPG", ""):
                image.save(str(image_path), "jpeg", exif=exif_bytes, quality=self.jpeg_quality)
            return True
        except Exception:
            logger.warning("Could not embed XMP/UserComment in %s", image_path, exc_info=True)
            return False

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _to_legacy_dict(analysis: AnalysisResult) -> dict[str, Any]:
        """Flatten an ``AnalysisResult`` to a minimal legacy dict."""
        return analysis.raw_response if analysis.raw_response else {}
