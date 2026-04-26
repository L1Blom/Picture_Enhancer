"""EXIF metadata writer.

Implements ``MetadataWriter`` and ``MetadataReader`` protocols from
``core/interfaces.py`` using piexif to embed analysis results directly
into JPEG EXIF data.

Embedded tags:
  - ``ImageDescription`` (0x010E) — human-readable formatted text
  - ``UserComment`` (0x9286)      — minified JSON backup of all metadata
  - ``GPS IFD``                   — latitude/longitude from geocoding
  - ``DateTime`` / ``DateTimeOriginal`` — parsed from description.txt Date: line
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import piexif
from PIL import Image

from ..config.defaults import (
    DEFAULT_DESCRIPTION_MAX_LENGTH,
    DEFAULT_DESCRIPTION_TRUNCATE_AT,
    DEFAULT_GPS_DATUM,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_METADATA_LANGUAGE,
)
from ..core.models import AnalysisResult, GeoLocation
from ..data.prompt_loader import load_translations

logger = logging.getLogger(__name__)


class ExifWriter:
    """Write analysis results into JPEG EXIF tags.

    Satisfies both ``MetadataWriter`` and ``MetadataReader`` protocols::

        writer = ExifWriter(language="nl")
        writer.write(Path("photo.jpg"), analysis)

    Args:
        language:             BCP-47 language code for label translations.
        jpeg_quality:         JPEG quality when re-saving (1–100).
        max_description_length: Truncation limit for ``ImageDescription``.
    """

    def __init__(
        self,
        language: str = DEFAULT_METADATA_LANGUAGE,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        max_description_length: int = DEFAULT_DESCRIPTION_MAX_LENGTH,
    ) -> None:
        self.language = language
        self.jpeg_quality = jpeg_quality
        self.max_description_length = max_description_length

    # ── MetadataWriter Protocol ───────────────────────────────────────────────

    def write(self, image_path: Path, analysis: AnalysisResult) -> bool:
        """Embed *analysis* metadata into *image_path*'s EXIF in-place."""
        legacy = self._to_legacy_dict(analysis)
        return self.write_from_dict(image_path, image_path, legacy)

    # ── MetadataReader Protocol ───────────────────────────────────────────────

    def read(self, image_path: Path) -> dict[str, Any]:
        """Read EXIF tags from *image_path* as a flat string-keyed dict."""
        try:
            return self._parse_exif_dict(piexif.load(str(image_path)))
        except Exception:
            logger.warning("Could not read EXIF from %s", image_path, exc_info=True)
            return {}

    # ── Extended helpers ──────────────────────────────────────────────────────

    def write_from_dict(
        self,
        source_path: Path | str,
        output_path: Path | str,
        analysis_data: dict[str, Any],
    ) -> bool:
        """Write EXIF from a pre-built analysis dict.

        Preserves backward compatibility with callers that construct the dict
        themselves (e.g. pipeline steps that merge multiple sources).
        """
        try:
            image = Image.open(str(source_path))
            exif_dict: dict[str, dict] = {"0th": {}, "Exif": {}, "GPS": {}}
            exif_dict = self._prepare_exif_dict(exif_dict, analysis_data)
            exif_dict = self._sanitize_exif_dict(exif_dict)
            exif_bytes = piexif.dump(exif_dict)
            self._save_jpeg(image, str(output_path), exif_bytes)
            return True
        except Exception:
            logger.warning("Could not write EXIF to %s", output_path, exc_info=True)
            # Attempt save without EXIF rather than losing the file
            with contextlib.suppress(Exception):
                Image.open(str(source_path)).save(str(output_path))
            return False

    def copy_exif(
        self,
        source_path: Path | str,
        target_path: Path | str,
        output_path: Path | str,
    ) -> bool:
        """Copy EXIF from *source_path* onto *target_path*, writing to *output_path*."""
        try:
            exif_dict = self._sanitize_exif_dict(piexif.load(str(source_path)))
            exif_bytes = piexif.dump(exif_dict)
            image = Image.open(str(target_path))
            self._save_jpeg(image, str(output_path), exif_bytes)
            return True
        except Exception:
            logger.warning("Could not copy EXIF from %s", source_path, exc_info=True)
            return False

    def add_gps(self, exif_dict: dict, geo: GeoLocation) -> None:
        """Insert GPS data from a ``GeoLocation`` model into *exif_dict* in-place."""
        self._add_gps_to_exif(
            exif_dict,
            {"latitude": geo.latitude, "longitude": geo.longitude},
        )

    # ── AnalysisResult → legacy dict ──────────────────────────────────────────

    def _to_legacy_dict(self, analysis: AnalysisResult) -> dict[str, Any]:
        result: dict[str, Any] = {}
        metadata: dict[str, Any] = {}

        if analysis.keywords:
            metadata["objects"] = analysis.keywords
        if analysis.people:
            metadata["persons"] = analysis.people
        if analysis.mood:
            metadata["mood_atmosphere"] = analysis.mood
        if analysis.scene_type:
            metadata["scene_type"] = analysis.scene_type
        if analysis.description:
            metadata["location_setting"] = analysis.description
        if analysis.photography_style:
            metadata["photography_style"] = analysis.photography_style
        if analysis.composition_quality:
            metadata["composition_quality"] = analysis.composition_quality
        if analysis.era:
            if analysis.era.time_of_day:
                metadata["time_of_day"] = analysis.era.time_of_day
            if analysis.era.season:
                metadata["season_date"] = analysis.era.season
        result["metadata"] = metadata

        if analysis.location:
            result["location_detection"] = {
                "country": analysis.location.country or "",
                "region": analysis.location.region or "",
                "city_or_area": analysis.location.city or "",
                "confidence": analysis.location.confidence,
            }
            if analysis.location.coordinates:
                result["gps_coordinates"] = {
                    "latitude": analysis.location.coordinates.latitude,
                    "longitude": analysis.location.coordinates.longitude,
                }

        if analysis.enhancement_recommendations:
            result["enhancement"] = {
                "recommended_enhancements": [
                    e.raw_text for e in analysis.enhancement_recommendations
                ],
            }

        if analysis.description_context:
            result["source_description"] = analysis.description_context

        if analysis.slide_profile:
            result["slide_profiles"] = [
                {
                    "profile": analysis.slide_profile.profile_name,
                    "confidence": analysis.slide_profile.confidence,
                }
            ]

        # Merge raw_response keys that aren't already populated
        if analysis.raw_response:
            for key in ("metadata", "enhancement", "location_detection"):
                if key in analysis.raw_response and key not in result:
                    result[key] = analysis.raw_response[key]

        return result

    # ── EXIF construction ─────────────────────────────────────────────────────

    def _prepare_exif_dict(
        self, exif_dict: dict, analysis_data: dict[str, Any]
    ) -> dict:
        metadata = analysis_data.get("metadata", analysis_data)
        location_detection = analysis_data.get("location_detection") or {}
        source_description = analysis_data.get("source_description")

        if isinstance(metadata, dict):
            description = self._format_metadata_description(
                metadata, location_detection, source_description
            )
            exif_dict["0th"][piexif.ImageIFD.ImageDescription] = description.encode("utf-8")

        # UserComment: JSON backup (ASCII prefix required by the EXIF spec)
        backup: dict[str, Any] = {}
        if isinstance(metadata, dict):
            backup["metadata"] = {k: v for k, v in metadata.items() if k != "raw_response"}
        if location_detection:
            backup["location_detection"] = location_detection
        if source_description:
            backup["source_description"] = source_description

        exif_dict["Exif"][piexif.ExifIFD.UserComment] = (
            b"ASCII\x00\x00\x00" + json.dumps(backup, separators=(",", ":")).encode("utf-8")
        )

        coordinates = analysis_data.get("gps_coordinates")
        if coordinates:
            self._add_gps_to_exif(exif_dict, coordinates)

        date_str = self._extract_date_from_description(source_description)
        if date_str:
            for tag in (piexif.ImageIFD.DateTime,):
                exif_dict["0th"][tag] = date_str.encode("utf-8")
            for tag in (piexif.ExifIFD.DateTimeOriginal, piexif.ExifIFD.DateTimeDigitized):
                exif_dict["Exif"][tag] = date_str.encode("utf-8")

        return exif_dict

    # ── Description formatting ────────────────────────────────────────────────

    def _format_metadata_description(
        self,
        metadata: dict[str, Any],
        location_detection: dict[str, Any] | None = None,
        source_description: str | None = None,
    ) -> str:
        lines: list[str] = []
        t = load_translations(self.language)

        if location_detection:
            parts = [
                p
                for p in (
                    location_detection.get("country", ""),
                    location_detection.get("region", ""),
                    location_detection.get("city_or_area", ""),
                )
                if p and p.lower() not in ("uncertain", "unknown")
            ]
            confidence = location_detection.get("confidence", "")
            if parts:
                conf_key = t.get('Confidence', 'Confidence')
                conf_str = f" ({conf_key}: {confidence}%)" if confidence else ""
                lines.append(f"{t.get('LOCATION', 'LOCATION')}: {', '.join(parts)}{conf_str}")
            elif confidence:
                lines.append(
                    f"{t.get('Location uncertain', 'Location uncertain')} "
                    f"({t.get('Confidence', 'Confidence')}: {confidence}%)"
                )
            if lines:
                lines.append("")

        field_labels: dict[str, str] = {
            "objects": t.get("Objects", "Objects"),
            "persons": t.get("Persons", "Persons"),
            "weather": t.get("Weather", "Weather"),
            "mood_atmosphere": t.get("Mood/Atmosphere", "Mood/Atmosphere"),
            "mood": t.get("Mood/Atmosphere", "Mood/Atmosphere"),
            "time_of_day": t.get("Time of Day", "Time of Day"),
            "season_date": t.get("Season/Date", "Season/Date"),
            "scene_type": t.get("Scene Type", "Scene Type"),
            "location_setting": t.get("Setting", "Setting"),
            "activity_action": t.get("Activity", "Activity"),
            "activity": t.get("Activity", "Activity"),
            "photography_style": t.get("Photography Style", "Photography Style"),
            "composition_quality": t.get("Composition Quality", "Composition Quality"),
        }

        for key, label in field_labels.items():
            if key in metadata:
                val = metadata[key]
                val_str = ", ".join(str(v) for v in val) if isinstance(val, list) else str(val)
                lines.append(f"{label}: {val_str}")

        for key, val in metadata.items():
            if key not in field_labels:
                label = key.replace("_", " ").title()
                if isinstance(val, list):
                    val_str = ", ".join(str(v) for v in val[:5])
                    if len(val) > 5:
                        val_str += f", ... (+{len(val) - 5} more)"
                elif isinstance(val, dict):
                    val_str = str(val)
                else:
                    val_str = str(val)
                lines.append(f"{label}: {val_str}")

        if source_description:
            lines.append("")
            header = t.get(
                "SOURCE_DESCRIPTION_HEADER",
                "SOURCE DESCRIPTION (from description.txt)",
            )
            lines.append(f"{header}:")
            lines.append(source_description)

        description = "\n".join(lines)
        if len(description) > self.max_description_length:
            description = description[: self.max_description_length]
            last_nl = description.rfind("\n")
            if last_nl > DEFAULT_DESCRIPTION_TRUNCATE_AT:
                description = description[:last_nl] + "\n[... truncated]"
        return description

    # ── Date parsing ──────────────────────────────────────────────────────────

    @staticmethod
    def _extract_date_from_description(source_description: str | None) -> str | None:
        """Parse a ``Date:`` / ``Datum:`` line into EXIF datetime format.

        Accepts many European and ISO date variants::

            "1984", "June 1984", "Juli 1984", "25 december 1986",
            "July 4, 1984", "04-07-1984", "1984-07-04"

        Returns ``"YYYY:MM:DD 00:00:00"`` or ``None``.
        """
        if not source_description:
            return None
        m = re.search(r"(?im)^(?:date|datum)\s*:\s*(.+)$", source_description)
        if not m:
            return None
        raw = m.group(1).strip()
        if not raw:
            return None

        # Normalise: "Juni, 1990" → "Juni 1990"
        raw = re.sub(r"([a-zA-Z]+),\s*(\d{4})", r"\1 \2", raw)
        # Strip range notation: "Juli-augustus 1986" → "Juli 1986"
        raw = re.sub(r"([a-zA-Z]+)[,\-]\s*[a-zA-Z]+\s+(\d{4})", r"\1 \2", raw)

        _MONTHS: dict[str, int] = {
            "januari": 1, "january": 1, "jan": 1,
            "februari": 2, "february": 2, "feb": 2,
            "maart": 3, "march": 3, "mar": 3,
            "april": 4, "apr": 4,
            "mei": 5, "may": 5,
            "juni": 6, "june": 6, "jun": 6,
            "juli": 7, "july": 7, "jul": 7,
            "augustus": 8, "august": 8, "aug": 8,
            "augsutus": 8, "aguustus": 8, "augutus": 8,  # common typos
            "september": 9, "sep": 9, "sept": 9,
            "oktober": 10, "october": 10, "oct": 10, "okt": 10,
            "november": 11, "nov": 11,
            "december": 12, "dec": 12,
        }

        year, month, day = None, 1, 1

        # ISO: "YYYY-MM-DD"
        mp = re.match(r"(\d{4})-(\d{2})-(\d{2})", raw)
        if mp:
            year, month, day = int(mp.group(1)), int(mp.group(2)), int(mp.group(3))
        else:
            # European: "DD-MM-YYYY"
            mp = re.match(r"(\d{2})-(\d{2})-(\d{4})", raw)
            if mp:
                day, month, year = int(mp.group(1)), int(mp.group(2)), int(mp.group(3))

        # "25 december 1986" (day month year)
        if year is None:
            mp = re.search(r"(\d{1,2})\s+([a-zA-Z]+)\s+(\d{4})", raw)
            if mp and mp.group(2).lower() in _MONTHS:
                day, month, year = int(mp.group(1)), _MONTHS[mp.group(2).lower()], int(mp.group(3))

        # "July 4, 1984" / "July 1984"
        if year is None:
            mp = re.search(r"([a-zA-Z]+)\s+(\d{1,2}),?\s+(\d{4})", raw)
            if mp and mp.group(1).lower() in _MONTHS:
                month, day, year = _MONTHS[mp.group(1).lower()], int(mp.group(2)), int(mp.group(3))
        if year is None:
            mp = re.search(r"([a-zA-Z]+)\s+(\d{4})", raw)
            if mp and mp.group(1).lower() in _MONTHS:
                month, year = _MONTHS[mp.group(1).lower()], int(mp.group(2))
        if year is None:
            mp = re.search(r"(\d{4})\s+([a-zA-Z]+)", raw)
            if mp and mp.group(2).lower() in _MONTHS:
                month, year = _MONTHS[mp.group(2).lower()], int(mp.group(1))

        # Plain year: "1984"
        if year is None:
            mp = re.fullmatch(r"\d{4}", raw.strip())
            if mp:
                year = int(mp.group(0))

        return f"{year:04d}:{month:02d}:{day:02d} 00:00:00" if year else None

    # ── GPS helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _add_gps_to_exif(exif_dict: dict, coordinates: dict[str, float]) -> None:
        lat = coordinates.get("latitude")
        lon = coordinates.get("longitude")
        if lat is None or lon is None:
            return

        def _dms(decimal: float) -> tuple:
            abs_val = abs(decimal)
            deg = int(abs_val)
            min_dec = (abs_val - deg) * 60
            mins = int(min_dec)
            secs = int((min_dec - mins) * 60 * 100)
            return ((deg, 1), (mins, 1), (secs, 100))

        gps = exif_dict.setdefault("GPS", {})
        gps[piexif.GPSIFD.GPSLatitude] = _dms(lat)
        gps[piexif.GPSIFD.GPSLatitudeRef] = b"N" if lat >= 0 else b"S"
        gps[piexif.GPSIFD.GPSLongitude] = _dms(lon)
        gps[piexif.GPSIFD.GPSLongitudeRef] = b"E" if lon >= 0 else b"W"
        gps[piexif.GPSIFD.GPSVersionID] = b"\x02\x02\x00\x00"
        gps[piexif.GPSIFD.GPSMapDatum] = DEFAULT_GPS_DATUM.encode()

    # ── Sanitisation ──────────────────────────────────────────────────────────

    @staticmethod
    def _sanitize_exif_dict(exif_dict: dict) -> dict:
        """Remove malformed EXIF values that piexif cannot serialise."""
        for ifd in ("0th", "1st", "Exif", "GPS", "Interop"):
            if ifd not in exif_dict:
                continue
            bad = [
                tag
                for tag, val in exif_dict[ifd].items()
                if (isinstance(val, int) and tag in (282, 283))
                or (isinstance(val, int) and tag == 296 and val not in (1, 2, 3))
            ]
            for tag in bad:
                del exif_dict[ifd][tag]
        return exif_dict

    # ── Read helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _parse_exif_dict(exif_dict: dict) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for ifd_name in ("0th", "Exif"):
            if ifd_name not in exif_dict:
                continue
            for tag, value in exif_dict[ifd_name].items():
                try:
                    tag_name: str = piexif.TAGS[ifd_name][tag]["name"]
                except (KeyError, TypeError):
                    tag_name = str(tag)
                result[tag_name] = value.decode("utf-8") if isinstance(value, bytes) else value
        return result

    # ── Save helper ───────────────────────────────────────────────────────────

    def _save_jpeg(
        self, image: Image.Image, output_path: str, exif_bytes: bytes
    ) -> None:
        if image.mode in ("RGBA", "LA", "P"):
            rgb = Image.new("RGB", image.size, (255, 255, 255))
            mask = image.split()[-1] if image.mode in ("RGBA", "LA") else None
            rgb.paste(image, mask=mask)
            rgb.save(output_path, "jpeg", exif=exif_bytes, quality=self.jpeg_quality)
        elif image.mode != "RGB":
            image.convert("RGB").save(
                output_path, "jpeg", exif=exif_bytes, quality=self.jpeg_quality
            )
        else:
            image.save(output_path, "jpeg", exif=exif_bytes, quality=self.jpeg_quality)
