"""Tests for metadata/exif_writer.py (ExifWriter)."""

from __future__ import annotations

import json
from pathlib import Path

import piexif
from PIL import Image

from picture_enhancer.core.models import (
    AnalysisResult,
    GeoLocation,
    LocationInfo,
)
from picture_enhancer.metadata.exif_writer import ExifWriter


def _save_jpeg(path: Path) -> None:
    Image.new("RGB", (4, 4), (128, 100, 80)).save(str(path), "JPEG")


def _make_analysis(**kwargs) -> AnalysisResult:
    return AnalysisResult(**kwargs)


# ── _extract_date_from_description ───────────────────────────────────────────


class TestExtractDate:
    def _parse(self, text: str) -> str | None:
        return ExifWriter._extract_date_from_description(text)

    def test_returns_none_when_no_date_line(self):
        assert self._parse("Some text without date") is None

    def test_returns_none_for_empty(self):
        assert self._parse(None) is None

    def test_plain_year(self):
        assert self._parse("Date: 1984") == "1984:01:01 00:00:00"

    def test_dutch_month_year(self):
        assert self._parse("Datum: Juni 1984") == "1984:06:01 00:00:00"

    def test_english_month_year(self):
        assert self._parse("Date: June 1984") == "1984:06:01 00:00:00"

    def test_iso_format(self):
        assert self._parse("Date: 1984-07-04") == "1984:07:04 00:00:00"

    def test_european_format(self):
        assert self._parse("Date: 04-07-1984") == "1984:07:04 00:00:00"

    def test_day_month_year(self):
        assert self._parse("Datum: 25 december 1986") == "1986:12:25 00:00:00"

    def test_month_day_year(self):
        assert self._parse("Date: July 4, 1984") == "1984:07:04 00:00:00"

    def test_range_notation_uses_first_month(self):
        result = self._parse("Datum: Juli-augustus 1986")
        assert result == "1986:07:01 00:00:00"

    def test_comma_between_month_and_year(self):
        result = self._parse("Datum: Juni, 1990")
        assert result == "1990:06:01 00:00:00"

    def test_case_insensitive_month(self):
        assert self._parse("Date: JUNE 1984") == "1984:06:01 00:00:00"


# ── ExifWriter.write ──────────────────────────────────────────────────────────


class TestExifWriterWrite:
    def test_write_returns_true(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        writer = ExifWriter()
        assert writer.write(src, _make_analysis()) is True

    def test_write_creates_valid_jpeg(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        ExifWriter().write(src, _make_analysis(keywords=["park", "summer"]))
        # Must be readable by piexif
        exif = piexif.load(str(src))
        assert "0th" in exif

    def test_image_description_contains_keywords(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        analysis = _make_analysis(keywords=["mountain", "snow"])
        ExifWriter().write(src, analysis)
        exif = piexif.load(str(src))
        desc = exif["0th"][piexif.ImageIFD.ImageDescription].decode("utf-8")
        assert "mountain" in desc

    def test_user_comment_contains_json(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        analysis = _make_analysis(keywords=["forest"])
        ExifWriter().write(src, analysis)
        exif = piexif.load(str(src))
        raw = exif["Exif"][piexif.ExifIFD.UserComment]
        json_part = raw[8:].decode("utf-8")  # skip ASCII prefix
        data = json.loads(json_part)
        assert "metadata" in data

    def test_gps_embedded_from_location(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        analysis = _make_analysis(
            location=LocationInfo(
                location_name="Amsterdam, Netherlands",
                country="Netherlands",
                city="Amsterdam",
                coordinates=GeoLocation(latitude=52.37, longitude=4.89),
            )
        )
        ExifWriter().write(src, analysis)
        exif = piexif.load(str(src))
        assert piexif.GPSIFD.GPSLatitude in exif["GPS"]
        assert piexif.GPSIFD.GPSLongitude in exif["GPS"]

    def test_date_embedded_from_description_context(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        analysis = _make_analysis(description_context="Date: 1984\nSome info")
        ExifWriter().write(src, analysis)
        exif = piexif.load(str(src))
        assert piexif.ExifIFD.DateTimeOriginal in exif["Exif"]

    def test_write_returns_false_on_bad_path(self):
        writer = ExifWriter()
        result = writer.write(Path("/nonexistent/photo.jpg"), _make_analysis())
        assert result is False


# ── ExifWriter.read ───────────────────────────────────────────────────────────


class TestExifWriterRead:
    def test_read_returns_dict(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        ExifWriter().write(src, _make_analysis(keywords=["test"]))
        result = ExifWriter().read(src)
        assert isinstance(result, dict)

    def test_read_returns_empty_dict_on_bad_path(self):
        result = ExifWriter().read(Path("/nonexistent.jpg"))
        assert result == {}

    def test_read_contains_image_description(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        ExifWriter().write(src, _make_analysis(keywords=["beach"]))
        result = ExifWriter().read(src)
        assert "ImageDescription" in result


# ── ExifWriter.copy_exif ──────────────────────────────────────────────────────


class TestExifWriterCopyExif:
    def test_copy_exif(self, tmp_path):
        src = tmp_path / "source.jpg"
        target = tmp_path / "target.jpg"
        out = tmp_path / "out.jpg"
        _save_jpeg(src)
        _save_jpeg(target)
        ExifWriter().write(src, _make_analysis(keywords=["forest"]))
        result = ExifWriter().copy_exif(src, target, out)
        assert result is True
        assert out.exists()


# ── GPS helper ────────────────────────────────────────────────────────────────


class TestAddGps:
    def test_add_gps_to_exif_dict(self):
        exif_dict: dict = {"GPS": {}}
        writer = ExifWriter()
        geo = GeoLocation(latitude=52.37, longitude=4.89)
        writer.add_gps(exif_dict, geo)
        assert piexif.GPSIFD.GPSLatitude in exif_dict["GPS"]
        lat_ref = exif_dict["GPS"][piexif.GPSIFD.GPSLatitudeRef]
        assert lat_ref == b"N"

    def test_negative_lat_lon_refs(self):
        exif_dict: dict = {"GPS": {}}
        writer = ExifWriter()
        geo = GeoLocation(latitude=-33.86, longitude=-70.65)
        writer.add_gps(exif_dict, geo)
        assert exif_dict["GPS"][piexif.GPSIFD.GPSLatitudeRef] == b"S"
        assert exif_dict["GPS"][piexif.GPSIFD.GPSLongitudeRef] == b"W"


# ── Description formatting ────────────────────────────────────────────────────


class TestFormatMetadataDescription:
    def _fmt(self, metadata, location=None, source=None, lang="en"):
        return ExifWriter(language=lang)._format_metadata_description(
            metadata, location, source
        )

    def test_objects_appear_in_output(self):
        desc = self._fmt({"objects": ["tree", "sky"]})
        assert "tree" in desc
        assert "sky" in desc

    def test_list_joined_with_comma(self):
        desc = self._fmt({"objects": ["a", "b", "c"]})
        assert "a, b, c" in desc

    def test_location_section_first(self):
        desc = self._fmt(
            {},
            location={"country": "France", "city_or_area": "Paris", "confidence": 90},
        )
        assert desc.startswith("LOCATION") or "LOCATION" in desc.split("\n")[0]

    def test_source_description_appended(self):
        desc = self._fmt({}, source="Some historical context")
        assert "Some historical context" in desc

    def test_truncation_at_max_length(self):
        writer = ExifWriter(max_description_length=50)
        desc = writer._format_metadata_description(
            {"objects": ["a" * 100]},
        )
        assert len(desc) <= 50

    def test_unknown_field_title_cased(self):
        desc = self._fmt({"custom_note": "hello world"})
        assert "Custom Note" in desc


# ── Sanitise ──────────────────────────────────────────────────────────────────


class TestSanitiseExifDict:
    def test_removes_bad_xresolution_as_int(self):
        exif: dict = {"0th": {282: 72, 283: 72}}  # XResolution / YResolution as int
        result = ExifWriter._sanitize_exif_dict(exif)
        assert 282 not in result["0th"]
        assert 283 not in result["0th"]

    def test_keeps_valid_resolutionunit(self):
        exif: dict = {"0th": {296: 2}}  # ResolutionUnit = inch — valid
        result = ExifWriter._sanitize_exif_dict(exif)
        assert 296 in result["0th"]

    def test_removes_invalid_resolutionunit(self):
        exif: dict = {"0th": {296: 99}}  # 99 is not a valid ResolutionUnit
        result = ExifWriter._sanitize_exif_dict(exif)
        assert 296 not in result["0th"]
