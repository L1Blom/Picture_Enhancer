"""Tests for metadata/xmp_writer.py (XmpWriter)."""

from __future__ import annotations

import json
from pathlib import Path

import piexif
from PIL import Image

from picture_enhancer.core.models import AnalysisResult
from picture_enhancer.metadata.xmp_writer import XmpWriter


def _save_jpeg(path: Path) -> None:
    Image.new("RGB", (4, 4), (100, 120, 140)).save(str(path), "JPEG")


def _make_analysis(**kwargs) -> AnalysisResult:
    return AnalysisResult(**kwargs)


class TestXmpWriterWrite:
    def test_write_returns_true(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        assert XmpWriter().write(src, _make_analysis()) is True

    def test_write_embeds_user_comment(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        analysis = _make_analysis(
            raw_response={"metadata": {"objects": ["cat"]}, "enhancement": {}}
        )
        XmpWriter().write(src, analysis)
        exif = piexif.load(str(src))
        raw = exif["Exif"][piexif.ExifIFD.UserComment]
        json_part = raw[8:].decode("utf-8")
        data = json.loads(json_part)
        assert "metadata" in data

    def test_write_returns_false_on_bad_path(self):
        result = XmpWriter().write(Path("/no/such/file.jpg"), _make_analysis())
        assert result is False

    def test_write_from_dict_returns_true(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        data = {"metadata": {"objects": ["dog"]}, "enhancement": {}}
        assert XmpWriter().write_from_dict(src, data) is True

    def test_write_from_dict_embeds_timestamp(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        XmpWriter().write_from_dict(src, {"metadata": {}, "enhancement": {}})
        exif = piexif.load(str(src))
        raw = exif["Exif"][piexif.ExifIFD.UserComment]
        data = json.loads(raw[8:].decode("utf-8"))
        assert "timestamp" in data

    def test_write_from_dict_includes_location(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        analysis_data = {
            "metadata": {},
            "enhancement": {},
            "location_detection": {"country": "Germany"},
        }
        XmpWriter().write_from_dict(src, analysis_data)
        exif = piexif.load(str(src))
        raw = exif["Exif"][piexif.ExifIFD.UserComment]
        data = json.loads(raw[8:].decode("utf-8"))
        assert data.get("location_detection", {}).get("country") == "Germany"

    def test_existing_exif_gps_preserved(self, tmp_path):
        """GPS data written by ExifWriter should survive an XmpWriter update."""
        from picture_enhancer.core.models import GeoLocation, LocationInfo
        from picture_enhancer.metadata.exif_writer import ExifWriter

        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        analysis = _make_analysis(
            location=LocationInfo(
                location_name="Belgium",
                country="Belgium",
                coordinates=GeoLocation(latitude=50.85, longitude=4.35),
            )
        )
        ExifWriter().write(src, analysis)

        # Now update UserComment via XmpWriter — GPS must survive
        XmpWriter().write_from_dict(src, {"metadata": {}, "enhancement": {}})
        exif = piexif.load(str(src))
        assert piexif.GPSIFD.GPSLatitude in exif.get("GPS", {})

    def test_raw_response_excluded_from_enhancement(self, tmp_path):
        src = tmp_path / "photo.jpg"
        _save_jpeg(src)
        data = {
            "metadata": {},
            "enhancement": {"recommended_enhancements": ["BRIGHTNESS: 20%"], "raw_response": "x"},
        }
        XmpWriter().write_from_dict(src, data)
        exif = piexif.load(str(src))
        raw = exif["Exif"][piexif.ExifIFD.UserComment]
        payload = json.loads(raw[8:].decode("utf-8"))
        assert "raw_response" not in payload.get("enhancement", {})
