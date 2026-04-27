"""Tests for reporting.report.ReportGenerator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """A minimal pipeline output directory with one image + JSON."""
    img_path = tmp_path / "photo_analysis.json"
    analysis = {
        "title": "Test Photo",
        "description": "A test description.",
        "keywords": ["test", "photo"],
        "scene_type": "outdoor",
        "mood": "cheerful",
        "location": {
            "location_name": "Amsterdam",
            "coordinates": {"latitude": 52.3676, "longitude": 4.9041},
        },
        "enhancement_recommendations": [
            {"raw_text": "increase brightness slightly"},
        ],
        "slide_profile": {"profile_name": "faded", "confidence": 75},
    }
    img_path.write_text(json.dumps(analysis), encoding="utf-8")

    # Small real JPEG for thumbnail tests
    src = tmp_path / "photo.jpg"
    Image.new("RGB", (100, 80), color=(120, 100, 80)).save(src, "JPEG")

    return tmp_path


# ── ReportGenerator.generate_report ──────────────────────────────────────────

def test_generate_report_returns_markdown(output_dir: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    gen = ReportGenerator()
    md = gen.generate_report(output_dir)

    assert "# Picture Analysis Report" in md
    assert "photo" in md
    assert "Test Photo" in md


def test_generate_report_saves_file(output_dir: Path, tmp_path: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    out = tmp_path / "reports" / "report.md"
    gen = ReportGenerator()
    gen.generate_report(output_dir, report_path=out)

    assert out.exists()
    assert "Picture Analysis Report" in out.read_text()


def test_generate_report_empty_directory(tmp_path: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    gen = ReportGenerator()
    md = gen.generate_report(tmp_path)

    assert "**Images processed:** 0" in md


def test_generate_report_includes_location(output_dir: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    md = ReportGenerator().generate_report(output_dir)
    assert "Amsterdam" in md


def test_generate_report_includes_keywords(output_dir: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    md = ReportGenerator().generate_report(output_dir)
    assert "test" in md
    assert "photo" in md


def test_generate_report_includes_enhancement_recs(output_dir: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    md = ReportGenerator().generate_report(output_dir)
    assert "increase brightness" in md


def test_generate_report_includes_slide_profile(output_dir: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    md = ReportGenerator().generate_report(output_dir)
    assert "faded" in md


def test_generate_report_folder_description(output_dir: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    (output_dir / "description.txt").write_text("Family holiday 1985", encoding="utf-8")
    md = ReportGenerator().generate_report(output_dir)
    assert "Family holiday 1985" in md


def test_generate_report_skips_invalid_json(tmp_path: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    (tmp_path / "bad_analysis.json").write_text("{not valid json", encoding="utf-8")
    gen = ReportGenerator()
    md = gen.generate_report(tmp_path)  # should not raise
    assert "**Images processed:** 0" in md


# ── ReportGenerator.generate_gallery ─────────────────────────────────────────

def test_generate_gallery_returns_markdown(output_dir: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    md = ReportGenerator().generate_gallery(output_dir)
    assert "# Picture Gallery" in md
    assert "photo" in md


def test_generate_gallery_saves_file(output_dir: Path, tmp_path: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    out = tmp_path / "gallery.md"
    ReportGenerator().generate_gallery(output_dir, report_path=out)
    assert out.exists()


def test_generate_gallery_table_headers(output_dir: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    md = ReportGenerator().generate_gallery(output_dir)
    assert "| # |" in md
    assert "| Name |" in md or "Name" in md


def test_generate_gallery_empty_directory(tmp_path: Path) -> None:
    from picture_enhancer.reporting import ReportGenerator

    md = ReportGenerator().generate_gallery(tmp_path)
    assert "**Total images:** 0" in md


# ── Thumbnail creation ────────────────────────────────────────────────────────

def test_make_thumbnail_creates_file(output_dir: Path) -> None:
    from picture_enhancer.reporting.report import ReportGenerator

    gen = ReportGenerator(thumbnail_size=64)
    src = output_dir / "photo.jpg"
    thumb = gen._make_thumbnail(src, output_dir)

    assert thumb is not None
    assert thumb.exists()
    assert "_thumb" in thumb.stem


def test_make_thumbnail_idempotent(output_dir: Path) -> None:
    from picture_enhancer.reporting.report import ReportGenerator

    gen = ReportGenerator(thumbnail_size=64)
    src = output_dir / "photo.jpg"
    thumb1 = gen._make_thumbnail(src, output_dir)
    thumb2 = gen._make_thumbnail(src, output_dir)
    assert thumb1 == thumb2


def test_make_thumbnail_handles_rgba(tmp_path: Path) -> None:
    from picture_enhancer.reporting.report import ReportGenerator

    rgba = tmp_path / "rgba.png"
    Image.new("RGBA", (100, 80), color=(100, 200, 50, 128)).save(rgba, "PNG")
    gen = ReportGenerator(thumbnail_size=64)
    thumb = gen._make_thumbnail(rgba, tmp_path)
    assert thumb is not None
    assert thumb.exists()


def test_make_thumbnail_returns_none_on_error(tmp_path: Path) -> None:
    from picture_enhancer.reporting.report import ReportGenerator

    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    gen = ReportGenerator()
    result = gen._make_thumbnail(broken, tmp_path)
    assert result is None


def test_make_thumbnail_skips_existing_thumb(output_dir: Path) -> None:
    from picture_enhancer.reporting.report import ReportGenerator

    gen = ReportGenerator(thumbnail_size=64)
    src = output_dir / "photo.jpg"
    gen._make_thumbnail(src, output_dir)

    # Calling again should return early (no write)
    thumb = gen._make_thumbnail(src, output_dir)
    assert thumb is not None
