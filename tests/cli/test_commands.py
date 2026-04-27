"""Tests for picture_enhancer.cli commands."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from picture_enhancer.cli import main

# ── Helpers ───────────────────────────────────────────────────────────────────

@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def small_jpeg(tmp_path: Path) -> Path:
    from PIL import Image
    p = tmp_path / "test.jpg"
    Image.new("RGB", (10, 10), color=(100, 100, 100)).save(p, "JPEG")
    return p


@pytest.fixture
def output_with_json(tmp_path: Path) -> Path:
    """Output dir with one analysis JSON."""
    analysis = {
        "title": "Holiday",
        "description": "Nice day",
        "keywords": ["holiday"],
        "location": {"location_name": "Paris"},
    }
    (tmp_path / "img_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    return tmp_path


# ── main group ────────────────────────────────────────────────────────────────

def test_main_help(runner: CliRunner) -> None:
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "analyze" in result.output
    assert "process" in result.output
    assert "report" in result.output
    assert "gallery" in result.output


def test_main_version(runner: CliRunner) -> None:
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0


# ── analyze ───────────────────────────────────────────────────────────────────

def test_analyze_help(runner: CliRunner) -> None:
    result = runner.invoke(main, ["analyze", "--help"])
    assert result.exit_code == 0
    assert "--batch" in result.output


def test_analyze_single_success(runner: CliRunner, small_jpeg: Path, tmp_path: Path) -> None:
    mock_ctx = MagicMock()
    mock_ctx.success = True

    with (
        patch("picture_enhancer.pipeline.builder.build_pipeline") as mock_build,
        patch("picture_enhancer.cli.commands.build_pipeline", mock_build),
    ):
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = mock_ctx
        mock_build.return_value = mock_pipeline

        result = runner.invoke(main, [
            "analyze", str(small_jpeg),
            "-o", str(tmp_path / "output"),
        ])

    assert result.exit_code == 0
    assert "done" in result.output


def test_analyze_single_failure(runner: CliRunner, small_jpeg: Path, tmp_path: Path) -> None:
    mock_ctx = MagicMock()
    mock_ctx.success = False

    with patch("picture_enhancer.cli.commands.build_pipeline") as mock_build:
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = mock_ctx
        mock_build.return_value = mock_pipeline

        result = runner.invoke(main, [
            "analyze", str(small_jpeg),
            "-o", str(tmp_path / "output"),
        ])

    assert result.exit_code != 0


def test_analyze_batch_no_images(runner: CliRunner, tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    result = runner.invoke(main, ["analyze", str(empty_dir), "--batch"])
    assert result.exit_code != 0
    assert "No supported images" in result.output


def test_analyze_batch_processes_all(runner: CliRunner, tmp_path: Path) -> None:
    from PIL import Image
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("a.jpg", "b.jpg"):
        Image.new("RGB", (4, 4)).save(img_dir / name, "JPEG")

    mock_ctx = MagicMock()
    mock_ctx.success = True

    with patch("picture_enhancer.cli.commands.build_pipeline") as mock_build:
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = mock_ctx
        mock_build.return_value = mock_pipeline

        result = runner.invoke(main, ["analyze", str(img_dir), "--batch",
                                      "-o", str(tmp_path / "out")])

    assert result.exit_code == 0
    assert mock_pipeline.run.call_count == 2


# ── process ───────────────────────────────────────────────────────────────────

def test_process_help(runner: CliRunner) -> None:
    result = runner.invoke(main, ["process", "--help"])
    assert result.exit_code == 0
    assert "--no-enhance" in result.output


def test_process_single_success(runner: CliRunner, small_jpeg: Path, tmp_path: Path) -> None:
    mock_ctx = MagicMock()
    mock_ctx.success = True

    with patch("picture_enhancer.cli.commands.build_pipeline") as mock_build:
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = mock_ctx
        mock_build.return_value = mock_pipeline

        result = runner.invoke(main, ["process", str(small_jpeg), "-o", str(tmp_path)])

    assert result.exit_code == 0
    assert "done" in result.output


def test_process_batch(runner: CliRunner, tmp_path: Path) -> None:
    from PIL import Image
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("c.jpg", "d.jpg", "e.jpg"):
        Image.new("RGB", (4, 4)).save(img_dir / name, "JPEG")

    mock_ctx = MagicMock()
    mock_ctx.success = True

    with patch("picture_enhancer.cli.commands.build_pipeline") as mock_build:
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = mock_ctx
        mock_build.return_value = mock_pipeline

        result = runner.invoke(main, ["process", str(img_dir), "--batch",
                                      "-o", str(tmp_path / "out")])

    assert result.exit_code == 0
    assert mock_pipeline.run.call_count == 3


def test_process_failure_exits_nonzero(runner: CliRunner, small_jpeg: Path, tmp_path: Path) -> None:
    mock_ctx = MagicMock()
    mock_ctx.success = False

    with patch("picture_enhancer.cli.commands.build_pipeline") as mock_build:
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = mock_ctx
        mock_build.return_value = mock_pipeline

        result = runner.invoke(main, ["process", str(small_jpeg), "-o", str(tmp_path)])

    assert result.exit_code != 0


# ── report ────────────────────────────────────────────────────────────────────

def test_report_help(runner: CliRunner) -> None:
    result = runner.invoke(main, ["report", "--help"])
    assert result.exit_code == 0


def test_report_generates_file(
    runner: CliRunner, output_with_json: Path, tmp_path: Path
) -> None:
    out = tmp_path / "report.md"
    result = runner.invoke(main, ["report", str(output_with_json), "-o", str(out)])
    assert result.exit_code == 0
    assert out.exists()
    assert "Picture Analysis Report" in out.read_text()


def test_report_default_output_path(runner: CliRunner, output_with_json: Path) -> None:
    result = runner.invoke(main, ["report", str(output_with_json)])
    assert result.exit_code == 0
    default_out = output_with_json / "report.md"
    assert default_out.exists()


# ── gallery ───────────────────────────────────────────────────────────────────

def test_gallery_help(runner: CliRunner) -> None:
    result = runner.invoke(main, ["gallery", "--help"])
    assert result.exit_code == 0


def test_gallery_generates_file(
    runner: CliRunner, output_with_json: Path, tmp_path: Path
) -> None:
    out = tmp_path / "gallery.md"
    result = runner.invoke(main, ["gallery", str(output_with_json), "-o", str(out)])
    assert result.exit_code == 0
    assert out.exists()
    assert "Picture Gallery" in out.read_text()


def test_gallery_default_output_path(runner: CliRunner, output_with_json: Path) -> None:
    result = runner.invoke(main, ["gallery", str(output_with_json)])
    assert result.exit_code == 0
    default_out = output_with_json / "gallery.md"
    assert default_out.exists()
