"""Tests for picture_enhancer.web.editor_app (DescriptionEditor + Flask routes)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def photos_dir(tmp_path: Path) -> Path:
    """Create a photos root with two album sub-directories and sample images."""
    for album in ("album_a", "album_b"):
        d = tmp_path / album
        d.mkdir()
        # Two small JPEGs per album
        for name in ("img1.jpg", "img2.jpg"):
            Image.new("RGB", (20, 15), color=(100, 150, 200)).save(d / name, "JPEG")

    # album_a has a description.txt already
    (tmp_path / "album_a" / "description.txt").write_text(
        "Album A description", encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def editor(photos_dir: Path):
    from picture_enhancer.web.editor_app import DescriptionEditor

    return DescriptionEditor(photos_dir=photos_dir)


@pytest.fixture
def flask_client(photos_dir: Path):
    from picture_enhancer.web.editor_app import create_app

    app = create_app(photos_dir=photos_dir)
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


# ── DescriptionEditor.get_directories ────────────────────────────────────────

def test_get_directories_returns_both_albums(editor, photos_dir: Path) -> None:
    dirs = editor.get_directories()
    names = [d["name"] for d in dirs]
    assert "album_a" in names
    assert "album_b" in names


def test_get_directories_image_count(editor) -> None:
    dirs = {d["name"]: d for d in editor.get_directories()}
    assert dirs["album_a"]["image_count"] == 2
    assert dirs["album_b"]["image_count"] == 2


def test_get_directories_has_description(editor) -> None:
    dirs = {d["name"]: d for d in editor.get_directories()}
    assert dirs["album_a"]["has_description"] is True
    assert dirs["album_b"]["has_description"] is False


def test_get_directories_preview_truncated(photos_dir: Path) -> None:
    from picture_enhancer.web.editor_app import DescriptionEditor

    long_text = "x" * 200
    (photos_dir / "album_a" / "description.txt").write_text(long_text, encoding="utf-8")
    editor = DescriptionEditor(photos_dir=photos_dir)
    dirs = {d["name"]: d for d in editor.get_directories()}
    assert len(dirs["album_a"]["description_preview"]) <= 105  # 100 chars + ellipsis


def test_get_directories_empty_photos_dir(tmp_path: Path) -> None:
    from picture_enhancer.web.editor_app import DescriptionEditor

    editor = DescriptionEditor(photos_dir=tmp_path)
    assert editor.get_directories() == []


# ── DescriptionEditor.get_directory_details ──────────────────────────────────

def test_get_directory_details_returns_images(editor) -> None:
    details = editor.get_directory_details("album_a")
    assert details["total_images"] == 2
    names = [i["name"] for i in details["images"]]
    assert "img1.jpg" in names


def test_get_directory_details_existing_description(editor) -> None:
    details = editor.get_directory_details("album_a")
    assert "Album A description" in details["description"]


def test_get_directory_details_no_description_uses_template(editor) -> None:
    details = editor.get_directory_details("album_b")
    assert len(details["description"]) > 0  # template is non-empty


def test_get_directory_details_raises_on_missing(editor) -> None:
    with pytest.raises(ValueError):
        editor.get_directory_details("nonexistent_album")


def test_get_directory_details_rejects_path_traversal(editor) -> None:
    with pytest.raises(ValueError):
        editor.get_directory_details("../../../etc")


# ── DescriptionEditor.save_description ───────────────────────────────────────

def test_save_description_writes_file(editor, photos_dir: Path) -> None:
    assert editor.save_description("album_b", "New description") is True
    text = (photos_dir / "album_b" / "description.txt").read_text(encoding="utf-8")
    assert text == "New description"


def test_save_description_strips_whitespace(editor, photos_dir: Path) -> None:
    editor.save_description("album_b", "  trimmed  \n")
    text = (photos_dir / "album_b" / "description.txt").read_text(encoding="utf-8")
    assert text == "trimmed"


def test_save_description_returns_false_on_bad_path(editor) -> None:
    with pytest.raises(ValueError):
        editor.save_description("does_not_exist", "text")


# ── DescriptionEditor.get_thumbnail ──────────────────────────────────────────

def test_get_thumbnail_returns_bytes(editor) -> None:
    data = editor.get_thumbnail("album_a/img1.jpg")
    assert isinstance(data, bytes)
    assert len(data) > 0


def test_get_thumbnail_custom_size(editor) -> None:
    import io

    data = editor.get_thumbnail("album_a/img1.jpg", size=32)
    with Image.open(io.BytesIO(data)) as img:
        assert max(img.size) <= 32


def test_get_thumbnail_raises_on_missing(editor) -> None:
    with pytest.raises(ValueError):
        editor.get_thumbnail("album_a/ghost.jpg")


# ── Flask routes ──────────────────────────────────────────────────────────────

def test_index_returns_html(flask_client) -> None:
    resp = flask_client.get("/")
    assert resp.status_code == 200
    assert b"text/html" in resp.content_type.encode()
    assert b"Description Editor" in resp.data


def test_api_list_directories(flask_client) -> None:
    resp = flask_client.get("/api/directories")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data["success"] is True
    names = [d["name"] for d in data["directories"]]
    assert "album_a" in names


def test_api_get_directory(flask_client) -> None:
    resp = flask_client.get("/api/directory/album_a")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data["success"] is True
    assert data["directory"]["total_images"] == 2


def test_api_get_directory_not_found(flask_client) -> None:
    resp = flask_client.get("/api/directory/no_such_album")
    assert resp.status_code == 404


def test_api_save_directory(flask_client, photos_dir: Path) -> None:
    resp = flask_client.post(
        "/api/directory/album_b",
        data=json.dumps({"description": "Written via API"}),
        content_type="application/json",
    )
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data["success"] is True
    assert (photos_dir / "album_b" / "description.txt").read_text() == "Written via API"


def test_api_save_directory_not_found(flask_client) -> None:
    resp = flask_client.post(
        "/api/directory/ghost",
        data=json.dumps({"description": "nope"}),
        content_type="application/json",
    )
    assert resp.status_code == 404


def test_api_thumbnail(flask_client) -> None:
    resp = flask_client.get("/api/thumbnail/album_a/img1.jpg")
    assert resp.status_code == 200
    assert "image" in resp.content_type


def test_api_thumbnail_with_size(flask_client) -> None:
    resp = flask_client.get("/api/thumbnail/album_a/img1.jpg?size=32")
    assert resp.status_code == 200


def test_api_thumbnail_not_found(flask_client) -> None:
    resp = flask_client.get("/api/thumbnail/album_a/ghost.jpg")
    assert resp.status_code == 404


# ── CLI: web command ──────────────────────────────────────────────────────────

def test_web_command_help(photos_dir: Path) -> None:
    from click.testing import CliRunner

    from picture_enhancer.cli import main

    runner = CliRunner()
    result = runner.invoke(main, ["web", "--help"])
    assert result.exit_code == 0
    assert "--host" in result.output
    assert "--port" in result.output
