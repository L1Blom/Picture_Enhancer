"""Shared test fixtures."""

from pathlib import Path

import pytest


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    """Creates a minimal 1x1 JPEG for unit tests that need a real file."""
    from PIL import Image

    img = Image.new("RGB", (1, 1), color=(100, 100, 100))
    path = tmp_path / "sample.jpg"
    img.save(path, "JPEG")
    return path
