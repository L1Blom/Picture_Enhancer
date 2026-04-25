"""Tests for data/prompt_loader.py."""

from __future__ import annotations

import pytest

from picture_enhancer.data.prompt_loader import (
    PromptLoader,
    clear_profile_cache,
    clear_translation_cache,
    load_slide_profiles,
    load_translations,
)

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _clear_caches():
    """Ensure module-level caches are cleared between tests."""
    clear_translation_cache()
    clear_profile_cache()
    yield
    clear_translation_cache()
    clear_profile_cache()


# ── PromptLoader — load() ─────────────────────────────────────────────────────


def test_load_preamble():
    loader = PromptLoader()
    text = loader.load("preamble", language="Dutch")
    assert "Dutch" in text
    assert len(text) > 10


def test_load_metadata_template():
    loader = PromptLoader()
    text = loader.load("metadata", language="English")
    assert "English" in text
    assert "METADATA" in text


def test_load_enhancement_ignores_language():
    loader = PromptLoader()
    text = loader.load("enhancement", language="Dutch")
    # enhancement.txt is English-only; language token not present but no crash
    assert "ENHANCEMENT" in text


def test_load_missing_template_raises():
    loader = PromptLoader()
    with pytest.raises(FileNotFoundError):
        loader.load("nonexistent_section_xyz")


def test_load_custom_templates_dir(tmp_path):
    (tmp_path / "hello.txt").write_text("Hello {greeting}!", encoding="utf-8")
    loader = PromptLoader(templates_dir=tmp_path)
    assert loader.load("hello", greeting="World") == "Hello World!"


def test_safe_format_leaves_unknown_placeholders():
    loader = PromptLoader()
    # enhancement.txt has {{...}} double-braces for JSON examples — no crash
    text = loader.load("enhancement")
    assert text  # just verify it doesn't crash


# ── PromptLoader — combined() ─────────────────────────────────────────────────


def test_combined_default_sections():
    loader = PromptLoader()
    full = loader.combined(language="English")
    assert "METADATA" in full
    assert "LOCATION" in full
    assert "ENHANCEMENT" in full
    assert "SLIDE RESTORATION" in full


def test_combined_custom_sections():
    loader = PromptLoader()
    text = loader.combined(sections=["metadata"], language="Dutch")
    assert "METADATA SECTION" in text
    # slide_profiles and enhancement sections not requested
    assert "SLIDE RESTORATION" not in text
    assert "ENHANCEMENT RECOMMENDATIONS" not in text


def test_combined_returns_string():
    loader = PromptLoader()
    result = loader.combined(language="English")
    assert isinstance(result, str)
    assert len(result) > 100


# ── PromptLoader — description_template() ────────────────────────────────────


def test_description_template_english():
    loader = PromptLoader()
    text = loader.description_template("en")
    assert "Album" in text or "album" in text.lower()


def test_description_template_dutch():
    loader = PromptLoader()
    text = loader.description_template("nl")
    assert "Albumnaam" in text


def test_description_template_fallback_to_english():
    loader = PromptLoader()
    text = loader.description_template("xx")  # non-existent language
    # Should fall back to English without raising
    assert isinstance(text, str)


# ── load_translations() ───────────────────────────────────────────────────────


def test_load_translations_english():
    labels = load_translations("en")
    assert labels["Objects"] == "Objects"
    assert labels["LOCATION"] == "LOCATION"
    assert "Persons" in labels


def test_load_translations_dutch():
    labels = load_translations("nl")
    assert labels["Objects"] == "Objecten"
    assert labels["LOCATION"] == "LOCATIE"


def test_load_translations_fallback_to_english():
    labels = load_translations("xx")  # non-existent
    assert labels["Objects"] == "Objects"


def test_load_translations_cached():
    a = load_translations("en")
    b = load_translations("en")
    assert a is b


def test_clear_translation_cache():
    a = load_translations("en")
    clear_translation_cache()
    b = load_translations("en")
    assert a is not b


# ── load_slide_profiles() ─────────────────────────────────────────────────────


def test_load_slide_profiles_returns_expected_keys():
    profiles = load_slide_profiles()
    assert "faded" in profiles
    assert "well_preserved" in profiles
    assert "red_cast" in profiles
    assert "yellow_cast" in profiles
    assert "aged" in profiles
    assert "color_cast" in profiles


def test_slide_profile_values_faded():
    from picture_enhancer.core.models import SlideProfile

    profiles = load_slide_profiles()
    faded = profiles["faded"]
    assert isinstance(faded, SlideProfile)
    assert faded.saturation > 1.0
    assert faded.contrast > 1.0
    assert faded.denoise is True


def test_slide_profile_well_preserved_no_denoise():
    profiles = load_slide_profiles()
    wp = profiles["well_preserved"]
    assert wp.denoise is False
    assert wp.saturation < 1.3  # gentle adjustment


def test_slide_profiles_cached():
    a = load_slide_profiles()
    b = load_slide_profiles()
    assert a is b


def test_clear_profile_cache():
    a = load_slide_profiles()
    clear_profile_cache()
    b = load_slide_profiles()
    assert a is not b


def test_load_slide_profiles_custom_dir(tmp_path):
    yaml_content = """
name: Test Profile
saturation: 1.3
contrast: 1.4
brightness: 1.1
sharpness: 1.15
color_balance:
  red: 1.0
  green: 1.0
  blue: 1.0
denoise: true
denoise_radius: 0.5
"""
    (tmp_path / "test_profile.yaml").write_text(yaml_content, encoding="utf-8")
    profiles = load_slide_profiles(custom_dir=tmp_path)
    assert "test_profile" in profiles
    assert profiles["test_profile"].saturation == pytest.approx(1.3)


def test_load_slide_profiles_custom_dir_bypasses_cache(tmp_path):
    """Custom dir calls must not be cached under the module-level key."""
    (tmp_path / "x.yaml").write_text(
        "name: X\nsaturation: 1.0\ncontrast: 1.0\nbrightness: 1.0\n"
        "sharpness: 1.0\ncolor_balance:\n  red: 1.0\n  green: 1.0\n  blue: 1.0\n"
        "denoise: false\ndenoise_radius: 0.5\n",
        encoding="utf-8",
    )
    custom = load_slide_profiles(custom_dir=tmp_path)
    bundled = load_slide_profiles()  # should still be the bundled set
    assert "x" in custom
    assert "faded" in bundled  # bundled set is intact
