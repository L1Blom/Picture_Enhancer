"""Data asset loaders for picture-enhancer.

Provides three public utilities:

* :class:`PromptLoader` — loads ``.txt`` prompt templates from ``data/templates/``
* :func:`load_translations` — loads ``data/translations/<lang>.yaml``
* :func:`load_slide_profiles` — loads ``data/profiles/*.yaml`` into
  :class:`~picture_enhancer.core.models.SlideProfile` objects

All loaders have graceful fallbacks so the application never crashes if a
bundled file is missing.

Typical usage::

    from picture_enhancer.data.prompt_loader import (
        PromptLoader,
        load_translations,
        load_slide_profiles,
    )

    loader = PromptLoader()
    prompt = loader.combined(language="Dutch")

    labels = load_translations("nl")          # {"Objects": "Objecten", ...}
    profiles = load_slide_profiles()          # {"faded": SlideProfile(...), ...}
"""

from __future__ import annotations

from pathlib import Path

from ..core.models import ColorBalance, SlideProfile

# ── Path helpers ──────────────────────────────────────────────────────────────

_DATA_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _DATA_DIR / "templates"
_TRANSLATIONS_DIR = _DATA_DIR / "translations"
_PROFILES_DIR = _DATA_DIR / "profiles"

# ── PromptLoader ──────────────────────────────────────────────────────────────

_DEFAULT_SECTIONS = ["metadata", "location", "enhancement", "slide_profiles"]


class PromptLoader:
    """Loads named prompt templates and substitutes placeholder tokens.

    All templates support ``{language}`` substitution.  Technical-only
    templates (``enhancement.txt``, ``slide_profiles.txt``) contain no
    ``{language}`` placeholder and the argument is silently ignored for them.

    Args:
        templates_dir: Override the bundled templates directory.  Useful
            for testing or user-supplied custom prompts.
    """

    def __init__(self, templates_dir: Path | None = None) -> None:
        self._dir = templates_dir or _TEMPLATES_DIR

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self, name: str, **kwargs: str) -> str:
        """Load a named template and substitute *kwargs*.

        Args:
            name: Template name without extension, e.g. ``"metadata"``.
            **kwargs: Substitution tokens, e.g. ``language="Dutch"``.

        Returns:
            The substituted template text.

        Raises:
            FileNotFoundError: If no ``<name>.txt`` file exists.
        """
        path = self._dir / f"{name}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Prompt template '{name}' not found at {path}")
        text = path.read_text(encoding="utf-8")
        if kwargs:
            text = _safe_format(text, kwargs)
        return text

    def combined(
        self,
        sections: list[str] | None = None,
        **kwargs: str,
    ) -> str:
        """Concatenate section templates into a single analysis prompt.

        This reproduces the legacy monolithic ``ANALYSIS_PROMPT`` when called
        with the default *sections* list.

        Args:
            sections: Section names to include, in order.  Defaults to
                ``["metadata", "location", "enhancement", "slide_profiles"]``.
            **kwargs: Substitution tokens passed to every section.

        Returns:
            A single combined prompt string.
        """
        if sections is None:
            sections = _DEFAULT_SECTIONS

        parts: list[str] = [self.load("preamble", **kwargs)]
        parts += [self.load(s, **kwargs) for s in sections]

        # Section-specific JSON schema lines
        schema_lines: list[str] = []
        for section in sections:
            footer_path = self._dir / f"footer_{section}.txt"
            if footer_path.exists():
                schema_lines.append(self.load(f"footer_{section}", **kwargs))
        if schema_lines:
            parts.append("".join(schema_lines))

        parts.append(self.load("footer", **kwargs))
        return "\n".join(parts)

    def description_template(self, language: str = "en") -> str:
        """Return the description.txt template for the given language.

        Falls back to English if no file exists for *language*.

        Args:
            language: ISO 639-1 code (``"en"``, ``"nl"``, …).
        """
        path = self._dir / f"description_{language}.txt"
        if not path.exists():
            path = self._dir / "description_en.txt"
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")


# ── Translation loader ────────────────────────────────────────────────────────

_translations_cache: dict[str, dict[str, str]] = {}


def load_translations(language: str = "en") -> dict[str, str]:
    """Load UI/EXIF label translations for *language*.

    Falls back to English if the requested language file does not exist,
    then to a hardcoded English dict as the last resort.

    Args:
        language: ISO 639-1 code (``"en"``, ``"nl"``, …).

    Returns:
        Flat ``{key: translated_label}`` mapping.
    """
    if language in _translations_cache:
        return _translations_cache[language]

    data = _load_yaml(_TRANSLATIONS_DIR / f"{language}.yaml")
    if data is None and language != "en":
        data = _load_yaml(_TRANSLATIONS_DIR / "en.yaml")
    if data is None:
        data = _english_fallback()

    _translations_cache[language] = data
    return data


def clear_translation_cache() -> None:
    """Clear the in-memory translations cache (intended for tests)."""
    _translations_cache.clear()


def _english_fallback() -> dict[str, str]:
    return {
        "LOCATION": "LOCATION",
        "SOURCE_DESCRIPTION_HEADER": "SOURCE DESCRIPTION (from description.txt)",
        "Confidence": "Confidence",
        "Location uncertain": "Location uncertain",
        "Objects": "Objects",
        "Persons": "Persons",
        "Weather": "Weather",
        "Mood/Atmosphere": "Mood/Atmosphere",
        "Time of Day": "Time of Day",
        "Season/Date": "Season/Date",
        "Scene Type": "Scene Type",
        "Setting": "Setting",
        "Activity": "Activity",
        "Photography Style": "Photography Style",
        "Composition Quality": "Composition Quality",
    }


# ── Slide profile loader ──────────────────────────────────────────────────────

_profiles_cache: dict[str, SlideProfile] | None = None


def load_slide_profiles(
    custom_dir: Path | str | None = None,
) -> dict[str, SlideProfile]:
    """Load all slide restoration profiles.

    Resolution order:
        1. *custom_dir* (if provided and is a directory)
        2. Bundled ``data/profiles/*.yaml``
        3. Hardcoded defaults from
           :data:`~picture_enhancer.config.defaults.DEFAULT_SLIDE_PROFILES`

    Args:
        custom_dir: Optional directory containing custom YAML profiles.
            Passing a value bypasses the module-level cache.

    Returns:
        ``{profile_key: SlideProfile}`` mapping (e.g. ``{"faded": ...}``).
    """
    global _profiles_cache
    if custom_dir is None and _profiles_cache is not None:
        return _profiles_cache

    profiles: dict[str, SlideProfile] = {}

    if custom_dir:
        custom_path = Path(custom_dir)
        if custom_path.is_dir():
            profiles = _load_profiles_from_dir(custom_path)

    if not profiles and _PROFILES_DIR.is_dir():
        profiles = _load_profiles_from_dir(_PROFILES_DIR)

    if not profiles:
        profiles = _profiles_from_defaults()

    if custom_dir is None:
        _profiles_cache = profiles

    return profiles


def clear_profile_cache() -> None:
    """Clear the profile cache (intended for tests)."""
    global _profiles_cache
    _profiles_cache = None


def _load_profiles_from_dir(directory: Path) -> dict[str, SlideProfile]:
    profiles: dict[str, SlideProfile] = {}
    for yaml_file in sorted(directory.glob("*.yaml")):
        try:
            data = _load_yaml(yaml_file)
            if not data:
                continue
            key = yaml_file.stem
            cb = data.get("color_balance", {})
            profiles[key] = SlideProfile(
                name=data.get("name", key.replace("_", " ").title()),
                saturation=float(data.get("saturation", 1.0)),
                contrast=float(data.get("contrast", 1.0)),
                brightness=float(data.get("brightness", 1.0)),
                sharpness=float(data.get("sharpness", 1.0)),
                color_balance=ColorBalance(
                    red=float(cb.get("red", 1.0)),
                    green=float(cb.get("green", 1.0)),
                    blue=float(cb.get("blue", 1.0)),
                ),
                denoise=bool(data.get("denoise", False)),
                denoise_radius=float(data.get("denoise_radius", 0.5)),
            )
        except Exception as exc:
            # Non-fatal — log and skip
            import warnings

            warnings.warn(f"Could not load slide profile {yaml_file}: {exc}", stacklevel=2)
    return profiles


def _profiles_from_defaults() -> dict[str, SlideProfile]:
    from ..config.defaults import DEFAULT_SLIDE_PROFILES

    profiles: dict[str, SlideProfile] = {}
    for key, data in DEFAULT_SLIDE_PROFILES.items():
        cb = data.get("color_balance", {})
        profiles[key] = SlideProfile(
            name=data.get("name", key.replace("_", " ").title()),
            saturation=float(data["saturation"]),
            contrast=float(data["contrast"]),
            brightness=float(data["brightness"]),
            sharpness=float(data["sharpness"]),
            color_balance=ColorBalance(
                red=float(cb.get("red", 1.0)),
                green=float(cb.get("green", 1.0)),
                blue=float(cb.get("blue", 1.0)),
            ),
            denoise=bool(data.get("denoise", False)),
            denoise_radius=float(data.get("denoise_radius", 0.5)),
        )
    return profiles


# ── YAML helper ───────────────────────────────────────────────────────────────


def _load_yaml(path: Path) -> dict | None:
    """Load a YAML file, returning ``None`` on any failure."""
    try:
        import yaml

        if path.is_file():
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return None


# ── Safe string formatter ─────────────────────────────────────────────────────


class _SafeFormatMap(dict):
    """Return ``{key}`` verbatim for missing keys (no KeyError)."""

    def __missing__(self, key: str) -> str:  # type: ignore[override]
        return "{" + key + "}"


def _safe_format(text: str, kwargs: dict) -> str:
    """Like ``str.format_map`` but leaves unknown placeholders intact."""
    return text.format_map(_SafeFormatMap(kwargs))
