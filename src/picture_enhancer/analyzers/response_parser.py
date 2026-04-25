"""AI response parsing — JSON extraction, normalisation, and model conversion.

This module is a pure-function layer between raw AI text output and the typed
``AnalysisResult`` Pydantic model.  It has no dependencies on HTTP clients,
configuration, or provider-specific SDKs.

Design note: all normalisation is applied before model construction so that the
converter (``to_analysis_result``) can make simple, linear field mappings.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Any

from ..core.models import (
    AnalysisResult,
    Enhancement,
    EraInfo,
    ImageData,
    LocationInfo,
    SlideProfileDetection,
)

logger = logging.getLogger(__name__)

# ── JSON extraction ────────────────────────────────────────────────────────────


def parse_json_response(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an AI text response.

    Handles:
    - Triple-backtick fenced code blocks (json or plain)
    - Raw ``{ … }`` when no fence is present
    - DeepSeek-R1 style ``<think>…</think>`` reasoning blocks (stripped first)
    - Escaped underscores in keys (``\\_`` → ``_``) emitted by some models

    Returns a normalised dict on success, or ``{"raw_response": text}`` when
    parsing fails entirely.
    """
    # Strip reasoning blocks before any other processing
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    json_str: str | None = None

    if "```json" in cleaned:
        start = cleaned.find("```json") + 7
        end = cleaned.find("```", start)
        if end > start:
            json_str = cleaned[start:end].strip()
    elif "```" in cleaned:
        start = cleaned.find("```") + 3
        end = cleaned.find("```", start)
        if end > start:
            json_str = cleaned[start:end].strip()

    if not json_str:
        j_start = cleaned.find("{")
        j_end = cleaned.rfind("}") + 1
        if j_start != -1 and j_end > j_start:
            json_str = cleaned[j_start:j_end]

    if json_str:
        # Some models escape underscores in JSON keys: \_ → _
        for candidate in (json_str.replace("\\_", "_"), json_str):
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    return normalise_response(data)
            except json.JSONDecodeError:
                continue

    logger.warning("Could not parse JSON from AI response (length=%d)", len(text))
    return {"raw_response": text}


# ── Response normalisation ─────────────────────────────────────────────────────


def normalise_response(data: dict[str, Any]) -> dict[str, Any]:
    """Normalise provider-specific response quirks into a canonical shape.

    Handles differences across models:
    - llava: ``slide_profiles`` nested inside ``metadata``
    - gpt-oss: ``enhancement`` as a list of filter objects
    - Various ``location_detection`` field name variants (``city`` vs ``city_or_area``)
    - Confidence expressed as 0-1 float, 0-100 int, or word strings
    - Uppercase / mixed-case top-level keys
    """
    # Lowercase all top-level keys
    data = {k.lower(): v for k, v in data.items()}

    metadata: dict[str, Any] = data.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    # ── Hoist slide_profiles out of metadata (llava) ──────────────────
    if "slide_profiles" not in data and "slide_profiles" in metadata:
        data = {**data, "slide_profiles": metadata.pop("slide_profiles")}
        data["metadata"] = metadata

    # ── objects / persons: numeric-count strings → empty list ─────────
    for field in ("objects", "persons"):
        val = metadata.get(field)
        if isinstance(val, str) and val.strip().isdigit():
            metadata[field] = []
    data["metadata"] = metadata

    # ── enhancement: list of objects → canonical dict ──────────────────
    enhancement = data.get("enhancement", {})
    if isinstance(enhancement, list):
        recs = []
        for item in enhancement:
            if isinstance(item, dict):
                name = item.get("name", "")
                desc = item.get("description", "")
                recs.append(f"{name.upper()}: {desc}" if desc else name.upper())
            elif isinstance(item, str):
                recs.append(item)
        data["enhancement"] = {"recommended_enhancements": recs}
    else:
        top_recs = data.get("enhancement_recommendations")
        if top_recs and isinstance(top_recs, list) and isinstance(enhancement, dict):
            if not enhancement.get("recommended_enhancements"):
                enhancement["recommended_enhancements"] = top_recs
            data["enhancement"] = enhancement
        # Merge image_analysis into enhancement when recs are missing
        if isinstance(enhancement, dict) and not enhancement.get("recommended_enhancements"):
            image_analysis = data.get("image_analysis", {})
            if isinstance(image_analysis, dict):
                data["enhancement"] = {**image_analysis, **enhancement}

    # ── location_detection field name variants ─────────────────────────
    loc = data.get("location_detection")
    if isinstance(loc, dict):
        if "city_or_area" not in loc and "city" in loc:
            loc = {**loc, "city_or_area": loc["city"]}
        loc = {**loc, "confidence": parse_confidence(loc.get("confidence"))}
        data["location_detection"] = loc

    # ── slide_profiles: normalise profile names and confidence ─────────
    profiles = data.get("slide_profiles")
    if isinstance(profiles, list):
        data["slide_profiles"] = [_normalise_profile(p) for p in profiles]

    return data


_PROFILE_ALIASES: dict[str, str] = {
    "goed bewaard": "well_preserved", "goed_bewaard": "well_preserved",
    "vervaagd": "faded", "verouderd": "aged",
    "geel verval": "yellow_cast", "geel_verval": "yellow_cast",
    "rood verval": "red_cast", "rood_verval": "red_cast",
    "kleurverval": "color_cast", "kleur_verval": "color_cast",
    "bien conservé": "well_preserved", "bien_conserve": "well_preserved",
    "vieilli": "aged", "décoloré": "faded",
    "gut erhalten": "well_preserved", "gut_erhalten": "well_preserved",
    "verblasst": "faded", "gealtert": "aged",
    "well preserved": "well_preserved",
    "yellow cast": "yellow_cast", "red cast": "red_cast", "color cast": "color_cast",
}


def _normalise_profile(p: Any) -> Any:
    if not isinstance(p, dict):
        return p
    if "profile" not in p and "profile_name" in p:
        p = {**p, "profile": p["profile_name"]}
    if "confidence" not in p and "confidence_score" in p:
        p = {**p, "confidence": p["confidence_score"]}
    raw_name = str(p.get("profile", "")).strip().lower()
    canonical = _PROFILE_ALIASES.get(raw_name)
    if canonical:
        p = {**p, "profile": canonical}
    return {**p, "confidence": parse_confidence(p.get("confidence"))}


# ── Location enforcement ───────────────────────────────────────────────────────


def enforce_location_from_description(
    raw_dict: dict[str, Any], description_text: str
) -> dict[str, Any]:
    """Override location fields with ground-truth from a description.txt.

    When the description contains an explicit ``Location:`` / ``Locatie:`` line,
    that value takes precedence over whatever the model produced (which may be
    truncated or wrong due to hallucination).
    """
    match = re.search(r"(?im)^(?:location|locatie)\s*:\s*(.+)$", description_text)
    if not match:
        return raw_dict

    raw_location = match.group(1).strip()

    loc: dict[str, Any] = dict(raw_dict.get("location_detection") or {})

    if "/" in raw_location:
        loc.update({
            "country": " / ".join(p.strip() for p in raw_location.split("/") if p.strip()),
            "region": "",
            "city_or_area": "",
            "location_type": loc.get("location_type", "country"),
            "confidence": 100,
            "reasoning": "Explicitly named in the description",
        })
        return {**raw_dict, "location_detection": loc}

    parts = [p.strip() for p in raw_location.split(",") if p.strip()]
    if not parts:
        return raw_dict

    field_map: dict[str, str] = {}
    if len(parts) >= 1:
        field_map["city_or_area"] = parts[0]
    if len(parts) >= 2:
        field_map["region"] = parts[1]
    if len(parts) >= 3:
        field_map["country"] = parts[2]

    loc.update(field_map)
    loc.setdefault("location_type", "city")
    loc["confidence"] = 100
    loc["reasoning"] = "Explicitly named in the description"
    return {**raw_dict, "location_detection": loc}


# ── Model construction ─────────────────────────────────────────────────────────


def to_analysis_result(
    raw: dict[str, Any],
    image: ImageData,
    model_name: str,
) -> AnalysisResult:
    """Convert a normalised AI response dict into a typed ``AnalysisResult``.

    This is the single point of conversion from the loose JSON structure
    (metadata / enhancement / location_detection / slide_profiles) into the
    Phase-1 Pydantic model.
    """
    metadata: dict[str, Any] = raw.get("metadata", {}) or {}
    enhancement: dict[str, Any] = raw.get("enhancement", {}) or {}
    location_det: dict[str, Any] = raw.get("location_detection", {}) or {}
    slide_profiles: list[Any] = raw.get("slide_profiles", []) or []

    # ── Location ──────────────────────────────────────────────────────
    location: LocationInfo | None = None
    if location_det:
        location = LocationInfo(
            location_name=_join_parts(
                location_det.get("city_or_area", ""),
                location_det.get("region", ""),
                location_det.get("country", ""),
            ),
            country=_str(location_det.get("country")) or None,
            region=_str(location_det.get("region")) or None,
            city=_str(location_det.get("city_or_area")) or None,
            confidence=parse_confidence(location_det.get("confidence")),
            source="ai",
        )

    # ── Enhancement recommendations ────────────────────────────────────
    enhancements: list[Enhancement] = []
    recs = enhancement.get("recommended_enhancements", [])
    if isinstance(recs, list):
        for rec in recs:
            if isinstance(rec, str):
                text = rec
            elif isinstance(rec, dict):
                action = rec.get("action", "")
                value = rec.get("value", "")
                text = f"{action}: {value}" if value else action
            else:
                text = str(rec)
            enhancements.append(Enhancement(action=_extract_action(text), raw_text=text))

    # ── Slide profile detection ────────────────────────────────────────
    slide_profile: SlideProfileDetection | None = None
    if slide_profiles:
        best = slide_profiles[0]
        if isinstance(best, dict):
            slide_profile = SlideProfileDetection(
                profile_name=best.get("profile", "aged"),
                confidence=parse_confidence(best.get("confidence")),
            )

    # ── Era ───────────────────────────────────────────────────────────
    era: EraInfo | None = None
    season_date = _str(metadata.get("season_date"))
    time_of_day = _str(metadata.get("time_of_day"))
    if season_date or time_of_day:
        era = EraInfo(
            time_of_day=time_of_day or None,
            season=season_date or None,
        )

    # ── Dominant colors ────────────────────────────────────────────────
    color_analysis = enhancement.get("color_analysis")
    dominant_colors: list[str] = []
    if isinstance(color_analysis, dict):
        dominant_colors = _to_list(color_analysis.get("dominant_colors", []))

    return AnalysisResult(
        title=_str(metadata.get("scene_type", "")),
        description=_str(metadata.get("location_setting", "")),
        keywords=_to_list(metadata.get("objects", [])),
        people=_to_list(metadata.get("persons", [])),
        objects=_to_list(metadata.get("objects", [])),
        people_count=None,
        location=location,
        era=era,
        scene_type=_str(metadata.get("scene_type")) or None,
        mood=_str(metadata.get("mood_atmosphere") or metadata.get("mood")) or None,
        photography_style=_str(metadata.get("photography_style")) or None,
        composition_quality=_str(metadata.get("composition_quality")) or None,
        lighting_quality=_str(enhancement.get("lighting_quality")) or None,
        enhancement_recommendations=enhancements,
        slide_profile=slide_profile,
        dominant_colors=dominant_colors,
        confidence_scores={},
        raw_response=raw,
        source_path=image.path,
        analyzed_at=datetime.now(),
        analyzer_model=model_name,
    )


# ── Module-level helpers ───────────────────────────────────────────────────────

_CONFIDENCE_WORDS: dict[str, int] = {
    "very high": 90, "high": 80, "medium high": 70, "medium": 60,
    "moderate": 55, "low medium": 45, "low": 30, "very low": 15,
    "none": 0, "unknown": 0,
}


def parse_confidence(value: Any) -> int:
    """Convert any confidence representation to a 0-100 integer.

    Handles:
    - ``int`` / ``float`` in 0-1 range  → multiply by 100
    - ``int`` / ``float`` in 0-100 range → pass through as int
    - Word strings (``"high"``, ``"medium"``) → lookup table
    - ``None`` / unparseable              → 0
    """
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        if value <= 1.0:
            return int(value * 100)
        return int(value)
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in _CONFIDENCE_WORDS:
            return _CONFIDENCE_WORDS[lower]
        try:
            f = float(lower.rstrip("%"))
            return int(f) if f > 1.0 else int(f * 100)
        except ValueError:
            pass
    return 0


_NONE_PHRASES = frozenset({"not detected", "none", "unknown", "geen"})
_NONE_PREFIXES = ("no ", "niet ", "keine ", "geen ")


def _to_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value if v]
    if isinstance(value, str):
        if not value:
            return []
        lower = value.lower().strip()
        if lower in _NONE_PHRASES or any(lower.startswith(p) for p in _NONE_PREFIXES):
            return []
        return [s.strip() for s in value.split(",") if s.strip()]
    return []


def _str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value)


def _join_parts(*parts: str) -> str:
    return ", ".join(p for p in parts if p and p.strip())


def _extract_action(text: str) -> str:
    """Extract the action keyword from a recommendation string like 'BRIGHTNESS: ...'."""
    text_lower = text.lower().strip()
    if ":" in text_lower:
        action = text_lower.split(":")[0].strip()
        for prefix in ("- ", "* ", "• "):
            action = action.removeprefix(prefix)
        return action
    return text_lower.split()[0] if text_lower.split() else "unknown"
