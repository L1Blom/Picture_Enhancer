"""Nominatim (OpenStreetMap) geocoder.

Implements both ``Geocoder`` and ``GeocoderWithCache`` protocols from
``core/interfaces.py`` using the free Nominatim geocoding service.

Rate limiting: Nominatim's usage policy requires at most 1 request per
second.  This is enforced via a monotonic timestamp gate on every call to
``_query_nominatim``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx

from ..config.defaults import (
    DEFAULT_GEO_CACHE_PATH,
    DEFAULT_GEO_CONFIDENCE_THRESHOLD,
    DEFAULT_GEO_MAX_RESULTS,
    DEFAULT_GEO_TIMEOUT,
    DEFAULT_GEO_USER_AGENT,
    DEFAULT_VAGUE_LOCATION_TERMS,
)
from ..core.models import GeoLocation, LocationInfo

logger = logging.getLogger(__name__)


class NominatimGeocoder:
    """Geocoder backed by OpenStreetMap's Nominatim service.

    Satisfies both ``Geocoder`` and ``GeocoderWithCache`` protocols::

        geo: Geocoder = NominatimGeocoder()
        location = geo.geocode("Oostkapelle, Netherlands")

    Results are stored in a JSON file on disk so repeated runs avoid hitting
    the API.  A ``None`` sentinel is cached when Nominatim returns 200 but
    no matches, to prevent repeated futile lookups.

    Args:
        cache_path:           Path to the JSON cache file.
        confidence_threshold: Minimum confidence (0–100) to attempt geocoding.
        user_agent:           HTTP ``User-Agent`` sent to Nominatim.
        timeout:              Per-request timeout in seconds.
        max_results:          Maximum results requested from Nominatim.
        vague_terms:          Set of location terms that are too vague to geocode.
    """

    NOMINATIM_BASE = "https://nominatim.openstreetmap.org/search"

    def __init__(
        self,
        cache_path: Path | str = DEFAULT_GEO_CACHE_PATH,
        confidence_threshold: int = DEFAULT_GEO_CONFIDENCE_THRESHOLD,
        user_agent: str = DEFAULT_GEO_USER_AGENT,
        timeout: int = DEFAULT_GEO_TIMEOUT,
        max_results: int = DEFAULT_GEO_MAX_RESULTS,
        vague_terms: frozenset[str] | set[str] | None = None,
    ) -> None:
        self._cache_path = Path(cache_path)
        self.confidence_threshold = confidence_threshold
        self.user_agent = user_agent
        self.timeout = timeout
        self.max_results = max_results
        self.vague_terms: set[str] = set(vague_terms or DEFAULT_VAGUE_LOCATION_TERMS)
        self._cache: dict[str, Any] = self._load_cache()
        self._last_request_time: float = 0.0

    # ── Geocoder Protocol ─────────────────────────────────────────────────────

    def geocode(self, location: str) -> GeoLocation | None:
        """Convert a location string to GPS coordinates.

        Returns ``None`` when the location is empty, too vague, or not found.
        Transient errors (timeouts, HTTP 5xx) are not cached so they retry
        on the next call.
        """
        location = location.strip()
        if not location:
            return None

        if location in self._cache:
            cached = self._cache[location]
            if cached is None:
                return None  # previously confirmed not found
            coords = cached.get("coordinates", cached)
            if "latitude" in coords and "longitude" in coords:
                return GeoLocation(
                    latitude=float(coords["latitude"]),
                    longitude=float(coords["longitude"]),
                    display_name=coords.get("display_name"),
                )

        result, not_found = self._query_nominatim(location)
        if result:
            self._cache[location] = {
                "coordinates": {
                    "latitude": result.latitude,
                    "longitude": result.longitude,
                    "display_name": result.display_name,
                },
                "query": location,
            }
        elif not_found:
            # 200 OK but empty — cache None so we skip future identical queries
            self._cache[location] = None
        self._save_cache()
        return result

    # ── GeocoderWithCache Protocol ────────────────────────────────────────────

    def clear_cache(self) -> None:
        """Remove all cached geocoding entries and persist the empty cache."""
        self._cache = {}
        self._save_cache()

    def cache_size(self) -> int:
        """Return the number of cached entries (including None sentinels)."""
        return len(self._cache)

    # ── High-level helpers ────────────────────────────────────────────────────

    def geocode_from_location_info(
        self,
        location_data: dict[str, Any],
        confidence_threshold: int | None = None,
    ) -> GeoLocation | None:
        """Geocode from a legacy ``location_detection`` dict.

        Tries progressively less specific queries until one succeeds,
        always starting with the most precise combination.

        Args:
            location_data:        Dict with keys ``country``, ``region``,
                                  ``city_or_area``, ``confidence``.
            confidence_threshold: Override the instance-level threshold.

        Returns:
            ``GeoLocation`` or ``None``.
        """
        threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else self.confidence_threshold
        )
        confidence = int(location_data.get("confidence", 0))
        if confidence < threshold:
            return None

        country = self._normalize_country((location_data.get("country") or "").strip())
        region = self._strip_noise((location_data.get("region") or "").strip())
        city = self._strip_noise((location_data.get("city_or_area") or "").strip())

        candidates: list[list[str]] = []
        if city and region and country:
            candidates.append([city, region, country])
        if region and country:
            candidates.append([region, country])
        if city and country:
            candidates.append([city, country])
        if city and region and not country:
            candidates.append([city, region])
        if region and not country:
            candidates.append([region])
        if city and not country:
            candidates.append([city])

        for parts in candidates:
            filtered = [p for p in parts if p.lower() not in self.vague_terms]
            if not filtered:
                continue
            result = self.geocode(", ".join(filtered))
            if result:
                return result
        return None

    def geocode_location_info(self, location: LocationInfo) -> LocationInfo:
        """Return a new ``LocationInfo`` enriched with GPS coordinates.

        Returns the original object unchanged when confidence is below the
        threshold or geocoding fails.
        """
        if location.confidence < self.confidence_threshold:
            return location
        query = self._build_query_from_info(location)
        if not query:
            return location
        geo = self.geocode(query)
        if geo:
            return location.model_copy(update={"coordinates": geo})
        return location

    # ── GPS formatting ────────────────────────────────────────────────────────

    @staticmethod
    def format_gps_string(geo: GeoLocation) -> str:
        """Format a ``GeoLocation`` as a human-readable coordinate string."""
        lat_dir = "N" if geo.latitude >= 0 else "S"
        lon_dir = "E" if geo.longitude >= 0 else "W"
        return f"{abs(geo.latitude):.4f}°{lat_dir}, {abs(geo.longitude):.4f}°{lon_dir}"

    # ── Country normalisation map ─────────────────────────────────────────────

    # Dutch/French/German country names that Nominatim cannot resolve.
    _COUNTRY_NAME_MAP: dict[str, str] = {
        "nederland": "Netherlands",
        "zwitserland": "Switzerland",
        "duitsland": "Germany",
        "frankrijk": "France",
        "belgie": "Belgium",
        "belgië": "Belgium",
        "oostenrijk": "Austria",
        "italie": "Italy",
        "italië": "Italy",
        "spanje": "Spain",
        "noorwegen": "Norway",
        "denemarken": "Denmark",
        "zweden": "Sweden",
        "finland": "Finland",
        "griekenland": "Greece",
        "portugal": "Portugal",
        "tsjechie": "Czech Republic",
        "tsjechië": "Czech Republic",
        "slovenie": "Slovenia",
        "slovenië": "Slovenia",
        "kroatie": "Croatia",
        "kroatië": "Croatia",
        "hongarije": "Hungary",
        "polen": "Poland",
        "rusland": "Russia",
        "verenigde staten": "United States",
        "engeland": "England",
        "schotland": "Scotland",
        "ierland": "Ireland",
        "groot-brittannie": "United Kingdom",
        "groot-brittannië": "United Kingdom",
        "marokko": "Morocco",
        "tunesie": "Tunisia",
        "tunesië": "Tunisia",
        "egypte": "Egypt",
        "turkije": "Turkey",
        "israel": "Israel",
        "israël": "Israel",
        "jordanie": "Jordan",
        "jordanië": "Jordan",
        "australie": "Australia",
        "australië": "Australia",
        "nieuw-zeeland": "New Zealand",
        "mexiko": "Mexico",
        "argentinie": "Argentina",
        "argentinië": "Argentina",
        "brazilie": "Brazil",
        "brazilië": "Brazil",
        "indonesie": "Indonesia",
        "indonesië": "Indonesia",
        "slovakije": "Slovakia",
        "roemenie": "Romania",
    }

    # ── Noise stripping ───────────────────────────────────────────────────────

    _NOISE_RE = re.compile(
        r"\s*\([^)]*\)"          # parenthetical notes: (nu gemeente Veere)
        r"|\s*,?\s*o\.a\..*$"    # "o.a. ..." (onder andere)
        r"|\s*,?\s*e\.a\..*$"    # "e.a. ..."
        r"|\s+en\s+\w.*$",       # " en locatie ..."
        re.IGNORECASE,
    )

    @classmethod
    def _strip_noise(cls, text: str) -> str:
        return cls._NOISE_RE.sub("", text).strip().rstrip(",").strip()

    @classmethod
    def _normalize_country(cls, country: str) -> str:
        return cls._COUNTRY_NAME_MAP.get(country.lower(), country)

    def _build_query_from_info(self, location: LocationInfo) -> str | None:
        raw = [location.city, location.region, location.country]
        parts = []
        for i, p in enumerate(raw):
            if not p:
                continue
            val = self._normalize_country(p.strip()) if i == 2 else self._strip_noise(p.strip())
            if val.lower() not in self.vague_terms:
                parts.append(val)
        return ", ".join(parts) if parts else None

    # ── Nominatim HTTP call ───────────────────────────────────────────────────

    def _query_nominatim(self, query: str) -> tuple[GeoLocation | None, bool]:
        """Hit the Nominatim API with rate-limiting (≤1 req/s).

        Returns:
            ``(result, not_found)`` — *result* is the best ``GeoLocation``,
            *not_found* is ``True`` when Nominatim returned 200 but no matches
            (distinct from a transient error).
        """
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)
        self._last_request_time = time.monotonic()

        params = {"q": query, "format": "json", "limit": self.max_results}
        headers = {"User-Agent": self.user_agent}

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.get(self.NOMINATIM_BASE, params=params, headers=headers)

                if response.status_code == 429:
                    logger.warning("Nominatim rate-limited; retrying after 2 s")
                    time.sleep(2.0)
                    self._last_request_time = time.monotonic()
                    response = client.get(self.NOMINATIM_BASE, params=params, headers=headers)

                if response.status_code == 200:
                    results = response.json()
                    if results:
                        best = results[0]
                        return GeoLocation(
                            latitude=float(best["lat"]),
                            longitude=float(best["lon"]),
                            display_name=best.get("display_name", query),
                        ), False
                    return None, True  # 200 but empty — confirmed not found

                logger.warning(
                    "Nominatim returned HTTP %d for %r", response.status_code, query
                )
                return None, False  # transient server error

        except httpx.TimeoutException:
            logger.warning("Nominatim timeout for %r", query)
            return None, False
        except Exception:
            logger.warning("Nominatim error for %r", query, exc_info=True)
            return None, False

    # ── Cache persistence ─────────────────────────────────────────────────────

    def _load_cache(self) -> dict[str, Any]:
        if self._cache_path.exists():
            try:
                return json.loads(self._cache_path.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Could not load geocoding cache from %s", self._cache_path)
        return {}

    def _save_cache(self) -> None:
        try:
            self._cache_path.write_text(
                json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except Exception:
            logger.warning("Could not save geocoding cache to %s", self._cache_path)
