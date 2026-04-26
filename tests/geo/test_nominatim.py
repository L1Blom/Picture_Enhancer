"""Tests for geo/nominatim.py — NominatimGeocoder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from picture_enhancer.core.models import GeoLocation, LocationInfo
from picture_enhancer.geo.nominatim import NominatimGeocoder

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def cache_path(tmp_path: Path) -> Path:
    return tmp_path / "geocache.json"


@pytest.fixture()
def geocoder(cache_path: Path) -> NominatimGeocoder:
    return NominatimGeocoder(
        cache_path=cache_path,
        confidence_threshold=50,
        user_agent="picture-enhancer-test/1.0",
        timeout=5,
    )


def _nominatim_hit(lat: str = "51.5", lon: str = "3.8", name: str = "Zeeland") -> list[dict]:
    return [{"lat": lat, "lon": lon, "display_name": name}]


# ── geocode — basic behaviour ─────────────────────────────────────────────────


class TestGeocode:
    def test_returns_geolocation_on_hit(self, geocoder: NominatimGeocoder, respx_mock):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(200, json=_nominatim_hit("51.5", "3.8", "Zeeland"))
        )
        result = geocoder.geocode("Zeeland, Netherlands")
        assert result is not None
        assert result.latitude == pytest.approx(51.5)
        assert result.longitude == pytest.approx(3.8)
        assert result.display_name == "Zeeland"

    def test_returns_none_for_empty_string(self, geocoder: NominatimGeocoder):
        result = geocoder.geocode("")
        assert result is None

    def test_returns_none_for_whitespace(self, geocoder: NominatimGeocoder):
        result = geocoder.geocode("   ")
        assert result is None

    def test_returns_none_when_nominatim_returns_empty(
        self, geocoder: NominatimGeocoder, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(200, json=[])
        )
        result = geocoder.geocode("nowhere special")
        assert result is None

    def test_returns_none_on_http_error(
        self, geocoder: NominatimGeocoder, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(500)
        )
        result = geocoder.geocode("Some Place")
        assert result is None

    def test_returns_none_on_timeout(self, geocoder: NominatimGeocoder, respx_mock):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            side_effect=httpx.TimeoutException("timed out")
        )
        result = geocoder.geocode("Some Place")
        assert result is None

    def test_returns_none_on_connection_error(
        self, geocoder: NominatimGeocoder, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            side_effect=httpx.ConnectError("refused")
        )
        result = geocoder.geocode("Some Place")
        assert result is None


# ── geocode — rate-limit retry ────────────────────────────────────────────────


class TestGeocodeRateLimit:
    def test_retries_on_429(self, geocoder: NominatimGeocoder, respx_mock):
        """On 429 the geocoder sleeps 2 s and retries once."""
        responses = [
            httpx.Response(429),
            httpx.Response(200, json=_nominatim_hit()),
        ]
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(side_effect=responses)

        with patch("time.sleep"):
            result = geocoder.geocode("Zeeland")

        assert result is not None

    def test_returns_none_when_still_429_after_retry(
        self, geocoder: NominatimGeocoder, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(429)
        )
        with patch("time.sleep"):
            result = geocoder.geocode("Zeeland")
        assert result is None


# ── geocode — caching ─────────────────────────────────────────────────────────


class TestGeocodeCache:
    def test_result_is_cached_to_disk(
        self, geocoder: NominatimGeocoder, cache_path: Path, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(200, json=_nominatim_hit())
        )
        geocoder.geocode("Zeeland")
        assert cache_path.exists()
        data = json.loads(cache_path.read_text())
        assert "Zeeland" in data

    def test_cache_hit_skips_api(
        self, geocoder: NominatimGeocoder, cache_path: Path, respx_mock
    ):
        # Pre-populate cache
        cache_path.write_text(
            json.dumps({
                "Zeeland": {
                    "coordinates": {"latitude": 51.5, "longitude": 3.8, "display_name": "Zeeland"},
                    "query": "Zeeland",
                }
            }),
            encoding="utf-8",
        )
        g = NominatimGeocoder(cache_path=cache_path)
        # respx_mock: any call to NOMINATIM_BASE would raise if made
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            side_effect=AssertionError("should not call API")
        )
        result = g.geocode("Zeeland")
        assert result is not None
        assert result.latitude == pytest.approx(51.5)

    def test_none_sentinel_cached_for_not_found(
        self, geocoder: NominatimGeocoder, cache_path: Path, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(200, json=[])
        )
        geocoder.geocode("unknownplace123")
        data = json.loads(cache_path.read_text())
        assert data["unknownplace123"] is None

    def test_none_sentinel_skips_api_on_second_call(
        self, geocoder: NominatimGeocoder, cache_path: Path, respx_mock
    ):
        cache_path.write_text(json.dumps({"unknownplace123": None}), encoding="utf-8")
        g = NominatimGeocoder(cache_path=cache_path)
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            side_effect=AssertionError("should not call API")
        )
        result = g.geocode("unknownplace123")
        assert result is None

    def test_transient_error_not_cached(
        self, geocoder: NominatimGeocoder, cache_path: Path, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(500)
        )
        geocoder.geocode("SomePlace")
        if cache_path.exists():
            data = json.loads(cache_path.read_text())
            assert "SomePlace" not in data

    def test_clear_cache_removes_entries(
        self, geocoder: NominatimGeocoder, cache_path: Path, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(200, json=_nominatim_hit())
        )
        geocoder.geocode("Zeeland")
        assert geocoder.cache_size() > 0
        geocoder.clear_cache()
        assert geocoder.cache_size() == 0
        assert json.loads(cache_path.read_text()) == {}

    def test_cache_size_counts_none_sentinels(
        self, geocoder: NominatimGeocoder, cache_path: Path, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(200, json=[])
        )
        geocoder.geocode("nowhere1")
        geocoder.geocode("nowhere1")  # second call should use cache
        assert geocoder.cache_size() == 1

    def test_loads_existing_cache_on_init(self, cache_path: Path):
        cache_path.write_text(
            json.dumps({
                "Paris": {
                    "coordinates": {"latitude": 48.8, "longitude": 2.3, "display_name": "Paris"},
                    "query": "Paris",
                }
            }),
            encoding="utf-8",
        )
        g = NominatimGeocoder(cache_path=cache_path)
        assert g.cache_size() == 1

    def test_invalid_cache_file_starts_empty(self, cache_path: Path):
        cache_path.write_text("not-json", encoding="utf-8")
        g = NominatimGeocoder(cache_path=cache_path)
        assert g.cache_size() == 0


# ── geocode_from_location_info ────────────────────────────────────────────────


class TestGeocodeFromLocationInfo:
    def test_returns_none_when_confidence_too_low(self, geocoder: NominatimGeocoder):
        data = {"country": "Netherlands", "region": "Zeeland", "city_or_area": "Middelburg",
                "confidence": 10}
        result = geocoder.geocode_from_location_info(data)
        assert result is None

    def test_tries_full_query_first(
        self, geocoder: NominatimGeocoder, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(200, json=_nominatim_hit())
        )
        data = {
            "country": "Netherlands", "region": "Zeeland",
            "city_or_area": "Middelburg", "confidence": 80,
        }
        result = geocoder.geocode_from_location_info(data)
        assert result is not None

    def test_falls_back_to_less_specific(
        self, geocoder: NominatimGeocoder, respx_mock
    ):
        """First (full) query returns empty; second (region+country) succeeds."""
        responses = iter([
            httpx.Response(200, json=[]),          # city+region+country → miss
            httpx.Response(200, json=_nominatim_hit()),   # region+country → hit
        ])
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            side_effect=lambda req: next(responses)
        )
        data = {
            "country": "Netherlands", "region": "Zeeland",
            "city_or_area": "Middelburg", "confidence": 80,
        }
        result = geocoder.geocode_from_location_info(data)
        assert result is not None

    def test_skips_vague_city(self, geocoder: NominatimGeocoder, respx_mock):
        """'unknown' city is stripped from query; only region+country used."""
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(200, json=_nominatim_hit())
        )
        data = {
            "country": "Netherlands", "region": "Zeeland",
            "city_or_area": "unknown", "confidence": 80,
        }
        result = geocoder.geocode_from_location_info(data)
        assert result is not None

    def test_returns_none_when_all_parts_vague(self, geocoder: NominatimGeocoder):
        result = geocoder.geocode_from_location_info(
            {"country": "unknown", "region": "unknown", "city_or_area": "unknown", "confidence": 90}
        )
        assert result is None

    def test_custom_threshold_overrides_instance(
        self, geocoder: NominatimGeocoder, respx_mock
    ):
        # confidence 30 < instance threshold 50, but explicit threshold is 20 → should geocode
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(200, json=_nominatim_hit())
        )
        result = geocoder.geocode_from_location_info(
            {"country": "Netherlands", "region": "Zeeland", "confidence": 30},
            confidence_threshold=20,
        )
        assert result is not None

    def test_normalises_dutch_country_name(
        self, geocoder: NominatimGeocoder, respx_mock
    ):
        captured_params: list[Any] = []

        def capture(request: httpx.Request):
            captured_params.append(dict(httpx.QueryParams(request.url.query)))
            return httpx.Response(200, json=_nominatim_hit())

        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(side_effect=capture)
        geocoder.geocode_from_location_info(
            {"country": "nederland", "region": "Zeeland", "confidence": 80}
        )
        assert any("Netherlands" in p.get("q", "") for p in captured_params)


# ── geocode_location_info ─────────────────────────────────────────────────────


class TestGeocodeLocationInfo:
    def _make_location(self, **kwargs: Any) -> LocationInfo:
        defaults: dict[str, Any] = {
            "location_name": "Test Location",
            "confidence": 80,
        }
        defaults.update(kwargs)
        return LocationInfo(**defaults)

    def test_enriches_with_coordinates(
        self, geocoder: NominatimGeocoder, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(200, json=_nominatim_hit("52.0", "4.3", "Den Haag"))
        )
        loc = self._make_location(country="Netherlands", city="Den Haag")
        result = geocoder.geocode_location_info(loc)
        assert result.coordinates is not None
        assert result.coordinates.latitude == pytest.approx(52.0)

    def test_returns_unchanged_when_confidence_too_low(
        self, geocoder: NominatimGeocoder
    ):
        loc = self._make_location(confidence=10, country="Netherlands")
        result = geocoder.geocode_location_info(loc)
        assert result.coordinates is None
        assert result is loc  # same object returned

    def test_returns_unchanged_when_query_is_empty(self, geocoder: NominatimGeocoder):
        loc = self._make_location(confidence=90)  # no country/city/region
        result = geocoder.geocode_location_info(loc)
        assert result is loc

    def test_returns_unchanged_when_geocoding_fails(
        self, geocoder: NominatimGeocoder, respx_mock
    ):
        respx_mock.get(NominatimGeocoder.NOMINATIM_BASE).mock(
            return_value=httpx.Response(200, json=[])
        )
        loc = self._make_location(country="Netherlands", city="Middelburg")
        result = geocoder.geocode_location_info(loc)
        assert result.coordinates is None


# ── Country normalisation & noise stripping ───────────────────────────────────


class TestNormaliseAndStrip:
    def test_normalises_known_dutch_names(self):
        assert NominatimGeocoder._normalize_country("nederland") == "Netherlands"
        assert NominatimGeocoder._normalize_country("duitsland") == "Germany"
        assert NominatimGeocoder._normalize_country("belgie") == "Belgium"

    def test_leaves_unknown_names_unchanged(self):
        assert NominatimGeocoder._normalize_country("France") == "France"

    def test_strips_parenthetical_notes(self):
        assert NominatimGeocoder._strip_noise("Veere (nu gemeente Veere)") == "Veere"

    def test_strips_oa_annotation(self):
        assert NominatimGeocoder._strip_noise("Walcheren, o.a. Middelburg") == "Walcheren"

    def test_strips_en_suffix(self):
        assert NominatimGeocoder._strip_noise("Middelburg en omgeving") == "Middelburg"

    def test_leaves_plain_names_unchanged(self):
        assert NominatimGeocoder._strip_noise("Middelburg") == "Middelburg"


# ── format_gps_string ─────────────────────────────────────────────────────────


class TestFormatGpsString:
    def test_north_east(self):
        geo = GeoLocation(latitude=51.5, longitude=3.8)
        s = NominatimGeocoder.format_gps_string(geo)
        assert "N" in s and "E" in s

    def test_south_west(self):
        geo = GeoLocation(latitude=-33.9, longitude=-70.7)
        s = NominatimGeocoder.format_gps_string(geo)
        assert "S" in s and "W" in s

    def test_format_contains_four_decimal_places(self):
        geo = GeoLocation(latitude=51.5, longitude=3.8)
        s = NominatimGeocoder.format_gps_string(geo)
        # Both components should have 4 decimal places
        assert "51.5000" in s
        assert "3.8000" in s
