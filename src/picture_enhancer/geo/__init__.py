"""Geo sub-package: geocoding / reverse-geocoding providers."""

from .nominatim import NominatimGeocoder

__all__ = ["NominatimGeocoder"]
