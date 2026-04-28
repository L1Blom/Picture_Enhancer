"""Centralized default values for all configuration.

Every hardcoded value from the legacy codebase lives here so there is
exactly ONE place to look up or change a default.  ``settings.py``
references these constants as Pydantic field defaults.
"""

from __future__ import annotations

# ── Pipeline ──────────────────────────────────────────────────────────────────
DEFAULT_PIPELINE_MODE = "single"  # "single" | "stepped"

# ── AI providers ─────────────────────────────────────────────────────────────
DEFAULT_ANALYZER_PROVIDER = "ollama"   # "openai" | "ollama"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_MODEL = "llama3.2-vision:11b"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_TIMEOUT = 1200  # 20 min; CPU inference + cold model reload
DEFAULT_OLLAMA_NUM_CTX = 16384  # mllama tiles ≈ 8 000 tok; leave room for prompt
DEFAULT_OLLAMA_KEEP_ALIVE = 300   # seconds; 0 = unload immediately after request
DEFAULT_OLLAMA_UNLOAD_AFTER_BATCH = True  # POST keep_alive:0 after batch completes
DEFAULT_MAX_TOKENS = 16384
DEFAULT_DETAIL_LEVEL = "auto"  # "auto" | "low" | "high"

# ── Image processing ──────────────────────────────────────────────────────────
DEFAULT_JPEG_QUALITY = 95
DEFAULT_COLOR_TEMP_BASELINE = 6500         # Kelvin (daylight neutral)
DEFAULT_KELVIN_RANGE = (1500, 15000)
DEFAULT_CHANNEL_FACTOR_RANGE = (0.1, 2.5)
DEFAULT_UNSHARP_MASK: dict = {"radius": 2, "percent": 150, "threshold": 3}
DEFAULT_DENOISE_RADIUS = 0.5

# ── Supported image formats ───────────────────────────────────────────────────
DEFAULT_SUPPORTED_FORMATS = frozenset({
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp", ".heic",
})

MIME_TYPE_MAP: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
    ".heic": "image/heic",
}

# ── Language ──────────────────────────────────────────────────────────────────
DEFAULT_METADATA_LANGUAGE = "en"

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "nl": "Dutch",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "ja": "Japanese",
    "zh": "Chinese",
    "ru": "Russian",
}

# ── Geocoding ─────────────────────────────────────────────────────────────────
DEFAULT_GEO_PROVIDER = "nominatim"
DEFAULT_GEO_CACHE_PATH = ".geocoding_cache.json"
DEFAULT_GEO_CONFIDENCE_THRESHOLD = 80   # 0–100
DEFAULT_GEO_USER_AGENT = "picture-enhancer/1.0"
DEFAULT_GEO_TIMEOUT = 5                 # seconds
DEFAULT_GEO_MAX_RESULTS = 1

DEFAULT_VAGUE_LOCATION_TERMS = frozenset({
    "uncertain", "unknown", "dichtbij", "near", "around", "approximately",
    "stadscentrum", "city center", "centrum", "ergens", "somewhere",
    "onbekend", "onzeker", "het", "de", "een",
})

# ── Metadata writing ──────────────────────────────────────────────────────────
DEFAULT_WRITE_EXIF = True
DEFAULT_WRITE_XMP = True
DEFAULT_WRITE_GPS = True
DEFAULT_DESCRIPTION_MAX_LENGTH = 16000
DEFAULT_DESCRIPTION_TRUNCATE_AT = 15800
DEFAULT_GPS_VERSION = (2, 3, 0, 0)
DEFAULT_GPS_DATUM = "WGS-84"
DEFAULT_USER_COMMENT_PREFIX = "PICTURE_ANALYSIS:"

XMP_NAMESPACE = "http://example.com/picture-analysis/1.0/"

# ── Output / file naming ──────────────────────────────────────────────────────
DEFAULT_OUTPUT_DIR = "output"
DEFAULT_OUTPUT_RELATIVE_TO_INPUT = False
DEFAULT_OUTPUT_SIBLING_DIR = "enhanced"
DEFAULT_TEMP_DIR = "tmp"
DEFAULT_NAMING_PATTERN = "{stem}_analyzed{suffix}"
DEFAULT_ENHANCED_PATTERN = "{stem}_enhanced{suffix}"
DEFAULT_RESTORED_PATTERN = "{stem}_restored_{profile}{suffix}"
DEFAULT_THUMBNAILS_DIR = "thumbnails"
DEFAULT_THUMBNAIL_SIZE = 150
DEFAULT_THUMBNAIL_QUALITY = 85
DEFAULT_CLEANUP_TEMP = True

# ── Batch processing ──────────────────────────────────────────────────────────
DEFAULT_BATCH_SIZE = 5

# ── Slide restoration ─────────────────────────────────────────────────────────
DEFAULT_PROFILE_CONFIDENCE_THRESHOLD = 0  # apply all detected profiles

# ── Prompt / analysis ─────────────────────────────────────────────────────────
DEFAULT_DETECT_SLIDE_PROFILES = True
DEFAULT_RECOMMEND_ENHANCEMENTS = True
DEFAULT_DETECT_LOCATION = True
DEFAULT_DETECT_PEOPLE = True
DEFAULT_DETECT_ERA = True

ENHANCEMENT_KEYWORDS = frozenset({
    "brightness", "contrast", "saturation", "color_temperature",
    "sharpness", "noise_reduction", "red_channel", "blue_channel",
    "green_channel", "green_saturation", "unsharp_mask", "shadows",
    "highlights", "vibrance", "clarity", "yellow_cast_removal",
    "no_enhancements",
})

# ── Web UI ────────────────────────────────────────────────────────────────────
DEFAULT_WEB_HOST = "127.0.0.1"
DEFAULT_WEB_PORT = 7000
DEFAULT_WEB_DEBUG = False
DEFAULT_WEB_THUMBNAIL_SIZE = 300
DEFAULT_WEB_THUMBNAIL_FORMAT = "JPEG"
DEFAULT_WEB_PHOTOS_DIR = "."
DEFAULT_DESCRIPTION_TEMPLATE = ""

# ── Reporting ─────────────────────────────────────────────────────────────────
DEFAULT_REPORT_FORMAT = "markdown"
DEFAULT_REPORT_TEMPLATE = "report"
DEFAULT_REPORT_INCLUDE_THUMBNAILS = True
DEFAULT_REPORT_THUMBNAIL_MAX_SIZE = 400
DEFAULT_REPORT_BASE64_THUMBNAILS = False
DEFAULT_REPORT_FILENAME = "report.md"
DEFAULT_GALLERY_FILENAME = "gallery.md"

# ── Luminance coefficients (used in EXIF brightness calculation) ──────────────
LUMINANCE_RED = 0.299
LUMINANCE_GREEN = 0.587
LUMINANCE_BLUE = 0.114

# ── EXIF tags that may cause issues and should be cleaned up ──────────────────
PROBLEMATIC_EXIF_TAGS: frozenset[int] = frozenset({
    0x9286,  # UserComment — we write this ourselves
    0xA420,  # ImageUniqueID
})
