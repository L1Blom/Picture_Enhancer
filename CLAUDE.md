# Picture Enhancer

AI-powered photo analysis, enhancement, and metadata embedding.  
Rebuild of `../pictures` — agent-based, plugin-based, properly packaged.

## Project Purpose

Analyse images with AI (Ollama local models or OpenAI), generate rich EXIF/XMP metadata, enhance photos, detect GPS location from visual clues, restore scanned slides, and produce markdown reports — all via a composable pipeline.

## Architecture

```
src/picture_enhancer/
├── config/         # Pydantic Settings — all config from env vars / .env
├── core/           # Pipeline engine, data models (Pydantic), interfaces (Protocol), event bus
├── analyzers/      # AI vision providers: OllamaAnalyzer, OpenAIAnalyzer
├── enhancers/      # Image enhancement: AI-guided + profile-based slide restoration
├── metadata/       # EXIF (piexif) + XMP writers
├── geo/            # Geocoding: Nominatim provider + cache
├── reporting/      # Markdown report + gallery generation
├── web/            # Flask description editor (optional extra)
└── cli/            # Click CLI entry point, sub-commands per domain
```

**Key design rules:**
- Every AI backend / geocoder / metadata writer implements a Protocol from `core/interfaces.py`
- No component instantiates its own dependencies — receive via constructor injection
- All configuration comes from `config.Settings` (never hardcoded)
- Pipeline steps are plain callables `(PipelineContext) -> PipelineContext`

## Source of Truth for Legacy Code

The original monolith lives in `../pictures/`. When porting:
- Map old files → new packages (see table below)
- Remove all hardcoded values (port 7000, quality 95, model names, etc.)
- Replace direct imports with Protocol-typed constructor params

| Legacy file | New location |
|---|---|
| `picture_analyzer.py` | `analyzers/openai_analyzer.py`, `analyzers/ollama_analyzer.py` |
| `prompts.py` | `analyzers/prompt_builder.py` |
| `enhancement_filters.py` | `enhancers/filters/` |
| `slide_restoration.py` | `enhancers/profile_restorer.py` |
| `exif_handler.py` | `metadata/exif_writer.py` |
| `xmp_handler.py` | `metadata/xmp_writer.py` |
| `geolocation.py` | `geo/nominatim.py` |
| `metadata_manager.py` | `metadata/manager.py` |
| `report_generator.py` | `reporting/report.py` |
| `description_editor_app.py` | `web/editor_app.py` |
| `cli.py` + `cli_commands.py` | `cli/` sub-commands |
| `config.py` + `config.yaml` | `config/__init__.py` (Settings) |

## Build & Test

```bash
# Install in editable mode with all extras
pip install -e ".[all,dev]"

# Run tests
pytest

# Lint
ruff check src/ tests/

# Run CLI
picture-enhancer --help
```

## Environment

Copy `.env.example` → `.env` and fill in values.  
Required: at least one of `OPENAI_API_KEY` (for openai backend) or a running Ollama instance.

## Conventions

- All public functions/classes have type annotations
- Pydantic models for all data crossing module boundaries
- `AnalyzerProtocol`, `EnhancerProtocol`, `MetadataWriterProtocol`, `GeocoderProtocol` in `core/interfaces.py` are the extension points
- New providers: implement the Protocol, register in `config/providers.py` (to be created)
- Tests live in `tests/` mirroring the `src/` tree
