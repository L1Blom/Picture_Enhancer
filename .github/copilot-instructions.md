# Picture Enhancer — Copilot Guidelines

## Architecture
Plugin-based Python package in `src/picture_enhancer/`. Every AI backend, geocoder, metadata writer, and enhancer implements a **Protocol** from `core/interfaces.py`. The pipeline engine in `core/pipeline.py` composes steps as callables `(PipelineContext) -> PipelineContext`.

Key modules:
- `core/` — models, interfaces, pipeline engine, event bus (no I/O)
- `analyzers/` — AI vision providers (Ollama, OpenAI)
- `enhancers/` — PIL/NumPy image enhancement + slide restoration
- `metadata/` — piexif EXIF writer, XMP writer
- `geo/` — Nominatim geocoder + cache
- `config/` — Pydantic Settings (env vars / .env, no hardcoded values)
- `cli/` — Click sub-commands, one per domain

## Code Conventions
- Python 3.10+, type annotations on all public APIs
- Pydantic models for data crossing module boundaries (`core/models.py`)
- Dependency injection — no component instantiates its own deps
- `from __future__ import annotations` on every module with forward refs
- Line length 100, enforced by ruff

## Build & Test
```bash
pip install -e ".[all,dev]"
pytest
ruff check src/ tests/
picture-enhancer --help
```

## Adding a New Provider
1. Create `analyzers/my_provider.py` (or `geo/`, `metadata/`)
2. Implement the relevant Protocol from `core/interfaces.py`
3. Register in `config/__init__.py` provider map
4. Add tests in `tests/analyzers/test_my_provider.py`

## Legacy Source
The original monolith is at `../pictures/`. See `CLAUDE.md` for the file mapping table when porting code.  
Never copy legacy bugs — check `../pictures/ARCHITECTURE_PROPOSAL.md` §1.2 for the known issues list.
