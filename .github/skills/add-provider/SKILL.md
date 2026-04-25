---
name: add-provider
description: "Add a new AI analyzer, geocoder, or metadata writer provider to Picture Enhancer. Use when asked to add a new backend, integrate a new API, or extend the plugin system."
argument-hint: "Type and name of provider (e.g., 'OpenAI analyzer', 'Google geocoder')"
---

# Add a New Provider

Extend Picture Enhancer with a new pluggable backend.

## When to Use
- Adding a new AI vision provider (Azure, Anthropic, Google Vision, etc.)
- Adding a new geocoder backend
- Adding a new metadata writer format (IPTC, sidecar JSON, etc.)

## Procedure

1. **Load the interface** — read `core/interfaces.py` to find the right Protocol
2. **Load the instruction** — read `.github/instructions/provider-pattern.instructions.md`
3. **Check for existing providers** of the same type for code patterns to follow
4. **Create the module** in the correct sub-package:
   - `analyzers/<name>_analyzer.py`
   - `geo/<name>_geocoder.py`
   - `metadata/<name>_writer.py`
5. **Add required settings** to `config/__init__.py` `Settings` class and `.env.example`
6. **Register** the provider in the backend map in `config/__init__.py`
7. **Write tests** — mock the HTTP client; assert on `AnalysisResult` / `EnhancementResult` / tuple fields
8. **Run** `ruff check src/ tests/` and `pytest`

## References
- [Protocol contracts](../../../src/picture_enhancer/core/interfaces.py)
- [Provider pattern instruction](./../instructions/provider-pattern.instructions.md)
- [Settings](../../../src/picture_enhancer/config/__init__.py)
