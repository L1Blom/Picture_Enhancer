---
description: "Use when writing tests for this project. Covers pytest conventions, mocking providers, fixture usage, and what NOT to test against real APIs."
applyTo: "tests/**/*.py"
---
# Testing Conventions

- Test file mirrors source: `tests/analyzers/test_openai_analyzer.py` ↔ `src/picture_enhancer/analyzers/openai_analyzer.py`
- Use the `sample_image` fixture from `conftest.py` for any test needing a real image file
- Mock all external I/O: HTTP clients (`requests`, `openai`, `ollama`), filesystem writes in metadata tests
- Never call real APIs or load real images from `../pictures/` in unit tests
- Use `pytest.raises` to test error cases; do not assert on exception messages (they can change)
- Integration tests that need a real Ollama instance go in `tests/integration/` and are skipped by default (`@pytest.mark.skipif`)
- Aim for 100% branch coverage on `core/` (pipeline, models, events)
