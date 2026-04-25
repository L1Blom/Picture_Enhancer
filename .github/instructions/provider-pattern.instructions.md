---
description: "Use when adding a new AI analyzer provider, geocoder provider, or metadata writer to this project. Covers the Protocol contract, registration pattern, and required test structure."
---
# Adding a New Provider

## 1. Choose the Protocol
From `core/interfaces.py`:
- AI vision → `AnalyzerProtocol` (implement `.analyze(image_path, context) -> AnalysisResult`)
- Geocoder → `GeocoderProtocol` (implement `.geocode(location_text) -> tuple[float, float] | None`)
- Metadata writer → `MetadataWriterProtocol` (implement `.write(image_path, result) -> None`)
- Enhancer → `EnhancerProtocol` (implement `.enhance(ctx) -> EnhancementResult`)

## 2. Create the Module
- `analyzers/<name>_analyzer.py` — one class, constructor receives all config
- Never import `Settings` inside the class — accept values via `__init__` params

## 3. Register the Provider
Add to `config/__init__.py` provider maps (when they exist):
```python
ANALYZER_BACKENDS = {
    "openai": lambda s: OpenAIAnalyzer(api_key=s.openai_api_key, model=s.openai_model),
    "ollama": lambda s: OllamaAnalyzer(base_url=s.ollama_base_url, model=s.ollama_model),
    "my_provider": lambda s: MyAnalyzer(...),
}
```

## 4. Tests
- `tests/<sub-package>/test_<name>_<type>.py`
- Mock the underlying HTTP client in `setUp` or a `pytest.fixture`
- Assert the returned Pydantic model fields, not the raw dict
