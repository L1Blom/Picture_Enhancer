---
description: "Use when writing or reviewing Python code in this project. Covers type annotations, Pydantic models, Protocol pattern, dependency injection, and module conventions."
applyTo: "src/**/*.py"
---
# Python Conventions

- `from __future__ import annotations` at the top of every module that uses forward references or `X | Y` union syntax
- Type annotations on all public functions and class attributes
- Pydantic `BaseModel` for all data structures that cross module boundaries
- No component may call `Settings()` directly — always `from picture_enhancer.config import get_settings`
- No component may instantiate its own AI client or HTTP session — receive via constructor
- Protocols from `core/interfaces.py` are the only type contracts between sub-packages
- Line length: 100 characters (ruff enforced)
- Prefer `pathlib.Path` over `str` for all file system paths
