---
name: port-from-legacy
description: "Port a specific file or feature from the legacy ../pictures monolith into the new Picture_Enhancer structure. Use when asked to migrate, refactor, or port legacy code."
argument-hint: "Name of the legacy file to port (e.g., exif_handler.py)"
---

# Port From Legacy

Safely migrate a legacy file from `../pictures/` into `src/picture_enhancer/`.

## When to Use
- Porting a specific legacy `.py` file into the new package
- Migrating a feature that exists in `../pictures/` but not yet in `src/`

## Procedure

1. **Read the bug list** — load `../pictures/ARCHITECTURE_PROPOSAL.md` §1.2 before touching any legacy file
2. **Look up the target location** — consult the mapping table in `CLAUDE.md`
3. **Read the legacy file** in full
4. **Identify hardcoded values** — cross-reference `.env.example` for which settings already exist
5. **Write the new module**:
   - Apply conventions from `.github/instructions/python-conventions.instructions.md`
   - Implement the relevant Protocol from `core/interfaces.py`
   - Replace all hardcoded values with `config.Settings` fields
   - Do NOT copy any bug from the §1.2 bug list
6. **Write tests** — follow `.github/instructions/testing.instructions.md`
7. **Run** `ruff check src/ tests/` and `pytest` before declaring done

## References
- [Bug list](../../../pictures/ARCHITECTURE_PROPOSAL.md)
- [File mapping](../../../CLAUDE.md)
- [Python conventions](./../instructions/python-conventions.instructions.md)
- [Testing conventions](./../instructions/testing.instructions.md)
