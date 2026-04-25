"""Memory management helpers for long-running pipeline runs.

Responsibilities
----------------
- Unload Ollama models from GPU/RAM between pipeline phases so they do not
  hold VRAM when the next (non-vision) steps run.
- Release large transient objects (base64 image payloads) from
  ``PipelineContext`` once they are no longer needed.
- Offer an explicit ``force_gc()`` helper for after heavyweight steps.

Ollama unload mechanism
-----------------------
Sending ``keep_alive: 0`` with an empty prompt/messages list immediately
evicts the model::

    POST /api/generate  {"model": "…", "prompt": "", "keep_alive": 0}

The API returns ``{"done_reason": "unload", "done": true}`` on success.
A 404 response means the model was never loaded — treated as success.
"""

from __future__ import annotations

import gc
import logging
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from .models import PipelineContext

logger = logging.getLogger(__name__)

# ── Public helpers ─────────────────────────────────────────────────────────────


def unload_ollama_model(host: str, model: str, *, timeout: float = 30.0) -> bool:
    """Ask the Ollama daemon to evict *model* from memory.

    Parameters
    ----------
    host:
        Ollama base URL, e.g. ``"http://127.0.0.1:11434"``.
    model:
        Model name as returned by ``ollama list``, e.g.
        ``"llama3.2-vision:11b"``.
    timeout:
        HTTP request timeout in seconds.  Kept intentionally short because
        the server should respond instantly — it is not running inference.

    Returns
    -------
    bool
        ``True`` when the model was successfully unloaded (or was not loaded
        at all); ``False`` when the request fails for any other reason.
    """
    url = f"{host.rstrip('/')}/api/generate"
    payload = {"model": model, "prompt": "", "keep_alive": 0}

    try:
        response = httpx.post(url, json=payload, timeout=timeout)
        if response.status_code == 404:
            # Model was not loaded — nothing to do.
            logger.debug("Ollama model %r was not loaded; skipping unload.", model)
            return True
        response.raise_for_status()
        data = response.json()
        if data.get("done_reason") == "unload" or data.get("done"):
            logger.info("Ollama model %r unloaded successfully.", model)
            return True
        logger.warning("Unexpected Ollama unload response for %r: %s", model, data)
        return False
    except httpx.HTTPError as exc:
        logger.warning("Failed to unload Ollama model %r: %s", model, exc)
        return False


def release_image_data(ctx: PipelineContext) -> PipelineContext:
    """Clear the base64 image payload from *ctx* once analysis is done.

    The ``ImageData.base64_data`` field can be several megabytes.  This
    function replaces it with an empty string so the memory can be
    reclaimed before the enhancement and metadata steps run.

    Parameters
    ----------
    ctx:
        The pipeline context to mutate in-place.

    Returns
    -------
    PipelineContext
        The same *ctx* instance (for step-chain convenience).
    """
    if ctx.image_data is not None and ctx.image_data.base64_data:
        # Replace with empty string — the field validator accepts "".
        ctx.image_data = ctx.image_data.model_copy(update={"base64_data": ""})
        logger.debug("Released base64 image data from PipelineContext.")
    return ctx


def force_gc() -> None:
    """Run a full CPython garbage-collection cycle.

    Call this after steps that allocate large NumPy arrays or PIL images
    that might not be immediately collected due to reference cycles.
    """
    collected = gc.collect()
    logger.debug("GC collected %d objects.", collected)
