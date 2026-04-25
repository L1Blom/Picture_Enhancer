"""Lightweight progress / event bus.  No external dependencies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum


class EventKind(str, Enum):
    STARTED = "started"
    PROGRESS = "progress"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class PipelineEvent:
    kind: EventKind
    step: str
    message: str = ""
    progress: float = 0.0          # 0–1
    payload: dict = field(default_factory=dict)


EventHandler = Callable[[PipelineEvent], None]


class EventBus:
    def __init__(self) -> None:
        self._handlers: list[EventHandler] = []

    def subscribe(self, handler: EventHandler) -> None:
        self._handlers.append(handler)

    def emit(self, event: PipelineEvent) -> None:
        for h in self._handlers:
            h(event)
