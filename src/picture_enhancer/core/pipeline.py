"""Pipeline engine — composes and runs ordered steps on a PipelineContext."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .events import EventBus, EventKind, PipelineEvent
from .models import AnalysisContext, PipelineContext

StepFn = Callable[[PipelineContext], PipelineContext]
# Called after every step with (step_name, ctx).  Useful for releasing
# per-step resources (e.g. clearing base64 image data after analysis).
StepHook = Callable[[str, PipelineContext], None]
# Called once after the entire pipeline finishes (successfully or not).
TeardownFn = Callable[[], None]


@dataclass
class PipelineStep:
    name: str
    fn: StepFn
    skip_on_error: bool = False


@dataclass
class Pipeline:
    steps: list[PipelineStep] = field(default_factory=list)
    bus: EventBus = field(default_factory=EventBus)
    # Optional hook invoked after each step completes (even on error).
    on_step_complete: StepHook | None = None
    # Optional teardown called once when run() exits — use to unload models.
    teardown: TeardownFn | None = None

    def add(self, step: PipelineStep) -> Pipeline:
        self.steps.append(step)
        return self

    def run(
        self,
        image_path: Path,
        output_dir: Path,
        analysis_context: AnalysisContext | None = None,
    ) -> PipelineContext:
        ctx = PipelineContext(
            image_path=image_path,
            output_dir=output_dir,
            analysis_context=analysis_context or AnalysisContext(),
        )
        total = len(self.steps)
        try:
            for i, step in enumerate(self.steps):
                self.bus.emit(PipelineEvent(
                    kind=EventKind.PROGRESS,
                    step=step.name,
                    message=f"Running {step.name}",
                    progress=(i / total),
                ))
                try:
                    ctx = step.fn(ctx)
                except Exception as exc:  # noqa: BLE001
                    ctx.errors.append(f"{step.name}: {exc}")
                    self.bus.emit(PipelineEvent(
                        kind=EventKind.ERROR,
                        step=step.name,
                        message=str(exc),
                    ))
                    if not step.skip_on_error:
                        break
                finally:
                    if self.on_step_complete is not None:
                        self.on_step_complete(step.name, ctx)
        finally:
            if self.teardown is not None:
                self.teardown()
        self.bus.emit(PipelineEvent(kind=EventKind.COMPLETED, step="pipeline", progress=1.0))
        return ctx
