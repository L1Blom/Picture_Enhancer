"""Tests for core/pipeline.py — step sequencing, error isolation, event bus."""

from __future__ import annotations

from picture_enhancer.core.events import EventKind, PipelineEvent
from picture_enhancer.core.models import AnalysisContext, PipelineContext
from picture_enhancer.core.pipeline import Pipeline, PipelineStep


def _noop(ctx: PipelineContext) -> PipelineContext:
    return ctx


def _failing(ctx: PipelineContext) -> PipelineContext:
    raise RuntimeError("deliberate failure")


def _recorder(events: list):
    def _step(ctx: PipelineContext) -> PipelineContext:
        events.append("ran")
        return ctx
    return _step


class TestPipeline:
    def test_empty_pipeline_completes(self, tmp_path):
        p = Pipeline()
        ctx = p.run(tmp_path / "img.jpg", tmp_path)
        assert ctx.errors == []

    def test_steps_run_in_order(self, tmp_path):
        order: list[str] = []
        def make_step(name):
            def fn(ctx):
                order.append(name)
                return ctx
            return PipelineStep(name=name, fn=fn)

        p = Pipeline(steps=[make_step("a"), make_step("b"), make_step("c")])
        p.run(tmp_path / "img.jpg", tmp_path)
        assert order == ["a", "b", "c"]

    def test_error_aborts_remaining_steps(self, tmp_path):
        ran: list[str] = []

        def before(ctx):
            ran.append("before")
            return ctx

        def after(ctx):
            ran.append("after")
            return ctx

        p = Pipeline(steps=[
            PipelineStep(name="before", fn=before),
            PipelineStep(name="fail", fn=_failing),
            PipelineStep(name="after", fn=after),
        ])
        ctx = p.run(tmp_path / "img.jpg", tmp_path)
        assert "before" in ran
        assert "after" not in ran
        assert len(ctx.errors) == 1

    def test_skip_on_error_continues(self, tmp_path):
        ran: list[str] = []

        def after(ctx):
            ran.append("after")
            return ctx

        p = Pipeline(steps=[
            PipelineStep(name="fail", fn=_failing, skip_on_error=True),
            PipelineStep(name="after", fn=after),
        ])
        ctx = p.run(tmp_path / "img.jpg", tmp_path)
        assert "after" in ran
        assert len(ctx.errors) == 1

    def test_analysis_context_passed(self, tmp_path):
        received: list[AnalysisContext] = []

        def capture(ctx):
            received.append(ctx.analysis_context)
            return ctx

        p = Pipeline(steps=[PipelineStep(name="capture", fn=capture)])
        ac = AnalysisContext(language="nl")
        p.run(tmp_path / "img.jpg", tmp_path, analysis_context=ac)
        assert received[0].language == "nl"

    def test_event_bus_emits_progress_and_complete(self, tmp_path):
        emitted: list[PipelineEvent] = []

        p = Pipeline(steps=[PipelineStep(name="noop", fn=_noop)])
        p.bus.subscribe(emitted.append)
        p.run(tmp_path / "img.jpg", tmp_path)

        kinds = [e.kind for e in emitted]
        assert EventKind.PROGRESS in kinds
        assert EventKind.COMPLETED in kinds

    def test_event_bus_emits_error(self, tmp_path):
        emitted: list[PipelineEvent] = []

        p = Pipeline(steps=[PipelineStep(name="fail", fn=_failing)])
        p.bus.subscribe(emitted.append)
        p.run(tmp_path / "img.jpg", tmp_path)

        assert any(e.kind == EventKind.ERROR for e in emitted)

    def test_on_step_complete_hook_called_for_every_step(self, tmp_path):
        hook_calls: list[str] = []

        def hook(step_name: str, ctx: PipelineContext) -> None:
            hook_calls.append(step_name)

        p = Pipeline(
            steps=[
                PipelineStep(name="a", fn=_noop),
                PipelineStep(name="b", fn=_noop),
            ],
            on_step_complete=hook,
        )
        p.run(tmp_path / "img.jpg", tmp_path)
        assert hook_calls == ["a", "b"]

    def test_on_step_complete_hook_called_even_on_error(self, tmp_path):
        hook_calls: list[str] = []

        def hook(step_name: str, ctx: PipelineContext) -> None:
            hook_calls.append(step_name)

        p = Pipeline(
            steps=[PipelineStep(name="fail", fn=_failing)],
            on_step_complete=hook,
        )
        p.run(tmp_path / "img.jpg", tmp_path)
        assert "fail" in hook_calls

    def test_teardown_called_after_successful_run(self, tmp_path):
        calls: list[str] = []

        p = Pipeline(
            steps=[PipelineStep(name="noop", fn=_noop)],
            teardown=lambda: calls.append("teardown"),
        )
        p.run(tmp_path / "img.jpg", tmp_path)
        assert calls == ["teardown"]

    def test_teardown_called_after_failed_run(self, tmp_path):
        calls: list[str] = []

        p = Pipeline(
            steps=[PipelineStep(name="fail", fn=_failing)],
            teardown=lambda: calls.append("teardown"),
        )
        p.run(tmp_path / "img.jpg", tmp_path)
        assert calls == ["teardown"]
