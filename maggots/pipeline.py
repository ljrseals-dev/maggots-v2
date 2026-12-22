"""Sequential pipelines and their execution."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any
from uuid import uuid4

from .backend import Backend
from .registry import ModelRegistry


@dataclass(frozen=True)
class PipelineStep:
    name: str
    model: str

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.model.strip():
            raise ValueError("step name and model name must be non-empty")


class Pipeline:
    def __init__(self, steps) -> None:
        self.steps = tuple(steps)
        if not self.steps:
            raise ValueError("pipeline must contain at least one step")
        if len({step.name for step in self.steps}) != len(self.steps):
            raise ValueError("pipeline step names must be unique")


@dataclass(frozen=True)
class StepTiming:
    step: str
    model: str
    elapsed_seconds: float


@dataclass(frozen=True)
class RunResult:
    run_id: str
    device: str
    output: Any
    timings: tuple[StepTiming, ...]


def run_pipeline(
    pipeline: Pipeline,
    value: Any,
    registry: ModelRegistry,
    backend: Backend,
    check: Callable[[], None] = lambda: None,
) -> RunResult:
    """Tuples are passed on as positional arguments, dicts as keyword arguments."""
    timings = []
    with backend.inference():
        for step in pipeline.steps:
            check()
            with registry.use(step.model) as model:
                model = backend.prepare(model)
                value = backend.move(value)
                start = perf_counter()
                if isinstance(value, tuple):
                    value = model(*value)
                elif isinstance(value, dict):
                    value = model(**value)
                else:
                    value = model(value)
                backend.synchronize()
                timings.append(StepTiming(step.name, step.model, perf_counter() - start))
    return RunResult(str(uuid4()), backend.device, value, tuple(timings))
