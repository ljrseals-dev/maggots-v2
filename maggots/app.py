"""The composition root: builds the parts and wires them together."""

from __future__ import annotations

from pathlib import Path

from .backend import Backend, TorchBackend
from .checkpoints import CheckpointStore
from .jobs import JobQueue, Worker
from .pipeline import Pipeline, RunResult, run_pipeline
from .registry import ModelRegistry
from .store import Store


class Maggots:
    def __init__(self, home="~/.maggots", *, device="cpu", backend: Backend | None = None) -> None:
        home = Path(home).expanduser()
        store = Store(home / "state.sqlite")
        self.models = ModelRegistry()
        self.jobs = JobQueue(store)
        self.checkpoints = CheckpointStore(store, home / "checkpoints")
        self._device, self._backend = device, backend

    @property
    def backend(self) -> Backend:
        if self._backend is None:
            self._backend = TorchBackend(self._device)
        return self._backend

    def run(self, pipeline: Pipeline, value, check=lambda: None) -> RunResult:
        return run_pipeline(pipeline, value, self.models, self.backend, check)

    def save_checkpoint(self, checkpoint_id: str, name: str):
        with self.models.use(name) as model:
            return self.checkpoints.save(
                checkpoint_id, model, self.backend, name=name, version=self.models.version(name)
            )

    def load_checkpoint(self, checkpoint_id: str, name: str) -> None:
        with self.models.use(name) as model:
            self.checkpoints.load(checkpoint_id, model, self.backend)

    def worker(self, handlers: dict, lease: float = 30.0) -> Worker:
        return Worker(self.jobs, handlers, lease)
