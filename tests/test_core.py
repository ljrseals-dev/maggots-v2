"""Core behavior, run with a fake backend so PyTorch is not needed."""

import json
import tempfile
import time
import unittest
from contextlib import nullcontext
from pathlib import Path

from maggots import Maggots, Pipeline, PipelineStep
from maggots.agents import AgentRegistry, WorkOrder
from maggots.errors import Conflict, IntegrityError, NotFound
from maggots.manifests import write_manifest
from maggots.resources import MemoryBudget


class FakeBackend:
    device = "fake"

    def prepare(self, model):
        return model

    def move(self, value):
        return value

    def inference(self):
        return nullcontext()

    def synchronize(self):
        pass

    def save_state(self, model, path):
        path.write_text(json.dumps(model))

    def load_state(self, model, data):
        model.update(json.loads(data))


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.app = Maggots(self.home, backend=FakeBackend())


class PipelineTests(Base):
    def test_steps_run_in_order_and_load_lazily(self):
        self.app.models.register("double", factory=lambda: lambda x: x * 2)
        self.app.models.register("add", lambda x: x + 1)
        self.assertFalse(self.app.models.loaded("double"))
        result = self.app.run(Pipeline([PipelineStep("a", "double"), PipelineStep("b", "add")]), 3)
        self.assertEqual(result.output, 7)

    def test_model_in_use_cannot_be_removed(self):
        self.app.models.register("m", object())
        with self.app.models.use("m"):
            with self.assertRaises(Conflict):
                self.app.models.remove("m")
        self.app.models.remove("m")
        with self.assertRaises(NotFound):
            self.app.models.unload("m")

    def test_failed_load_can_be_retried(self):
        attempts = []

        def factory():
            attempts.append(1)
            if len(attempts) == 1:
                raise OSError("disk")
            return "ok"

        self.app.models.register("m", factory=factory)
        with self.assertRaises(OSError):
            with self.app.models.use("m"):
                pass
        with self.app.models.use("m") as model:
            self.assertEqual(model, "ok")


class JobTests(Base):
    def test_priority_success_failure_and_retry(self):
        order = []

        def handler(payload, check):
            order.append(payload["n"])
            if payload["n"] == 1:
                raise ValueError("bad")
            return {"n": payload["n"]}

        low = self.app.jobs.submit("work", {"n": 1})
        high = self.app.jobs.submit("work", {"n": 2}, priority=5)
        self.assertEqual(self.app.worker({"work": handler}).drain(), 2)
        self.assertEqual(order, [2, 1])
        self.assertEqual(self.app.jobs.get(high.id).result, {"n": 2})
        self.assertEqual(self.app.jobs.get(low.id).state, "FAILED")
        self.assertEqual(self.app.jobs.retry(low.id).state, "QUEUED")

    def test_running_job_can_be_cancelled(self):
        job = self.app.jobs.submit("work")

        def handler(payload, check):
            self.app.jobs.cancel(job.id)
            check()

        self.assertEqual(self.app.worker({"work": handler}).run_once().state, "CANCELLED")

    def test_only_expired_leases_are_recovered(self):
        self.app.jobs.submit("work")
        job = self.app.jobs.claim(("work",), "other", 0.2)
        self.assertEqual(self.app.jobs.recover_expired(), 0)
        time.sleep(0.3)
        self.assertEqual(self.app.jobs.recover_expired(), 1)
        self.app.jobs.finish(job.id, "other", "SUCCEEDED")  # a stale worker cannot overwrite
        self.assertEqual(self.app.jobs.get(job.id).state, "FAILED")

    def test_heartbeat_keeps_a_long_job_alive(self):
        self.app.jobs.submit("work")

        def handler(payload, check):
            time.sleep(1.0)
            self.assertEqual(self.app.jobs.recover_expired(), 0)

        job = self.app.worker({"work": handler}, lease=0.6).run_once()
        self.assertEqual(job.state, "SUCCEEDED")

    def test_unhandled_kind_stays_queued(self):
        job = self.app.jobs.submit("other")
        self.assertIsNone(self.app.worker({"work": lambda p, c: None}).run_once())
        self.assertEqual(self.app.jobs.get(job.id).state, "QUEUED")


class StorageTests(Base):
    def test_checkpoint_round_trip_duplicate_and_tampering(self):
        weights = {"w": 1}
        self.app.models.register("m", weights)
        record = self.app.save_checkpoint("c1", "m")
        weights["w"] = 2
        self.app.load_checkpoint("c1", "m")
        self.assertEqual(weights["w"], 1)
        with self.assertRaises(Conflict):
            self.app.save_checkpoint("c1", "m")
        (self.home / "checkpoints" / f"{record.sha256}.pt").write_text("{}")
        with self.assertRaises(IntegrityError):
            self.app.load_checkpoint("c1", "m")

    def test_manifest_is_write_once(self):
        write_manifest(self.home, {"run_id": "r"})
        with self.assertRaises(FileExistsError):
            write_manifest(self.home, {"run_id": "r"})


class SafetyTests(unittest.TestCase):
    def test_agent_needs_permission_for_the_task_type(self):
        agents = AgentRegistry()
        agents.register("a", lambda order: "ok", {"verify"})
        self.assertEqual(agents.dispatch(WorkOrder("a", "verify", "result")), "ok")
        with self.assertRaises(PermissionError):
            agents.dispatch(WorkOrder("a", "train", "result"))

    def test_memory_budget_releases(self):
        budget = MemoryBudget(10)
        with budget.reserve(8):
            with self.assertRaises(MemoryError):
                with budget.reserve(3):
                    pass
        self.assertEqual(budget.used, 0)


if __name__ == "__main__":
    unittest.main()
