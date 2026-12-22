"""Real-tensor integration tests; skipped when PyTorch is not installed."""

import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

from maggots import Maggots, Pipeline, PipelineStep
from maggots.training import TrainingConfig, train


@unittest.skipIf(torch is None, "PyTorch not installed")
class TorchTests(unittest.TestCase):
    def test_pipeline_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as home:
            app = Maggots(home)
            model = torch.nn.Linear(2, 1)
            app.models.register("linear", model)
            value = torch.ones(1, 2)
            before = app.run(Pipeline([PipelineStep("s", "linear")]), value).output.clone()
            app.save_checkpoint("c", "linear")
            with torch.no_grad():
                model.weight.zero_()
            app.load_checkpoint("c", "linear")
            after = app.run(Pipeline([PipelineStep("s", "linear")]), value).output
            self.assertTrue(torch.equal(before, after))

    def test_partial_accumulation_group(self):
        data = torch.utils.data.TensorDataset(torch.ones(2, 1), torch.ones(2, 1))
        weights = []
        for every in (1, 4):
            torch.manual_seed(0)
            model = torch.nn.Linear(1, 1)
            loader = torch.utils.data.DataLoader(data, batch_size=2)
            train(model, loader, torch.nn.MSELoss(),
                  TrainingConfig(gradient_accumulation_steps=every))
            weights.append(model.weight.detach().clone())
        self.assertTrue(torch.allclose(*weights))


if __name__ == "__main__":
    unittest.main()
