"""Single-process PyTorch training loop."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1
    learning_rate: float = 1e-3
    seed: int = 0
    gradient_accumulation_steps: int = 1
    gradient_clip_norm: float | None = None
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.learning_rate <= 0 or self.gradient_accumulation_steps < 1:
            raise ValueError("invalid training configuration")
        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive")


@dataclass(frozen=True)
class TrainingResult:
    epochs_completed: int
    mean_loss: float
    duration_seconds: float
    device: str


def train(model, loader, loss_fn, config: TrainingConfig, check: Callable[[], None] = lambda: None):
    import torch

    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    every = config.gradient_accumulation_steps
    losses, start = [], perf_counter()

    def step() -> None:
        if config.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    model.train()
    try:
        for _ in range(config.epochs):
            optimizer.zero_grad(set_to_none=True)
            count = 0
            for count, (inputs, targets) in enumerate(loader, start=1):
                check()
                loss = loss_fn(model(inputs.to(device)), targets.to(device))
                (loss / every).backward()
                losses.append(float(loss.detach().cpu()))
                if count % every == 0:
                    step()
            if not count:
                raise ValueError("training loader produced no batches")
            if count % every:
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(every / (count % every))
                step()
    finally:
        model.eval()
    mean = sum(losses) / len(losses)
    return TrainingResult(config.epochs, mean, perf_counter() - start, str(device))
