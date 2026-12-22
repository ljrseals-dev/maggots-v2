"""The only boundary between the core and a tensor library."""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Protocol


class Backend(Protocol):
    device: str

    def prepare(self, model: Any) -> Any: ...
    def move(self, value: Any) -> Any: ...
    def inference(self) -> AbstractContextManager: ...
    def synchronize(self) -> None: ...
    def save_state(self, model: Any, path: Path) -> None: ...
    def load_state(self, model: Any, data: bytes) -> None: ...


class TorchBackend:
    def __init__(self, device: str = "cpu") -> None:
        import torch  # imported here so the core works without it

        self._torch = torch
        self._device = torch.device(device)
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.device = str(self._device)

    def prepare(self, model):
        if not isinstance(model, self._torch.nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        model.to(self._device)
        model.eval()
        return model

    def move(self, value):
        if isinstance(value, self._torch.Tensor):
            return value.to(self._device)
        if isinstance(value, dict):
            return {key: self.move(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.move(item) for item in value]
        if isinstance(value, tuple):
            items = [self.move(item) for item in value]
            return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
        return value

    def inference(self):
        return self._torch.inference_mode()

    def synchronize(self) -> None:
        if self._device.type == "cuda":
            self._torch.cuda.synchronize(self._device)

    def save_state(self, model, path: Path) -> None:
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        self._torch.save(state, path)

    def load_state(self, model, data: bytes) -> None:
        import io

        state = self._torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
