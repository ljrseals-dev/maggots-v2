"""Device inventory and advisory memory reservations."""

from __future__ import annotations

import os
import platform
from contextlib import contextmanager
from threading import Lock


def runtime_report() -> dict:
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch": None,
        "cuda_devices": [],
    }
    try:
        import torch
    except ImportError:
        return report
    report["torch"] = torch.__version__
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(index)
            report["cuda_devices"].append({
                "index": index, "name": torch.cuda.get_device_name(index),
                "free_memory_bytes": free, "total_memory_bytes": total,
            })
    return report


class MemoryBudget:
    """Byte budget for one device, e.g. MemoryBudget(free_bytes_from_the_report)."""

    def __init__(self, total_bytes: int) -> None:
        self.total, self.used, self._lock = total_bytes, 0, Lock()

    @contextmanager
    def reserve(self, size: int):
        with self._lock:
            if size < 0:
                raise ValueError("size must not be negative")
            if self.used + size > self.total:
                raise MemoryError("memory budget exceeded")
            self.used += size
        try:
            yield
        finally:
            with self._lock:
                self.used -= size
