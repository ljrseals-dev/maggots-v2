"""One registry for models: lazy loading, in-use pinning, explicit unloading."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import RLock
from typing import Any

from .errors import Conflict, NotFound


class _Entry:
    def __init__(self, factory: Callable[[], Any], version: str) -> None:
        self.factory, self.version = factory, version
        self.model: Any = None
        self.users = 0
        self.removed = False
        self.lock = RLock()


class ModelRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}
        self._lock = RLock()

    def register(self, name: str, model: Any = None, *, factory=None, version: str = "0") -> None:
        """Register a ready instance, or a factory that builds one on first use."""
        if not name or not name.strip():
            raise ValueError("model name must be non-empty")
        if (model is None) == (factory is None):
            raise ValueError("pass exactly one of model or factory")
        if factory is None:
            factory = lambda: model  # noqa: E731
        with self._lock:
            if name in self._entries:
                raise Conflict(f"model already registered: {name}")
            self._entries[name] = _Entry(factory, version)

    def _entry(self, name: str) -> _Entry:
        with self._lock:
            try:
                return self._entries[name]
            except KeyError:
                raise NotFound(f"unknown model: {name}") from None

    @contextmanager
    def use(self, name: str) -> Iterator[Any]:
        """Load if needed and keep the model from being unloaded while in use."""
        entry = self._entry(name)
        with entry.lock:
            if entry.removed:
                raise NotFound(f"unknown model: {name}")
            if entry.model is None:
                loaded = entry.factory()  # a failed load leaves the entry retryable
                if loaded is None:
                    raise TypeError("model factory returned None")
                entry.model = loaded
            entry.users += 1
            model = entry.model
        try:
            yield model
        finally:
            with entry.lock:
                entry.users -= 1

    def unload(self, name: str) -> None:
        entry = self._entry(name)
        with entry.lock:
            if entry.users:
                raise Conflict(f"model is in use: {name}")
            entry.model = None

    def remove(self, name: str) -> None:
        entry = self._entry(name)
        with entry.lock:
            if entry.users:
                raise Conflict(f"model is in use: {name}")
            entry.removed, entry.model = True, None
            with self._lock:
                self._entries.pop(name, None)

    def version(self, name: str) -> str:
        return self._entry(name).version

    def loaded(self, name: str) -> bool:
        return self._entry(name).model is not None

    def names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._entries))
