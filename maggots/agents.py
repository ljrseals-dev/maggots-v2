"""Permission-checked, in-process agent handlers. This is not an OS sandbox."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from .errors import Conflict, NotFound


@dataclass(frozen=True)
class WorkOrder:
    agent_id: str
    task_type: str
    expected_output: str
    inputs: tuple[str, ...] = ()
    validation_criteria: tuple[str, ...] = ()
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __post_init__(self) -> None:
        if not all(x.strip() for x in (self.agent_id, self.task_type, self.expected_output)):
            raise ValueError("agent_id, task_type and expected_output are required")


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, tuple[Callable, frozenset]] = {}

    def register(self, agent_id: str, handler: Callable, permissions) -> None:
        if not agent_id.strip() or not callable(handler):
            raise ValueError("agent needs an id and a callable handler")
        if agent_id in self._agents:
            raise Conflict(f"agent already registered: {agent_id}")
        self._agents[agent_id] = (handler, frozenset(permissions))

    def dispatch(self, order: WorkOrder):
        """The permission needed is the task type, so callers cannot choose a weaker one."""
        if order.agent_id not in self._agents:
            raise NotFound(f"unknown agent: {order.agent_id}")
        handler, permissions = self._agents[order.agent_id]
        if order.task_type not in permissions:
            raise PermissionError(f"agent lacks permission: {order.task_type}")
        return handler(order)
