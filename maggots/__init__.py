"""Maggots: modular orchestration for models. Importing it never imports PyTorch."""

from .app import Maggots
from .pipeline import Pipeline, PipelineStep, RunResult
from .registry import ModelRegistry

__all__ = ["Maggots", "ModelRegistry", "Pipeline", "PipelineStep", "RunResult"]
__version__ = "0.2.0"
