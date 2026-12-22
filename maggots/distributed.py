"""Thin adapter over torch.distributed process groups."""

from __future__ import annotations

import os


def status() -> dict:
    try:
        import torch.distributed as dist
    except ImportError:
        return {"available": False, "initialized": False}
    active = dist.is_available() and dist.is_initialized()
    info = {"available": dist.is_available(), "initialized": active}
    if active:
        info.update(rank=dist.get_rank(), world_size=dist.get_world_size(),
                    backend=str(dist.get_backend()))
    return info


def initialize(backend="gloo", init_method="env://", rank=None, world_size=None) -> dict:
    import torch
    import torch.distributed as dist

    if not dist.is_available() or dist.is_initialized():
        raise RuntimeError("torch.distributed is unavailable or already initialized")
    rank = int(os.environ["RANK"]) if rank is None and "RANK" in os.environ else rank
    if world_size is None and "WORLD_SIZE" in os.environ:
        world_size = int(os.environ["WORLD_SIZE"])
    if rank is None or world_size is None or not 0 <= rank < world_size:
        raise ValueError("need 0 <= rank < world_size")
    if backend == "nccl" and not torch.cuda.is_available():
        raise RuntimeError("NCCL requires CUDA")
    dist.init_process_group(backend=backend, init_method=init_method, rank=rank,
                            world_size=world_size)
    return status()


def shutdown() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
