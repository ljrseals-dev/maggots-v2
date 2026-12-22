# Architecture

    cli / your code
          |
        app.Maggots            composition root
       /      |       \
    registry  jobs   checkpoints
       \      |       /      |
       pipeline     store    |
            \_______________ backend (Protocol) -> PyTorch

## Rules

1. Importing `maggots` never imports PyTorch.
2. Pipelines and checkpoints reach tensors only through `Backend`.
   `training` and `distributed` are explicit PyTorch modules.
3. All durable metadata is in one SQLite file. Weights are files named by SHA-256.
4. A model in use cannot be unloaded or removed.
5. Only a job's lease owner can finish it. Cancellation is cooperative.
6. Failed jobs are never replayed automatically.

## Limits

One machine; jobs run one at a time per worker; a handler that never calls `check()`
cannot be cancelled. No DDP/FSDP, AMP, schedulers, batching or training resume.
Unreferenced checkpoint files are not garbage-collected.
