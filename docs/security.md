# Security boundaries

- Model factories must be supplied by trusted application code.
- No remote model downloads or config-driven imports are performed.
- Checkpoint loading verifies SHA-256 and uses weights_only=True.
- Configuration supports JSON and Python 3.11+ TOML parsing; YAML is intentionally not required.
- Agent handlers run in-process and must be trusted. Permissions are checked at dispatch, but this is not an OS sandbox.
- Resource reservations are advisory and do not guarantee physical GPU memory.
- Job recovery marks interrupted jobs failed and does not replay them automatically.
