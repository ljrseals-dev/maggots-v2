# MAGGOTS-SKYDIVE-01 — SkyWiggle Looped-Transformer Specialist Integration

**Repository:** `ljrseals-dev/maggots`  
**Upstream model:** [Twu31/Skydive-Style-Looped-Transformer](https://huggingface.co/Twu31/Skydive-Style-Looped-Transformer)  
**Upstream implementation:** [twu3202/SkyWiggle](https://github.com/twu3202/SkyWiggle)  
**Execution conductor:** Apple Cider Autonomous Engineering Agent  
**Execution type:** Source audit, architecture reconstruction, isolated model adapter, training/inference integration, tests, security review  
**Status:** Design and execution contract. No model code, checkpoint, or runtime has been integrated by this document alone.

## 1. Mission

Add the SkyWiggle/Skydive-style looped Transformer as an optional, isolated **visual computer-use specialist** inside Maggots. Maggots remains the orchestration and lifecycle layer. This specialist consumes screenshots plus bounded task context and emits typed action proposals. It must not become the orchestration core, silently execute arbitrary desktop actions, or require the upstream desktop application to be copied wholesale.

The initial target is a reproducible PyTorch training/evaluation path and a separately testable CPU inference adapter. Native acceleration is optional and must follow a working, measured reference implementation.

## 2. Repository baseline and safety

At execution start:

1. Inspect the exact current `main` tree, commit, branches, open PRs, workflows, and repository settings. The repository baseline observed when this specification was created contained only the MIT `LICENSE` file; re-check rather than assuming this remains true.
2. Record base SHA, branch, toolchain, Python/PyTorch versions, OS, architecture, and available accelerators.
3. Create a new branch named `feat/skydive-looped-transformer` (already created for this specification); do all implementation work there.
4. Never commit directly to `main`, force-push, overwrite unrelated work, or merge without explicit approval.
5. Keep this integration optional. Do not add a mandatory heavyweight dependency to Maggots' base install.
6. Do not claim source, checkpoint, license, benchmark, or test facts until verified from the pinned artifacts.
7. Preserve all upstream notices and license files. The Hugging Face model card's license declaration is not a substitute for inspecting the source repository, bundled assets, dataset lineage, and individual file notices.

## 3. Phase 0 — Upstream provenance and technical audit (blocking gate)

Before implementation, inspect and record:

- Hugging Face model card, repository tree, every configuration, tokenizer/processor, tensor file, and download metadata.
- Upstream GitHub source at a pinned commit; inspect desktop, loopnet, native, training, examples, and docs independently.
- Exact checkpoint format. Prefer SafeTensors; reject pickle-based `.pt`/`.pth` loading unless a separately reviewed, isolated conversion procedure is explicitly approved. Never use unrestricted `torch.load` on untrusted artifacts.
- SHA-256 for every downloaded source archive, model/configuration file, and binary artifact. Store a machine-readable manifest and verify hashes before loading.
- Tensor names, shapes, dtypes, parameter counts, model configuration, and actual checkpoint-to-model compatibility. Reconcile model-card claims against tensor inspection.
- Dependency versions, build scripts, install hooks, subprocess execution, network calls, telemetry, dynamic code loading, native extensions, and external download URLs.
- Dataset origins, synthetic-task generation, teacher/student lineage, and any data licensing or privacy restrictions that can be established.
- Declared license and file-level notices for source, model, data, and bundled third-party components.

Deliver `docs/skydive/UPSTREAM-AUDIT.md`, `artifacts/skydive/manifest.json`, and a reproducible audit command. If provenance or safe loading cannot be established, stop before loading the checkpoint and report `INSUFFICIENT_EVIDENCE`.

## 4. Target architecture

Keep the integration behind a feature extra and explicit interfaces:

```
Maggots Orchestrator
  └── Specialist Registry
       └── SkyWiggle Adapter (optional)
            ├── Input Contract / Screenshot Normalizer
            ├── Vision Encoder(s)
            ├── Looped Transformer Controller
            ├── Typed Action Proposal Decoder
            └── Evidence / Confidence / Completion Report
  └── Policy & Safety Supervisor
       ├── Schema and coordinate validation
       ├── Allowlisted action policy
       ├── Risk classification and approval gate
       ├── Rate / step / time budgets
       └── Independent post-action verification
```

Define stable, versioned Python protocols for:

- `Observation`: screenshot bytes or tensor, viewport dimensions, timestamp, optional accessibility tree, and task context with strict size limits.
- `ActionProposal`: action enum, normalized coordinates or validated target reference, bounded scroll/key data, rationale code, confidence, model/checkpoint identity, and observation ID.
- `Decision`: proposal, `continue | completed | uncertain | blocked`, and evidence references.
- `ExecutionResult`: supervisor decision, whether an action was actually executed, resulting observation, and independent verification result.

No raw shell command, arbitrary URL navigation, unrestricted keyboard macro, filesystem operation, or arbitrary code execution may be emitted by the model interface.

## 5. Model implementation requirements

Reconstruct the architecture from pinned upstream source rather than inferring it from marketing text:

- Preserve the shared/reused Transformer-block loop semantics and the exact number/order of recurrent passes supported by the selected checkpoint.
- Reproduce positional encoding, normalization, residual paths, attention masks, state/history inputs, image preprocessing, and output heads exactly.
- Load weights with strict key/shape checks. Missing, unexpected, or mismatched tensors are fatal unless a documented migration maps them explicitly.
- Provide deterministic CPU reference inference where the upstream implementation permits it.
- Keep optional acceleration (CUDA, MPS, ONNX, or native CPU kernels) behind capability detection and numerical-parity tests.
- Do not silently change precision, image resolution, recurrence count, or action decoding defaults.
- Record latency, peak memory, parameter count, and model/checkpoint hashes for every benchmark.

A clean-room reimplementation is acceptable only when it is behaviorally checked against the pinned upstream implementation and does not copy code contrary to its license.

## 6. PyTorch training and orchestration integration

Maggots owns job scheduling, resource accounting, experiment metadata, and lifecycle. The specialist owns its model-specific forward/training logic.

Implement:

- Reproducible dataset manifests and immutable train/validation/test splits.
- Dataset validation, schema versioning, deduplication, and leakage checks.
- Config-driven training with explicit seeds, optimizer, scheduler, precision, batch size, gradient accumulation, checkpoint cadence, and early-stop policy.
- CPU-first smoke training; CUDA/MPS only when detected and explicitly selected.
- Resource-aware queueing, cancellation, timeout, checkpoint/resume, and cleanup.
- Checkpoint registry with SHA-256, model config, source commit, dataset manifest hash, training config, metrics, and environment manifest.
- Evaluation reports separating action accuracy, target localization, false completion, invalid action rate, calibration, latency, and memory.
- No network download or telemetry during training/inference unless explicitly enabled and documented.

Do not fabricate a training corpus or claim that a checkpoint has been trained. If no legally usable dataset is available, implement dataset interfaces and synthetic fixtures clearly labeled as fixtures.

## 7. Safety contract — proposals are not permissions

The model is untrusted and advisory. The safety supervisor must be outside the model's control and must enforce:

- Strict action schema validation and viewport-bound coordinates.
- Allowlisted action types and target scopes.
- Per-task action count, wall-clock, and retry limits.
- Human confirmation for purchases, payments, account/security changes, sending messages, deletion, publishing, or other consequential actions.
- No credentials, secrets, or private data in model prompts, logs, traces, or training artifacts unless separately authorized and protected.
- Independent observation after each executed action; never accept the model's own `completed` output as proof of completion.
- Stop on uncertainty, repeated failures, unexpected navigation, stale observations, policy violations, or supervisor errors.
- Redacted audit logs with observation IDs, proposal, policy decision, execution result, and verification evidence.

A false completion report must be represented as a failed verification, not success.

## 8. Testing and acceptance gates

### Phase 0 — Audit
Pass only when source and artifact provenance, license review, hashes, tensor inventory, and safe-loading path are documented. Otherwise stop with `INSUFFICIENT_EVIDENCE`.

### Phase 1 — Isolated inference adapter
- SafeTensors hash verification and strict load tests.
- Golden tensor/output parity against pinned upstream fixtures.
- Input bounds, malformed screenshot, unsupported viewport, and invalid checkpoint tests.
- Deterministic CPU smoke inference.
- No desktop actions executed by tests.

### Phase 2 — Maggots specialist registration
- Optional dependency import tests (base Maggots works without PyTorch/model extras).
- Registry discovery, versioned protocol, cancellation, timeout, and resource-budget tests.
- Contract tests for every proposal/decision field.
- Supervisor rejection tests for out-of-bounds and disallowed actions.

### Phase 3 — Training and evaluation
- Tiny synthetic fixture overfit/smoke test, clearly not a real-world performance claim.
- Checkpoint save/resume parity.
- Dataset split/leakage and manifest-hash tests.
- Reproducibility test with fixed seed and pinned environment.
- Benchmark reports with hardware and software details.

### Phase 4 — Controlled end-to-end evaluation
- Offline sandbox only; no real user accounts or consequential actions.
- Compare against a deterministic baseline and pinned upstream implementation.
- Report task success using independent environment state, not model self-report.
- Include false-positive completion, invalid action, recovery, latency, and resource metrics.

Each phase ends with an evidence report and waits for explicit approval before the next phase. No phase may be marked passed because code merely exists.

## 9. Deliverables

Expected paths (adapt only after inspecting repository conventions):

- `docs/skydive/UPSTREAM-AUDIT.md`
- `docs/skydive/ARCHITECTURE.md`
- `docs/skydive/SAFETY.md`
- `artifacts/skydive/manifest.json`
- `maggots/specialists/skydive/` — isolated adapter and contracts
- `maggots/training/skydive/` — model-specific training integration
- `tests/skydive/` — unit, contract, parity, and safety tests
- `benchmarks/skydive/` — reproducible CPU/accelerator benchmark harness
- optional dependency groups and CI jobs, added only after inspecting existing packaging conventions

Do not create empty placeholder modules solely to satisfy this list. Prefer a coherent vertical slice with working tests.

## 10. Reporting requirements

At each stop report:

- Base SHA, branch, head SHA, changed files, and PR URL.
- Exact commands run and exact test/CI results, including run IDs.
- Mark every unexecuted command/test `NOT RUN`; distinguish `written, not run` from verified.
- Model/source hashes, dependency versions, and hardware used.
- Known limitations, unresolved risks, and evidence gaps.
- Explicit phase status: `PASS`, `FAIL`, or `INSUFFICIENT_EVIDENCE`.

Never claim production readiness, general GUI competence, or real-world success from synthetic benchmarks alone.

## 11. Stop conditions

Stop immediately if upstream provenance is unclear, checkpoint loading requires unsafe deserialization, license compatibility is unresolved, parity cannot be established, the model proposes unrestricted actions, the safety supervisor can be bypassed, or tests reveal false success. Do not weaken tests to obtain a green gate.

**Initial execution instruction:** perform Phase 0 only. Do not download or execute unreviewed artifacts, do not begin training, do not connect to a real desktop, and do not advance to Phase 1 until the audit report is complete and explicitly approved.
