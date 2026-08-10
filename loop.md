# Bounded Improvement Loop

Run one reviewable cycle at a time. This protocol authorizes implementation inside the selected
cycle; it does not authorize unrelated changes, destructive Git operations, external publishing,
dataset acquisition, or unbounded self-directed work.

## 1. Orient

- Read `AGENTS.md`, `agent.md`, `loop.md`, and `goal.md` completely.
- Inspect the working tree and preserve unrelated changes.
- Select exactly the **Next Authorized Development Cycle** in `goal.md`, or the highest-priority
  incomplete goal whose prerequisites are satisfied when no next cycle is declared.
- Restate one measurable hypothesis and list the exact acceptance criteria.

## 2. Establish the Baseline

- Inspect the complete path under change, including source, tests, configuration, packaging, and
  documentation.
- Run the smallest existing tests that cover the behavior.
- Add a characterization test first when current behavior is unclear.
- For quality or performance work, record checkpoint/artifact hash, workload, data, hardware,
  driver, precision, seed, warmup, shapes, and metric definitions.

## 3. Research the Concrete Gap

- Search primary sources only for unresolved questions that affect the selected cycle.
- Record concise findings and direct URLs in the `goal.md` research log.
- Record the adoption decision, licensing concern, expected benefit, failure mode, and test that
  would accept or reject it.
- Prefer the least complex option that satisfies the acceptance criteria.

## 4. Implement Coherently

- Make one coherent change at a time and preserve legacy behavior by default.
- Keep serving/scheduling, language, speaker, model, codec, checkpoint, and evaluation concerns in
  separate modules or explicit interfaces.
- Preserve independent target and reference languages throughout the change.
- Version new trained state and make incomplete or legacy checkpoint metadata fail closed.
- Add deterministic network-free/GPU-free tests and user-facing documentation in the same cycle.

## 5. Verify in Layers

Run in order:

1. Focused tests for the changed behavior.
2. Editable installation with `python -m pip install -e ".[dev]"`.
3. `python -m unittest discover -s tests -v`.
4. `ruff check .`.
5. `ruff format --check .`.
6. `python -m build`.

Use the repository virtual environment if bare commands are unavailable. If optional dependencies,
data, CUDA, or named hardware prevent a check, record the exact limitation and keep a deterministic
contract test in the default suite. Never invent a performance or audio result.

## 6. Evaluate Against the Baseline

- Compare the same workload and metrics before and after the change.
- Reject or revise changes that miss the acceptance criterion or regress required behavior.
- For latency, report queue, conditioning, generation, decode, transfer, and packetization
  separately; distinguish cold and warm runs.
- For audio-affecting changes, keep WER/CER, external speaker similarity, artifacts, continuity,
  and human listening separate. Do not hide a trade-off in one scalar score.

## 7. Record and Re-read

- Update goal status, current-cycle evidence, research, decisions, risks, unresolved questions,
  checks, and changed files in `goal.md`.
- Re-read `goal.md` completely after the update and confirm that no status overclaims observed
  evidence.
- Select another cycle only after the current cycle is independently reviewable.

## 8. Publish Only When Authorized

- Stage only files belonging to the cycle; preserve all other changes.
- Commit and push only when the user explicitly requests it, and report the exact branch/remote.
- Never push generated audio, checkpoints, datasets, credentials, or unrelated files.

## Stop Conditions

Stop and request human direction when work would:

- break a public API or alter legacy checkpoint interpretation;
- introduce or migrate a trained architecture, codec, quantized engine, or serving dependency
  without an approved contract;
- create a dataset/model license obligation, require secrets, or publish external artifacts;
- trade intelligibility against speaker similarity without agreed metrics and thresholds;
- claim multilingual, cross-lingual, streaming, 50-user, or sub-100-ms capability without the
  required checkpoint, named hardware, workload, and evaluation evidence;
- require GPU/data access that is unavailable after all deterministic in-scope work is complete.
