# Continuous Improvement Loop

Run this loop for each bounded improvement. It is a development protocol, not an unattended
process that may rewrite or publish code without review.

## 1. Orient

- Read `agent.md` and `goal.md`.
- Inspect the current working tree and preserve unrelated changes.
- Select the highest-priority incomplete goal whose prerequisites are satisfied.
- Restate one measurable hypothesis for the cycle.

## 2. Establish a Baseline

- Run the smallest existing tests that cover the selected behavior.
- Add a characterization test first when current behavior is unclear.
- For quality or performance work, record the checkpoint, data, hardware, seed, and metric.

## 3. Research the Gap

- Search primary sources for the specific unresolved question.
- Record concise findings and URLs in the `goal.md` research log.
- Choose the least complex approach that can satisfy the acceptance criteria.

## 4. Implement

- Make one coherent change at a time.
- Keep language, speaker, model-loading, and audio-generation responsibilities in separate
  modules or explicit interfaces.
- Maintain compatibility shims for existing public calls where practical.
- Add or update tests and user-facing documentation in the same cycle.

## 5. Verify

Run, in order:

1. Focused unit tests for the changed behavior.
2. `python -m unittest discover -s tests -v`.
3. `ruff check .`.
4. `ruff format --check .`.
5. `python -m build` when packaging or public modules change.

If optional dependencies or hardware prevent a check, record the exact limitation and keep a
network-free/GPU-free contract test in the default suite.

## 6. Evaluate and Record

- Compare results with the baseline and reject changes that do not improve the selected metric or
  maintain required behavior.
- Update goal status, evidence, decisions, and newly discovered risks in `goal.md`.
- Pick the next cycle only after the current cycle is independently reviewable.

## Stop Conditions

Stop and request human direction when a change would break a public API, change checkpoint
compatibility, introduce a dataset or model license obligation, publish artifacts, require secrets,
or trade speaker similarity against intelligibility without an agreed metric and threshold.
