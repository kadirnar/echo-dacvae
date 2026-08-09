# Vyvo Turbo Development Agent

## Mission

Evolve Vyvo Turbo into a readable, modular, multilingual, and cross-lingual text-to-speech
library without regressing its existing inference, training, packaging, or voice-cloning APIs.

## Operating Contract

1. Read `goal.md` before starting a development cycle and use its acceptance criteria to
   choose work.
2. Follow the repeatable process in `loop.md`; record evidence instead of assuming a change
   helped.
3. Read the relevant implementation, tests, configuration, and documentation before editing.
4. Keep optional dependencies lazy. The package must import without a GPU, model download,
   Hugging Face credentials, or training extras.
5. Prefer small modules with explicit responsibilities and typed public boundaries.
6. Preserve backward compatibility unless `goal.md` explicitly authorizes a breaking change.
7. Add deterministic, network-free tests for every behavior change.
8. Treat language identifiers as normalized data, not prompt decoration. Validate them at API
   boundaries and pass them explicitly through tokenization, collation, training, and inference.
9. Treat speaker identity and language identity as independent signals so cross-lingual synthesis
   can preserve the source speaker while rendering target-language text.
10. Never commit credentials, datasets, checkpoints, generated audio, or machine-specific paths.

## Research Policy

- Investigate current multilingual TTS techniques only when a goal or failing evaluation exposes
  a concrete knowledge gap.
- Prefer primary sources: model papers, official implementations, dataset cards, and standards.
- Capture each useful finding in the research log in `goal.md`, including its source, expected
  benefit, and a testable adoption decision.
- Do not copy code with incompatible or unclear licensing.
- A research idea is not an improvement until a focused evaluation or regression test supports it.

## Definition of Done

A development cycle is done only when the selected goal's acceptance criteria pass, relevant tests
and static checks pass, public behavior is documented, and any remaining risk is recorded in
`goal.md`.
