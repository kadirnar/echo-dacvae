# Echo DACVAE Goals

Last reviewed: 2026-08-10

## North-Star Outcome

Given text in any declared supported language and an optional speaker reference in the same or a
different language, Echo DACVAE should synthesize intelligible target-language speech while
preserving the requested speaker identity. Existing single-language and no-reference workflows
must continue to work. The project should support scratch training from DACVAE latents on one or
many GPUs and ultimately serve at least 50 concurrent streaming users from one named GPU with
measured time-to-first-audio below 100 ms.

## G1 — Readable, Modular Core (completed)

Evidence:

- Language normalization is centralized in `vyvotts/languages.py`; checkpoint validation,
  speaker-reference selection, dataset validation, and optional imports have explicit boundaries.
- DACVAE and dataset preparation dependencies load lazily, so core imports do not require the
  training stack.
- Existing public imports and legacy English call signatures remain compatible.
- The supported Python 3.12 verification environment passes the full suite, Ruff checks, editable
  installation, and source/wheel builds.

## G2 — Multilingual Support (completed for library infrastructure)

Evidence:

- An append-only, versioned registry defines 18 canonical BCP 47-style language codes, aliases,
  scripts, and stable one-based checkpoint IDs; zero is reserved for classifier-free guidance.
- Dataset preparation, tokenization, collation, training, EchoDiT text encoding, ODE inference,
  real-time inference, benchmarks, and evaluation validate an explicit target language.
- Checkpoints record registry version, conditioning version, exact supported IDs, and embedding
  width. Missing, unversioned, mismatched, or unsupported capabilities fail before synthesis.
- Legacy calls remain English by default, and deterministic tests cover Latin, CJK, and alias
  behavior without network or GPU access.

This status means the software can train and run a compatible multilingual checkpoint. It does
not mean the published English-only `Vyvo/echo-ft` weights have become multilingual.

## G3 — Cross-Lingual Voice Cloning (completed for library infrastructure)

Evidence:

- `LanguagePair` represents target-text language and reference-audio language independently.
- Reference audio is encoded only as speaker conditioning; target language is sent only through
  the text/language path. Dataset rows likewise retain `language` and `speaker_language`.
- Independent CFG tests prove language is dropped with text conditioning, not speaker
  conditioning, and source-language changes do not alter the target-language ID.
- Checkpoints declare reference-audio language coverage separately from target-language coverage.
  Same-language speaker checkpoints remain compatible, while cross-lingual calls require both
  explicit metadata and a supported source/target pair.
- Inference, real-time inference, data preparation, validation, README examples, and checkpoint
  capability errors cover same-language and cross-lingual calls.

This status means the API and model boundary support the workflow. Audible quality still depends
on a checkpoint trained with both language and speaker conditioning.

## G4 — Sustainable Improvement (in progress)

Completed:

- Unicode-aware WER/CER selection reports target-language intelligibility.
- `cross_lingual_quality_report` combines intelligibility with cosine similarity from a fixed,
  external speaker-verification embedding model and records the source/target language pair,
  evaluator identities, optional thresholds, individual checks, and the aggregate result.
- Benchmarks record checkpoint artifacts, seed, hardware, configuration, language pair, and exact
  checkpoint capability sets.
- `agent.md` and `loop.md` define a bounded, evidence-driven research and verification process;
  no loop publishes code, models, or benchmark claims automatically.

Remaining:

- Train or obtain a versioned multilingual speaker checkpoint and evaluate a held-out
  source/target language matrix with a fixed ASR and speaker-verification model.
- Choose thresholds for intelligibility and speaker similarity only after recording baseline
  distributions per language pair.

## G5 — Scalable Scratch Training and Model Families (completed for software contracts)

Evidence:

- Scratch training consumes datasets prepared with the configured DACVAE codec and does not
  require pretrained EchoDiT weights.
- `tiny`, `small`, `medium`, `large`, and `xlarge` presets define internally valid EchoDiT, text,
  and speaker encoder dimensions while retaining multilingual/cross-lingual conditioning paths.
- The same public training API works on one GPU or DDP multi-GPU launches, assigning each process
  its `LOCAL_RANK` device before any model or DACVAE allocation.
- Standard, fine-tuning, and Emilia data preparation shard work deterministically across ranks and
  merge only on the global main process.
- Default tests validate preset and distributed contracts without requiring CUDA or a process
  group; an actual multi-GPU smoke run remains required before a release claim.

This status establishes executable configuration and process contracts. It does not claim that
every preset has been trained, that its quality target is met, or that a physical multi-GPU run
has completed.

## G6 — Streaming, Concurrency, and Latency (in progress)

Completed:

- Named `quality`, `balanced`, `fast`, and `turbo` generation profiles are packaged and validated.
- The reproducible benchmark records TTFT, current non-streaming TTFA, checkpoint artifacts,
  hardware, seeds, generation settings, and capability metadata.
- `vyvotts.serving` provides dependency-free request/language metadata, exact shape buckets,
  bounded admission/deadline state, deterministic first/continuation scheduling, stage timing,
  and JSON-compatible aggregate statistics.
- A clock-injected synthetic suite covers synchronized bursts and steady streams at 1, 8, 16,
  32, and 50 clients. Synthetic and complete-waveform records explicitly fail the named-GPU
  streaming-evidence gate.
- Existing benchmark timing names and values remain intact; additive stage views map generation,
  decode, and transfer while retaining complete-waveform TTFA semantics.

Remaining acceptance criteria:

- Produce the first independently playable audio packet before the full utterance is generated;
  yielding slices of a completed waveform does not count as model streaming.
- Connect the scheduling foundation to actual compatible multi-request model execution and run a
  named-GPU load benchmark that reports throughput, queue delay, first-audio median/p95/p99,
  failures, and GPU memory at 50 or more clients.
- Demonstrate p95 time-to-first-audio below 100 ms at 50 concurrent clients on a named single GPU,
  checkpoint, text/duration distribution, language pair, precision, and warmup protocol.
- Preserve quality with held-out intelligibility and speaker-similarity evaluation for the chosen
  streaming block/receptive-field design.

## G7 — EchoDiT v2 Learned Duration (completed for software contracts)

Evidence:

- EchoDiT v2 optionally predicts non-negative per-token DACVAE frame contributions, sums only valid
  text tokens, and trains the resulting `log1p(frame_count)` with a weighted Huber objective.
- The head consumes the target-language-conditioned text state and can optionally consume speaker
  state without accepting or deriving a reference-language ID; source and target roles stay
  independent.
- Scratch and fine-tuning configurations, DDP-safe model forward, inference, real-time inference,
  and batch inference carry the duration architecture. An explicit inference duration still wins.
- Checkpoints store and validate the EchoDiT architecture version, duration version, hidden width,
  layer count, speaker dependency, core tensor shapes, and residual-block layout. Legacy,
  incomplete, or mismatched checkpoints fail closed, and adding a new head requires an explicit
  initialization option plus a positive training loss.
- Deterministic CPU tests cover padding isolation, target-language conditioning, optional speaker
  conditioning, frame targets, strict loading, capability gates, and explicit-duration override.

This status establishes trainable infrastructure, not learned quality. No existing checkpoint has
become learned-duration, multilingual, speaker-conditioned, or cross-lingual. A newly trained v2
checkpoint still needs held-out duration error, truncation, intelligibility, and speaker-quality
evaluation by target/reference language pair.

## G8 — Zero-Shot Voice-Cloning Post-Training (completed for protocol and data contracts)

Evidence:

- `docs/post_pretraining.md` defines population-level continuation after pretraining: high-quality
  supervised continuation, reference-robust cloning, hard-text intelligibility training, optional
  transcript-free/self-correction experiments, and human preference refinement only after an
  explicit trade-off decision.
- The raw-data contract requires speaker-disjoint train/validation/test sets, at least two
  utterances per speaker, globally unique utterance IDs when supplied, explicit languages, and
  optional cross-session coverage. `validate_zero_shot_splits` enforces these rules before costly
  DACVAE preparation.
- All speaker-conditioned preparation paths can require deterministic same-speaker,
  different-utterance, different-session references while preserving target and reference
  languages independently.
- Release evaluation forbids target-speaker adapters, LoRA, embedding updates, prompt inversion,
  optimized cached latents, or any other per-voice training. Evaluation speakers may provide only
  inference-time reference audio.
- Promotion keeps WER/CER and external speaker similarity separate. A candidate that improves one
  while regressing the other stops for human direction instead of hiding the trade-off in one
  scalar score.

Remaining execution criteria:

- Acquire and audit licensed, consented multilingual multi-session data; record immutable split
  manifests, quality filters, duplicate checks, and target/reference language-pair coverage.
- Run the staged training ablations on named GPUs, establish evaluator revisions and baseline
  distributions, select per-pair gates, and perform language-matched human listening tests.
- Promote capability metadata only for a checkpoint whose actual training coverage and held-out
  results demonstrate the declared multilingual, speaker-conditioned, and cross-lingual behavior.

## G9 — Single-GPU Diffusion Inference Research (completed for architecture decision)

Evidence:

- `docs/inference_optimization.md` separates current-checkpoint throughput work from the new
  training and codec work required for true streaming. It defines first playable audio rather than
  an internal ODE event as TTFA.
- The documented capacity model treats a 50-request synchronized burst and 50 continuously active
  streams as separate tests. It budgets admission/queue, conditioning, first-block generation,
  causal decode, transfer, and packetization independently.
- The optimization matrix covers static compilation/CUDA graphs, step-synchronous dynamic
  batching, fused CFG, Cache-DiT, attention, reduced precision, reference caching, solver
  schedules, and parallel-in-time diffusion without transferring image-model speed or quality
  results to speech.
- The recommended new-checkpoint path combines a one- or two-step distilled blockwise generator,
  a causal lower-rate codec, deadline-aware first/continuation scheduling, and independent target
  and reference language conditioning.
- The release gate requires a named GPU, synchronized-burst and steady-stream tests, true p95 TTFA
  below 100 ms for at least 50 clients, continuation stability, artifact provenance, and reviewed
  intelligibility and speaker-preservation results.

Remaining execution criteria:

- Profile the current checkpoint and run the compatible optimization matrix on the named target
  GPU. Integrate actual step-synchronous batch execution behind the implemented scheduler without
  calling complete-waveform output streaming.
- Train and evaluate the few-step blockwise student and causal codec; version their checkpoint and
  dataset contracts rather than migrating legacy capabilities implicitly.
- Demonstrate the SLA and acoustic gates. The research decision does not establish any latency,
  concurrency, multilingual, speaker, or cross-lingual capability for existing weights.

## G10 — Agent-Ready Development Workflow (completed for local orchestration)

Evidence:

- `AGENTS.md`, `agent.md`, and `loop.md` direct every new agent to read the complete operating
  contract, preserve unrelated work, execute one authorized cycle, verify in layers, re-read this
  file, and publish only with explicit user authorization.
- The locally installed `$echo-dacvae-development` skill triggers for EchoDiT, DACVAE,
  multilingual/cross-lingual, training, checkpoint, TTFA, serving, benchmark, and evaluation work.
  It preserves capability truth and directs the agent back to repository-owned goals rather than
  duplicating changing implementation details.
- G6.1 was deliberately narrow, deterministic, and GPU-free. It produced an honest serving
  measurement boundary without claiming that the current checkpoint streams or meets the
  hardware SLA.

This status describes local agent orchestration. It does not add model, serving, training, or
checkpoint capability, and the personal skill is not part of the Python package.

## Completed Development Cycle — G6.1 Measurement and Scheduling Foundation

Acceptance evidence:

- The implementation is isolated in `vyvotts/serving/` and imports no Torch, serving framework,
  network client, or optional acceleration package.
- `ShapeBucketKey` includes checkpoint, profile, precision, text/reference/latent/block buckets,
  solver step state, and CFG layout. The scheduler batches only exact equal keys and applies
  stable deadline/readiness/admission ordering.
- Admission records capacity rejection, absolute first-audio deadlines, bounded queue expiry, and
  continuation expiry. First blocks are preferred while a configurable streak limit guarantees
  continuation progress.
- `StageTiming` and aggregate reports cover queue, conditioning, generation, decode, transfer,
  packetization, and TTFA with linear p50/p95/p99 calculation.
- `run_synthetic_load_suite` returns deterministic burst/steady reports for 1, 8, 16, 32, and 50
  clients. Reports contain counts, reason breakdowns, stage percentiles, throughput, batch-size
  distribution/history, resource placeholders, and independent target/reference language data.
- Synthetic reports say `synthetic=true`, `hardware_measured=false`, `model_streaming=false`, and
  `claim_eligible=false`. Existing benchmark results say `complete_waveform` and keep
  `named_gpu_streaming_evidence=false`.
- `README.md`, `docs/serving.md`, and `docs/inference_optimization.md` document the public boundary
  and the remaining named-GPU and new-checkpoint gates.

No checkpoint, capability metadata, inference signature, or legacy benchmark timing field changed.

## Next Authorized Development Cycle — G6.2 Named-GPU Current-Checkpoint Baseline

Prerequisite and stop condition:

- A human must name and provide access to the target NVIDIA GPU, driver/runtime, and checkpoint
  artifact. Stop before implementation if that environment is unavailable. Do not add a serving
  dependency or change a public/checkpoint contract without separate approval.

Objective:

- Establish the honest current-checkpoint ceiling on one named GPU, connect compatible scheduler
  batches to measured model execution, and preserve `streaming=false` complete-waveform semantics.

Required evidence:

- Record GPU/driver, checkpoint and artifact hash, precision, shapes, profile/solver/steps/CFG,
  compilation/cache policy, warmup, arrival distribution, and scheduler limits.
- Measure cold and warm conditioning, every generation step, full decode, transfer, queue delay,
  complete-waveform TTFA, throughput, failures, batch sizes, and peak GPU memory at 1, 8, 16, 32,
  and 50 clients for synchronized bursts and steady offered load.
- Compare eager and the approved current-checkpoint optimizations without claiming playable first
  audio, true streaming, multilingual capability, or cross-lingual quality.
- Keep deterministic GPU-free contract tests and add hardware-gated integration coverage. Stop
  for human direction if quality changes, a new dependency is required, or the named hardware
  cannot run the workload.

## Current Cycle

- Cycle 10 hypothesis: a pure-Python exact-bucket scheduler plus clock-injected load simulation can
  make G6 serving semantics deterministic and testable without fabricating model, GPU, audio, or
  streaming evidence.
- Baseline: 17 focused timing, solver-benchmark, packaging, and lazy-import tests passed in the
  repository Python 3.12 virtual environment. Bare `python` was unavailable, so every required
  command used `.venv/bin/python` or `.venv/bin/ruff`. No `vyvotts/serving/` package, concurrent
  scheduler, stage schema, or load harness existed; benchmark TTFA meant complete waveform only.
- Result: exact bucket isolation, admission/capacity/deadline states, bounded queue delay,
  first-block priority with deterministic continuation fairness, stage timing, p50/p95/p99 load
  statistics, JSON writing, and burst/steady matrices are implemented. Target and reference
  languages remain separate in workload, request, state, and result records. Complete-waveform
  benchmark fields and signatures remain compatible and gain only additive stage/evidence data.
- Verification: 26 focused tests passed; editable `.[dev]` installation succeeded; all 176 tests
  passed with two expected skips for the uninstalled optional Cache-DiT integration; `ruff check
  .` passed; `ruff format --check .` reported all 98 files formatted; and `python -m build`
  produced `vyvotts-0.2.0.tar.gz` and `vyvotts-0.2.0-py3-none-any.whl`. Archive inspection found
  all five serving modules in both artifacts and the four new test files in the sdist.
- Skipped hardware evidence: no CUDA GPU, checkpoint download, network request, generated audio,
  actual multi-request ODE execution, or named-GPU load run was used. Therefore no streaming,
  multilingual checkpoint, 50-user, or sub-100-ms claim is made.
- Decisions: use exact full-key equality rather than partial compatibility; expire queue delay
  separately from absolute first-audio completion deadlines; prefer first blocks but force one
  continuation batch after a bounded streak; and adapt legacy benchmark timings instead of
  renaming or redefining them.
- Remaining risks and questions: synthetic fixed batch times model scheduler behavior only; actual
  batch scaling, GPU memory, compile misses, conditioning reuse, execution failure recovery, and
  acoustic effects remain unmeasured. G6.2 requires a human-provided named NVIDIA environment.
- Changed files: `README.md`, `docs/inference_optimization.md`, `docs/serving.md`,
  `vyvotts/benchmark.py`, `vyvotts/benchmark_solvers.py`, `vyvotts/serving/__init__.py`,
  `vyvotts/serving/load.py`, `vyvotts/serving/metadata.py`, `vyvotts/serving/scheduler.py`,
  `vyvotts/serving/timing.py`, `tests/test_benchmark_compatibility.py`,
  `tests/test_serving_load.py`, `tests/test_serving_metadata.py`,
  `tests/test_serving_scheduler.py`, and this file.

## Research Log

| Date | Question | Primary source | Finding / adoption decision | Evidence status |
| --- | --- | --- | --- | --- |
| 2026-08-10 | How should language identifiers remain interoperable? | [IETF RFC 5646](https://www.rfc-editor.org/rfc/rfc5646) | Normalize user aliases to canonical BCP 47-style codes; keep checkpoint IDs append-only and separately versioned. | Implemented and unit tested |
| 2026-08-10 | How should cross-lingual speaker and language signals be separated? | [VALL-E X](https://arxiv.org/abs/2303.03926) | Represent the acoustic prompt's source language separately and use an explicit target-language signal; do not infer one from the other. | Implemented as independent API/data/model paths |
| 2026-08-10 | Is multilingual zero-shot speaker transfer a reasonable architecture goal? | [YourTTS](https://arxiv.org/abs/2112.02418) | Multilingual training can enable zero-shot transfer, but the capability must be demonstrated by weights and evaluation rather than claimed by an API. | Capability-gated; acoustic evaluation pending |
| 2026-08-10 | Can source-language coverage be inferred from a speaker encoder? | [VALL-E X](https://arxiv.org/abs/2303.03926) and [XTTS](https://arxiv.org/abs/2406.04904) | No. Both attribute cross-language behavior to multilingual training and report it over concrete languages; store source-reference coverage independently and do not infer it from generic speaker weights. | Implemented and unit tested |
| 2026-08-10 | What objective record is useful for multilingual cloning? | [XTTS](https://arxiv.org/abs/2406.04904) | XTTS reports character error rate and speaker-embedding cosine similarity per multilingual evaluation. Keep intelligibility and speaker preservation separate and record the fixed model identities before comparing runs. | Report schema implemented and tested; acoustic thresholds deferred |
| 2026-08-10 | What checkpoint behavior should the library expose? | Repository checkpoint inspection | The published checkpoint has no versioned language or speaker-conditioning state. Treat it as English/text-only and reject unsupported requests early. | Implemented and unit tested |
| 2026-08-10 | Would richer phonological conditioning help unseen languages? | [Dynamic Language and Phonology Embedding](https://arxiv.org/abs/2212.03435) | Potential future experiment, but adding phonology features now would change training data and checkpoint architecture without a baseline. | Deferred pending multilingual checkpoint evaluation |
| 2026-08-10 | What rank identifies a GPU process in a multi-node DDP launch? | [PyTorch multi-node DDP tutorial](https://docs.pytorch.org/tutorials/intermediate/ddp_series_multinode.html) | `torchrun` supplies `LOCAL_RANK` per process; select that CUDA device before allocating the model or codec and keep global `RANK` separate for main-process work. | Implemented and contract tested; CUDA smoke run pending |
| 2026-08-10 | Can the current global flow model become genuinely streaming by slicing decoded output? | [StreamFlow](https://arxiv.org/abs/2506.23986) | No. The paper identifies the global receptive field as the streaming obstacle and trains block-wise guided attention. Treat decoder chunking or post-hoc waveform slicing as transport behavior, not model streaming. | Architecture experiment deferred; acceptance criterion recorded |
| 2026-08-10 | How should 50-client single-GPU capacity be established? | [NVIDIA Triton dynamic batching guide](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/optimization.html) | Dynamic batching can improve concurrent throughput, but batch size/delay must be tuned and measured against the latency budget with a load tool. Record queueing separately from compute. | Scheduler/load schema implemented; named-GPU execution pending |
| 2026-08-10 | Does the bundled waveform codec produce deterministic training targets? | [Meta DACVAE repository](https://github.com/facebookresearch/dacvae) | No. The official continuous VAE path samples `mean + noise * std`; the bundled source retains that behavior. Posterior-mean encoding is a useful experiment, but changing it silently would alter both target and reference distributions for checkpoints trained on samples. | Risk recorded; explicit codec-encoding metadata needed before adoption |
| 2026-08-10 | How does the closest current Echo-style implementation handle duration, codec latents, and padding? | [Irodori-TTS repository](https://github.com/Aratako/Irodori-TTS) | The current implementation uses a 32-dimensional codec, deterministic posterior-mean encoding, an integrated duration predictor, inverse-normal-CDF timestep stratification, and the target latent mask inside joint attention. Adopt the two checkpoint-compatible correctness fixes; treat the other choices as new-training experiments. | Sampler and attention masking implemented and regression tested |
| 2026-08-10 | Is codec reconstruction quality alone enough to choose a TTS latent space? | [LongCat-AudioDiT](https://arxiv.org/abs/2603.29339) | No. Its ablations report that the best reconstruction codec was not the best downstream TTS interface, and favor a smaller, lower-rate VAE latent in that system. Benchmark Vyvo's 128-dimensional, approximately 86-Hz representation against smaller/lower-rate alternatives instead of assuming codec fidelity transfers to TTS quality. | Versioned codec ablation pending |
| 2026-08-10 | What handles alignment and output length in a strong non-autoregressive flow model? | [F5-TTS](https://arxiv.org/abs/2410.06885) | F5-TTS pads text to the speech sequence and refines it with a ConvNeXt text module; its published system is trained for the alignment behavior. EchoDiT v2 now has total-frame prediction, but not an equivalent learned text/speech alignment mechanism. | Total-duration infrastructure implemented; alignment experiment pending |
| 2026-08-10 | What architectural work appears in systems that emit audio incrementally? | [CosyVoice 2](https://arxiv.org/abs/2412.10117) and [Qwen3-TTS](https://arxiv.org/abs/2601.15621) | Current streaming systems use causal/chunk-aware generation and a causal or streaming codec/tokenizer path. This supports the existing stop condition: a globally bidirectional ODE followed by whole-utterance DACVAE decode cannot meet the first-playable-packet criterion through serving changes alone. | New blockwise/causal checkpoint design pending |
| 2026-08-10 | Can purpose-trained flow/codec systems approach a true 100-ms first packet? | [StreamFlow](https://arxiv.org/abs/2506.23986), [Qwen3-TTS](https://arxiv.org/abs/2601.15621), and [Ultra-Low Latency End-to-End Streaming TTS](https://arxiv.org/abs/2604.12438) | Yes on different architectures: the papers report 180 ms, 97 ms, and 48.99 ms respectively. The sub-100 results use blockwise/discrete causal paths and do not transfer to Echo's current global ODE plus full DACVAE decode. | Feasibility evidence only; Echo benchmark pending |
| 2026-08-10 | What removes the sequential ODE-step bottleneck while retaining zero-shot conditioning? | [FlashSpeech](https://arxiv.org/abs/2404.14700) and [DSFlow](https://arxiv.org/abs/2602.09041) | Consistency/flow distillation can train one- or few-step students. Adopt one- and two-step-per-block candidates for a new checkpoint, with separate multilingual intelligibility and speaker-similarity gates. | Training experiment pending |
| 2026-08-10 | Should one GPU parallelize denoising time or concurrent users first? | [Parallel-in-Time Diffusion Sampling](https://openreview.net/forum?id=VVV5lGwuyQ) and [NVIDIA Triton dynamic batching](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/optimization.html) | Parallel-in-time adds simultaneous evaluations and memory; 50 compatible requests already expose parallel work. Prioritize step-synchronous request batching with bounded queue delay, and run parallel-in-time only if profiling finds unused compute. | Deterministic scheduler/load contract implemented; GPU execution pending |
| 2026-08-10 | Which launch and feature-reuse optimizations preserve the current model contract? | [PyTorch CUDA graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) and [Cache-DiT](https://github.com/vipshop/cache-dit) | Fixed-shape graph replay reduces launch overhead and feature caching can remove later-step work. Both need Echo-specific measurement and neither makes a globally generated prefix independently playable. | Compile/cache support exists; bucketed serving ablation pending |
| 2026-08-10 | Can diffusion quantization results be assumed safe for TTS voice cloning? | [TensorRT quantization schemes](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/quantized-types-schemes.html) and [Q-DiT](https://arxiv.org/abs/2406.17343) | No. Start with BF16/FP16, gate supported FP8 engines on speech metrics, and consider INT8/INT4 only after WER/CER, speaker similarity, artifact, and listener evaluation. Image/video quality results are not acoustic evidence. | Hardware-specific experiment pending |
| 2026-08-10 | What duration architecture is supported by the closest current DACVAE/flow implementation? | [Irodori-TTS parameter guide](https://github.com/Aratako/Irodori-TTS/blob/main/docs/parameters.md) | Its v3 duration path regresses `log1p(num_frames)` with Huber loss, and its current ablation-selected design sums non-negative per-token frame contributions with optional speaker conditioning. Adopt the token-sum inductive bias as opt-in EchoDiT v2 state, while keeping legacy weights on the heuristic. | Implemented and deterministically tested; acoustic evaluation pending |
| 2026-08-10 | Is a duration head the only valid flow-TTS alignment design? | [F5-TTS](https://arxiv.org/abs/2410.06885) and [E2 TTS](https://arxiv.org/abs/2406.18009) | No. Both train alignment-free/filler-token flow systems without a separate duration model. Echo DACVAE retains its existing global-flow body and adds only total-frame prediction in this bounded cycle; it does not claim F5/E2-style learned alignment. | Alternative alignment architecture remains a separate experiment |
| 2026-08-10 | Can ASR error guide post-pretraining checkpoint selection? | [ASR Guided Speech Intelligibility Measure for TTS Model Selection](https://arxiv.org/abs/2006.01463) | In the paper's controlled Hindi experiment, phone-error-guided selection aligned with higher subjective intelligibility better than training loss. Use fixed external WER/CER as one selection dimension, retain evaluator provenance, and require human listening rather than treating ASR as ground truth. | Protocol documented; Echo acoustic baseline pending |
| 2026-08-10 | Is intelligibility-only cycle training safe for speaker identity? | [Speaker consistency loss and step-wise optimization for semi-supervised joint TTS/ASR](https://arxiv.org/abs/2207.04659) | The authors report that cycle training can make speech easier for ASR while weakening reference-speaker characteristics, and add an explicit speaker-consistency term. Do not optimize Echo against ASR alone; gate WER/CER and external speaker similarity separately. | Pareto promotion rule documented; loss experiment deferred |
| 2026-08-10 | What is a concrete post-training route to transcript-free cross-lingual prompts? | [X-Voice](https://arxiv.org/abs/2605.05611) | The paper uses standard conditional flow training followed by a separate stage with speaker-consistent synthesized prompt pairs and masked prompt text. Treat this as an isolated future ablation with consent, contamination, and artifact audits—not as a default recipe or existing Echo capability. | Experimental stage documented; not implemented or claimed |

## Decision Log

| Date | Decision | Reason | Revisit when |
| --- | --- | --- | --- |
| 2026-08-10 | Preserve legacy English calls | Backward compatibility is an explicit constraint | A major-version API is planned |
| 2026-08-10 | Require versioned language checkpoint metadata | Code-level options must not create false capability claims | A reviewed checkpoint migration is designed |
| 2026-08-10 | Gate cross-lingual calls on separate reference-language metadata | A versioned speaker encoder proves neither multilingual training nor source-language coverage | A versioned acoustic evaluation demonstrates broader coverage |
| 2026-08-10 | Reserve language ID zero for CFG null conditioning | Text and language must be removed together while speaker guidance remains independent | The CFG architecture changes |
| 2026-08-10 | Never auto-detect language | Silent detection errors would select the wrong learned embedding | A separately tested opt-in detector is proposed |
| 2026-08-10 | Use WER for spaced scripts and CER for current CJK entries | ASCII-only normalization invalidates multilingual evaluation | A language-specific tokenizer is validated |
| 2026-08-10 | Require evaluator provenance and explicit thresholds | Scores are not comparable across ASR/speaker models, and universal thresholds are not established | Per-pair baseline distributions and reviewed evaluator choices exist |
| 2026-08-10 | Do not call post-hoc waveform slicing model streaming | Current global-flow integration completes before decode; real streaming needs a trained incremental/blockwise receptive field | A streaming architecture passes first-packet and quality evaluation |
| 2026-08-10 | Treat 50-user/100-ms performance as a measured SLA | Concurrency, queueing, GPU, checkpoint, duration, and percentile determine the result | A reproducible load benchmark passes on named hardware |
| 2026-08-10 | Keep improvement cycles reviewable and bounded | Reproducibility and safety require evidence-based changes | Never for unattended publishing |
| 2026-08-10 | Mask padded target latents inside joint attention | Loss-only masking does not stop valid queries from attending to padded noise; the change adds no weights and preserves the all-valid inference path | A model adopts a different packed-sequence attention design |
| 2026-08-10 | Correct stratified logit-normal sampling with the inverse normal CDF | The previous logit/sigmoid transform produced the wrong default distribution; the corrected method matches the intended objective and the closest current implementation | A different timestep distribution is selected by experiment |
| 2026-08-10 | Keep sampled DACVAE encoding as the compatibility default for now | Posterior-mean encoding changes the learned target/reference distribution and is not described by current checkpoint metadata | A versioned codec-encoding contract and controlled scratch-training comparison are ready |
| 2026-08-10 | Add learned duration/alignment only in a new checkpoint architecture | Character-count duration is weak across scripts, but a predictor adds trained state and cannot be retrofitted truthfully into legacy weights | Revisit after multilingual v2 duration evaluation or before adding learned alignment |
| 2026-08-10 | Use token-sum EchoDiT v2 duration state and fail closed on metadata | Token contributions expose text-length structure directly; explicit architecture/tensor validation prevents config-only capability claims | A trained multilingual v2 checkpoint is evaluated and a different duration design wins |
| 2026-08-10 | Improve cloning through population-level continuation, never target-voice adaptation | The deployment goal is zero-shot generalization; per-speaker updates would measure memorization/adaptation rather than reference-conditioned cloning | A separately scoped personalized-voice product with consent and new acceptance criteria is approved |
| 2026-08-10 | Split speakers before utterance pairing and prefer cross-session references | Speaker overlap or same-recording references leak identity/channel information and inflate zero-shot results | A reviewed evaluation design proves an alternative prevents leakage equally well |
| 2026-08-10 | Promote post-trained checkpoints on separate intelligibility and speaker gates | ASR optimization can trade away voice identity, and a weighted average can hide that regression | Baselines, listener studies, and an explicitly approved utility function establish a safe trade-off |
| 2026-08-10 | Split latency work into current-checkpoint throughput and a new streaming checkpoint | Compilation, caching, batching, and precision can accelerate the current global path but cannot emit a final latent prefix or playable audio before full integration/decode | A trained incremental architecture changes the dependency boundary |
| 2026-08-10 | Prioritize step-synchronous request batching over parallel-in-time diffusion on one GPU | Fifty concurrent requests provide parallel work without multiplying denoising evaluations; queue delay and memory remain explicit SLA costs | Profiling shows idle GPU capacity and a ParaDiGMS ablation wins end-to-end p95 |
| 2026-08-10 | Train one/two-step blocks with a causal lower-rate codec for true TTFA | Published low-latency systems change generator causality and codec/tokenizer behavior; current 86-Hz global DACVAE latents cannot be made causal by serving configuration | A different measured architecture passes all latency and acoustic gates |
| 2026-08-10 | Treat reduced-precision engines as versioned, quality-gated deployment artifacts | Hardware formats, engine profiles, and calibration affect compatibility; speech errors and speaker drift cannot be inferred from image-model quality scores | A validated engine/checkpoint contract and acoustic baseline exist |
| 2026-08-10 | Keep `goal.md` authoritative and the local skill procedural | Repository goals change with evidence and are version-controlled; a thin skill can reliably discover and execute them without duplicating stale technical state | The workflow moves to a different orchestration system |
| 2026-08-10 | Implement deterministic serving contracts before GPU integration | Bucket, deadline, timing, serialization, and load-statistics semantics can be tested without a serving framework or fabricated hardware result | G6.1 passes and a named-GPU integration cycle is authorized |
| 2026-08-10 | Require exact full-key equality for a scheduled batch | Checkpoint, precision, every padded shape, solver step, and CFG layout can change graph or tensor compatibility; partial matching risks invalid execution | A measured executor proves a documented field can be safely relaxed |
| 2026-08-10 | Bound first-block preference with deterministic continuation fairness | Unbounded first priority can starve admitted streams, while continuation-only priority can miss new-request deadlines | Named-GPU load traces establish a better deadline/slack policy |
| 2026-08-10 | Add stage views without renaming legacy benchmark timings | Existing TTFA is complete-waveform availability and existing consumers may depend on its fields; additive evidence preserves compatibility and technical truth | A versioned benchmark schema migration is approved |

## Risks and Open Questions

- The default checkpoint remains English-only and cannot clone voices; a library refactor cannot
  manufacture learned multilingual or speaker capability.
- The `cl100k_base` tokenizer can encode Unicode text but has not been validated as the optimal
  acoustic text representation for every registered language.
- Cross-lingual conditioning is covered by deterministic software tests, not an audio-quality
  claim. Real evaluation needs licensed data, trained weights, GPU time, ASR, and a fixed external
  speaker-verification model.
- The language registry is intentionally finite. New entries must be appended without reordering
  existing IDs, or introduced through a versioned checkpoint migration.
- The current EchoDiT path is globally non-streaming: its ODE integration finishes before DACVAE
  decode. Quality-preserving blockwise streaming changes training and checkpoint behavior and must
  not be introduced as an inference-only compatibility shim.
- Existing RTX timing tables are single-request measurements, not evidence for 50 concurrent
  users or sub-100 ms first audio. No serving SLA is currently demonstrated.
- Synthetic service durations and batch-size distributions validate scheduler/report behavior only.
  The scheduler is not connected to actual EchoDiT/DACVAE execution, so GPU scaling, memory,
  compile misses, and real failure recovery remain unknown.
- Complete-waveform benchmark stage views use zero queue for direct calls and zero packetization
  because no first packet exists; neither value means the current model emits audio incrementally.
- "50 concurrent users" is ambiguous between a synchronized admission burst and 50 continuing
  streams. The load gate must test both; a system that passes only one cannot claim the target.
- Queue delay, compilation misses, graph-bucket padding, cache approximation, and reduced precision
  can each consume the latency or acoustic-quality budget. Stage timings and evaluator results must
  stay visible rather than being hidden in one aggregate throughput number.
- Legacy output duration is estimated from Unicode character count and a fixed
  characters-per-second rate. EchoDiT v2 provides trainable duration infrastructure, but no v2
  checkpoint has yet been trained or evaluated across writing systems, speaking rates, and
  code-switched text.
- The bundled codec uses 128-dimensional stochastic latents at roughly 86 frames per second. That
  long continuous sequence raises global attention and ODE cost; reconstruction quality alone does
  not establish that it is the best TTS representation.
- `flow_sigma_min` is stored by `FlowMatchingLoss` but is not used by the implemented straight
  rectified-flow path. Its configuration comment is misleading and should be deprecated or given
  defined semantics in a separately reviewed objective change.
- No licensed multilingual, multi-session training manifest or trained post-pretraining checkpoint
  is present in this repository. The new recipe and validation code do not demonstrate lower WER
  or better speaker similarity.
- External ASR and speaker-verification scores can be language-, accent-, channel-, and
  duration-sensitive. Their revisions, normalizers, and baseline distributions must stay fixed,
  and promotion still requires human listening.
- True supervised cross-lingual pairs require speakers recorded in multiple languages. Synthetic
  prompt pairs may expand coverage but can copy teacher artifacts or create consent and data-lineage
  risks, so they remain a separate gated experiment.
- `$echo-dacvae-development` is installed in the local Codex skill directory and is not packaged
  with the repository. A different machine must install or recreate the skill; repository-owned
  `AGENTS.md`, `agent.md`, `loop.md`, and `goal.md` remain the portable source of truth.
