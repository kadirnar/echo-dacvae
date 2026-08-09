# Vyvo Turbo Goals

Last reviewed: 2026-08-10

## North-Star Outcome

Given text in any declared supported language and an optional speaker reference in the same or a
different language, Vyvo Turbo should synthesize intelligible target-language speech while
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

Remaining acceptance criteria:

- Produce the first independently playable audio packet before the full utterance is generated;
  yielding slices of a completed waveform does not count as model streaming.
- Add a concurrency-aware serving/batching layer and a load benchmark that reports throughput,
  queue delay, first-audio median/p95/p99, failures, and GPU memory at 50 or more clients.
- Demonstrate p95 time-to-first-audio below 100 ms at 50 concurrent clients on a named single GPU,
  checkpoint, text/duration distribution, language pair, precision, and warmup protocol.
- Preserve quality with held-out intelligibility and speaker-similarity evaluation for the chosen
  streaming block/receptive-field design.

## Current Cycle

- Cycle 4 hypothesis: comparing the implemented continuous-latent global-flow architecture with
  current official TTS implementations will expose correctness fixes that are safe for existing
  weights and distinguish them from experiments that require a newly trained checkpoint.
- Baseline: 30 focused training, collation, DACVAE-loading, and speaker-conditioning tests pass.
  Stratified timestep sampling applies a logit transform to uniform CDF values, which reduces to a
  uniform distribution at the default parameters instead of a logit-normal distribution. The loss
  masks padded latent frames only after inference through EchoDiT, so valid queries can attend to
  padded noisy keys. Output length is a character-rate heuristic, DACVAE encoding samples the VAE
  posterior, and the bundled 128-dimensional codec produces about 86 latent frames per second.
- Result: stratified sampling now uses the inverse normal CDF, and target latent masks
  propagate from the collator through the flow loss into every EchoDiT joint-attention block. Five
  deterministic regression areas cover the sampler, argument validation, mask propagation,
  padded-key isolation, and invalid mask shapes. The all-valid inference path retains its
  mask-free fused attention behavior and no parameter names or shapes changed. The cycle closes
  with 142 passing tests, two optional Cache-DiT skips, clean Ruff lint/format checks, a successful
  editable development install, and verified source/wheel builds.
- Stop condition: learned duration/alignment, deterministic codec encoding, a lower-rate/lower-width
  codec, and blockwise streaming all alter the training distribution or checkpoint architecture.
  They must be introduced as versioned experiments and evaluated with newly trained weights, not
  presented as capabilities of the existing checkpoint.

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
| 2026-08-10 | How should 50-client single-GPU capacity be established? | [NVIDIA Triton dynamic batching guide](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/optimization.html) | Dynamic batching can improve concurrent throughput, but batch size/delay must be tuned and measured against the latency budget with a load tool. Record queueing separately from compute. | Serving layer and load benchmark pending |
| 2026-08-10 | Does the bundled waveform codec produce deterministic training targets? | [Meta DACVAE repository](https://github.com/facebookresearch/dacvae) | No. The official continuous VAE path samples `mean + noise * std`; the bundled source retains that behavior. Posterior-mean encoding is a useful experiment, but changing it silently would alter both target and reference distributions for checkpoints trained on samples. | Risk recorded; explicit codec-encoding metadata needed before adoption |
| 2026-08-10 | How does the closest current Echo-style implementation handle duration, codec latents, and padding? | [Irodori-TTS repository](https://github.com/Aratako/Irodori-TTS) | The current implementation uses a 32-dimensional codec, deterministic posterior-mean encoding, an integrated duration predictor, inverse-normal-CDF timestep stratification, and the target latent mask inside joint attention. Adopt the two checkpoint-compatible correctness fixes; treat the other choices as new-training experiments. | Sampler and attention masking implemented and regression tested |
| 2026-08-10 | Is codec reconstruction quality alone enough to choose a TTS latent space? | [LongCat-AudioDiT](https://arxiv.org/abs/2603.29339) | No. Its ablations report that the best reconstruction codec was not the best downstream TTS interface, and favor a smaller, lower-rate VAE latent in that system. Benchmark Vyvo's 128-dimensional, approximately 86-Hz representation against smaller/lower-rate alternatives instead of assuming codec fidelity transfers to TTS quality. | Versioned codec ablation pending |
| 2026-08-10 | What handles alignment and output length in a strong non-autoregressive flow model? | [F5-TTS](https://arxiv.org/abs/2410.06885) | F5-TTS pads text to the speech sequence and refines it with a ConvNeXt text module; its published system is trained for the alignment behavior. Vyvo currently has neither learned duration nor an equivalent alignment mechanism, so the character-rate duration heuristic is a multilingual quality risk. | Learned duration/alignment experiment pending |
| 2026-08-10 | What architectural work appears in systems that emit audio incrementally? | [CosyVoice 2](https://arxiv.org/abs/2412.10117) and [Qwen3-TTS](https://arxiv.org/abs/2601.15621) | Current streaming systems use causal/chunk-aware generation and a causal or streaming codec/tokenizer path. This supports the existing stop condition: a globally bidirectional ODE followed by whole-utterance DACVAE decode cannot meet the first-playable-packet criterion through serving changes alone. | New blockwise/causal checkpoint design pending |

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
| 2026-08-10 | Add learned duration/alignment only in a new checkpoint architecture | Character-count duration is weak across scripts, but a predictor adds trained state and cannot be retrofitted truthfully into legacy weights | A versioned model revision and multilingual duration evaluation are approved |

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
- Output duration is estimated from Unicode character count and a fixed characters-per-second
  rate. It is not learned from audio/text alignment and is especially fragile across writing
  systems, speaking rates, and code-switched text.
- The bundled codec uses 128-dimensional stochastic latents at roughly 86 frames per second. That
  long continuous sequence raises global attention and ODE cost; reconstruction quality alone does
  not establish that it is the best TTS representation.
- `flow_sigma_min` is stored by `FlowMatchingLoss` but is not used by the implemented straight
  rectified-flow path. Its configuration comment is misleading and should be deprecated or given
  defined semantics in a separately reviewed objective change.
