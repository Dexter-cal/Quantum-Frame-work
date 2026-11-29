# QAI Framework — Focus List (What Is Genuinely Not Built Yet)

> See also: [README](../README.md) · [Module Registry](MODULE_REGISTRY.md) · [Roadmap](ROADMAP.md) · [User Manual](USER_MANUAL.md) · [Task Manual](guides/README.md)

**This is the only document that tracks remaining work.** Every feature not on
this list is built, tested, and documented — see the
[Module Registry](MODULE_REGISTRY.md) for the complete A–Z of what exists.

**Status (v1.8.13, 2026-11-29): the focus list is EMPTY.** All 11 items
that this file has tracked since its creation are resolved — every entry
below is kept as a historical record of what was missing, when it was
fixed, and which tests enforce it. New gaps found by the verification
method below get added as new numbered items; as of this version there
are none.

The old version of this file mixed two things together: a list of everything
built (which belongs in the README and the Task Manual) and a list of what was
still missing. It also carried two stale claims — `load_region()` and
peer-to-peer `connect_peer` were listed as "still missing" when both have been
built for a long time (`qai.WeightRegionLoader.load_region()` /
`unload_region()` in `qai/upgrades.py`, and `qai.PeerConnection` with
listen/connect modes in `qai/upgrades.py`). Those items are now removed. This
file is now the verified record of every gap that was found and closed.

All 108 spec sections are implemented. The entries below were **residual
gaps inside those implementations** — spots where a function was a documented
stand-in, a fallback path returned a placeholder, or a loader defers to an
external tool. Each one is now fixed; each entry cites the tests that keep
it fixed, so you can verify every claim yourself.

> **v1.8.4 update (2026-11-27):** External review found four bugs in
> already-"built" features that this focus list didn't track because they
> weren't "unbuilt" — they were "built but wrong". All four are now fixed:
> (1) `.qmodel` signature now covers `logic.py` (security: tampered logic
> used to pass `verify_bundle` and execute at load time), (2) `TimeBudget`
> now actually interrupts long-running functions via SIGALRM, (3) module
> constants now travel with bundled logic, (4) `import qai` works without
> PyTorch. See `CHANGELOG.md` v1.8.4 for full details.
>
> **v1.8.5 update (2026-11-27):** Focus-list item 2 (real distillation loss)
> is resolved — the five scattered distillation implementations were
> consolidated into one canonical module (`qai.distillation_v2`) with the
> real Hinton KL loss and one entry point (`qai.distill(...)`).
>
> **v1.8.6 update (2026-11-27):** Focus-list item 1 (structured pruning)
> is resolved — `qai.structured_prune()` now actually removes neurons and
> rebuilds downstream layers (was a `not_implemented` stub).
>
> **v1.8.7 update (2026-11-27):** Focus-list item 3 (`bayesian_optimize`
> random stand-in) is resolved — all five scattered "Bayesian" code paths
> (the fake `qai.bayesian_optimize()`, `AutoTuner(strategy="bayesian")`,
> the two same-named `HyperparameterOptimizer` classes, and
> `HyperOptimizer(strategy="bayesian")` which was literally the random
> branch) now delegate to ONE canonical GP + Expected-Improvement engine
> in `qai.hyperparam_optimizer`, with every candidate scored by real
> cross-validation.
>
> **v1.8.8 update (2026-11-27):** Focus-list item 4 (GPU `conv2d` numpy
> fallback) is resolved — without PyTorch, `qai.gpu.conv2d()` now computes
> a real vectorized cross-correlation (`sliding_window_view` + `einsum`)
> instead of returning the input unchanged.
>
> **v1.8.9 update (2026-11-27):** Focus-list item 5 (GGUF in `qai.formats`)
> is resolved — both dishonest paths now delegate to the ONE canonical
> GGUF reader/writer in `qai.conversion`, and the canonical writer (which
> crashed on every export) is fixed and made metadata-aware. The same
> sweep found a FIFTH GGUF writer — `qai.quantization.save_gguf` (aka
> `qai.save_gguf`, used by `Model.save(format="gguf")`) — writing a
> counterfeit binary format with real GGUF magic bytes that no tool could
> read; it and `qai.load_gguf` now delegate to the canonical pair too.
> Its counterfeit twin `save_exl2` refuses to fake it (new item 11). 6
> items below remain the genuine "not yet implemented" list.
>
> **v1.8.10 update (2026-11-27):** Focus-list item 7 (OAuth callback
> receiver) is resolved — `OAuthConnector.listen_for_code()` completes the
> authorization-code loop with a built-in short-lived localhost listener
> (stdlib `http.server`, loopback-only, CSRF state check, OAuth-error and
> timeout surfaces). qai now covers the full OAuth flow — auth URL →
> callback catch → token exchange → refresh — with zero third-party OAuth
> libraries. 5 items below remain the genuine "not yet implemented" list.
>
> **v1.8.11 update (2026-11-27):** Focus-list item 8 (unsupervised scoring
> in `compare_techniques` / `auto_train`) is resolved — both runners now
> score clusterings through ONE canonical numpy scorer
> (`qai.auto_ml.unsupervised_score()`: silhouette with exact sklearn
> parity, Davies–Bouldin fallback, honest 0.0 for single-cluster), with
> the metric name recorded in `TechniqueResult.metric`. 4 items below
> remain the genuine "not yet implemented" list.
>
> **v1.8.12 update (2026-11-28):** Focus-list item 9 (agent planner
> argument extraction) is resolved — `qai.agent_planner.AgentPlanner` is
> now the ONE planner behind `qai.advanced.AIAgent`, with one entry
> point (`next_action()`): LLM-backed when a qai causal LM is passed
> (`AIAgent(model=..., tokenizer=...)` or `AIAgent(planner=...)`), the
> deterministic keyword heuristic as the offline fallback. Model answers
> are parsed leniently (prompt echoes, code fences) and validated
> strictly (template echoes, unknown tools and non-dict args all fall
> back), and completion is the planner's own verdict — the count-based
> 3-call rule survives only in heuristic mode. 3 items below remained
> after this change (6, 10, 11).
>
> **v1.8.13 update (2026-11-29):** the focus list is now EMPTY — items
> 6, 10 and 11 are resolved in one sweep ("Runtime Hinges"). All three
> are external-runtime hinges: they lazy-import their runtime, raise an
> honest [WHAT]/[WHY]/[FIX] error when it is absent, and run the real
> thing when it is present. The developing sandbox has none of the
> runtimes installed, so the happy paths are verified against
> documented-contract fakes (see CHANGELOG v1.8.13 for the honesty
> note); the error surfaces are tested for real. The same sweep
> consolidated the two FAISS index classes into one implementation.

---

## The focus list (priority order)

### 1. ~~Structured pruning — `qai.governance.extended`~~ — FIXED in v1.8.6
- **Resolved**: structured pruning was consolidated into ONE canonical
  implementation (`qai/pruning.py`) that actually removes neurons/filters
  and rebuilds downstream shapes — not just zeroing weights. The entry
  point is `qai.structured_prune(model, layer_name=..., fraction=...)`.
  `qai.governance.PruningPipeline.structured_prune`,
  `qai.compression.Pruner.structured_prune`, and
  `qai.surgery.ChannelPruner.remove` are all delegates. The old
  `ChannelPruner.prune` (zero-mask) is kept for backward compat and now
  honestly says "zeroed, not removed" in its return value. Enforced by
  `tests/test_structured_pruning.py` (17 tests).

### 2. ~~Real distillation loss in `qai.distillation_v2`~~ — FIXED in v1.8.5
- **Resolved**: distillation was consolidated into ONE canonical
  implementation (`qai/distillation_v2.py`) with the real Hinton loss
  (`alpha * CE + (1-alpha) * T² * KL`) running on the torch path, and an
  honest confidence-weighted / hard-label fallback for numpy-only
  techniques. `qai.advanced.KnowledgeDistiller`, `qai.compression.Distiller`,
  `qai.KnowledgeDistiller2`, and `qai.ModelDistiller` are now thin delegates
  with zero algorithm code of their own (enforced by
  `tests/test_distillation_consolidated.py`). The user-facing entry point
  is `qai.distill(teacher, student, X, y, strategy=..., temperature=...,
  alpha=...)` — one feature, parameters for the rest.

### 3. ~~`qai.bayesian_optimize()` is a random-search stand-in~~ — FIXED in v1.8.7
- **Resolved**: all five scattered "Bayesian" implementations were
  consolidated into ONE canonical engine (`qai.hyperparam_optimizer`
  — RBF-kernel GP posterior + Expected Improvement). The public entry
  `qai.bayesian_optimize()` now scores every candidate with real k-fold
  cross-validation of a real qai model (its `best_loss` used to be
  `np.random.uniform(0.01, 0.5)`, never touching the model).
  `AutoTuner(strategy="bayesian")`, `HyperOptimizer(strategy="bayesian")`
  and `qai.hparam_optimizer` (which carried a second class with the same
  name) are all delegates. Enforced by `tests/test_bayesian_consolidated.py`
  (15 tests, including a spy proving every entry point calls the same
  `optimize`).

### 4. ~~GPU `conv2d` fallback without PyTorch~~ — FIXED in v1.8.8
- **Resolved**: the numpy fallback of `qai.gpu.conv2d()` now computes a
  real cross-correlation — vectorized as
  `numpy.lib.stride_tricks.sliding_window_view` + `einsum` (the import
  that sat unused since the placeholder was written) — with torch
  semantics (no kernel flip). Supports (C_in,H,W) and (N,C_in,H,W)
  inputs, (C_out,C_in,kH,kW) kernels (plus two 3-dim tolerations),
  int or (h,w) stride/padding, and per-channel bias. Enforced by
  `tests/test_gpu_conv2d.py` (13 tests): parity against a naive loop
  reference across strides/paddings, a torch-parity test that activates
  automatically when torch is installed, and honest [WHAT]/[WHY]/[FIX]
  errors for channel mismatch / oversized kernels / bad ndims.

### 5. ~~GGUF model loading — `qai.formats`~~ — FIXED in v1.8.9
- **Resolved** (and renamed: this item said `ModelIO.load`, but the real
  class is `qai.formats.UniversalConverter`). The `.gguf` branches of
  `_load()` and `_save()` now delegate to the ONE canonical GGUF reader
  (`qai.conversion.import_model`) and writer
  (`qai.conversion.GGUFExporter`); `to_gguf()` writes a real container
  instead of raising. The writer is metadata-aware (typed
  str/int/float/bool/list key-value pairs, readable by any GGUF tooling)
  and honestly records the requested quantization without pretending it
  quantizes. Fixing the round trip also exposed and repaired three
  adjacent bugs: the canonical writer crashed on every export (a
  `GGUFWriter.add_block_type` call for a method that no longer exists),
  `_extract_weights` crashed on plain dict models for EVERY exporter, and
  the `.npz`/`.npy` alias made npz loads return a raw zip handle and npz
  saves write `x.npz.npy`. Enforced by `tests/test_gguf_formats.py`.
  The same sweep consolidated the FIFTH GGUF writer —
  `qai.quantization.save_gguf` (`qai.save_gguf`, behind
  `Model.save(format="gguf")`) — which wrote a counterfeit binary layout
  with real GGUF magic bytes (unreadable by llama.cpp/Ollama/LM Studio,
  fake int8 "quantization", `NameError` without torch); `save_gguf` and
  `load_gguf` are now delegates of the canonical reader/writer, `f16` is
  stored natively, and legacy counterfeit files are honestly rejected.
  Full suite: `tests/test_gguf_formats.py` (29 tests, including
  source-level "one writer" checks).

### 6. ~~`import_model` for tflite / openvino / tensorrt — `qai.conversion`~~ — FIXED in v1.8.13
- **Resolved**: `import_model()` returns real predict-wrappers for all
  three formats — `qai.TFLiteModel` (via `tensorflow.lite.Interpreter`
  or the lightweight `tflite-runtime`), `qai.OpenVINOModel` (via
  `openvino.Core`, device selectable through `device=`), and
  `qai.TensorRTModel` (via `tensorrt.Runtime` + `pycuda`, supporting
  both the TRT 8.x binding API and the TRT 9/10 tensor-name API). All
  three share one calling convention (`.predict(x)`, `__call__`,
  `.input_shape`), keep the raw runtime handle for power users, raise
  honest [WHAT]/[WHY]/[FIX] ImportErrors when the runtime is missing,
  and now also work through `compare()` / `benchmark_formats()`.
  Enforced by `tests/test_runtime_imports.py` (24 tests: real error
  surfaces + documented-contract fakes for every wrapper + one-impl
  source checks).

### 7. ~~OAuth callback receiver — `qai.network`~~ — FIXED in v1.8.10
- **Resolved**: `OAuthConnector.listen_for_code()` now runs the short-lived
  localhost HTTP listener itself (stdlib `http.server`, one background
  thread, always shut down): binds loopback only by default, blocks until
  the redirect arrives, and returns the `code` for `exchange_code()`.
  Port defaults to the one embedded in `redirect_uri` (missing →
  [WHAT]/[WHY]/[FIX] ValueError); `expected_state=` rejects mismatched
  `state` (CSRF) with a ValueError; provider `error` redirects raise
  RuntimeError with the provider's description; requests without
  `code`/`error` (favicon, scanners) are ignored and the listener keeps
  waiting; timeout raises TimeoutError with the listener address in the
  message. Enforced by `tests/test_oauth_callback.py` (12 tests, a real
  urllib client against a real bound socket — no mocks).

### 8. ~~Unsupervised scoring in `qai.compare_techniques` / `auto_train`~~ — FIXED in v1.8.11
- **Resolved**: `qai.auto_ml.unsupervised_score()` is now the ONE canonical
  clustering scorer (numpy-only) behind both runners' `y=None` paths — no
  more `accuracy = 0.0  # placeholder`. It picks the most informative
  well-defined metric and records its name in `TechniqueResult.metric`:
  silhouette (range [-1, 1], verified against
  `sklearn.metrics.silhouette_score` to 6 decimals), `1/(1+davies_bouldin)`
  when every point is its own cluster, honest 0.0 + `none (single cluster)`
  when everything got one label. Noise labels (DBSCAN -1) are their own
  cluster; inputs above 1000 samples are deterministically subsampled;
  zero-denominator guarded. Because clustering metrics are intrinsic, both
  runners score labels over the FULL dataset (the sequential split can
  contain only one cluster). Supervised paths now record their metric names
  too (`accuracy`, `1 - mean_abs_error/std`), and `AutoMLResult.summary()`
  names the score column after the metric actually used. Side effect fixed:
  `auto_train` unsupervised runs now really select a best model.
  Enforced by `tests/test_unsupervised_scoring.py` (14 tests, incl. a
  monkeypatch spy proving both runners delegate to the one engine).

### 9. ~~Agent planner argument extraction — `qai.advanced`~~ — FIXED in v1.8.12
- **Resolved**: planning (tool choice + argument extraction + completion)
  was consolidated into ONE canonical planner,
  `qai.agent_planner.AgentPlanner`, behind one entry point
  (`next_action(task, tools, context, history, step)`). It is LLM-backed
  when a language model is supplied — `AIAgent(model=..., tokenizer=...)`
  or `AIAgent(planner=...)` with any object exposing `next_action` — and
  works with any qai causal LM (`generate(prompt, ...) -> str`): the
  model reads real tool signatures (via `inspect.signature`, replacing
  the buggy `co_varnames` sniffing that also matched local variables),
  the task, the context and the execution history, and answers one JSON
  decision. Parsing is lenient (prompt echoes, code fences), validation
  is strict (unknown tools, non-dict args, verbatim template echoes →
  automatic heuristic fallback with the reason in `last_fallback` and
  the thinking log). Completion is now the planner's own
  `{"complete": true}` verdict in LLM mode; the count-based 3-call
  cutoff survives only in heuristic mode, where the old behavior is
  byte-for-byte preserved. Enforced by `tests/test_agent_planner.py`
  (34 tests, incl. source-level one-implementation checks and ScriptedLM
  reproducing the exact qai `generate()` contract).

### 10. ~~CLIP-style multimodal similarity is approximate~~ — FIXED in v1.8.13
- **Resolved**: `qai.clip_score()` lazy-loads a real pretrained CLIP via
  `transformers` (`CLIPModel` + `CLIPProcessor`, `openai/clip-vit-base-patch32`
  by default, any HF model via `model_name=`, cached in-process) and
  scores with the standard cosine × 100 convention. The approximate
  pixel-stat proxy survives only as the numpy-only fallback; the engine
  actually used is recorded in `clip_score.last_engine`, and
  `strict=True` refuses the fallback with an ImportError. Two adjacent
  bugs fixed: the old `clip_model=` path returned raw cosine (≈0.3)
  while the docstring promised "~25-35", and equal-word-count texts made
  the fallback return `nan`. Enforced by `tests/test_clip_score.py`
  (17 tests, including a documented-contract fake for the transformers
  branch — this sandbox has no transformers/torch).

### 11. ~~EXL2 export — `qai.quantization.save_exl2`~~ — FIXED in v1.8.13
- **Resolved**: with `exllamav2` installed, `save_exl2(hf_dir, out_dir,
  bits_per_weight)` really produces EXL2 files by orchestrating the
  OFFICIAL `convert.py` from an exllamav2 repo checkout (located via
  `exllamav2_repo=`, the `EXLLAMAV2_REPO` env var, or `./exllamav2` /
  `../exllamav2`) as a subprocess with the documented `-i/-o/-cf/-b`
  flags — because the pip package ships the runtime, not a writer API,
  and re-implementing the binary layout is exactly how the old
  counterfeit was born. Failures propagate as RuntimeError with the
  converter's stderr, and success is verified (the output directory
  must actually contain `.safetensors`). Honest scoping: EXL2
  quantizes transformer LLMs from their HF source layout, so the source
  must be an HF model directory — anything else gets a
  [WHAT]/[WHY]/[FIX] TypeError, never a counterfeit file. Without
  exllamav2 the ImportError still points at `save_gguf()` as the
  working alternative. Enforced by `tests/test_exl2_export.py`
  (12 tests, including real subprocess orchestration against a
  stand-in convert.py).

---

## Verification method (so this list stays honest)

1. `grep` the whole `qai/` tree for `NotImplementedError`, `TODO`, `stub`,
   `placeholder`, `not implemented`, `coming soon` — every hit is triaged:
   real gap → this list; false positive (e.g. an abstract base class raising
   `NotImplementedError` by design, or an HTML input placeholder attribute)
   → ignored.
2. Module-coverage check: every module under `qai/` is searched for across
   all docs — anything undocumented goes to the
   [Module Registry](MODULE_REGISTRY.md), not here.
3. Any item fixed is moved out of this list with a note in the
   [CHANGELOG](../CHANGELOG.md).

## Everything else is built

Everything not listed above is implemented, tested, and documented — 108/108
spec sections plus the 2026 additions — and as of v1.8.13 the list itself is
empty too. Do not look here for what the framework can do; look at the
[Module Registry](MODULE_REGISTRY.md) (complete A–Z) or
the [Task Manual](guides/README.md) (navigate by what you want to accomplish).
The entries above are internal quality fixes, kept as a record.
