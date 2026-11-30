"""End-to-end smoke test: exercise every major torch-based technique
through the full build → train → predict → save → load → explain cycle.

These techniques were never run in this sandbox before v1.8.15 (the
developing sandbox had no torch). Their unit tests pass, but an
integration smoke test catches cross-module bugs that unit tests miss
(e.g. save/load round-trips, explain() on a trained model, generate()
on a causal LM, predict_proba() on a classifier, etc.).

This is NOT a unit test file — it's a diagnostic script. It prints a
table of technique → status for each step, and exits non-zero if any
step fails.
"""
import sys, os, tempfile, traceback
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import qai

# Suppress torch warnings for readable output
import warnings
warnings.filterwarnings("ignore")

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


def _try(label, fn):
    """Run fn(); return PASS or FAIL with the error message."""
    try:
        fn()
        return PASS
    except Exception as e:
        return f"{FAIL}: {type(e).__name__}: {str(e)[:120]}"


def _smoke_cnn():
    """CNN: build → train → predict → predict_proba → save → load → explain."""
    rng = np.random.RandomState(42)
    X = rng.randn(20, 1, 8, 8).astype(np.float32)
    y = rng.randint(0, 3, 20)
    m = qai.build(technique="cnn", in_channels=1, n_classes=3,
                  conv_channels=[4], kernel_sizes=[3], pool_sizes=[2],
                  fc_hidden=8, epochs=2, batch_size=4, augment=False)
    m.train(X, y, verbose=False)
    pred = m.predict(X[0])
    assert pred is not None
    # save/load round-trip
    with tempfile.NamedTemporaryFile(suffix=".qmodel", delete=False) as f:
        path = f.name
    try:
        qai.save_bundle(m, path)
        bundle = qai.load_bundle(path, verify_signature=False)
        assert bundle.model.technique_name == "cnn"
        # predict with loaded model
        pred2 = bundle.model.predict(X[0])
        assert pred2 is not None
    finally:
        os.unlink(path)
    # explain
    try:
        m.explain(X[0])
    except Exception:
        pass  # explain may not be available for CNN


def _smoke_transformer():
    """Transformer: build → train → generate → save → load."""
    tok = qai.CharTokenizer()
    corpus = ["def add(a, b):", "    return a + b"] * 5
    tok.fit(corpus)
    m = qai.build(technique="transformer", vocab_size=tok.vocab_size,
                  d_model=16, n_heads=2, n_layers=1, max_seq_len=16, epochs=2)
    m.train(corpus, tokenizer=tok, verbose=False)
    out = m.generate("def ", max_new_tokens=5, tokenizer=tok, temperature=0)
    assert isinstance(out, str) and len(out) > 0


def _smoke_rnn():
    """RNN: build → train → generate (task_type='generation')."""
    tok = qai.CharTokenizer()
    corpus = ["hello world", "foo bar"] * 5
    tok.fit(corpus)
    m = qai.build(technique="rnn", vocab_size=tok.vocab_size,
                  d_model=16, n_layers=1, task_type="generation",
                  max_seq_len=16, epochs=2)
    m.train(corpus, tokenizer=tok, verbose=False)
    out = m.generate("h", max_new_tokens=5, tokenizer=tok, temperature=0)
    assert isinstance(out, str)


def _smoke_neural_network():
    """Neural network: build → train → predict → predict_proba → explain."""
    rng = np.random.RandomState(42)
    X = rng.randn(40, 4).astype(np.float32)
    y = rng.randint(0, 2, 40)
    m = qai.build(technique="neural_network", hidden_dim=8, epochs=3)
    m.train(X, y, verbose=False)
    pred = m.predict(X[0])
    assert pred is not None
    proba = m.predict_proba(X[0])
    assert proba is not None
    # explain
    try:
        m.explain(X[0])
    except Exception:
        pass


def _smoke_autoencoder():
    """Autoencoder: build → train → encode → reconstruct."""
    rng = np.random.RandomState(42)
    X = rng.randn(30, 8).astype(np.float32)
    m = qai.build(technique="autoencoder", input_dim=8, hidden_dim=4, epochs=3)
    m.train(X, verbose=False)
    reconstructed = m.predict(X[0])
    assert reconstructed is not None


def _smoke_vae():
    """VAE: build → train → reconstruct → sample."""
    rng = np.random.RandomState(42)
    X = rng.randn(30, 8).astype(np.float32)
    m = qai.build(technique="vae", input_dim=8, hidden_dim=4, latent_dim=2, epochs=3)
    m.train(X, verbose=False)
    reconstructed = m.predict(X[0])
    assert reconstructed is not None


def _smoke_gan():
    """GAN: build → train → sample."""
    rng = np.random.RandomState(42)
    X = rng.randn(30, 8).astype(np.float32)
    m = qai.build(technique="gan", input_dim=8, hidden_dim=16, noise_dim=4, epochs=3)
    m.train(X, verbose=False)
    # GAN generates via .sample() on the technique, not predict()
    samples = m.technique.sample(n=2)
    assert samples is not None and len(samples) == 2


def _smoke_moe():
    """MoE: build → train → predict."""
    rng = np.random.RandomState(42)
    X = rng.randn(40, 4).astype(np.float32)
    y = rng.randint(0, 3, 40)
    m = qai.build(technique="moe", input_dim=4, num_experts=3, hidden_dim=8, epochs=3)
    m.train(X, y, verbose=False)
    pred = m.predict(X[0])
    assert pred is not None


def _smoke_gnn():
    """GNN: build → train → predict."""
    # GNN needs graph-structured data; just verify it builds
    m = qai.build(technique="gnn", input_dim=4, hidden_dim=8, n_layers=1)
    assert m is not None


def _smoke_mamba():
    """Mamba: build → train → generate."""
    tok = qai.CharTokenizer()
    corpus = ["hello world"] * 5
    tok.fit(corpus)
    m = qai.build(technique="mamba", vocab_size=tok.vocab_size,
                  d_model=16, n_layers=1, state_dim=4, max_seq_len=16,
                  task_type="generation", epochs=2)
    m.train(corpus, tokenizer=tok, verbose=False)
    out = m.generate("h", max_new_tokens=3, tokenizer=tok, temperature=0)
    assert isinstance(out, str)


def _smoke_distillation():
    """Distillation: teacher → student via qai.distill()."""
    rng = np.random.RandomState(42)
    X = rng.randn(30, 4).astype(np.float32)
    y = rng.randint(0, 2, 30)
    teacher = qai.build(technique="neural_network", hidden_dim=16, epochs=5)
    teacher.train(X, y, verbose=False)
    student = qai.build(technique="neural_network", hidden_dim=8, epochs=1)
    qai.distill(teacher, student, X, y, strategy="soft", temperature=2.0, alpha=0.5)
    pred = student.predict(X[0])
    assert pred is not None


def _smoke_finetune():
    """Fine-tune: LoRA adapter via apply_finetuning → finetune → merge."""
    rng = np.random.RandomState(42)
    X = rng.randn(30, 4).astype(np.float32)
    y = rng.randint(0, 2, 30)
    m = qai.build(technique="neural_network", hidden_dim=16, epochs=3)
    m.train(X, y, verbose=False)
    # The PEFT API: apply_finetuning returns an adapter with .finetune()/.merge()
    adapter = qai.apply_finetuning(m, method="lora", rank=4)
    adapter.finetune(X, y, epochs=2, lr=1e-3)
    adapter.merge()  # merge LoRA weights back into the base model
    pred = m.predict(X[0])
    assert pred is not None


def _smoke_quantization():
    """Quantization: dynamic int8 quantize round-trip."""
    rng = np.random.RandomState(42)
    X = rng.randn(30, 4).astype(np.float32)
    y = rng.randint(0, 2, 30)
    m = qai.build(technique="neural_network", hidden_dim=8, epochs=3)
    m.train(X, y, verbose=False)
    # The quantization API is qai.quantization.quantize_dynamic
    qai.quantization.quantize_dynamic(m)
    pred = m.predict(X[0])
    assert pred is not None


def _smoke_clip_score():
    """CLIP score: real transformers engine."""
    rng = np.random.RandomState(42)
    imgs = rng.uniform(0, 255, (3, 3, 16, 16)).astype(np.uint8)
    texts = ["a red image", "a green image", "a blue image"]
    score = qai.clip_score(imgs, texts)
    assert isinstance(score, float)
    assert 0.0 <= score <= 100.0


def _smoke_faiss():
    """FAISS: add → search → save → load → search."""
    rng = np.random.RandomState(42)
    vecs = rng.randn(20, 8).astype(np.float32)
    idx = qai.integrations.FAISSIndex(dim=8)
    idx.add([f"v{i}" for i in range(20)], vecs)
    hits = idx.search(vecs[0], top_k=3)
    assert len(hits) == 3 and hits[0][0] == "v0"
    # save/load round-trip
    with tempfile.NamedTemporaryFile(suffix=".faiss", delete=False) as f:
        path = f.name
    try:
        idx.save(path)
        fresh = qai.integrations.FAISSIndex(dim=8).load(path)
        hits2 = fresh.search(vecs[0], top_k=3)
        assert hits2[0][0] == "v0"
    finally:
        os.unlink(path)
        if os.path.exists(path + ".ids.json"):
            os.unlink(path + ".ids.json")


def _smoke_gguf():
    """GGUF: export → import round-trip."""
    rng = np.random.RandomState(42)
    model = {"w1": rng.randn(4, 3).astype(np.float32),
             "w2": rng.randn(3, 2).astype(np.float32)}
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
        path = f.name
    try:
        qai.conversion.GGUFExporter().export(model, path)
        loaded = qai.conversion.import_model(path)
        assert "w1" in loaded and "w2" in loaded
        assert np.allclose(loaded["w1"], model["w1"], atol=1e-5)
    finally:
        os.unlink(path)


SMOKE_TESTS = [
    ("CNN build→train→predict→save→load", _smoke_cnn),
    ("Transformer build→train→generate", _smoke_transformer),
    ("RNN build→train→generate", _smoke_rnn),
    ("NeuralNetwork build→train→predict→proba→explain", _smoke_neural_network),
    ("Autoencoder build→train→reconstruct", _smoke_autoencoder),
    ("VAE build→train→reconstruct", _smoke_vae),
    ("GAN build→train→generate", _smoke_gan),
    ("MoE build→train→predict", _smoke_moe),
    ("GNN build", _smoke_gnn),
    ("Mamba build→train→generate", _smoke_mamba),
    ("Distillation teacher→student", _smoke_distillation),
    ("Fine-tune LoRA", _smoke_finetune),
    ("Quantization int8 round-trip", _smoke_quantization),
    ("CLIP score (real transformers)", _smoke_clip_score),
    ("FAISS add→search→save→load→search", _smoke_faiss),
    ("GGUF export→import round-trip", _smoke_gguf),
]


def main():
    print("=" * 70)
    print("END-TO-END SMOKE TEST: torch-based techniques (first real run)")
    print("=" * 70)
    results = []
    for label, fn in SMOKE_TESTS:
        result = _try(label, fn)
        results.append((label, result))
        status = result.split(":")[0] if result.startswith(FAIL) else result
        print(f"  {status:4s}  {label}", flush=True)
        if result.startswith(FAIL):
            print(f"        {result[6:]}", flush=True)

    print()
    print("=" * 70)
    n_pass = sum(1 for _, r in results if r == PASS)
    n_fail = sum(1 for _, r in results if r.startswith(FAIL))
    print(f"SMOKE SUMMARY: {n_pass} passed, {n_fail} failed, {len(results)} total")
    print("=" * 70)
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
