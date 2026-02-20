import math
import pytest
from jaraxxus.memory.embedder import NPUEmbedder, INTENT_CLASSES


def test_embedder_fallback_returns_384_floats():
    emb = NPUEmbedder(onnx_path=None, model_name="all-MiniLM-L6-v2")
    result = emb.embed("hello world")
    assert isinstance(result, list)
    assert len(result) == 384


def test_embedder_output_is_unit_normalised():
    emb = NPUEmbedder()
    vec = emb.embed("test embedding normalisation")
    norm = math.sqrt(sum(x * x for x in vec))
    assert abs(norm - 1.0) < 0.01


def test_embedder_nonexistent_onnx_path_falls_back():
    emb = NPUEmbedder(onnx_path="/nonexistent/model.onnx")
    result = emb.embed("test")
    assert isinstance(result, list) and len(result) == 384


def test_classify_intent_returns_valid_class():
    emb = NPUEmbedder()
    intent, confidence = emb.classify_intent("Write a Python function to sort a list")
    assert intent in INTENT_CLASSES
    assert 0.0 <= confidence <= 1.0


def test_classify_intent_code_generation():
    emb = NPUEmbedder()
    intent, _ = emb.classify_intent(
        "Write a Python script that downloads a file from the internet and saves it"
    )
    assert intent == "CODE_GENERATION"
