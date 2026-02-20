"""NPU-accelerated embedder with CPU fallback.

Tries VitisAIExecutionProvider (AMD XDNA2 NPU) via onnxruntime.
Falls back to CPUExecutionProvider if NPU not available.
Falls back to sentence-transformers if no ONNX path or init fails.
"""
from __future__ import annotations
import logging
import math
from pathlib import Path

_log = logging.getLogger(__name__)

INTENT_CLASSES = [
    "CODE_GENERATION", "FILESYSTEM", "RESEARCH",
    "REASONING", "DIRECT_ANSWER", "AGENTIC",
]

_INTENT_PROTOTYPES = {
    "CODE_GENERATION": "Write a Python script that implements a function to accomplish the task",
    "FILESYSTEM":      "Read the file at the given path and return its contents to me",
    "RESEARCH":        "Search for current information about this topic on the web and summarise",
    "REASONING":       "Analyze why this error occurs and explain the root cause step by step",
    "DIRECT_ANSWER":   "What is the capital of France? Tell me a simple fact.",
    "AGENTIC":         "Set up, configure, install, and deploy the complete service end to end",
}


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


class NPUEmbedder:
    def __init__(
        self,
        onnx_path: str | None = None,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self._model_name = model_name
        self._session = None
        self._tokenizer = None
        self._fallback = False
        if onnx_path and Path(onnx_path).exists():
            self._init_onnx(onnx_path)
        else:
            self._init_fallback()

    def _init_onnx(self, onnx_path: str) -> None:
        try:
            import onnxruntime as ort
            wanted = ["VitisAIExecutionProvider", "CPUExecutionProvider"]
            available = ort.get_available_providers()
            providers = [p for p in wanted if p in available] or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(onnx_path, providers=providers)
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            _log.info("NPUEmbedder: ONNX session active (providers: %s)", providers)
        except Exception as e:
            _log.warning("NPUEmbedder ONNX init failed (%s) — CPU fallback", e)
            self._init_fallback()

    def _init_fallback(self) -> None:
        self._fallback = True
        from sentence_transformers import SentenceTransformer
        self._st_model = SentenceTransformer(self._model_name)
        _log.info("NPUEmbedder: sentence-transformers CPU mode")

    def embed(self, text: str) -> list[float]:
        if self._fallback or self._session is None:
            return self._embed_cpu(text)
        return self._embed_onnx(text)

    def _embed_onnx(self, text: str) -> list[float]:
        import numpy as np
        enc = self._tokenizer(
            text, return_tensors="np", padding=True, truncation=True, max_length=128
        )
        outputs = self._session.run(None, dict(enc))
        emb = outputs[0].mean(axis=1)[0]
        norm = np.linalg.norm(emb)
        return (emb / norm if norm > 0 else emb).tolist()

    def _embed_cpu(self, text: str) -> list[float]:
        return self._st_model.encode(
            text, normalize_embeddings=True
        ).tolist()

    def classify_intent(self, text: str) -> tuple[str, float]:
        """Return (intent_class, confidence) via prototype cosine similarity."""
        query = self.embed(text)
        best_cls, best_sim = "DIRECT_ANSWER", -1.0
        for cls, proto_text in _INTENT_PROTOTYPES.items():
            sim = _cosine_sim(query, self.embed(proto_text))
            if sim > best_sim:
                best_sim, best_cls = sim, cls
        return best_cls, max(0.0, float(best_sim))
