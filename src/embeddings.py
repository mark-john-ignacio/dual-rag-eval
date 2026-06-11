import time
from typing import Protocol

import numpy as np
from huggingface_hub import InferenceClient
from huggingface_hub.utils import HfHubHTTPError


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HFInferenceEmbedder:
    """Comparison embedder — must match the n8n HuggingFace Inference node."""

    def __init__(self, model: str, token: str, max_retries: int = 5):
        self.client = InferenceClient(model=model, token=token)
        self.max_retries = max_retries

    def _embed_one(self, text: str) -> list[float]:
        last = None
        for attempt in range(self.max_retries):
            try:
                arr = np.asarray(self.client.feature_extraction(text), dtype=float)
                if arr.ndim == 2:          # token-level output → mean pool
                    arr = arr.mean(axis=0)
                return arr.tolist()
            except HfHubHTTPError as e:     # 503 = model loading
                last = e
                time.sleep(2 ** attempt)
        if last is not None:
            raise last
        raise RuntimeError(
            f"feature_extraction made no attempt (max_retries={self.max_retries})")

    def embed_documents(self, texts):
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text):
        return self._embed_one(text)


class LocalSentenceTransformerEmbedder:
    """Offline default; NOT vector-compatible with the cloud n8n path."""

    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=False).tolist()

    def embed_query(self, text):
        return self.model.encode([text], normalize_embeddings=False)[0].tolist()


def get_embedder(model: str, token: str, local: bool = False) -> Embedder:
    if local:
        return LocalSentenceTransformerEmbedder(model)
    return HFInferenceEmbedder(model, token)
