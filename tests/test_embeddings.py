from src.embeddings import get_embedder, HFInferenceEmbedder

class _StubClient:
    def feature_extraction(self, text):
        n = len(text)
        return [n, n + 1, n + 2, n + 3]

def test_hf_embedder_uses_client(monkeypatch):
    emb = HFInferenceEmbedder.__new__(HFInferenceEmbedder)
    emb.client = _StubClient()
    emb.max_retries = 1
    assert emb.embed_query("ab") == [2, 3, 4, 5]
    assert emb.embed_documents(["a", "bb"]) == [[1, 2, 3, 4], [2, 3, 4, 5]]

class _Stub2DClient:
    def feature_extraction(self, text):
        # token-level (2-D) output → embedder must mean-pool over axis 0
        return [[1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0, 6.0]]

def test_hf_embedder_mean_pools_2d_output():
    emb = HFInferenceEmbedder.__new__(HFInferenceEmbedder)
    emb.client = _Stub2DClient()
    emb.max_retries = 1
    assert emb.embed_query("x") == [2.0, 3.0, 4.0, 5.0]

def test_get_embedder_returns_hf_by_default():
    e = get_embedder("some-model", token="x", local=False)
    assert isinstance(e, HFInferenceEmbedder)
