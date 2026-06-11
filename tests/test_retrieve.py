import src.retrieve as retrieve_mod
from src.retrieve import retrieve

class _FakeCol:
    def query(self, query_embeddings, n_results, include):
        return {
            "documents": [["refund text", "late fee text"]],
            "metadatas": [[{"doc_id": "refund-policy", "chunk_id": "refund-policy#0"},
                           {"doc_id": "late-fee-dunning", "chunk_id": "late-fee-dunning#1"}]],
            "distances": [[0.10, 0.40]],
        }

class _FakeEmbedder:
    def embed_query(self, text): return [0.0, 0.0, 0.0]

def test_retrieve_shapes_results(monkeypatch):
    monkeypatch.setattr(retrieve_mod.store, "get_collection", lambda: _FakeCol())
    out = retrieve("how do refunds work?", _FakeEmbedder(), k=2)
    assert out[0]["doc_id"] == "refund-policy"
    assert out[0]["chunk_id"] == "refund-policy#0"
    assert abs(out[0]["score"] - 0.90) < 1e-9      # score = 1 - distance
    assert out[0]["text"] == "refund text"
    assert len(out) == 2
