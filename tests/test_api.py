from fastapi.testclient import TestClient
import src.api as api

def test_query_returns_full_contract(monkeypatch):
    monkeypatch.setattr(api, "embedder", lambda: object())
    monkeypatch.setattr(api, "retrieve", lambda q, e, k: [
        {"doc_id": "refund-policy", "chunk_id": "refund-policy#0", "score": 0.9, "text": "..."}])
    monkeypatch.setattr(api, "generate", lambda q, r: {
        "answer": "Refunds 5-7 days [refund-policy].",
        "citations": ["refund-policy"],
        "usage": {"input_tokens": 10, "output_tokens": 5, "model": "claude-sonnet-4-6"}})
    client = TestClient(api.app)
    resp = client.post("/query", json={"question": "refunds?", "k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["citations"] == ["refund-policy"]
    assert body["retrieved"][0]["doc_id"] == "refund-policy"
    assert body["usage"]["model"] == "claude-sonnet-4-6"
    assert isinstance(body["latency_ms"], int)
