import time

from fastapi import FastAPI
from pydantic import BaseModel

from src import config
from src.embeddings import get_embedder
from src.retrieve import retrieve
from src.generate import generate

app = FastAPI(title="rag-dual code backend")
_embedder = None


def embedder():
    global _embedder
    if _embedder is None:
        _embedder = get_embedder(config.EMBEDDING_MODEL, config.HF_API_TOKEN)
    return _embedder


class QueryRequest(BaseModel):
    question: str
    k: int = config.TOP_K


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/query")
def query(req: QueryRequest):
    t0 = time.time()
    retrieved = retrieve(req.question, embedder(), req.k)
    gen = generate(req.question, retrieved)
    return {
        "answer": gen["answer"],
        "citations": gen["citations"],
        "retrieved": retrieved,
        "usage": gen["usage"],
        "latency_ms": int((time.time() - t0) * 1000),
    }
