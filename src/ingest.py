import argparse
from dataclasses import asdict

import requests

from src import config, store
from src.chunk import chunk_corpus, write_chunks
from src.embeddings import get_embedder


def build_chroma(chunks, embedder) -> None:
    col = store.get_collection()
    existing = col.get()
    if existing["ids"]:
        col.delete(ids=existing["ids"])
    vectors = embedder.embed_documents([c.text for c in chunks])
    col.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[{"doc_id": c.doc_id, "chunk_id": c.chunk_id} for c in chunks],
    )


def push_to_n8n(chunks, url: str) -> dict:
    payload = {"chunks": [asdict(c) for c in chunks]}
    r = requests.post(url, json=payload, timeout=600)
    r.raise_for_status()
    return r.json()


def main(local: bool = False, push: bool = True) -> None:
    chunks = chunk_corpus(config.CORPUS_DIR, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    write_chunks(chunks, config.CHUNKS_PATH)
    embedder = get_embedder(config.EMBEDDING_MODEL, config.HF_API_TOKEN, local=local)
    build_chroma(chunks, embedder)
    print(f"Chroma: ingested {len(chunks)} chunks")
    if push and config.N8N_INGEST_WEBHOOK_URL:
        print("n8n ingest:", push_to_n8n(chunks, config.N8N_INGEST_WEBHOOK_URL))
    elif push:
        print("n8n ingest skipped: N8N_INGEST_WEBHOOK_URL not set (Phase 2 wires this)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="use local sentence-transformers")
    ap.add_argument("--no-push", action="store_true", help="skip n8n pgvector push")
    a = ap.parse_args()
    main(local=a.local, push=not a.no_push)
