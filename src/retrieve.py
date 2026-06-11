from src import store


def retrieve(question: str, embedder, k: int) -> list[dict]:
    col = store.get_collection()
    qv = embedder.embed_query(question)
    res = col.query(
        query_embeddings=[qv], n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    out = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        out.append({
            "doc_id": meta["doc_id"],
            "chunk_id": meta["chunk_id"],
            "score": 1.0 - dist,
            "text": doc,
        })
    return out
