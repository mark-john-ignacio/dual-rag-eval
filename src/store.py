import chromadb
from src import config

COLLECTION = "rag_chunks"


def get_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_PATH)
    return client.get_or_create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine"})
