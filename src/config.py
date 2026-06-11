import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
HF_API_TOKEN = os.environ.get("HF_API_TOKEN", "")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEN_MODEL = os.environ.get("GEN_MODEL", "claude-sonnet-4-6")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6")
N8N_QUERY_WEBHOOK_URL = os.environ.get("N8N_QUERY_WEBHOOK_URL", "")
N8N_INGEST_WEBHOOK_URL = os.environ.get("N8N_INGEST_WEBHOOK_URL", "")
CODE_API_URL = os.environ.get("CODE_API_URL", "http://127.0.0.1:8000")

CORPUS_DIR = os.environ.get("CORPUS_DIR", "corpus")
CHROMA_PATH = os.environ.get("CHROMA_PATH", "data/chroma")
CHUNKS_PATH = os.environ.get("CHUNKS_PATH", "data/chunks.jsonl")

TOP_K = int(os.environ.get("TOP_K", "5"))
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "160"))      # units: words
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "30")) # units: words

# USD per 1M tokens. CONFIRM against current Anthropic pricing page at run time.
PRICING = {
    "claude-sonnet-4-6": {"input": 3.0, "output": 15.0},
    "claude-opus-4-8": {"input": 15.0, "output": 75.0},
    "claude-haiku-4-5-20251001": {"input": 1.0, "output": 5.0},
}
