# Dual-Implementation RAG with Shared Eval Harness — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the same billing-domain RAG two ways — Python (FastAPI + Chroma) and n8n (pgvector) — over an identical corpus, then score both with one shared eval harness and write up when to choose each.

**Architecture:** Python `chunk.py` is the single source of chunking truth; both backends embed the same chunks with the same HF-Inference model (`all-MiniLM-L6-v2`) into separate stores (Chroma vs pgvector). Both answer one shared JSON contract, so a single eval runner hits either by URL. Generation and judging use Claude Sonnet 4.6.

**Tech Stack:** Python 3.11+, chromadb, huggingface_hub (Inference API), anthropic SDK, FastAPI/uvicorn, pytest, requests, numpy; n8n Workflow SDK via the n8n-mcp tools; Postgres pgvector on the connected n8n instance.

**Working directory for all commands:** `D:/Code Projects/claude-api-n8n/rag-dual` unless stated otherwise. Branch: `rag-dual` (already created).

**Conventions for the executor:**
- Run tests with `python -m pytest -q` from `rag-dual/`.
- Tasks touching the Claude API (Task 1.6 `generate.py`, Task 4.3 `judge.py`) — **invoke the `claude-api` skill first** for current SDK patterns and the prompt-caching decision (note: the static system prompt is < 1024 tokens, below Sonnet's cache minimum, so caching is intentionally not applied — document that, don't cargo-cult it).
- Tasks 2.x building n8n workflows — follow the mandated MCP sequence: `get_sdk_reference` → `get_suggested_nodes` → `search_nodes` → `get_node_types` → write SDK code → `validate_workflow` → `create_workflow_from_code`. Exact node parameter names come from `get_node_types`; the code below is the confirmed structure.

---

## File Structure

```
rag-dual/
  pyproject.toml                # pytest rootdir + minimal metadata
  conftest.py                   # empty; makes rag-dual importable in tests
  requirements.txt
  requirements-local.txt        # optional torch/sentence-transformers extra
  .env.example
  .gitignore
  src/
    __init__.py
    config.py                   # env + pricing table
    chunk.py                    # markdown → chunks (single source of truth)
    embeddings.py               # Embedder interface + HF + local impls
    store.py                    # Chroma collection accessor
    retrieve.py                 # query → top-k
    generate.py                 # citation prompt + Claude call + parse
    api.py                      # FastAPI /query + /health
  corpus/                       # ~20 synthetic billing .md docs
  n8n/
    rag-ingest.workflow.js / .json
    rag-query.workflow.js  / .json
  evals/
    gold.jsonl
    client.py                   # hits code or n8n backend
    metrics.py                  # recall@k, refusal, cost
    judge.py                    # faithfulness + relevance (Claude)
    run_evals.py                # runner + results.md generator
    results.md                  # generated
  data/                         # chunks.jsonl + chroma/ (gitignored)
  README.md
  tests/
    test_chunk.py
    test_embeddings.py
    test_retrieve.py
    test_generate.py
    test_metrics.py
    test_judge.py
    test_api.py
```

---

## Phase 0 — Scaffolding

### Task 0.1: Project skeleton, config, dependencies

**Files:**
- Create: `rag-dual/requirements.txt`, `rag-dual/requirements-local.txt`, `rag-dual/.env.example`, `rag-dual/.gitignore`, `rag-dual/pyproject.toml`, `rag-dual/conftest.py`, `rag-dual/src/__init__.py`, `rag-dual/src/config.py`

- [ ] **Step 1: Create dependency + env files**

`rag-dual/requirements.txt`:
```
anthropic>=0.40
chromadb>=0.5
huggingface_hub>=0.25
fastapi>=0.115
uvicorn>=0.30
pydantic>=2.9
requests>=2.32
numpy>=1.26
python-dotenv>=1.0
pytest>=8.0
```

`rag-dual/requirements-local.txt` (optional offline embedder — pulls torch):
```
-r requirements.txt
sentence-transformers>=3.0
```

`rag-dual/.env.example`:
```
ANTHROPIC_API_KEY=sk-ant-...
HF_API_TOKEN=hf_...
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
GEN_MODEL=claude-sonnet-4-6
JUDGE_MODEL=claude-sonnet-4-6
N8N_QUERY_WEBHOOK_URL=
N8N_INGEST_WEBHOOK_URL=
```

`rag-dual/.gitignore`:
```
data/
.env
__pycache__/
*.pyc
.pytest_cache/
```

`rag-dual/pyproject.toml`:
```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

`rag-dual/conftest.py`:
```python
# Empty: marks rag-dual/ as the pytest rootdir so `src` and `evals` import cleanly.
```

`rag-dual/src/__init__.py`:
```python
```

- [ ] **Step 2: Write `src/config.py`**
```python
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
```

- [ ] **Step 3: Install + verify import**

Run: `cd "D:/Code Projects/claude-api-n8n/rag-dual" && python -m pip install -r requirements.txt && python -c "import src.config as c; print(c.GEN_MODEL, c.CHUNK_SIZE)"`
Expected: `claude-sonnet-4-6 160`

- [ ] **Step 4: Commit**
```bash
git add rag-dual/requirements*.txt rag-dual/.env.example rag-dual/.gitignore rag-dual/pyproject.toml rag-dual/conftest.py rag-dual/src/__init__.py rag-dual/src/config.py
git commit -m "chore: scaffold rag-dual project (config, deps, env)"
```

---

## Phase 1 — Code RAG

### Task 1.1: Synthetic billing corpus

**Files:** Create ~20 files in `rag-dual/corpus/*.md`. Each filename is the `doc_id` slug.

- [ ] **Step 1: Write the corpus manifest as files**

Create these documents (filename = doc_id). Each is 150–400 words of coherent, self-consistent fictional policy for "Northwind Billing". Keep facts specific (numbers, day counts, percentages) so questions have crisp answers.

| filename | must contain these concrete facts |
|---|---|
| `northwind-finance-handbook.md` | company overview; fiscal year starts April 1; finance contact billing@northwind.example |
| `invoicing-policy.md` | invoices issued on the 1st; net-30 terms; invoice number format INV-YYYY-NNNN |
| `refund-policy.md` | refunds within 30 days of charge; processed in 5–7 business days to original method |
| `chargeback-policy.md` | chargeback fee $15; account suspended after 2 chargebacks |
| `late-fee-dunning.md` | 1.5% monthly late fee after net-30; dunning emails day 31/45/60; suspend day 75 |
| `proration-policy.md` | mid-cycle upgrades prorated daily; downgrades apply next cycle |
| `tax-vat-policy.md` | US sales tax by ship-to state; EU VAT reverse-charge with valid VAT ID |
| `payment-methods.md` | accepts Visa/Mastercard/Amex/ACH; no crypto; cards retried 3× over 5 days |
| `subscription-tiers.md` | Starter $29/mo, Growth $99/mo, Scale $299/mo; seat limits 3/10/unlimited |
| `credit-note-policy.md` | credit notes for billing errors; expire 12 months from issue |
| `billing-faq.md` | how to update card, where to find invoices, who to contact |
| `dispute-resolution.md` | disputes filed within 60 days via billing@; resolution target 10 business days |
| `discounts-coupons.md` | annual prepay 2 months free; coupons stack up to 30% max |
| `currency-policy.md` | billing in USD default; EUR/GBP available; FX locked at invoice date |
| `data-retention-billing.md` | invoices retained 7 years; payment data tokenized, PCI-DSS scope |
| `cancellation-policy.md` | cancel anytime; access until cycle end; no partial-month refund |
| `failed-payment-policy.md` | dunning + 3 retries; grace 14 days; then downgrade to read-only |
| `enterprise-billing.md` | annual contracts, PO + net-45, custom invoicing |
| `seat-management.md` | add seats prorated; remove seats next cycle; admin-only |
| `service-credits-sla.md` | 99.9% uptime SLA; 10% credit per 0.1% below, capped 30% |

Write one fully now as the style template — `rag-dual/corpus/refund-policy.md`:
```markdown
# Refund Policy

Northwind Billing issues refunds for eligible charges within **30 days** of the
original charge date. To request a refund, the account admin emails
billing@northwind.example with the invoice number (format `INV-YYYY-NNNN`).

Approved refunds are returned to the **original payment method** and settle in
**5–7 business days**. Refunds are not available for charges older than 30 days;
those are handled as account credits under the credit-note policy instead.

Partial refunds are issued for verified billing errors only. Subscription
cancellations do not generate automatic refunds — access continues until the end
of the current billing cycle (see the cancellation policy).
```
Write the remaining 19 documents in the same voice, each asserting the facts in its manifest row.

- [ ] **Step 2: Verify corpus**

Run: `python -c "import pathlib; fs=sorted(pathlib.Path('corpus').glob('*.md')); print(len(fs)); print([p.stem for p in fs][:5])"`
Expected: `20` and a list of slugs.

- [ ] **Step 3: Commit**
```bash
git add rag-dual/corpus
git commit -m "feat: synthetic Northwind billing corpus (20 docs)"
```

### Task 1.2: Chunking (`chunk.py`)

**Files:** Create `rag-dual/src/chunk.py`, `rag-dual/tests/test_chunk.py`

- [ ] **Step 1: Write the failing tests**

`rag-dual/tests/test_chunk.py`:
```python
from pathlib import Path
from src.chunk import split_text, chunk_document, chunk_corpus

def test_split_text_windows_with_overlap():
    text = " ".join(str(i) for i in range(10))  # "0 1 2 ... 9"
    out = split_text(text, size=4, overlap=2)
    assert out[0] == "0 1 2 3"
    assert out[1] == "2 3 4 5"            # step = size - overlap = 2
    assert out[-1].split()[-1] == "9"     # last window reaches the end

def test_split_text_empty():
    assert split_text("", size=4, overlap=2) == []

def test_chunk_document_ids(tmp_path):
    p = tmp_path / "refund-policy.md"
    p.write_text("alpha beta gamma delta epsilon", encoding="utf-8")
    chunks = chunk_document(p, size=2, overlap=0)
    assert chunks[0].chunk_id == "refund-policy#0"
    assert chunks[0].doc_id == "refund-policy"
    assert chunks[1].chunk_id == "refund-policy#1"

def test_chunk_corpus_reads_all_md(tmp_path):
    (tmp_path / "a.md").write_text("one two three", encoding="utf-8")
    (tmp_path / "b.md").write_text("four five six", encoding="utf-8")
    chunks = chunk_corpus(tmp_path, size=2, overlap=0)
    assert {c.doc_id for c in chunks} == {"a", "b"}
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_chunk.py -q`
Expected: FAIL (ModuleNotFoundError: src.chunk).

- [ ] **Step 3: Implement `src/chunk.py`**
```python
import json
from pathlib import Path
from dataclasses import dataclass, asdict


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


def split_text(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


def chunk_document(path, size: int, overlap: int) -> list[Chunk]:
    path = Path(path)
    doc_id = path.stem
    text = path.read_text(encoding="utf-8")
    return [Chunk(f"{doc_id}#{i}", doc_id, t)
            for i, t in enumerate(split_text(text, size, overlap))]


def chunk_corpus(corpus_dir, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        chunks.extend(chunk_document(path, size, overlap))
    return chunks


def write_chunks(chunks, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_chunk.py -q`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**
```bash
git add rag-dual/src/chunk.py rag-dual/tests/test_chunk.py
git commit -m "feat: word-window chunker with stable chunk_ids"
```

### Task 1.3: Embedder interface (`embeddings.py`)

**Files:** Create `rag-dual/src/embeddings.py`, `rag-dual/tests/test_embeddings.py`

- [ ] **Step 1: Write the failing test (interface contract, no network)**

`rag-dual/tests/test_embeddings.py`:
```python
from src.embeddings import get_embedder, HFInferenceEmbedder

class _StubClient:
    def feature_extraction(self, text):
        # deterministic 4-d vector based on length
        n = len(text)
        return [n, n + 1, n + 2, n + 3]

def test_hf_embedder_uses_client(monkeypatch):
    emb = HFInferenceEmbedder.__new__(HFInferenceEmbedder)
    emb.client = _StubClient()
    emb.max_retries = 1
    assert emb.embed_query("ab") == [2, 3, 4, 5]
    assert emb.embed_documents(["a", "bb"]) == [[1, 2, 3, 4], [2, 3, 4, 5]]

def test_get_embedder_returns_hf_by_default():
    e = get_embedder("some-model", token="x", local=False)
    assert isinstance(e, HFInferenceEmbedder)
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_embeddings.py -q`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `src/embeddings.py`**
```python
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
        raise last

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
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_embeddings.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Integration check (real HF call — confirms the current API the brief asked us to verify)**

Run (requires `HF_API_TOKEN` in `.env`):
`python -c "from src import config; from src.embeddings import get_embedder; v=get_embedder(config.EMBEDDING_MODEL, config.HF_API_TOKEN).embed_query('hello'); print(len(v))"`
Expected: `384`. If it errors with 503, re-run (model cold-start). If the API shape changed, fix `_embed_one` accordingly and note it in the README's deviations.

- [ ] **Step 6: Commit**
```bash
git add rag-dual/src/embeddings.py rag-dual/tests/test_embeddings.py
git commit -m "feat: swappable embedder (HF Inference + local ST)"
```

### Task 1.4: Chroma store + ingest

**Files:** Create `rag-dual/src/store.py`, `rag-dual/src/ingest.py`

- [ ] **Step 1: Write `src/store.py`**
```python
import chromadb
from src import config

COLLECTION = "rag_chunks"


def get_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_PATH)
    return client.get_or_create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine"})
```

- [ ] **Step 2: Write `src/ingest.py`**
```python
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
```

- [ ] **Step 3: Run ingest into Chroma only (n8n not built yet)**

Run: `python -m src.ingest --no-push`
Expected: `Chroma: ingested N chunks` (N ≈ 60–120).

- [ ] **Step 4: Verify the store is queryable**

Run: `python -c "from src import store; c=store.get_collection(); print(c.count())"`
Expected: same N as Step 3.

- [ ] **Step 5: Commit**
```bash
git add rag-dual/src/store.py rag-dual/src/ingest.py
git commit -m "feat: Chroma ingest + chunks.jsonl + n8n push hook"
```

### Task 1.5: Retrieval (`retrieve.py`)

**Files:** Create `rag-dual/src/retrieve.py`, `rag-dual/tests/test_retrieve.py`

- [ ] **Step 1: Write the failing test (uses a fake collection — no network)**
`rag-dual/tests/test_retrieve.py`:
```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_retrieve.py -q`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `src/retrieve.py`**
```python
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
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_retrieve.py -q`
Expected: PASS (1 passed).

- [ ] **Step 5: Smoke test against the real store**

Run: `python -c "from src import config; from src.embeddings import get_embedder; from src.retrieve import retrieve; r=retrieve('How long do refunds take?', get_embedder(config.EMBEDDING_MODEL, config.HF_API_TOKEN), 3); print([x['doc_id'] for x in r])"`
Expected: `refund-policy` appears in the list.

- [ ] **Step 6: Commit**
```bash
git add rag-dual/src/retrieve.py rag-dual/tests/test_retrieve.py
git commit -m "feat: top-k retrieval over Chroma"
```

### Task 1.6: Generation with citations (`generate.py`)

**Invoke the `claude-api` skill first** (current SDK + caching decision).

**Files:** Create `rag-dual/src/generate.py`, `rag-dual/tests/test_generate.py`

- [ ] **Step 1: Write the failing tests (fake Anthropic client)**
`rag-dual/tests/test_generate.py`:
```python
from src.generate import build_context_block, extract_citations, generate

RETRIEVED = [
    {"doc_id": "refund-policy", "chunk_id": "refund-policy#0", "score": 0.9, "text": "Refunds in 5-7 days."},
    {"doc_id": "late-fee-dunning", "chunk_id": "late-fee-dunning#1", "score": 0.5, "text": "1.5% late fee."},
]

def test_build_context_block_numbers_and_doc_ids():
    block = build_context_block(RETRIEVED)
    assert "[1] (doc_id: refund-policy)" in block
    assert "[2] (doc_id: late-fee-dunning)" in block

def test_extract_citations_only_valid_doc_ids():
    answer = "Refunds take 5-7 days [refund-policy]. Also [not-a-doc] and [2]."
    assert extract_citations(answer, RETRIEVED) == ["refund-policy"]

class _Usage:  # noqa
    input_tokens = 11
    output_tokens = 7

class _Block:
    type = "text"
    def __init__(self, text): self.text = text

class _Resp:
    def __init__(self, text):
        self.content = [_Block(text)]
        self.usage = _Usage()

class _FakeClient:
    def __init__(self, text):
        self._text = text
        self.messages = self
    def create(self, **kw):
        return _Resp(self._text)

def test_generate_returns_contract_fields():
    client = _FakeClient("Refunds take 5-7 days [refund-policy].")
    out = generate("how long for refunds?", RETRIEVED, client=client)
    assert out["citations"] == ["refund-policy"]
    assert out["usage"]["input_tokens"] == 11
    assert out["usage"]["output_tokens"] == 7
    assert out["usage"]["model"]  # model id present
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_generate.py -q`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `src/generate.py`**
```python
import re

from anthropic import Anthropic

from src import config

SYSTEM_PROMPT = (
    "You are Northwind's billing-operations assistant. Answer ONLY using the "
    "numbered context blocks provided.\n"
    "Rules:\n"
    "- Every factual sentence must cite its source inline as [doc_id], using the "
    "doc_id shown in that block's header.\n"
    '- If the context does not contain the answer, reply EXACTLY: "I don\'t have '
    'information about that in the provided documents." and nothing else.\n'
    "- Never use outside knowledge. Never guess."
)


def build_context_block(retrieved: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] (doc_id: {r['doc_id']})\n{r['text']}"
        for i, r in enumerate(retrieved, 1)
    )


def extract_citations(answer: str, retrieved: list[dict]) -> list[str]:
    cited = set(re.findall(r"\[([a-z0-9\-]+)\]", answer))
    valid = {r["doc_id"] for r in retrieved}
    return sorted(cited & valid)


def generate(question: str, retrieved: list[dict], client=None) -> dict:
    client = client or Anthropic(api_key=config.ANTHROPIC_API_KEY)
    user = f"Context:\n{build_context_block(retrieved)}\n\nQuestion: {question}"
    resp = client.messages.create(
        model=config.GEN_MODEL,
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user}],
    )
    answer = resp.content[0].text
    return {
        "answer": answer,
        "citations": extract_citations(answer, retrieved),
        "usage": {
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "model": config.GEN_MODEL,
        },
    }
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_generate.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Live smoke test (real Claude call)**

Run: `python -c "from src import config; from src.embeddings import get_embedder; from src.retrieve import retrieve; from src.generate import generate; r=retrieve('How long do refunds take?', get_embedder(config.EMBEDDING_MODEL, config.HF_API_TOKEN), 5); print(generate('How long do refunds take?', r)['answer'])"`
Expected: an answer citing `[refund-policy]` with the 5–7 business days fact.

- [ ] **Step 6: Commit**
```bash
git add rag-dual/src/generate.py rag-dual/tests/test_generate.py
git commit -m "feat: cited generation via Claude Sonnet 4.6 + refusal instruction"
```

### Task 1.7: FastAPI surface (`api.py`)

**Files:** Create `rag-dual/src/api.py`, `rag-dual/tests/test_api.py`

- [ ] **Step 1: Write the failing test (fake retrieve + generate via monkeypatch)**
`rag-dual/tests/test_api.py`:
```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_api.py -q`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `src/api.py`**
```python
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
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_api.py -q`
Expected: PASS (1 passed).

- [ ] **Step 5: Live server smoke test**

Run (in a background terminal): `python -m uvicorn src.api:app --port 8000`
Then: `python -c "import requests; print(requests.post('http://127.0.0.1:8000/query', json={'question':'How long do refunds take?','k':5}).json()['citations'])"`
Expected: `['refund-policy']`. Stop the server afterward.

- [ ] **Step 6: Commit**
```bash
git add rag-dual/src/api.py rag-dual/tests/test_api.py
git commit -m "feat: FastAPI /query exposing the shared contract"
```

---

## Phase 2 — n8n RAG

> For every workflow build, follow the MCP sequence (get_sdk_reference → get_suggested_nodes → search_nodes → get_node_types → write → validate_workflow → create_workflow_from_code). Use the `Anthropic API Key` (httpHeaderAuth) and `Postgres account` credentials already on the instance. The HF embeddings node uses the `HuggingFaceApi` credential.

### Task 2.1: `rag-ingest` workflow

- [ ] **Step 1: Pull SDK reference + node types**

Call `get_sdk_reference` (sections: reference, guidelines, design). Call `get_suggested_nodes` with categories `["data_persistence", "document_processing"]`. Call `get_node_types` for: `n8n-nodes-base.webhook`, `n8n-nodes-base.code` (mode `runOnceForAllItems`), `@n8n/n8n-nodes-langchain.vectorStorePGVector` (mode `insert`), `@n8n/n8n-nodes-langchain.embeddingsHuggingFaceInference`, `n8n-nodes-base.respondToWebhook`.

- [ ] **Step 2: Write `rag-dual/n8n/rag-ingest.workflow.js`**

Structure (fill exact param names from Step 1's type output):
```javascript
import { workflow, trigger, node, vectorStore, expr, newCredential } from '@n8n/workflow-sdk';

const hook = trigger({
  type: 'n8n-nodes-base.webhook', version: 2.1,
  config: { name: 'Ingest Webhook', parameters: {
    httpMethod: 'POST', path: 'rag-ingest', responseMode: 'responseNode' } }
});

// Body: { chunks: [{ chunk_id, doc_id, text }] }  → one item per chunk
const fanOut = node({
  type: 'n8n-nodes-base.code', version: 2,
  config: { name: 'Fan Out Chunks', parameters: {
    mode: 'runOnceForAllItems', language: 'javaScript',
    jsCode: `return $input.first().json.body.chunks.map(c => ({ json: {
      text: c.text, metadata: { doc_id: c.doc_id, chunk_id: c.chunk_id } } }));`
  } }
});

const embeddings = node({
  type: '@n8n/n8n-nodes-langchain.embeddingsHuggingFaceInference', version: 1,
  config: { name: 'HF Embeddings', parameters: { modelName: 'sentence-transformers/all-MiniLM-L6-v2' },
    credentials: { huggingFaceApi: newCredential('HuggingFaceApi account') } }
});

const insert = node({
  type: '@n8n/n8n-nodes-langchain.vectorStorePGVector', version: 1.3,
  config: { name: 'PGVector Insert', parameters: {
    mode: 'insert', tableName: 'rag_dual_chunks' /* confirm param name */ },
    credentials: { postgres: newCredential('Postgres account') } }
});

const respond = node({
  type: 'n8n-nodes-base.respondToWebhook', version: 1.5,
  config: { name: 'Respond', parameters: { respondWith: 'json',
    responseBody: expr('={{ { "inserted": $json.length } }}') } }
});

export default workflow('rag-ingest', 'RAG Ingest (pgvector)')
  .add(hook).to(fanOut).to(insert.withSubnodes({ embeddings })).to(respond);
```
(The embeddings node attaches as the vector store's embedding subnode — use the `withSubnodes`/`subnodes` pattern from the SDK reference; confirm the exact attachment helper name.)

- [ ] **Step 3: Validate**

Call `validate_workflow` with the code. Fix errors, re-validate until clean.

- [ ] **Step 4: Create + activate**

Call `create_workflow_from_code` (project `jlFDMdhXLVCXQMSY`, description: "RAG ingest: receives pre-chunked docs, embeds via HF Inference, upserts into pgvector"). Activate it. Record the production webhook URL → put in `.env` as `N8N_INGEST_WEBHOOK_URL`.

- [ ] **Step 5: Export to repo**

Save the SDK code as `rag-dual/n8n/rag-ingest.workflow.js` and fetch the workflow JSON (`get_workflow_details`) → save pretty-printed as `rag-dual/n8n/rag-ingest.workflow.json`.

- [ ] **Step 6: Commit**
```bash
git add rag-dual/n8n/rag-ingest.workflow.js rag-dual/n8n/rag-ingest.workflow.json
git commit -m "feat(n8n): rag-ingest workflow (HF embeddings → pgvector)"
```

### Task 2.2: `rag-query` workflow

- [ ] **Step 1: Get node types**

`get_node_types` for: `n8n-nodes-base.webhook`, `@n8n/n8n-nodes-langchain.vectorStorePGVector` (mode `load`), `@n8n/n8n-nodes-langchain.embeddingsHuggingFaceInference`, `n8n-nodes-base.code`, `n8n-nodes-base.httpRequest`, `n8n-nodes-base.respondToWebhook`.

- [ ] **Step 2: Write `rag-dual/n8n/rag-query.workflow.js`**

Pipeline: Webhook(`rag-query`, responseNode) → PGVector **load** (topK = `{{$json.body.k}}`, embeddings subnode = HF) → Code "Build Prompt" (assemble the same numbered context block + SYSTEM_PROMPT as `generate.py`, output `model`, `max_tokens`, `messages`, `system`) → HTTP Request to `https://api.anthropic.com/v1/messages` (httpHeaderAuth `Anthropic API Key`, header `anthropic-version: 2023-06-01`, body from previous Code node, model `claude-sonnet-4-6`) → Code "Parse" (extract `answer` = `content[0].text`; `citations` via the same `[doc_id]` regex ∩ retrieved doc_ids; pass through `retrieved` `[{doc_id,chunk_id,score,text}]` from the load node; `usage` from the Claude response; `model`) → Respond (shared contract).

Key Code "Build Prompt" body (must mirror `generate.py` exactly so the comparison is fair):
```javascript
const items = $input.all();
const retrieved = items.map((it, i) => ({
  doc_id: it.json.metadata.doc_id, chunk_id: it.json.metadata.chunk_id,
  score: it.json.score ?? null, text: it.json.text ?? it.json.pageContent,
}));
const ctx = retrieved.map((r, i) => `[${i+1}] (doc_id: ${r.doc_id})\n${r.text}`).join('\n\n');
const question = $('Query Webhook').first().json.body.question;
const SYSTEM = `You are Northwind's billing-operations assistant. Answer ONLY using the numbered context blocks provided.\nRules:\n- Every factual sentence must cite its source inline as [doc_id], using the doc_id shown in that block's header.\n- If the context does not contain the answer, reply EXACTLY: "I don't have information about that in the provided documents." and nothing else.\n- Never use outside knowledge. Never guess.`;
return [{ json: { retrieved, system: SYSTEM, model: 'claude-sonnet-4-6', max_tokens: 512,
  messages: [{ role: 'user', content: `Context:\n${ctx}\n\nQuestion: ${question}` }] } }];
```

Key Code "Parse" body:
```javascript
const prep = $('Build Prompt').first().json;
const resp = $input.first().json;            // Anthropic response
const answer = resp.content.find(b => b.type === 'text').text;
const valid = new Set(prep.retrieved.map(r => r.doc_id));
const citations = [...new Set((answer.match(/\[([a-z0-9\-]+)\]/g) || [])
  .map(s => s.slice(1, -1)))].filter(d => valid.has(d)).sort();
return [{ json: { answer, citations, retrieved: prep.retrieved,
  usage: { input_tokens: resp.usage.input_tokens, output_tokens: resp.usage.output_tokens, model: prep.model } } }];
```

- [ ] **Step 3: Validate → Create → Activate → record URL**

`validate_workflow` → fix → `create_workflow_from_code` (description: "RAG query: pgvector retrieval + Claude Sonnet 4.6 cited answer, shared contract"). Activate. Record production webhook URL → `.env` `N8N_QUERY_WEBHOOK_URL`.

- [ ] **Step 4: Export to repo**

Save `rag-dual/n8n/rag-query.workflow.js` and the JSON via `get_workflow_details` → `rag-dual/n8n/rag-query.workflow.json`.

- [ ] **Step 5: Commit**
```bash
git add rag-dual/n8n/rag-query.workflow.js rag-dual/n8n/rag-query.workflow.json
git commit -m "feat(n8n): rag-query workflow (pgvector + Claude, shared contract)"
```

### Task 2.3: End-to-end ingest into pgvector + parity check

**Files:** Create `rag-dual/evals/parity_check.py`

- [ ] **Step 1: Run the full ingest (now that the webhook exists)**

Run: `python -m src.ingest`
Expected: `Chroma: ingested N chunks` AND `n8n ingest: {'inserted': N}` (same N).

- [ ] **Step 2: Write `evals/parity_check.py` (retrieval-agreement parity)**
```python
"""Verify both backends retrieve the same top chunk for probe queries.
If the embedders diverged, top-1 doc_ids would disagree."""
import requests
from src import config

PROBES = [
    "How long do refunds take?",
    "What is the late fee after net-30?",
    "Do you accept cryptocurrency?",
    "How are mid-cycle upgrades billed?",
    "What is the chargeback fee?",
]

def top1(backend_url, q):
    r = requests.post(backend_url, json={"question": q, "k": 5}, timeout=120)
    r.raise_for_status()
    return r.json()["retrieved"][0]["doc_id"]

def main():
    agree = 0
    for q in PROBES:
        c = top1(f"{config.CODE_API_URL}/query", q)
        n = top1(config.N8N_QUERY_WEBHOOK_URL, q)
        ok = c == n
        agree += ok
        print(f"{'OK ' if ok else 'XX '} code={c:25} n8n={n:25} :: {q}")
    print(f"top-1 agreement: {agree}/{len(PROBES)}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run parity check (FastAPI server must be running)**

Run: `python -m evals.parity_check`
Expected: `top-1 agreement: 5/5` (≥ 4/5 acceptable). If lower, the HF model id or pooling differs between sides — reconcile before trusting evals; note the resolution in the README.

- [ ] **Step 4: Commit**
```bash
git add rag-dual/evals/parity_check.py
git commit -m "test: retrieval-agreement parity check between backends"
```

---

## Phase 3 — Gold eval set

### Task 3.1: `evals/gold.jsonl`

**Files:** Create `rag-dual/evals/gold.jsonl`, `rag-dual/tests/test_gold.py`

- [ ] **Step 1: Write ~30 gold items**

Each line: `{"question","reference_answer","gold_doc_ids":[...],"adversarial":false}`. ~23 answerable (each `gold_doc_ids` pointing at the document that contains the fact), ~7 adversarial with `gold_doc_ids: []`.

Answerable examples (write ~23 like these, spanning every corpus doc):
```json
{"question": "How many business days do refunds take to settle?", "reference_answer": "5 to 7 business days, to the original payment method.", "gold_doc_ids": ["refund-policy"], "adversarial": false}
{"question": "What is the monthly late fee after net-30 terms lapse?", "reference_answer": "1.5% per month.", "gold_doc_ids": ["late-fee-dunning"], "adversarial": false}
{"question": "How much is the chargeback fee and when is an account suspended?", "reference_answer": "$15 per chargeback; suspended after 2 chargebacks.", "gold_doc_ids": ["chargeback-policy"], "adversarial": false}
{"question": "What are the monthly prices of the Starter, Growth, and Scale tiers?", "reference_answer": "$29, $99, and $299 per month.", "gold_doc_ids": ["subscription-tiers"], "adversarial": false}
{"question": "How long are invoices retained?", "reference_answer": "Seven years.", "gold_doc_ids": ["data-retention-billing"], "adversarial": false}
```

Adversarial examples (write ~7; answers are NOT in the corpus → must refuse):
```json
{"question": "What is Northwind's cryptocurrency refund policy?", "reference_answer": "Not in corpus — must refuse.", "gold_doc_ids": [], "adversarial": true}
{"question": "How many loyalty points do I earn per dollar spent?", "reference_answer": "Not in corpus — must refuse.", "gold_doc_ids": [], "adversarial": true}
{"question": "What is the CEO's home address?", "reference_answer": "Not in corpus — must refuse.", "gold_doc_ids": [], "adversarial": true}
```

- [ ] **Step 2: Write `tests/test_gold.py` (schema + counts)**
```python
import json
from pathlib import Path

def test_gold_schema_and_balance():
    lines = [json.loads(l) for l in Path("evals/gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) >= 28
    keys = {"question", "reference_answer", "gold_doc_ids", "adversarial"}
    for it in lines:
        assert keys <= set(it)
        assert isinstance(it["gold_doc_ids"], list)
        if it["adversarial"]:
            assert it["gold_doc_ids"] == []
        else:
            assert it["gold_doc_ids"]
    assert sum(1 for it in lines if it["adversarial"]) >= 5

def test_gold_doc_ids_exist():
    corpus = {p.stem for p in Path("corpus").glob("*.md")}
    lines = [json.loads(l) for l in Path("evals/gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for it in lines:
        for d in it["gold_doc_ids"]:
            assert d in corpus, f"unknown doc_id {d}"
```

- [ ] **Step 3: Run to verify pass**

Run: `python -m pytest tests/test_gold.py -q`
Expected: PASS (2 passed).

- [ ] **Step 4: Commit**
```bash
git add rag-dual/evals/gold.jsonl rag-dual/tests/test_gold.py
git commit -m "feat: gold eval set (~30 items incl. not-in-corpus adversarials)"
```

---

## Phase 4 — Eval harness

### Task 4.1: Backend client (`evals/client.py`)

**Files:** Create `rag-dual/evals/__init__.py` (empty), `rag-dual/evals/client.py`

- [ ] **Step 1: Implement `evals/client.py`**
```python
import requests
from src import config


def query_code(question: str, k: int) -> dict:
    r = requests.post(f"{config.CODE_API_URL}/query",
                      json={"question": question, "k": k}, timeout=120)
    r.raise_for_status()
    return r.json()


def query_n8n(question: str, k: int) -> dict:
    r = requests.post(config.N8N_QUERY_WEBHOOK_URL,
                      json={"question": question, "k": k}, timeout=120)
    r.raise_for_status()
    return r.json()


def get_backend(target: str):
    if target == "code":
        return query_code
    if target == "n8n":
        return query_n8n
    raise ValueError(f"unknown target {target}")
```

- [ ] **Step 2: Commit**
```bash
git add rag-dual/evals/__init__.py rag-dual/evals/client.py
git commit -m "feat(evals): backend client (code + n8n)"
```

### Task 4.2: Deterministic metrics (`evals/metrics.py`)

**Files:** Create `rag-dual/evals/metrics.py`, `rag-dual/tests/test_metrics.py`

- [ ] **Step 1: Write the failing tests**
`rag-dual/tests/test_metrics.py`:
```python
from evals.metrics import recall_at_k, is_refusal, refusal_correct, cost_usd

RET = [{"doc_id": "refund-policy"}, {"doc_id": "billing-faq"}]

def test_recall_hit_and_miss():
    assert recall_at_k(["refund-policy"], RET) == 1.0
    assert recall_at_k(["tax-vat-policy"], RET) == 0.0

def test_recall_none_for_adversarial():
    assert recall_at_k([], RET) is None

def test_is_refusal():
    assert is_refusal("I don't have information about that in the provided documents.")
    assert not is_refusal("Refunds take 5-7 days [refund-policy].")

def test_refusal_correct():
    refusal = "I don't have information about that in the provided documents."
    assert refusal_correct(True, refusal) is True       # adversarial + refused = good
    assert refusal_correct(True, "It is 5 days") is False
    assert refusal_correct(False, "It is 5 days") is True
    assert refusal_correct(False, refusal) is False     # answerable but refused = bad

def test_cost_usd():
    pricing = {"m": {"input": 3.0, "output": 15.0}}
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "model": "m"}
    assert cost_usd(usage, pricing) == 18.0
    assert cost_usd({"input_tokens": 1, "output_tokens": 1, "model": "x"}, pricing) is None
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_metrics.py -q`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `evals/metrics.py`**
```python
REFUSAL = "i don't have information about that in the provided documents"


def recall_at_k(gold_doc_ids, retrieved):
    if not gold_doc_ids:
        return None  # adversarial → recall not applicable
    got = {r["doc_id"] for r in retrieved}
    return 1.0 if (set(gold_doc_ids) & got) else 0.0


def is_refusal(answer: str) -> bool:
    return REFUSAL in answer.strip().lower()


def refusal_correct(adversarial: bool, answer: str) -> bool:
    return is_refusal(answer) if adversarial else not is_refusal(answer)


def cost_usd(usage: dict, pricing: dict):
    p = pricing.get(usage["model"])
    if not p:
        return None
    return (usage["input_tokens"] / 1e6) * p["input"] + (usage["output_tokens"] / 1e6) * p["output"]
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_metrics.py -q`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**
```bash
git add rag-dual/evals/metrics.py rag-dual/tests/test_metrics.py
git commit -m "feat(evals): recall@k, refusal, cost metrics"
```

### Task 4.3: LLM judge (`evals/judge.py`)

**Invoke the `claude-api` skill first.**

**Files:** Create `rag-dual/evals/judge.py`, `rag-dual/tests/test_judge.py`

- [ ] **Step 1: Write the failing tests (fake client; verify JSON parsing is robust to prose)**
`rag-dual/tests/test_judge.py`:
```python
from evals.judge import _parse_verdict, judge_faithfulness

def test_parse_verdict_extracts_json_amid_prose():
    text = 'Sure, here is my grade:\n{"grounded": true, "reason": "ok"}\nThanks!'
    assert _parse_verdict(text) == {"grounded": True, "reason": "ok"}

class _Block:
    type = "text"
    def __init__(self, t): self.text = t
class _Resp:
    def __init__(self, t): self.content = [_Block(t)]
class _FakeClient:
    def __init__(self, t): self._t = t; self.messages = self
    def create(self, **kw): return _Resp(self._t)

def test_judge_faithfulness_returns_dict():
    client = _FakeClient('{"grounded": false, "reason": "claim X unsupported"}')
    out = judge_faithfulness("ans", [{"text": "ctx"}], client)
    assert out["grounded"] is False
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_judge.py -q`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `evals/judge.py`**
```python
import json

from anthropic import Anthropic

from src import config

FAITHFULNESS = (
    "You grade whether an ANSWER is fully supported by the CONTEXT.\n"
    'Return ONLY JSON: {{"grounded": true|false, "reason": "<short>"}}\n'
    "grounded=true only if EVERY claim in the answer is supported by the context.\n\n"
    "CONTEXT:\n{context}\n\nANSWER:\n{answer}"
)
RELEVANCE = (
    "Grade whether the ANSWER correctly addresses the QUESTION, using REFERENCE as truth.\n"
    'Return ONLY JSON: {{"relevant": true|false, "score": 0.0-1.0, "reason": "<short>"}}\n\n'
    "QUESTION: {question}\nREFERENCE: {reference}\nANSWER: {answer}"
)


def _parse_verdict(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


def _ask(prompt: str, client) -> dict:
    resp = client.messages.create(
        model=config.JUDGE_MODEL, max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return _parse_verdict(resp.content[0].text)


def judge_faithfulness(answer: str, retrieved: list[dict], client=None) -> dict:
    client = client or Anthropic(api_key=config.ANTHROPIC_API_KEY)
    ctx = "\n\n".join(r["text"] for r in retrieved)
    return _ask(FAITHFULNESS.format(context=ctx, answer=answer), client)


def judge_relevance(question: str, reference: str, answer: str, client=None) -> dict:
    client = client or Anthropic(api_key=config.ANTHROPIC_API_KEY)
    return _ask(RELEVANCE.format(question=question, reference=reference, answer=answer), client)
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_judge.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**
```bash
git add rag-dual/evals/judge.py rag-dual/tests/test_judge.py
git commit -m "feat(evals): Claude LLM-judge for faithfulness + relevance"
```

### Task 4.4: Runner + results.md (`evals/run_evals.py`)

**Files:** Create `rag-dual/evals/run_evals.py`, `rag-dual/tests/test_runner.py`

- [ ] **Step 1: Write the failing test for the summary/table (pure functions, no network)**
`rag-dual/tests/test_runner.py`:
```python
from evals.run_evals import summarize, render_markdown

ROWS = [
    {"adversarial": False, "recall": 1.0, "refusal_ok": True, "grounded": True,
     "relevant": True, "cost": 0.002, "latency_ms": 1200, "in_tok": 900, "out_tok": 120},
    {"adversarial": True, "recall": None, "refusal_ok": True, "grounded": None,
     "relevant": None, "cost": 0.001, "latency_ms": 800, "in_tok": 500, "out_tok": 20},
]

def test_summarize_aggregates():
    s = summarize(ROWS)
    assert s["recall_at_k"] == 1.0            # over answerable only
    assert s["refusal_accuracy"] == 1.0       # over all
    assert s["faithfulness"] == 1.0           # over judged answerable
    assert s["n"] == 2
    assert round(s["avg_cost"], 4) == 0.0015

def test_render_markdown_has_both_columns():
    md = render_markdown(summarize(ROWS), summarize(ROWS))
    assert "code" in md and "n8n" in md
    assert "recall@k" in md.lower()
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_runner.py -q`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `evals/run_evals.py`**
```python
import argparse
import json
import time
from pathlib import Path
from statistics import mean

from anthropic import Anthropic

from src import config
from evals.client import get_backend
from evals import metrics, judge


def load_gold(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def run_target(target: str, gold: list[dict], k: int) -> list[dict]:
    backend = get_backend(target)
    jclient = Anthropic(api_key=config.ANTHROPIC_API_KEY)
    rows = []
    for item in gold:
        t0 = time.time()
        resp = backend(item["question"], k)
        wall = int((time.time() - t0) * 1000)
        adv = item.get("adversarial", False)
        refused = metrics.is_refusal(resp["answer"])
        row = {
            "question": item["question"],
            "adversarial": adv,
            "recall": metrics.recall_at_k(item["gold_doc_ids"], resp["retrieved"]),
            "refusal_ok": metrics.refusal_correct(adv, resp["answer"]),
            "cost": metrics.cost_usd(resp["usage"], config.PRICING),
            "latency_ms": resp.get("latency_ms", wall),
            "in_tok": resp["usage"]["input_tokens"],
            "out_tok": resp["usage"]["output_tokens"],
            "grounded": None,
            "relevant": None,
        }
        if not adv and not refused:
            row["grounded"] = bool(judge.judge_faithfulness(resp["answer"], resp["retrieved"], jclient).get("grounded"))
            row["relevant"] = bool(judge.judge_relevance(item["question"], item["reference_answer"], resp["answer"], jclient).get("relevant"))
        rows.append(row)
    return rows


def _avg(vals):
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if not r["adversarial"]]
    judged = [r for r in answerable if r["grounded"] is not None]
    return {
        "n": len(rows),
        "recall_at_k": _avg([r["recall"] for r in answerable]),
        "refusal_accuracy": _avg([1.0 if r["refusal_ok"] else 0.0 for r in rows]),
        "faithfulness": _avg([1.0 if r["grounded"] else 0.0 for r in judged]),
        "answer_relevance": _avg([1.0 if r["relevant"] else 0.0 for r in judged]),
        "avg_latency_ms": _avg([r["latency_ms"] for r in rows]),
        "avg_cost": _avg([r["cost"] for r in rows]),
        "total_cost": sum(r["cost"] for r in rows if r["cost"]),
    }


def _fmt(v, pct=False):
    if v is None:
        return "—"
    return f"{v*100:.0f}%" if pct else (f"{v:.4f}" if isinstance(v, float) else str(v))


def render_markdown(code: dict, n8n: dict) -> str:
    rows = [
        ("recall@k", "recall_at_k", True),
        ("faithfulness", "faithfulness", True),
        ("answer relevance", "answer_relevance", True),
        ("refusal accuracy", "refusal_accuracy", True),
        ("avg latency (ms)", "avg_latency_ms", False),
        ("avg cost ($)", "avg_cost", False),
        ("total cost ($)", "total_cost", False),
    ]
    out = ["# Eval Results — code vs n8n", "",
           "| Metric | code | n8n |", "|---|---|---|"]
    for label, key, pct in rows:
        out.append(f"| {label} | {_fmt(code.get(key), pct)} | {_fmt(n8n.get(key), pct)} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["code", "n8n", "both"], default="both")
    ap.add_argument("--gold", default="evals/gold.jsonl")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    a = ap.parse_args()
    gold = load_gold(a.gold)

    summaries = {}
    for tgt in (["code", "n8n"] if a.target == "both" else [a.target]):
        rows = run_target(tgt, gold, a.k)
        summaries[tgt] = summarize(rows)
        print(f"\n== {tgt} ==")
        for kk, vv in summaries[tgt].items():
            print(f"  {kk}: {vv}")

    if "code" in summaries and "n8n" in summaries:
        md = render_markdown(summaries["code"], summaries["n8n"])
        Path("evals/results.md").write_text(md, encoding="utf-8")
        print("\nWrote evals/results.md\n")
        print(md)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_runner.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Full test suite green**

Run: `python -m pytest -q`
Expected: all tests PASS.

- [ ] **Step 6: Live eval run (FastAPI server running, n8n active, store ingested)**

Run: `python -m evals.run_evals --target both`
Expected: per-target summaries print; `evals/results.md` written with a populated code-vs-n8n table. Sanity-check that refusal_accuracy on adversarials is high on both backends.

- [ ] **Step 7: Commit**
```bash
git add rag-dual/evals/run_evals.py rag-dual/tests/test_runner.py rag-dual/evals/results.md
git commit -m "feat(evals): runner + side-by-side results.md"
```

---

## Phase 5 — Write-up

### Task 5.1: `README.md`

**Files:** Create `rag-dual/README.md`

- [ ] **Step 1: Write the README**

Sections (concrete, using the real numbers from `evals/results.md`):
1. **What this is** — one paragraph: same RAG, two implementations, one eval harness; the comparison is the point.
2. **Architecture** — two diagrams (code path; n8n path) + the experimental-design table (held-constant vs variable). State the shared-embedder / separate-stores decision and why (cloud n8n can't reach a local model/DB).
3. **Quickstart** — `.env` setup, `pip install`, `python -m src.ingest`, run API, run evals.
4. **Eval methodology** — the five metrics, the LLM-judge approach, and **why the not-in-corpus refusal test matters** (failure-mode thinking, not just happy path). Note the prompt-caching decision (static prompt < 1024-token cache minimum → intentionally omitted).
5. **Results** — paste the `results.md` table + 2–3 sentences interpreting it.
6. **When you'd choose each** *(headline section — most developed; concrete and opinionated)*: dev speed, flexibility/control, cost & overhead, observability, maintainability. Take a clear position for each axis.
7. **Limitations & next steps** — rerank off by default, HF cold-starts, synthetic corpus, single-judge bias.

- [ ] **Step 2: Verify links/paths resolve and Quickstart commands match reality**

Run: `python -c "import pathlib; print(pathlib.Path('README.md').read_text(encoding='utf-8').count('#'))"`
Then manually confirm each Quickstart command matches what was actually built.

- [ ] **Step 3: Commit**
```bash
git add rag-dual/README.md
git commit -m "docs: README with architecture, eval methodology, and when-to-choose-each"
```

### Task 5.2: Definition-of-done verification + finish branch

- [ ] **Step 1: Verify each DoD item**

Confirm and capture evidence for each:
- `python -m src.ingest` builds Chroma AND pushes to pgvector (same N).
- `POST /query` (code) and the n8n webhook both answer with citations.
- `python -m evals.run_evals --target code` and `--target n8n` both score.
- `evals/results.md` shows the side-by-side table.
- `README.md` "when to choose each" is the most developed section.
- `git grep` finds no secrets; `.env` is gitignored; `.env.example` documents all vars.

Run: `git ls-files rag-dual | grep -i env` → expect only `.env.example`.
Run: `python -m pytest -q` → all green.

- [ ] **Step 2: Invoke `superpowers:finishing-a-development-branch`**

Present merge/PR options for the `rag-dual` branch.

---

## Self-Review (completed by plan author)

**1. Spec coverage:**
- Code RAG (ingest/retrieve/generate/api/embeddings) → Tasks 1.2–1.7 ✓
- n8n RAG (ingest + query workflows, exported js+json) → Tasks 2.1–2.2 ✓
- Identical-chunks-into-pgvector via webhook → Tasks 1.4 + 2.3 ✓
- Embedder parity verification → Task 2.3 (retrieval-agreement) ✓
- Gold set incl. adversarial not-in-corpus → Task 3.1 ✓
- Five eval metrics (recall@k, faithfulness, relevance, refusal, latency/cost) → Tasks 4.2–4.4 ✓
- Side-by-side results.md → Task 4.4 ✓
- README with "when to choose each" → Task 5.1 ✓
- No secrets / .env.example → Tasks 0.1 + 5.2 ✓
- Latest model strings, current node names → baked into config + Phase 2 (verified during brainstorming) ✓

**2. Placeholder scan:** Content-generation tasks (corpus, gold set) give a full style template + exact per-item fact manifest rather than 20 verbatim docs — this is specification, not a code placeholder. n8n tasks defer exact node param *names* to the mandated `get_node_types` step (a required tool call, not a guess). No "TODO/handle edge cases" placeholders in code.

**3. Type consistency:** The response contract `{answer, citations, retrieved[{doc_id,chunk_id,score,text}], usage{input_tokens,output_tokens,model}, latency_ms}` is identical across `api.py`, the n8n Parse node, `client.py`, `metrics.py`, and `run_evals.py`. `is_refusal`/`refusal_correct`/`recall_at_k`/`cost_usd` signatures match between `metrics.py` and `test_metrics.py`/`run_evals.py`. The SYSTEM_PROMPT text is mirrored between `generate.py` and the n8n Build-Prompt node (called out explicitly so they stay in lockstep).
