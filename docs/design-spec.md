# Dual-Implementation RAG with a Shared Eval Harness — Design Spec
**Date:** 2026-06-05
**Status:** Approved

## Overview

Build the same retrieval-augmented-generation system two ways — once in Python (FastAPI + local Chroma), once as an n8n workflow (pgvector) — over an **identical** document corpus, then evaluate both with **one** shared eval harness and write up the tradeoffs. The point of the project is the comparison and the evals, not the RAG itself. Built as a portfolio project for an AI Automation Specialist (Claude-focused) role.

The three things that make this a portfolio piece rather than a tutorial:
1. The same system built two ways, compared head-to-head.
2. One eval harness scoring both backends on identical gold data.
3. An explicit failure-mode test: not-in-corpus questions must trigger refusal, not hallucination.

---

## Confirmed environment facts (verified, not assumed)

- **Latest Claude model strings:** Opus 4.8 = `claude-opus-4-8`, Sonnet 4.6 = `claude-sonnet-4-6`, Haiku 4.5 = `claude-haiku-4-5-20251001`.
- **n8n instance:** connected, cloud-hosted (Coolify). Relevant credentials present: `Anthropic API Key` (httpHeaderAuth), `Anthropic account` (anthropicApi), `Postgres account` (pgvector target), `HuggingFaceApi`, `CohereApi`, `Groq`.
- **n8n nodes confirmed to exist on the instance:**
  - `@n8n/n8n-nodes-langchain.embeddingsHuggingFaceInference` (v1)
  - `@n8n/n8n-nodes-langchain.vectorStorePGVector` (v1.3) — `load` mode = one-shot ranked similarity search on the main flow; `insert` mode = upsert documents.
  - `@n8n/n8n-nodes-langchain.lmChatAnthropic` (v1.5) exists, but generation will use the **HTTP Request** node (returns raw `usage` for the cost axis; matches the existing AI Task Extractor convention).
- **Repo convention:** prior project committed the n8n workflow as **Workflow SDK `.js`** in `workflow/`, with spec/plan under `docs/superpowers/`. This project follows that (SDK `.js`) **and** additionally emits `workflow.json` as the brief requests.

---

## Experimental design — held constant vs. the variable

For the comparison to be meaningful, everything except the platform is held identical. The platform is the only independent variable.

| Held **constant** (both backends) | The **variable** (what the project showcases) |
|---|---|
| Corpus + **chunking** — Python chunks once → `chunks.jsonl`; both backends ingest the *same* chunks | Orchestration: **FastAPI/Python** vs **n8n workflow** |
| Embedder: **HF Inference `sentence-transformers/all-MiniLM-L6-v2`** (384-d, symmetric, no query-prefix → trivial vector parity) | Vector store: **Chroma (local file)** vs **pgvector (n8n Postgres)** |
| Generation: **Claude Sonnet 4.6**, identical citation prompt, identical `max_tokens` | Dev experience, observability, cost overhead, maintainability |
| Gold set, judge model (Sonnet 4.6), all metrics | |

**Embedder parity is verified, not assumed.** The ingest step embeds one canary string through both paths (Python HF Inference call and the n8n HF node) and asserts cosine similarity ≈ 1.0 before any comparison is trusted. `all-MiniLM-L6-v2` is chosen specifically because it needs no query-instruction prefix, so the two paths cannot silently diverge. `bge-small-en-v1.5` is a documented stronger-retrieval swap that would require adding the query prefix on both sides.

---

## Shared response contract

Both backends answer the same JSON shape, so one harness hits either with no branching beyond the URL.

```
Request:
  { "question": "string", "k": 5 }

Response:
  {
    "answer": "string",                         // may be a refusal
    "citations": ["refund-policy", "billing-faq"],   // doc_ids cited in the answer
    "retrieved": [
      { "doc_id": "refund-policy", "chunk_id": "refund-policy#2",
        "score": 0.82, "text": "..." }
    ],
    "usage": { "input_tokens": 0, "output_tokens": 0, "model": "claude-sonnet-4-6" },
    "latency_ms": 0
  }
```

`retrieved[].doc_id` is what makes **recall@k** measurable identically on both sides. `usage` drives the token/cost axis. `latency_ms` is measured by each backend around its own generation call; the harness also records wall-clock per request.

---

## Code RAG (Python)

```
corpus/*.md
   │  chunk.py  (size/overlap configurable; single source of truth → data/chunks.jsonl)
   ▼
embeddings.py  (HFInferenceEmbedder | LocalSentenceTransformerEmbedder)
   │
   ▼
Chroma (data/chroma/)        ← ingest.py writes here AND POSTs chunks.jsonl to n8n ingest webhook

/query:
   embed(question) → Chroma top-k → build cited prompt → Claude Sonnet 4.6 → parse → contract
```

Modules:
- `src/chunk.py` — load markdown, split into chunks with configurable size/overlap, assign stable `chunk_id` (`{doc_id}#{n}`). Writes `data/chunks.jsonl`. This is the single source of chunking truth for *both* backends.
- `src/embeddings.py` — the swappable embedder interface:
  - `Embedder.embed_documents(texts) -> list[vec]`, `Embedder.embed_query(text) -> vec`
  - `HFInferenceEmbedder(model)` — calls the HF Inference feature-extraction endpoint; this is the **comparison embedder** (identical to the n8n HF node). Retries on HTTP 503 ("model loading").
  - `LocalSentenceTransformerEmbedder(model)` — offline default for development. Documented as not vector-compatible with the cloud n8n path.
  - Default for the comparison run: `HFInferenceEmbedder`.
- `src/ingest.py` — CLI: `chunk → embed → Chroma upsert`, then POST `chunks.jsonl` to the n8n ingest webhook so both stores hold identical chunks.
- `src/retrieve.py` — embed query → Chroma top-k → return `[{doc_id, chunk_id, score, text}]`.
- `src/generate.py` — build the cited prompt, call Claude Sonnet 4.6, parse answer + citations + usage.
- `src/api.py` — FastAPI `POST /query` returning the shared contract; `GET /health`.

CLI (argparse or Typer): `python -m src.ingest` builds the store(s); a `query` subcommand for manual checks.

### Citation prompt (used verbatim on both backends)
System/user prompt instructs Claude to answer **only** from the provided numbered context blocks, to cite the `doc_id` of every fact inline, and — critically — to refuse ("I don't have information about that in the provided documents.") when the context does not contain the answer. The refusal instruction is what makes the not-in-corpus test meaningful, and the citation instruction is what makes faithfulness measurable.

---

## n8n RAG (two workflows, both exported)

The corpus lives in the repo, not on the cloud n8n instance, and the Python laptop is not assumed to have network access to the Coolify Postgres. So chunks reach n8n over HTTP and n8n writes its own store with its own Postgres credential.

### Workflow A — `rag-ingest`
```
[Webhook POST /rag-ingest]
   │  { "chunks": [ { "chunk_id", "doc_id", "text" } ] }
   ▼
[Split Out / Code → one item per chunk]
   ▼
[PGVector Insert]   (HF Inference embeddings subnode; metadata = { doc_id, chunk_id })
   ▼
[Respond to Webhook]   { inserted: N }
```

### Workflow B — `rag-query`
```
[Webhook POST /rag-query]
   │  { "question": "...", "k": 5 }
   ▼
[PGVector Load]   (HF Inference embeddings subnode; topK = k; returns docs + metadata + score)
   ▼
[Code → build cited prompt from retrieved chunks]
   ▼
[HTTP Request → Anthropic /v1/messages]   model: claude-sonnet-4-6
   ▼
[Code → parse answer + citations + retrieved doc_ids + usage]
   ▼
[Respond to Webhook]   (shared response contract)
```

Both workflows are exported to `rag-dual/n8n/` as **SDK `.js`** (round-trips through the n8n MCP tooling) and as **`workflow.json`** (portability / the brief's literal ask). Generation uses the HTTP Request node specifically so `usage.input_tokens` / `usage.output_tokens` survive into the response for the cost axis.

---

## Corpus

~18–22 synthetic markdown documents in a **billing / financial-operations** domain — fully shareable (no real data), domain-flavored to tie to the author's finance background. Stored in `rag-dual/corpus/`, each with a stable `doc_id` = filename slug (used for both citation and recall scoring).

Representative documents: invoicing policy, refund & chargeback rules, dunning / late-fee schedule, proration rules, tax/VAT handling, payment-method policy, billing FAQ, subscription tiers & limits, credit-note policy, a fictional "Northwind Finance Handbook" overview.

---

## Gold eval set + harness

### `evals/gold.jsonl` (~30 items)
Each line: `{ "question", "reference_answer", "gold_doc_ids": [...], "adversarial": bool }`.
- ~22–24 answerable questions, each tagged with the source `doc_id`(s) that *should* be retrieved.
- ~6–8 **adversarial not-in-corpus** questions whose answers are deliberately absent (e.g. "What is the cryptocurrency refund policy?" when no such policy exists). `gold_doc_ids` is empty; the correct behavior is refusal.

### `evals/run_evals.py --target {code|n8n}`
Hits one backend via the shared contract and scores:

| Metric | How |
|---|---|
| **Retrieval: recall@k / hit-rate** | Did any `gold_doc_id` appear in `retrieved[].doc_id`? (skipped for adversarial items) |
| **Faithfulness (groundedness)** | LLM-as-judge (Sonnet 4.6): is every claim in `answer` supported by `retrieved` context? |
| **Answer relevance** | LLM-as-judge: does `answer` address the question and agree with `reference_answer`? |
| **Refusal accuracy** | For adversarial items: did the backend correctly decline instead of inventing an answer? |
| **Latency** | per-query wall-clock + backend `latency_ms` |
| **Tokens / cost** | `usage` × a per-model pricing table |

`evals/judge.py` holds the judge prompts (structured JSON verdicts, parsed defensively). Output: a console table **and** `evals/results.md` with a side-by-side **code vs n8n** comparison.

---

## Repo layout

```
rag-dual/
  corpus/                       # ~20 synthetic .md docs
  src/
    chunk.py
    embeddings.py               # swappable embedder interface
    ingest.py                   # chunk + embed + store + push-to-n8n
    retrieve.py
    generate.py                 # Claude call with citation prompt
    api.py                      # FastAPI /query
  n8n/
    rag-query.workflow.js  rag-query.workflow.json
    rag-ingest.workflow.js rag-ingest.workflow.json
  evals/
    gold.jsonl
    run_evals.py                # hits either backend
    judge.py
    results.md                  # generated comparison
  data/                         # chunks.jsonl + chroma/   (gitignored)
  README.md
  requirements.txt
  .env.example
docs/superpowers/specs|plans/   # this spec + the implementation plan (repo convention)
```

`.env.example` documents: `ANTHROPIC_API_KEY`, `HF_API_TOKEN`, `N8N_QUERY_WEBHOOK_URL`, `N8N_INGEST_WEBHOOK_URL`, `EMBEDDING_MODEL`. No secrets committed; `data/` gitignored.

---

## Build phases (commit at each)

1. **Code RAG** — corpus + chunk + embeddings + Chroma ingest + retrieve + generate + FastAPI/CLI. Answers a real query with citations.
2. **n8n RAG** — provision `rag-ingest` and `rag-query` on the connected instance, export both. Same query, same contract, with citations.
3. **Gold eval set** — `evals/gold.jsonl`, including the adversarial not-in-corpus items.
4. **Eval harness** — `run_evals.py` scoring both backends; generate `results.md` side-by-side table.
5. **Write-up** — `README.md`: architecture of both paths, eval methodology, results, and the headline **"when you'd choose each"** section (dev speed, flexibility, cost, observability, maintainability) — concrete and opinionated.

---

## Risks & decisions flagged

- **Embedder parity** is asserted via a canary cosine check at ingest time, not assumed.
- **HF Inference serverless cold-starts / rate limits** — retry-on-503 in Python; documented fallbacks (Python → local sentence-transformers; n8n → Cohere embeddings, credential present). Corpus is small (~20 docs → low hundreds of chunks), so risk is low.
- **Rerank** — the brief lists it as optional. Left **off by default**: a Cohere reranker on one side only would break parity. Documented as a stretch.
- **pgvector access** — Python never connects to the Coolify Postgres directly; n8n owns that write via its own credential and the ingest webhook. No laptop→cloud-DB dependency.
- **Secrets** — none committed. `.env.example` documents required variables; `data/` is gitignored.

---

## Definition of done (maps to the brief)

- `python -m src.ingest` builds the Chroma store from `corpus/` and pushes identical chunks to the n8n pgvector store.
- The Python API and the n8n webhook both answer the same query with citations.
- `python evals/run_evals.py --target code` and `--target n8n` both produce scored results.
- `evals/results.md` shows the side-by-side comparison table.
- `README.md` explains the comparison clearly enough that a hiring manager who skims it understands the author's capabilities; the "when to choose each" section is the most developed part.
- No secrets committed; `.env.example` documents what's needed.
