# Dual-Implementation RAG with a Shared Eval Harness

The **same** retrieval-augmented-generation system, built **two ways** — once in Python (FastAPI + Chroma) and once as an **n8n** workflow (Postgres pgvector) — over one identical corpus, then scored by **one** eval harness. The RAG itself is commodity; the point of this project is the **comparison**, the **evals**, and an opinionated take on **when you'd choose each**.

> Domain: a synthetic billing / financial-operations knowledge base for a fictional company, **Northwind**. Fully synthetic, fully shareable.
>
> **How it was built:** see [`docs/design-spec.md`](./docs/design-spec.md) and [`docs/implementation-plan.md`](./docs/implementation-plan.md) for the design and the step-by-step plan this was executed from.

## What this demonstrates

- **One system, two stacks** — identical corpus, chunking, embedder, generation model, and prompt; the *only* variable is the platform (Python vs n8n) and its vector store (Chroma vs pgvector).
- **One eval harness, both backends** — a single runner hits either backend through a shared JSON contract and scores retrieval, faithfulness, answer relevance, refusal accuracy, latency, and cost.
- **Failure-mode thinking** — the gold set includes 8 *not-in-corpus* questions; a good RAG must **refuse**, not hallucinate. This is what separates "I built RAG" from "I think about how RAG fails."
- **Citations everywhere** — both backends must cite the `doc_id` of every fact, which is what makes faithfulness measurable.

---

## Architecture

Everything except the platform is held constant, so the comparison isolates the platform itself:

| Held **constant** (both backends) | The **variable** |
|---|---|
| Corpus + chunking (Python chunks once → `data/chunks.jsonl`) | Orchestration: **FastAPI/Python** vs **n8n** |
| Embedder: **HF Inference `all-MiniLM-L6-v2`** (384-d, cosine) | Vector store: **Chroma (local)** vs **pgvector (Postgres)** |
| Generation: **Claude Sonnet 4.6**, identical citation prompt | Dev speed, control, observability, maintainability |
| Gold set, judge model (Sonnet 4.6), all metrics | |

### Code path (Python)
```
corpus/*.md → chunk.py → embeddings.py (HF Inference) → Chroma
POST /query : embed(question) → Chroma top-k → cited prompt → Claude → parse → contract
```

### n8n path (two workflows on a live instance)
```
rag-ingest : Webhook → Reset Table → Fan Out chunks → PGVector Insert (HF embeddings) → Respond
rag-query  : Webhook → PGVector Load (HF embeddings, topK) → Build Claude Request (Code)
             → HTTP Request → Claude → Parse (Code) → Respond
```
The Python ingester POSTs the **same pre-chunked corpus** to the n8n ingest webhook, so both stores hold identical chunks without the laptop needing direct access to the cloud database. Both workflows are versioned in [`n8n/`](./n8n) as SDK `.js` source **and** importable `.json`.

### Shared response contract
Both backends answer the same shape, so the harness is backend-agnostic:
```json
{
  "answer": "Approved refunds settle in 5–7 business days [refund-policy].",
  "citations": ["refund-policy"],
  "retrieved": [{"doc_id": "refund-policy", "chunk_id": "refund-policy#0", "score": 0.83, "text": "..."}],
  "usage": {"input_tokens": 806, "output_tokens": 40, "model": "claude-sonnet-4-6"},
  "latency_ms": 1875
}
```
`retrieved[].doc_id` is what makes **recall@k** measurable identically on both sides.

---

## Eval methodology

`evals/gold.jsonl` holds **44** question/answer items — **36 answerable** (each tagged with the source `doc_id`s that *should* be retrieved) and **8 adversarial not-in-corpus** questions (e.g. gift-card policy, loyalty points, SMS alerts) whose correct behavior is a refusal.

`evals/run_evals.py --target {code|n8n|both}` scores:

| Metric | How it's computed |
|---|---|
| **Retrieval (recall@k / hit-rate)** | did any gold `doc_id` appear in the retrieved chunks? (answerable items only) |
| **Faithfulness (groundedness)** | LLM-as-judge (Sonnet 4.6): is every claim in the answer supported by the retrieved context? |
| **Answer relevance** | LLM-as-judge: does the answer address the question, judged against the reference answer? |
| **Refusal accuracy** | for adversarial items, did the backend correctly decline instead of inventing an answer? |
| **Latency / tokens / cost** | per-query wall-clock + `usage` × a per-model pricing table |

The judge prompts return structured JSON verdicts and live in `evals/judge.py`. Output is a console table **and** [`evals/results.md`](./evals/results.md).

---

## Results

Scored over all 44 gold items (36 answerable + 8 not-in-corpus), generated and judged with Claude Sonnet 4.6 (regenerate with `python -m evals.run_evals --target both` → [`evals/results.md`](./evals/results.md)):

| Metric | code | n8n |
|---|---|---|
| recall@k | 100% | 100% |
| faithfulness | 100% | 100% |
| answer relevance | 100% | 100% |
| refusal accuracy | 98% | 95% |
| avg latency (ms) | 3400 | 5678 |
| avg cost / query ($) | 0.0049 | 0.0043 |
| total cost, 44 q ($) | 0.216 | 0.189 |

**Reading the numbers.** On *answerable* questions the two backends are functionally identical — both retrieve the gold document every time and produce fully grounded, on-target answers. With a small corpus and a strong model that's an expected ceiling; the value is that the harness **confirms** the parity instead of assuming it. The interesting signal is elsewhere:

- **Refusal accuracy is where the test bites** — code 98% (43/44), n8n 95% (42/44). A couple of edge items slipped through, which is precisely why the not-in-corpus suite exists. A RAG that scored 100% on the answerable set but was never tested for refusal would look perfect and quietly hallucinate in production.
- **Latency** — code ~3.4 s (local, server-measured) vs n8n ~5.7 s. These aren't strictly apples-to-apples: the n8n figure is wall-clock from the laptop and **includes the round-trip to the cloud instance**, whereas the code figure is server-side compute on the same machine. That gap *is* the real-world difference between a local container and a hosted webhook.
- **Cost** is a wash (~$0.004–0.005/query, same model). n8n's slight edge comes from marginally smaller retrieved context after its loader's re-chunking.

**Retrieval parity.** A diagnostic (`evals/parity_check.py`) compares the top-1 retrieved document for a set of probe queries across both backends: **6/8 agreement**. The two disagreements are on genuinely ambiguous queries (e.g. "late fee after net-30," which several documents discuss). The residual divergence comes from n8n's vector-store data loader applying its **own light re-chunking** during ingest, so the stored chunks aren't byte-identical to Python's — a useful reminder that "the same RAG, two ways" is never *exactly* the same. Document-level recall is unaffected.

---

## When you'd choose each

This is the part that matters. Both stacks produce a working, citing, refusing RAG — the difference is everything *around* the model. Opinions below are from actually building and debugging both.

**Development speed.** n8n gets you a *visible* first version fastest — drag nodes, wire a webhook, done. But getting it *right* was slower than code: credentials can't be attached to HTTP Request nodes via the API (a manual UI step), logic inside Code nodes is fiddly JavaScript-in-a-string with escaping hazards, and a subtle `onError: continueRegularOutput` gotcha (a failed node passing its *error* downstream as data) cost a debugging cycle. The Python side, built test-first, had 24 unit tests catching regressions before anything ran. **Verdict: code for logic you'll iterate on; n8n for wiring you'll rarely touch.**

**Flexibility & control.** Python gives total control over chunking, ranking, the prompt, and parsing. n8n's vector-store loader re-chunks on its own terms (the source of the parity gap above) and you're bound by each node's semantics. **Verdict: code when precision matters; n8n when the built-in nodes already do what you need.**

**Cost.** Identical model and embedder → identical per-query LLM/embedding cost (see the table). The real difference is operational: n8n is a hosted runtime you keep alive; the Python service is a container you deploy. Neither adds token cost over the other. **Verdict: a wash on tokens; n8n trades infra-you-run for a platform-you-maintain.**

**Observability.** n8n's execution viewer was genuinely excellent — both production bugs in this project (an `undefined` payload and an HF auth failure) were diagnosed directly from per-node execution data, with zero logging code. Python gives you nothing until you build it. **Verdict: n8n wins out-of-the-box; code wins when you want structured, queryable logs on your terms.**

**Maintainability.** Python is versioned, unit-tested, and reviewable as ordinary code. n8n's logic lives partly in Code-node JS strings that aren't unit-tested and diff awkwardly; the workflow JSON is versioned here, but credentials are environment-bound and must be re-attached per instance. **Verdict: code for long-lived systems an engineering team owns; n8n for pipelines owned by ops/non-engineers who value the visual canvas.**

**Bottom line.** Choose **n8n** when the value is connecting services and giving non-engineers an observable, visual pipeline. Choose **code** when the value is custom logic you'll test and evolve. For RAG specifically, n8n reaches a working pipeline fast, but the retrieval and prompt precision that actually move the eval scores are easier to control — and to *verify* — in code.

---

## Quickstart

```bash
python -m pip install -r requirements.txt
cp .env.example .env        # then fill ANTHROPIC_API_KEY and HF_API_TOKEN
```

```bash
# 1. Build the Chroma store and push identical chunks to the n8n pgvector store
python -m src.ingest

# 2. Serve the Python backend
python -m uvicorn src.api:app --port 8000

# 3. Query either backend (same contract)
curl -X POST http://127.0.0.1:8000/query -H "content-type: application/json" \
     -d '{"question": "How long do refunds take?", "k": 5}'

# 4. Score both backends → writes evals/results.md
python -m evals.run_evals --target both

# 5. (diagnostic) retrieval parity between backends
python -m evals.parity_check

# tests
python -m pytest -q
```

`.env` keys: `ANTHROPIC_API_KEY`, `HF_API_TOKEN`, `EMBEDDING_MODEL`, `GEN_MODEL`, `JUDGE_MODEL`, `N8N_QUERY_WEBHOOK_URL`, `N8N_INGEST_WEBHOOK_URL`. No secrets are committed.

---

## Repo layout

```
.
  corpus/            # 20 synthetic Northwind billing docs
  src/               # chunk, embeddings, store, ingest, retrieve, generate, api
  n8n/               # rag-ingest + rag-query workflows (.js source + .json export)
  evals/             # gold.jsonl, metrics, judge, client, run_evals, parity_check, results.md
  tests/             # 24 unit tests
  docs/              # design-spec.md + implementation-plan.md
  data/              # chunks.jsonl + chroma/ (gitignored)
  requirements.txt  .env.example  README.md
```

---

## Limitations & next steps

- **Rerank is off by default.** A Cohere reranker on one side only would break embedder parity; it's a documented stretch, not part of the core comparison.
- **HF Inference cold-starts.** The serverless embedder can return 503 while a model loads; the Python embedder retries with backoff.
- **Synthetic corpus.** Facts are internally consistent but small (20 docs / 40 chunks) — enough to exercise the harness, not a stress test of scale.
- **n8n loader re-chunking.** As noted, n8n's data loader doesn't preserve Python's exact chunk boundaries, which slightly lowers retrieval parity.
- **Single-judge bias.** Faithfulness/relevance use one judge model (Sonnet 4.6). A multi-judge or human-spot-check pass would harden the scores.
