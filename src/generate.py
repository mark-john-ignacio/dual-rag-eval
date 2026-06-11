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
