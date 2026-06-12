import re

from anthropic import Anthropic

from src import config

SYSTEM_PROMPT = (
    "You are Northwind's billing-operations assistant. Answer ONLY using the "
    "numbered context blocks provided.\n"
    "Rules:\n"
    "- After each fact, cite its source by writing the document's doc_id in square "
    "brackets, for example [refund-policy]. Use the exact value shown after 'doc_id:' "
    "in the block header, not the literal word 'doc_id'.\n"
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
    valid = {r["doc_id"] for r in retrieved}
    cited = set()
    for raw in re.findall(r"\[([^\]]+)\]", answer):
        token = raw.strip()
        if token.lower().startswith("doc_id:"):     # tolerate "[doc_id: x]" form
            token = token.split(":", 1)[1].strip()
        if token in valid:
            cited.add(token)
    return sorted(cited)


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
