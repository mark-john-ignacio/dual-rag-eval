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
