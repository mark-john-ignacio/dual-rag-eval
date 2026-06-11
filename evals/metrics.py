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
