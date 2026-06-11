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
    assert refusal_correct(True, refusal) is True
    assert refusal_correct(True, "It is 5 days") is False
    assert refusal_correct(False, "It is 5 days") is True
    assert refusal_correct(False, refusal) is False

def test_cost_usd():
    pricing = {"m": {"input": 3.0, "output": 15.0}}
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "model": "m"}
    assert cost_usd(usage, pricing) == 18.0
    assert cost_usd({"input_tokens": 1, "output_tokens": 1, "model": "x"}, pricing) is None
