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

def test_extract_citations_tolerates_doc_id_prefix():
    answer = "Refunds settle in 5-7 days [doc_id: refund-policy] and [late-fee-dunning]."
    assert extract_citations(answer, RETRIEVED) == ["late-fee-dunning", "refund-policy"]

class _Usage:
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
    assert out["usage"]["model"]
