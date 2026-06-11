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
