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
