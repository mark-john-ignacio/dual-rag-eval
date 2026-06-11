import json
from pathlib import Path
from dataclasses import dataclass, asdict


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


def split_text(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


def chunk_document(path, size: int, overlap: int) -> list[Chunk]:
    path = Path(path)
    doc_id = path.stem
    text = path.read_text(encoding="utf-8")
    return [Chunk(f"{doc_id}#{i}", doc_id, t)
            for i, t in enumerate(split_text(text, size, overlap))]


def chunk_corpus(corpus_dir, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        chunks.extend(chunk_document(path, size, overlap))
    return chunks


def write_chunks(chunks, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")
