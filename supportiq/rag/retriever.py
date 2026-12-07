"""Document chunking + retrieval. TF-IDF by default (zero extra deps, fast, offline);
dense embeddings (sentence-transformers) are an optional drop-in upgrade."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from supportiq import config


@dataclass
class Chunk:
    doc: str      # source document name (file stem)
    section: str  # section heading
    text: str


def load_chunks(kb_dir: Path | None = None, max_words: int = 80, overlap: int = 15) -> list[Chunk]:
    """Split each markdown file by `## ` section; long sections use a sliding word window."""
    kb_dir = Path(kb_dir or config.KB_DIR)
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title = re.search(r"^# (.+)$", raw, re.MULTILINE)
        title = title.group(1).strip() if title else path.stem
        for block in re.split(r"^## ", raw, flags=re.MULTILINE)[1:]:
            heading, _, body = block.partition("\n")
            words = body.split()
            step = max_words - overlap
            for start in range(0, max(len(words), 1), step):
                piece = " ".join(words[start:start + max_words])
                if piece:
                    chunks.append(Chunk(path.stem, heading.strip(), f"{title} - {heading.strip()}: {piece}"))
                if start + max_words >= len(words):
                    break
    return chunks


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def retrieve(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self.vectorizer.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()  # L2-normalised -> cosine similarity
        top = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


class EmbeddingRetriever:
    """Dense retrieval. Requires: pip install sentence-transformers"""

    def __init__(self, chunks: list[Chunk], model_name: str = config.EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.matrix = self.model.encode([c.text for c in chunks], normalize_embeddings=True)

    def retrieve(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.matrix @ q
        top = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


def build_retriever(kind: str | None = None, kb_dir: Path | None = None):
    chunks = load_chunks(kb_dir)
    if not chunks:
        raise FileNotFoundError(f"No markdown knowledge-base files found in {kb_dir or config.KB_DIR}")
    return EmbeddingRetriever(chunks) if (kind or config.RETRIEVER) == "embeddings" else TfidfRetriever(chunks)
