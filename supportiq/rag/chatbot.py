"""RAG orchestration: retrieve -> guard -> generate."""
from __future__ import annotations

from supportiq import config
from supportiq.rag.generator import get_generator
from supportiq.rag.retriever import build_retriever

FALLBACK = ("I'm sorry, I don't have information on that. I can connect you with a human "
            "support agent if you'd like.")


class RAGChatbot:
    def __init__(self, retriever=None, generator=None):
        self.retriever = retriever or build_retriever()
        self.generator = generator or get_generator()

    def answer(self, question: str, k: int = config.TOP_K) -> dict:
        hits = self.retriever.retrieve(question, k=k)
        best_score = hits[0][1] if hits else 0.0
        sources = [{"doc": c.doc, "section": c.section, "score": round(s, 4), "snippet": c.text[:160]}
                   for c, s in hits]
        if best_score < config.MIN_RETRIEVAL_SCORE:  # out-of-scope guardrail, no LLM call wasted
            return {"answer": FALLBACK, "grounded": False, "mode": self.generator.mode,
                    "confidence": round(best_score, 4), "sources": []}
        answer = self.generator.generate(question, [c.text for c, _ in hits])
        return {"answer": answer, "grounded": True, "mode": self.generator.mode,
                "confidence": round(best_score, 4), "sources": sources}
