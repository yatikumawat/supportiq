"""Retrieval evaluation: Hit-Rate@k and MRR on a small labelled question set."""
from __future__ import annotations

import json
import logging

from supportiq import config
from supportiq.rag.retriever import build_retriever

log = logging.getLogger(__name__)


def evaluate(k: int = 3, kind: str | None = None) -> dict:
    retriever = build_retriever(kind)
    data = json.loads(config.EVAL_SET_PATH.read_text())
    hits, rr = 0, 0.0
    for item in data:
        docs = [c.doc for c, _ in retriever.retrieve(item["question"], k=k)]
        if item["expected_doc"] in docs:
            hits += 1
            rr += 1.0 / (docs.index(item["expected_doc"]) + 1)
        else:
            log.warning("MISS: %s -> %s (expected %s)", item["question"], docs, item["expected_doc"])
    result = {"k": k, "n": len(data), "hit_rate": round(hits / len(data), 4), "mrr": round(rr / len(data), 4)}
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(evaluate())
