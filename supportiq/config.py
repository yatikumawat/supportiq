"""Central configuration. Every path/setting can be overridden with an env var."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = Path(os.getenv("SUPPORTIQ_DB", BASE_DIR / "data" / "supportiq.db"))
ARTIFACTS_DIR = Path(os.getenv("SUPPORTIQ_ARTIFACTS", BASE_DIR / "artifacts"))
KB_DIR = Path(os.getenv("SUPPORTIQ_KB", BASE_DIR / "data" / "kb"))
EVAL_SET_PATH = BASE_DIR / "data" / "rag_eval_set.json"

SEED = 42
CATEGORIES = [
    "billing",
    "technical_issue",
    "account_access",
    "shipping_delivery",
    "refund_return",
    "product_inquiry",
]

# --- RAG / LLM ---------------------------------------------------------------
RETRIEVER = os.getenv("RETRIEVER", "tfidf")  # "tfidf" | "embeddings"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
MIN_RETRIEVAL_SCORE = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.08"))
TOP_K = int(os.getenv("TOP_K", "3"))


def ensure_dirs() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
