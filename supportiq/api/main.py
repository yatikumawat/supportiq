"""FastAPI service exposing the classifiers and the RAG chatbot.

Run:  uvicorn supportiq.api.main:app --reload     ->  http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from supportiq import db
from supportiq.api.schemas import ChatRequest, ChatResponse, ClassifyRequest, ClassifyResponse
from supportiq.dl import train as dl_train
from supportiq.ml import train as ml_train
from supportiq.rag.chatbot import RAGChatbot

log = logging.getLogger("supportiq.api")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    # Load whatever is available; endpoints return 503 for anything missing instead of crashing.
    for key, path, cls in (("classical", ml_train.MODEL_PATH, ml_train.ClassicalClassifier),
                           ("deep", dl_train.MODEL_PATH, dl_train.DeepClassifier)):
        try:
            if path.exists():
                state[key] = cls(path)
            else:
                log.warning("%s model not found at %s - run training first", key, path)
        except Exception:
            log.exception("failed to load %s model", key)
    try:
        state["rag"] = RAGChatbot()
    except Exception:
        log.exception("failed to initialise RAG chatbot")
    yield
    state.clear()


app = FastAPI(title="SupportIQ", version="1.0.0",
              description="AI customer-support platform: ticket classification (ML + DL) and a RAG chatbot.",
              lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": sorted(state.keys())}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    clf = state.get(req.model)
    if clf is None:
        raise HTTPException(503, f"'{req.model}' model is not loaded. Train it first (see README).")
    t0 = time.perf_counter()
    label, conf, probs = clf.predict(req.text)
    latency = (time.perf_counter() - t0) * 1000
    db.log_prediction("/classify", clf.name, req.text, label, conf, latency)
    return ClassifyResponse(category=label, confidence=round(conf, 4), probabilities=probs,
                            model=clf.name, latency_ms=round(latency, 2))


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    bot = state.get("rag")
    if bot is None:
        raise HTTPException(503, "RAG chatbot is not available. Check the knowledge base directory.")
    t0 = time.perf_counter()
    result = bot.answer(req.question, k=req.top_k)
    category = None
    if "classical" in state:  # route the question to a team as a bonus
        category = state["classical"].predict(req.question)[0]
    latency = (time.perf_counter() - t0) * 1000
    db.log_prediction("/chat", f"rag-{result['mode']}", req.question, result["answer"],
                      result["confidence"], latency)
    return ChatResponse(**result, suggested_category=category, latency_ms=round(latency, 2))


@app.get("/analytics")
def analytics():
    """Usage analytics computed with SQL GROUP BY."""
    return {"usage": db.prediction_stats(), "recent": db.recent_predictions(10)}
