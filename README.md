# SupportIQ — AI Customer-Support Platform

![CI](https://github.com/yatikumawat/supportiq/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)

An end-to-end AI/ML project that takes raw support tickets from **data → trained models → deployed API**:

1. **Ticket classifier (classical ML)** — TF-IDF + Logistic Regression, compared against Naive Bayes, Linear SVM and Random Forest with cross-validation and grid-search tuning.
2. **Ticket classifier (deep learning)** — a **TextCNN built in PyTorch** (embeddings → multi-width 1-D convolutions → max-pool → dense) with early stopping.
3. **RAG chatbot (Generative AI)** — chunked knowledge base → retriever → LLM answer with citations, an out-of-scope guardrail, and a retrieval-evaluation harness. Works with **Claude** when an API key is set and falls back to an offline extractive answerer otherwise.
4. **FastAPI service** — `/classify`, `/chat`, `/analytics`, `/health`, with Pydantic validation, SQLite prediction logging and SQL analytics.
5. **Engineering** — pytest suite, ruff linting, Dockerfile, GitHub Actions CI.

```
                 ┌───────────────┐   train   ┌────────────────────────┐
 SQLite tickets ─►  preprocessing ├──────────►  sklearn pipeline (.joblib)│──┐
 (SQL)           └───────────────┘           │  PyTorch TextCNN (.pt)  │──┤
                                             └────────────────────────┘  │   ┌──────────────┐
 Markdown KB ─► chunker ─► TF-IDF / embeddings ─► retriever ─► LLM ───────┼──►   FastAPI     │──► SQLite logs
                                                                          │   └──────────────┘    + /analytics
                                                                          └─────────▲
```

## Results

| Component | Metric | Value |
|---|---|---|
| Classical model (tuned LogReg) | Test accuracy / macro-F1 | **96.8% / 0.969** |
| PyTorch TextCNN | Test accuracy / macro-F1 | **96.8% / 0.968** |
| RAG retrieval (19 labelled questions) | Hit-rate@3 / MRR | **1.00 / 0.97** |

5-fold CV macro-F1 (training set): Naive Bayes 0.960 · Logistic Regression 0.960 · Linear SVC 0.959 · Random Forest 0.952.

> **Honest note:** the ticket data is *synthetic* (template-generated, with typos and 3% label noise) because real support data is private, so these numbers show the pipeline works rather than real-world accuracy. The RAG eval set is small. To use real data, put tickets in the `tickets` SQL table (`text`, `category`) and re-run training — nothing else changes.

![Confusion matrix](docs/confusion_matrix.png)

## Quick start

```bash
git clone https://github.com/<your-username>/supportiq.git && cd supportiq
python -m venv .venv && source .venv/bin/activate
make install            # pip install -r requirements-dev.txt
make train              # generate data -> train classical -> train PyTorch
make eval-rag           # retrieval metrics
make test               # 16 tests
make run                # http://localhost:8000/docs
```

Or with Docker (models are trained during the build): `make docker`

### Enable LLM answers (optional)
```bash
export ANTHROPIC_API_KEY=sk-ant-...   # without it, /chat uses the offline extractive fallback
export RETRIEVER=embeddings           # optional dense retrieval: pip install sentence-transformers
```

### Try the API
```bash
curl -X POST localhost:8000/classify -H 'content-type: application/json' \
  -d '{"text": "I was charged twice for my order", "model": "deep"}'

curl -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question": "How long do credit card refunds take?"}'
```

## Project layout

```
supportiq/
├── data/            generate.py (synthetic tickets), preprocess.py (cleaning, stratified split)
├── ml/train.py      CV model comparison, GridSearchCV, metrics, confusion matrix
├── dl/train.py      PyTorch TextCNN, training loop, early stopping, inference wrapper
├── rag/             retriever.py, generator.py (Claude + fallback), chatbot.py, evaluate.py
├── api/             FastAPI app + Pydantic schemas
├── db.py            SQLite: ticket storage, prediction logs, SQL aggregates
└── config.py        paths & settings (env-overridable)
data/kb/             knowledge-base markdown (swap in your own docs)
tests/               preprocessing, models, RAG, API
```

## Design decisions
- **Compare, then tune** — several model families are cross-validated before tuning; Logistic Regression is served because it gives usable probabilities.
- **Guardrail before LLM** — if the top retrieval score is below a threshold the bot declines and offers a human agent, saving an LLM call and avoiding hallucinated policies.
- **Graceful degradation** — API starts with whichever models exist (503 for missing ones); `/chat` works with no API key.
- **Reproducibility** — fixed seeds, stratified splits, tests run in an isolated temp DB/artifacts dir.

## Ideas to extend
Swap in a real dataset (e.g. a Kaggle customer-support set) · fine-tune DistilBERT with Hugging Face · add FAISS/Chroma · add MLflow tracking · deploy to AWS/GCP · add a Streamlit UI.

## License
MIT
