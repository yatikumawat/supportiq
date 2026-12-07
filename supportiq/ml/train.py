"""Classical ML: compare several models with cross-validation, tune the best family,
evaluate on a held-out test set and persist the pipeline + metrics + confusion matrix."""
from __future__ import annotations

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from supportiq import config, db
from supportiq.data.generate import generate_tickets
from supportiq.data.preprocess import prepare_dataframe, split_data

log = logging.getLogger(__name__)
MODEL_PATH = config.ARTIFACTS_DIR / "classical_model.joblib"
METRICS_PATH = config.ARTIFACTS_DIR / "classical_metrics.json"


def _pipeline(clf) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", clf),
    ])


def load_or_create_data():
    db.init_db()
    df = db.load_tickets()
    if df.empty:
        log.info("No tickets in DB - generating synthetic data")
        df = generate_tickets()
        db.insert_tickets(df)
    return prepare_dataframe(df)


def run(save: bool = True) -> dict:
    config.ensure_dirs()
    train_df, test_df = split_data(load_or_create_data())
    X_tr, y_tr = train_df["clean"], train_df["category"]
    X_te, y_te = test_df["clean"], test_df["category"]

    # 1) Model comparison with stratified 5-fold CV (macro-F1)
    candidates = {
        "naive_bayes": MultinomialNB(),
        "linear_svc": LinearSVC(),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=config.SEED, n_jobs=-1),
        "logistic_regression": LogisticRegression(max_iter=1000),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    cv_scores = {}
    for name, clf in candidates.items():
        s = cross_val_score(_pipeline(clf), X_tr, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1)
        cv_scores[name] = {"mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4)}
        log.info("CV %-20s macro-F1 = %.4f +/- %.4f", name, s.mean(), s.std())

    # 2) Hyper-parameter tuning (Logistic Regression: gives calibrated probabilities for the API)
    grid = GridSearchCV(
        _pipeline(LogisticRegression(max_iter=1000)),
        {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf__C": [0.5, 1, 5, 10]},
        cv=cv, scoring="f1_macro", n_jobs=-1,
    )
    grid.fit(X_tr, y_tr)
    best = grid.best_estimator_

    # 3) Final evaluation on held-out test set
    preds = best.predict(X_te)
    metrics = {
        "cv_scores": cv_scores,
        "best_params": {k: str(v) for k, v in grid.best_params_.items()},
        "test_accuracy": round(accuracy_score(y_te, preds), 4),
        "test_macro_f1": round(f1_score(y_te, preds, average="macro"), 4),
        "per_class": classification_report(y_te, preds, output_dict=True, zero_division=0),
        "n_train": len(train_df), "n_test": len(test_df),
    }
    log.info("TEST accuracy=%.4f macro-F1=%.4f", metrics["test_accuracy"], metrics["test_macro_f1"])

    if save:
        joblib.dump(best, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2))
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(y_te, preds, xticks_rotation=40, ax=ax, colorbar=False)
        ax.set_title("Classical model - confusion matrix (test set)")
        fig.tight_layout()
        fig.savefig(config.ARTIFACTS_DIR / "classical_confusion_matrix.png", dpi=130)
        plt.close(fig)
    return metrics


class ClassicalClassifier:
    """Inference wrapper around the persisted sklearn pipeline."""

    name = "classical_tfidf_logreg"

    def __init__(self, path=MODEL_PATH):
        self.pipeline = joblib.load(path)
        self.classes = list(self.pipeline.classes_)

    def predict(self, text: str) -> tuple[str, float, dict[str, float]]:
        from supportiq.data.preprocess import clean_text

        probs = self.pipeline.predict_proba([clean_text(text)])[0]
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx]), {c: round(float(p), 4) for c, p in zip(self.classes, probs)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
