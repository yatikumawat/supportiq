"""Deep Learning: a TextCNN (Kim, 2014) in PyTorch trained from scratch on tickets."""
from __future__ import annotations

import json
import logging
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from supportiq import config
from supportiq.data.preprocess import clean_text, split_data
from supportiq.ml.train import load_or_create_data

log = logging.getLogger(__name__)
MODEL_PATH = config.ARTIFACTS_DIR / "textcnn.pt"
METRICS_PATH = config.ARTIFACTS_DIR / "textcnn_metrics.json"
PAD, UNK = 0, 1
MAX_LEN = 40


def set_seed(seed: int = config.SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_vocab(texts, min_freq: int = 2) -> dict[str, int]:
    counts = Counter(tok for t in texts for tok in t.split())
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for tok, c in counts.most_common():
        if c >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int], max_len: int = MAX_LEN) -> list[int]:
    ids = [vocab.get(tok, UNK) for tok in text.split()][:max_len]
    return ids + [PAD] * (max_len - len(ids))


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, emb_dim: int = 64, num_filters: int = 64,
                 kernel_sizes=(2, 3, 4), dropout: float = 0.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, L]
        e = self.embedding(x).transpose(1, 2)  # [B, E, L]
        pooled = [torch.relu(conv(e)).max(dim=2).values for conv in self.convs]
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))


def _tensors(df, vocab, label2id):
    X = torch.tensor([encode(t, vocab) for t in df["clean"]], dtype=torch.long)
    y = torch.tensor([label2id[c] for c in df["category"]], dtype=torch.long)
    return X, y


def _evaluate(model, loader, loss_fn):
    model.eval()
    losses, preds, ys = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            out = model(xb)
            losses.append(loss_fn(out, yb).item() * len(yb))
            preds.extend(out.argmax(1).tolist())
            ys.extend(yb.tolist())
    return sum(losses) / len(ys), np.array(ys), np.array(preds)


def run(epochs: int = 20, batch_size: int = 64, lr: float = 2e-3, patience: int = 3,
        save: bool = True) -> dict:
    set_seed()
    config.ensure_dirs()
    train_df, test_df = split_data(load_or_create_data())
    train_df, val_df = train_test_split(train_df, test_size=0.15, stratify=train_df["category"],
                                        random_state=config.SEED)
    labels = sorted(config.CATEGORIES)
    label2id = {c: i for i, c in enumerate(labels)}
    vocab = build_vocab(train_df["clean"])

    tr = DataLoader(TensorDataset(*_tensors(train_df, vocab, label2id)), batch_size=batch_size, shuffle=True)
    va = DataLoader(TensorDataset(*_tensors(val_df, vocab, label2id)), batch_size=256)
    te = DataLoader(TensorDataset(*_tensors(test_df, vocab, label2id)), batch_size=256)

    model = TextCNN(len(vocab), len(labels))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in tr:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        val_loss, yv, pv = _evaluate(model, va, loss_fn)
        row = {"epoch": epoch, "train_loss": round(total / len(train_df), 4),
               "val_loss": round(val_loss, 4), "val_acc": round(accuracy_score(yv, pv), 4)}
        history.append(row)
        log.info("epoch %02d  train_loss=%.4f  val_loss=%.4f  val_acc=%.4f", epoch,
                 row["train_loss"], row["val_loss"], row["val_acc"])
        if val_loss < best_val - 1e-4:  # early stopping on validation loss
            best_val, best_state, bad = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                log.info("early stopping at epoch %d", epoch)
                break

    model.load_state_dict(best_state)
    _, yt, pt = _evaluate(model, te, loss_fn)
    metrics = {"test_accuracy": round(accuracy_score(yt, pt), 4),
               "test_macro_f1": round(f1_score(yt, pt, average="macro"), 4),
               "epochs_run": len(history), "history": history,
               "n_params": sum(p.numel() for p in model.parameters())}
    log.info("TEST accuracy=%.4f macro-F1=%.4f", metrics["test_accuracy"], metrics["test_macro_f1"])
    if save:
        torch.save({"state_dict": model.state_dict(), "vocab": vocab, "labels": labels}, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


class DeepClassifier:
    """Inference wrapper for the saved TextCNN."""

    name = "pytorch_textcnn"

    def __init__(self, path=MODEL_PATH):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.vocab, self.classes = ckpt["vocab"], ckpt["labels"]
        self.model = TextCNN(len(self.vocab), len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def predict(self, text: str) -> tuple[str, float, dict[str, float]]:
        x = torch.tensor([encode(clean_text(text), self.vocab)], dtype=torch.long)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0].numpy()
        idx = int(probs.argmax())
        return self.classes[idx], float(probs[idx]), {c: round(float(p), 4) for c, p in zip(self.classes, probs)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
