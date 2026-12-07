"""Text cleaning and train/test splitting."""
from __future__ import annotations

import re

import pandas as pd
from sklearn.model_selection import train_test_split

from supportiq.config import SEED

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
ORDER_RE = re.compile(r"#\d+")
NUM_RE = re.compile(r"\b\d+\b")
NON_ALNUM_RE = re.compile(r"[^a-z\s_]")
WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, mask URLs/emails/order ids/numbers, strip punctuation."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = URL_RE.sub(" url ", t)
    t = EMAIL_RE.sub(" email ", t)
    t = ORDER_RE.sub(" orderid ", t)
    t = NUM_RE.sub(" num ", t)
    t = NON_ALNUM_RE.sub(" ", t)
    return WS_RE.sub(" ", t).strip()


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop empty/duplicate rows and add a `clean` column."""
    df = df.dropna(subset=["text", "category"]).copy()
    df["clean"] = df["text"].map(clean_text)
    df = df[df["clean"].str.len() > 0].drop_duplicates(subset=["clean", "category"])
    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    return train_test_split(df, test_size=test_size, stratify=df["category"], random_state=seed)
