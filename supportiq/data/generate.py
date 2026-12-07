"""Synthetic customer-support ticket generator.

Real ticket data is private, so we synthesise realistic tickets from templates with
random slot values, typos, shared "noise" phrases and ~3% label noise. Swap this out
for a real CSV (columns: text, category) and the rest of the pipeline still works.
"""
from __future__ import annotations

import random

import pandas as pd

from supportiq.config import CATEGORIES, SEED

PRODUCTS = ["wireless earbuds", "smart watch", "laptop stand", "air fryer", "phone case",
            "yoga mat", "bluetooth speaker", "desk lamp", "backpack", "keyboard"]

TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "I was charged twice for my {product} order, please fix the invoice",
        "There is an unknown charge of Rs {amount} on my credit card statement",
        "My subscription renewed but I wanted to cancel it last month",
        "The invoice for order {order} shows the wrong GST amount",
        "Payment was deducted from my bank but the order was not placed",
        "Can you send me a copy of the invoice for my last payment",
        "Why did my monthly plan price go up to Rs {amount}",
        "My coupon code was not applied at checkout and I paid full price",
    ],
    "technical_issue": [
        "The app crashes every time I open the {product} settings page",
        "I cannot connect my {product} to bluetooth, it keeps disconnecting",
        "Error 500 appears when I try to upload a photo on the website",
        "The {product} stopped working after the latest firmware update",
        "Website is very slow and the checkout page keeps freezing",
        "Notifications are not showing up on my phone after updating the app",
        "The device will not turn on even after charging for {days} hours",
        "Search feature returns blank results on the mobile app",
    ],
    "account_access": [
        "I forgot my password and the reset email never arrives",
        "My account is locked after too many login attempts",
        "I want to change the email address linked to my account",
        "Two factor authentication code is not working for me",
        "Someone else logged into my account, I need to secure it",
        "How do I delete my account and personal data permanently",
        "I cannot sign in with Google, it says account not found",
        "Please update the phone number on my profile",
    ],
    "shipping_delivery": [
        "My order {order} has not arrived after {days} days",
        "The tracking page says delivered but I never received the {product}",
        "Can I change the delivery address for order {order}",
        "The courier keeps rescheduling my delivery",
        "I received the wrong item instead of the {product} I ordered",
        "My package arrived damaged, the box was torn open",
        "What is the estimated delivery time to Jaipur for express shipping",
        "Tracking number has not updated for {days} days",
    ],
    "refund_return": [
        "I want to return the {product} and get my money back",
        "Refund for order {order} has not been credited yet",
        "How do I start a return, the {product} is defective",
        "I was promised a refund {days} days ago but nothing came",
        "Can I exchange the {product} for a different colour",
        "Please cancel order {order} and refund me",
        "The return pickup was never scheduled, please help",
        "Is the {product} eligible for replacement under warranty",
    ],
    "product_inquiry": [
        "Does the {product} come with a warranty and what does it cover",
        "Is the {product} compatible with both iOS and Android phones",
        "When will the {product} be back in stock",
        "What is the difference between the standard and pro version",
        "Do you offer bulk discounts on the {product} for businesses",
        "Can you tell me the battery life of the {product}",
        "Is there a user manual available for the {product}",
        "Does this {product} support fast charging",
    ],
}

OPENERS = ["", "", "Hi, ", "Hello team, ", "Hey, ", "Good morning, ", "Urgent: "]
CLOSERS = ["", "", " Please help.", " Thanks in advance.", " This is very frustrating.",
           " I have been waiting for a long time.", " Kindly respond asap."]


def _typo(text: str, rng: random.Random, p: float = 0.04) -> str:
    chars = list(text)
    for i in range(1, len(chars) - 1):
        if chars[i].isalpha() and rng.random() < p:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]  # swap adjacent letters
    return "".join(chars)


def generate_tickets(n: int = 3000, label_noise: float = 0.03, seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = rng.choice(CATEGORIES)
        body = rng.choice(TEMPLATES[label]).format(
            product=rng.choice(PRODUCTS),
            amount=rng.choice([299, 499, 999, 1499, 2499]),
            order=f"#{rng.randint(10000, 99999)}",
            days=rng.randint(2, 15),
        )
        text = rng.choice(OPENERS) + body + rng.choice(CLOSERS)
        if rng.random() < 0.35:
            text = _typo(text, rng)
        if rng.random() < label_noise:  # simulate annotator mistakes
            label = rng.choice([c for c in CATEGORIES if c != label])
        rows.append({"ticket_id": i + 1, "text": text, "category": label})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from supportiq import db

    df = generate_tickets()
    db.init_db()
    db.insert_tickets(df)
    print(f"Inserted {len(df)} tickets into SQLite. Class balance:\n{df.category.value_counts()}")
