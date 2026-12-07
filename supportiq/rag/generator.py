"""Answer generation. Uses Claude when ANTHROPIC_API_KEY is set, otherwise falls back to an
extractive answer so the project runs fully offline (great for demos and CI)."""
from __future__ import annotations

import logging
import os
import re

from supportiq import config

SYSTEM_PROMPT = """You are SupportIQ, a polite and concise customer-support assistant.
Answer ONLY using the provided context. If the context does not contain the answer, say you
don't have that information and offer to connect the customer with a human agent.
Keep answers under 120 words, use plain language, and mention the relevant policy steps or
timelines. Never invent policies, prices or timelines."""


def build_user_prompt(question: str, contexts: list[str]) -> str:
    ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    return f"Context:\n{ctx}\n\nCustomer question: {question}\n\nAnswer:"


class ExtractiveGenerator:
    """Pick the context sentences that best overlap with the question."""

    mode = "extractive"

    def generate(self, question: str, contexts: list[str]) -> str:
        q_words = set(re.findall(r"[a-z]+", question.lower()))
        sentences = [s.strip() for c in contexts[:2] for s in re.split(r"(?<=[.!?])\s+", c.split(": ", 1)[-1]) if s.strip()]
        ranked = sorted(sentences, key=lambda s: len(q_words & set(re.findall(r"[a-z]+", s.lower()))), reverse=True)
        return " ".join(ranked[:2]) if ranked else "I could not find that information."


class ClaudeGenerator:
    mode = "claude"

    def __init__(self):
        import anthropic

        self.client = anthropic.Anthropic()

    def generate(self, question: str, contexts: list[str]) -> str:
        resp = self.client.messages.create(
            model=config.LLM_MODEL,
            max_tokens=400,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_prompt(question, contexts)}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()


def get_generator():
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return ClaudeGenerator()
        except Exception:  # noqa: BLE001  - missing package / bad config -> degrade gracefully
            logging.getLogger(__name__).warning("Claude generator unavailable, using extractive fallback")
    return ExtractiveGenerator()
