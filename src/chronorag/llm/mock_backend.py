"""Deterministic, dependency-free backend for tests and dry runs.

It imitates a judge with lexical overlap and a predictor with a simple
extractive heuristic, so the whole pipeline can run on a laptop without a GPU.
Numbers produced with it are NOT model results.
"""

from __future__ import annotations

import hashlib
import math
import re

from chronorag.llm.base import LLMBackend

_STOP = set(
    "a an the of in on at to for from by with and or is was were are be been what which who whom "
    "whose when where why how did does do that this these those as it its his her their he she they "
    "between before after during until".split()
)
_WORD = re.compile(r"[A-Za-z0-9]+")
_CAP_SPAN = re.compile(r"(?:[A-Z][\w'.-]*)(?:\s+(?:of|the|de|and|for|[A-Z][\w'.-]*))*")


def _content_words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text) if w.lower() not in _STOP and len(w) > 1}


def _field(prompt: str, name: str) -> str:
    m = re.search(rf"{name}:\s*(.*?)(?:\n[A-Z ]+:|\Z)", prompt, re.S)
    return m.group(1).strip() if m else ""


def _noise(text: str, scale: float) -> float:
    h = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    return scale * ((h / 0xFFFFFFFF) - 0.5)


class MockBackend(LLMBackend):
    supports_logprobs = True

    def __init__(self, model: str = "mock", noise: float = 0.5, **_: object) -> None:
        self.model_name = model
        self.noise = noise

    # ---- judge -----------------------------------------------------------
    def predict_binary_prob(self, prompt: str, system: str | None = None) -> tuple[float, float]:
        question = _field(prompt, "QUESTION")
        document = _field(prompt, "DOCUMENT")
        draft = _field(prompt, "DRAFT ANSWER")
        q, d = _content_words(question), _content_words(document)
        overlap = len(q & d) / max(1, len(q))
        logit = 6.0 * (overlap - 0.35)
        if draft and "unanswerable" not in draft.lower():
            logit += 2.0 if draft.lower() in document.lower() else -1.0
        logit += _noise(prompt, self.noise)
        p_yes = 1.0 / (1.0 + math.exp(-logit))
        return p_yes, 1.0 - p_yes

    # ---- predictor -------------------------------------------------------
    def generate(self, prompt: str, system: str | None = None, max_tokens: int | None = None) -> str:
        question = _field(prompt, "QUESTION")
        if "Passage [" in prompt:
            context = prompt.split("QUESTION:")[0]
        else:
            context = _field(prompt, "DOCUMENT")
        q_words = _content_words(question)
        best, best_overlap = None, 0.0
        for sent in re.split(r"(?<=[.!?])\s+", context):
            overlap = len(q_words & _content_words(sent)) / max(1, len(q_words))
            if overlap > best_overlap:
                best, best_overlap = sent, overlap
        if best is None or best_overlap < 0.25:
            return "Unanswerable"
        for span in _CAP_SPAN.findall(best):
            span = span.strip()
            if span and not (_content_words(span) <= q_words) and span.lower() not in {"title", "passage"}:
                return span
        return "Unanswerable"
