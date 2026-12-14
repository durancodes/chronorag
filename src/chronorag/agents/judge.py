"""Judge agent: scores document support as log-odds of YES vs NO."""

from __future__ import annotations

import math

from chronorag.agents.prompts import (
    JUDGE_DOC_ONLY_TEMPLATE,
    JUDGE_SUFFIX,
    JUDGE_SYSTEM,
    JUDGE_TEMPLATE,
)
from chronorag.llm.base import LLMBackend
from chronorag.scoring.adaptive import _clip
from chronorag.types import Document


def format_document(doc: Document | str, max_chars: int = 1600) -> str:
    if isinstance(doc, str):
        text = doc
    else:
        text = f"Title: {doc.title}\n{doc.text}" if doc.title else doc.text
    return text[:max_chars] + "..." if len(text) > max_chars else text


class JudgeAgent:
    """Agent-2 of MAIN-RAG / ChronoRAG: r(d) = log P(Yes|q,d,a) - log P(No|q,d,a)."""

    def __init__(
        self,
        backend: LLMBackend,
        system_prompt: str = JUDGE_SYSTEM,
        clip_prob: float = 1e-12,
        use_draft: bool = True,
        max_doc_chars: int = 1600,
    ) -> None:
        self.backend = backend
        self.system_prompt = system_prompt
        self.clip_prob = clip_prob
        self.use_draft = use_draft
        self.max_doc_chars = max_doc_chars

    def build_prompt(self, question: str, doc: Document | str, draft: str | None = None) -> str:
        doc_str = format_document(doc, self.max_doc_chars)
        if not self.use_draft or draft is None:
            body = JUDGE_DOC_ONLY_TEMPLATE.format(question=question, document=doc_str)
        else:
            body = JUDGE_TEMPLATE.format(question=question, document=doc_str, draft=draft)
        return body + JUDGE_SUFFIX

    def score(self, question: str, doc: Document | str, draft: str | None = None) -> float:
        prompt = self.build_prompt(question, doc, draft)
        p_yes, p_no = self.backend.predict_binary_prob(prompt, system=self.system_prompt)
        return math.log(_clip(p_yes, self.clip_prob)) - math.log(_clip(p_no, self.clip_prob))
