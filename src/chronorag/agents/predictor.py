"""Predictor agent: drafts per-document answers and synthesizes the final answer."""

from __future__ import annotations

from typing import Sequence

from chronorag.agents.judge import format_document
from chronorag.agents.prompts import FINAL_TEMPLATE, PREDICTOR_SYSTEM, PREDICTOR_TEMPLATE
from chronorag.llm.base import LLMBackend
from chronorag.types import Document


def clean_answer(text: str) -> str:
    """Keep the first line and strip common lead-ins such as 'Answer:'."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    for prefix in ("answer:", "final answer:", "a:"):
        if line.lower().startswith(prefix):
            line = line[len(prefix):]
    return line.strip().strip('"').rstrip(".").strip()


class PredictorAgent:
    """Agent-1 (single-document drafter) and Agent-3 (final synthesizer)."""

    def __init__(
        self,
        backend: LLMBackend,
        system_prompt: str = PREDICTOR_SYSTEM,
        abstain_phrase: str = "Unanswerable",
        max_doc_chars: int = 1600,
        draft_max_tokens: int = 32,
        final_max_tokens: int = 48,
    ) -> None:
        self.backend = backend
        self.system_prompt = system_prompt
        self.abstain_phrase = abstain_phrase
        self.max_doc_chars = max_doc_chars
        self.draft_max_tokens = draft_max_tokens
        self.final_max_tokens = final_max_tokens

    def is_abstain(self, answer: str) -> bool:
        return not answer or self.abstain_phrase.lower() in answer.lower()

    def draft(self, question: str, doc: Document | str) -> str:
        prompt = PREDICTOR_TEMPLATE.format(
            question=question, document=format_document(doc, self.max_doc_chars)
        )
        ans = clean_answer(
            self.backend.generate(prompt, system=self.system_prompt, max_tokens=self.draft_max_tokens)
        )
        return ans or self.abstain_phrase

    def synthesize(
        self, question: str, docs: Sequence[Document | str], ref_time: float | None = None
    ) -> str:
        if not docs:
            return self.abstain_phrase
        passages = "\n\n".join(
            f"Passage [{i}]:\n{format_document(d, self.max_doc_chars)}" for i, d in enumerate(docs, 1)
        )
        time_hint = f"\nReference time (year): {int(ref_time)}" if ref_time is not None else ""
        prompt = FINAL_TEMPLATE.format(passages=passages, question=question, time_hint=time_hint)
        ans = clean_answer(
            self.backend.generate(prompt, system=self.system_prompt, max_tokens=self.final_max_tokens)
        )
        return ans or self.abstain_phrase
