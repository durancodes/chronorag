"""End-to-end pipelines.

MAIN-RAG mode (three agents):
    predictor drafts an answer per document -> judge scores r(d) = log P(Yes) - log P(No)
    -> adaptive bar tau keeps documents with r(d) > tau -> predictor answers from the kept set.

ChronoRAG mode (five stages):
    1. hypothesis generation (candidate answers)
    2. temporal evidence graph (dated observations, judged doc-only, robust median/MAD filter)
    3. timeline posterior P(answer | t) with change points
    4. acquisition check (least-determined interval)
    5. conformal decision: answer with validity interval, or abstain
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

from chronorag.agents.judge import JudgeAgent
from chronorag.agents.predictor import PredictorAgent
from chronorag.config import ChronoRAGConfig
from chronorag.eval.metrics import lenient_accuracy
from chronorag.llm import build_backend
from chronorag.llm.base import LLMBackend
from chronorag.scoring.adaptive import AdaptiveScorer
from chronorag.temporal.acquisition import find_least_determined_interval, generate_targeted_query
from chronorag.temporal.conformal import ConformalTimelineCalibrator
from chronorag.temporal.evidence import DatedClaimExtractor, TemporalEvidenceGraph
from chronorag.temporal.posterior import TimelinePosteriorEngine
from chronorag.types import (
    CandidateHypothesis,
    DatedObservation,
    Decision,
    Document,
    Example,
    TimelinePosterior,
)

logger = logging.getLogger(__name__)

CONTEXT_MODES = ("all", "topk", "mainrag", "robust", "gold")


@dataclass
class JudgedQuestion:
    """Per-question record of the MAIN-RAG agents' outputs (cached by experiments)."""

    qid: str
    drafts: list[str]
    scores: list[float]
    doc_ids: list[str]
    roles: list[str] = field(default_factory=list)


@dataclass
class ChronoRAGTrace:
    decision: Decision
    posterior: TimelinePosterior
    observations: list[DatedObservation]
    doc_scores: dict[str, float]
    tau: float
    follow_up_query: str | None = None


class ChronoRAGPipeline:
    def __init__(self, config: ChronoRAGConfig | None = None, backend: LLMBackend | None = None) -> None:
        self.config = config or ChronoRAGConfig()
        cfg = self.config
        self.backend = backend or build_backend(cfg.llm)
        self.judge = JudgeAgent(
            self.backend,
            clip_prob=cfg.scoring.clip_prob,
            use_draft=cfg.agents.judge_use_draft,
            max_doc_chars=cfg.agents.max_doc_chars,
        )
        self.doc_only_judge = JudgeAgent(
            self.backend, clip_prob=cfg.scoring.clip_prob, use_draft=False, max_doc_chars=cfg.agents.max_doc_chars
        )
        self.predictor = PredictorAgent(
            self.backend,
            abstain_phrase=cfg.agents.abstain_phrase,
            max_doc_chars=cfg.agents.max_doc_chars,
            draft_max_tokens=cfg.agents.predictor_max_tokens,
            final_max_tokens=cfg.agents.final_max_tokens,
        )
        self.scorer = AdaptiveScorer(cfg.scoring)
        self.claim_extractor = DatedClaimExtractor(self.backend)
        self.posterior_engine = TimelinePosteriorEngine(
            grid_resolution=cfg.temporal.time_grid_resolution,
            decay_half_life_years=cfg.temporal.half_life_years,
        )
        self.calibrator = ConformalTimelineCalibrator(
            target_coverage=cfg.abstention.conformal_coverage,
            default_qhat=cfg.abstention.default_qhat,
            unresolved_entropy=cfg.abstention.unresolved_entropy,
        )

    # ------------------------------------------------------------------ MAIN-RAG
    def judge_documents(
        self, question: str, documents: Sequence[Document], use_draft: bool | None = None
    ) -> tuple[list[str], list[float]]:
        use_draft = self.config.agents.judge_use_draft if use_draft is None else use_draft
        drafts: list[str] = []
        scores: list[float] = []
        for doc in documents:
            draft = self.predictor.draft(question, doc) if use_draft else ""
            judge = self.judge if use_draft else self.doc_only_judge
            drafts.append(draft)
            scores.append(judge.score(question, doc, draft or None))
        return drafts, scores

    def select(
        self,
        documents: Sequence[Document],
        scores: Sequence[float],
        mode: str = "mainrag",
        alpha: float | None = None,
        top_k: int | None = None,
    ) -> tuple[list[Document], float | None]:
        """Pick the context for the final answer. Returns (docs in score order, tau)."""
        order = sorted(range(len(documents)), key=lambda i: -scores[i])
        if mode == "all":
            return list(documents), None
        if mode == "gold":
            return [d for d in documents if d.metadata.get("is_gold")], None
        if mode == "topk":
            k = top_k or self.config.evaluation.top_k
            return [documents[i] for i in order[:k]], None
        if mode in ("mainrag", "robust"):
            stat = "mean_std" if mode == "mainrag" else "median_mad"
            mask, tau = self.scorer.decide(scores, alpha=alpha, statistic=stat)
            return [documents[i] for i in order if mask[i]], tau
        raise ValueError(f"Unknown context mode {mode!r}; choose from {CONTEXT_MODES}")

    def answer(self, question: str, documents: Sequence[Document], ref_time: float | None = None) -> str:
        return self.predictor.synthesize(question, documents, ref_time)

    def run_mainrag(
        self,
        question: str,
        documents: Sequence[Document],
        mode: str = "mainrag",
        alpha: float | None = None,
    ) -> dict:
        drafts, scores = self.judge_documents(question, documents)
        kept, tau = self.select(documents, scores, mode=mode, alpha=alpha)
        return {
            "answer": self.answer(question, kept),
            "tau": tau,
            "kept_doc_ids": [d.doc_id for d in kept],
            "scores": dict(zip([d.doc_id for d in documents], scores)),
            "drafts": dict(zip([d.doc_id for d in documents], drafts)),
        }

    # ------------------------------------------------------------------ ChronoRAG
    def generate_hypotheses(self, question: str, documents: Sequence[Document]) -> list[CandidateHypothesis]:
        drafts: list[str] = []
        for doc in documents[: self.config.agents.n_hypothesis_drafts]:
            d = self.predictor.draft(question, doc)
            if not self.predictor.is_abstain(d) and all(lenient_accuracy(d, x) == 0 for x in drafts):
                drafts.append(d)
        return [CandidateHypothesis(answer=d, candidate_id=f"c_{i}") for i, d in enumerate(drafts or ["Unknown"])]

    def build_evidence(
        self, question: str, documents: Sequence[Document]
    ) -> tuple[TemporalEvidenceGraph, list[DatedObservation], dict[str, float], float]:
        """Judge each document doc-only, filter with the robust bar, return kept observations."""
        graph = TemporalEvidenceGraph(scorer=self.scorer)
        doc_scores: dict[str, float] = {}
        for doc in documents:
            r = self.doc_only_judge.score(question, doc)
            doc_scores[doc.doc_id] = r
            for obs in self.claim_extractor.extract_all(doc):
                obs.judge_score = r
                graph.add_observation(obs)
        ids = list(doc_scores)
        kept_ids, tau = self.scorer.filter_documents(
            ids, [doc_scores[i] for i in ids], statistic="median_mad"
        )
        kept = set(kept_ids)
        floor = self.config.temporal.evidence_floor
        observations = []
        for obs in graph.observations:
            if obs.doc_id in kept:
                # evidence strength relative to the bar; kept documents always count positively
                obs.judge_score = max(floor, (doc_scores[obs.doc_id] - tau) + floor)
                observations.append(obs)
        return graph, observations, doc_scores, tau

    def run(
        self,
        question: str,
        documents: Sequence[Document],
        candidate_hypotheses: Sequence[CandidateHypothesis | str] | None = None,
        ref_time: float | None = None,
        abstain: bool | None = None,
    ) -> ChronoRAGTrace:
        abstain = self.config.abstention.enabled if abstain is None else abstain
        if candidate_hypotheses:
            candidates = [
                c if isinstance(c, CandidateHypothesis) else CandidateHypothesis(answer=c, candidate_id=f"c_{i}")
                for i, c in enumerate(candidate_hypotheses)
            ]
        else:
            candidates = self.generate_hypotheses(question, documents)

        graph, observations, doc_scores, tau = self.build_evidence(question, documents)
        posterior = self.posterior_engine.compute_posterior(
            candidates,
            observations,
            time_span=graph.time_span(),
            include_times=[ref_time] if ref_time is not None else [],
        )
        least = find_least_determined_interval(posterior)
        decision = self.calibrator.evaluate_decision(posterior, ref_time=ref_time, abstain=abstain)
        decision.kept_doc_ids = sorted({o.doc_id for o in observations})
        decision.tau_threshold = tau
        if least is not None and least not in decision.unresolved_intervals:
            decision.unresolved_intervals.append(least)
        return ChronoRAGTrace(
            decision=decision,
            posterior=posterior,
            observations=observations,
            doc_scores=doc_scores,
            tau=tau,
            follow_up_query=generate_targeted_query(question, least) if least else None,
        )

    def run_example(self, ex: Example, abstain: bool | None = None) -> ChronoRAGTrace:
        return self.run(ex.question, ex.documents, ex.candidate_hypotheses or None, ex.ref_time, abstain)

    def calibrate(self, traces: Sequence[ChronoRAGTrace], examples: Sequence[Example]) -> float:
        """Fit q_hat from posteriors on a held-out calibration split."""
        scores = []
        for tr, ex in zip(traces, examples):
            idx = next(
                (k for k, c in enumerate(tr.posterior.candidates) if any(lenient_accuracy(c, a) for a in ex.answers)),
                None,
            )
            scores.append(ConformalTimelineCalibrator.nonconformity(tr.posterior, idx, ex.ref_time))
        return self.calibrator.calibrate(scores)
