"""ChronoRAG temporal evaluation on TimeQA (report Table 4.4).

Per question we cache the full (non-abstaining) timeline posterior and the
baseline answers. Conformal calibration is then cross-fitted over K folds:
q_hat is fitted on K-1 folds and applied to the held-out fold, so every
question is evaluated by a calibrator that never saw it.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import asdict
from pathlib import Path

from chronorag.config import ChronoRAGConfig
from chronorag.eval.datasets import load_timeqa
from chronorag.eval.metrics import aurc, best_over_answers, compute_risk_coverage_curve, lenient_accuracy
from chronorag.eval.stats import wilson_score_interval
from chronorag.experiments.common import JsonlCache, pct, progress, write_results
from chronorag.pipeline import ChronoRAGPipeline
from chronorag.temporal.conformal import ConformalTimelineCalibrator
from chronorag.types import Example, TemporalInterval, TimelinePosterior

logger = logging.getLogger(__name__)
BASELINES = ("all", "topk", "mainrag", "gold")


def _correct(pred: str | None, ex: Example) -> bool:
    return bool(pred) and best_over_answers(lenient_accuracy, pred, ex.answers) > 0


def _true_idx(post: TimelinePosterior, ex: Example) -> int | None:
    return next((k for k, c in enumerate(post.candidates) if any(lenient_accuracy(c, a) for a in ex.answers)), None)


def run(
    cfg: ChronoRAGConfig,
    n_folds: int = 2,
    baselines: bool = True,
    risk_delta: float = 0.15,
    pipeline: ChronoRAGPipeline | None = None,
) -> dict:
    ev = cfg.evaluation
    out_dir = Path(ev.output_dir) / cfg.run_name
    examples = load_timeqa(ev.timeqa_path, n_questions=ev.n_questions)
    pipe = pipeline or ChronoRAGPipeline(cfg)
    cache = JsonlCache(out_dir / "timeqa_traces.jsonl")

    records: dict[str, dict] = {}
    for ex in progress(examples, len(examples), "timeqa"):

        def compute(ex=ex) -> dict:
            tr = pipe.run_example(ex, abstain=False)
            rec = {
                "posterior": asdict(tr.posterior),
                "doc_scores": tr.doc_scores,
                "tau": tr.tau,
                "n_observations": len(tr.observations),
                "follow_up_query": tr.follow_up_query,
            }
            if baselines:
                scores = [tr.doc_scores[d.doc_id] for d in ex.documents]
                answers = {}
                for mode in ("all", "topk", "gold"):
                    docs, _ = pipe.select(ex.documents, scores, mode=mode)
                    answers[mode] = pipe.answer(ex.question, docs, ex.ref_time)
                _, draft_scores = pipe.judge_documents(ex.question, ex.documents, use_draft=True)
                docs, _ = pipe.select(ex.documents, draft_scores, mode="mainrag")
                answers["mainrag"] = pipe.answer(ex.question, docs, ex.ref_time)
                rec["baseline_answers"] = answers
            return rec

        records[ex.qid] = cache.get_or_compute(ex.qid, compute)

    posteriors = {qid: TimelinePosterior(**r["posterior"]) for qid, r in records.items()}

    # cross-fitted conformal calibration
    folds = [examples[i::n_folds] for i in range(n_folds)]
    decisions = {}
    q_hats: list[float] = []
    risk_bars: list[float] = []
    for i, held_out in enumerate(folds):
        cal = [ex for j, f in enumerate(folds) if j != i for ex in f]
        calib = ConformalTimelineCalibrator(
            target_coverage=cfg.abstention.conformal_coverage,
            default_qhat=cfg.abstention.default_qhat,
            unresolved_entropy=cfg.abstention.unresolved_entropy,
        )
        q_hats.append(
            calib.calibrate(
                [calib.nonconformity(posteriors[ex.qid], _true_idx(posteriors[ex.qid], ex), ex.ref_time) for ex in cal]
            )
        )
        cal_full = [calib.evaluate_decision(posteriors[ex.qid], ex.ref_time, abstain=False) for ex in cal]
        risk_bars.append(
            calib.calibrate_risk(
                [d.confidence for d in cal_full],
                [_correct(d.answer, ex) for d, ex in zip(cal_full, cal)],
                delta=risk_delta,
            )
        )
        for ex in held_out:
            decisions[ex.qid] = (
                calib.evaluate_decision(posteriors[ex.qid], ex.ref_time, abstain=False),
                calib.evaluate_decision(posteriors[ex.qid], ex.ref_time, abstain=True),
                calib.decide_by_risk(posteriors[ex.qid], ex.ref_time),
            )

    n = len(examples)
    rows: dict[str, dict] = {}

    def row(name: str, answered: list[bool], correct: list[bool], ious: list[float] | None = None) -> None:
        k = sum(answered)
        sel = sum(c for a, c in zip(answered, correct) if a)
        rows[name] = {
            "coverage": k / n,
            "raw_acc": sum(correct) / n,
            "selective_acc": sel / k if k else float("nan"),
            "selective_ci": list(wilson_score_interval(sel, k, ev.confidence_level)) if k else [float("nan")] * 2,
            "interval_iou": statistics.fmean(ious) if ious else None,
        }

    if baselines:
        for mode in BASELINES:
            row(mode, [True] * n, [_correct(records[ex.qid]["baseline_answers"][mode], ex) for ex in examples])

    full = [decisions[ex.qid][0] for ex in examples]
    conf = [decisions[ex.qid][1] for ex in examples]
    full_correct = [_correct(d.answer, ex) for d, ex in zip(full, examples)]

    def ious(ds) -> list[float]:
        return [
            d.validity_interval.iou(ex.gold_interval)
            for d, ex in zip(ds, examples)
            if not d.abstained and d.validity_interval and ex.gold_interval
        ]

    row("chronorag_full", [True] * n, full_correct, ious(full))
    row("chronorag_conformal", [not d.abstained for d in conf], full_correct, ious(conf))
    risk = [decisions[ex.qid][2] for ex in examples]
    row("chronorag_risk_control", [not d.abstained for d in risk], full_correct, ious(risk))

    curve = compute_risk_coverage_curve([d.confidence for d in full], full_correct)
    candidate_recall = sum(_true_idx(posteriors[ex.qid], ex) is not None for ex in examples) / n
    results = {
        "run_name": cfg.run_name,
        "model": cfg.llm.model,
        "backend": cfg.llm.backend,
        "n_questions": n,
        "n_folds": n_folds,
        "q_hat_per_fold": q_hats,
        "risk_delta": risk_delta,
        "risk_bar_per_fold": risk_bars,
        "target_coverage": cfg.abstention.conformal_coverage,
        "candidate_recall": candidate_recall,
        "rows": rows,
        "aurc": aurc(curve),
        "risk_coverage": curve,
    }
    write_results(out_dir, "timeqa_results", results, _markdown(results))
    return results


def _markdown(r: dict) -> str:
    lines = [
        f"# ChronoRAG on TimeQA — {r['model']} ({r['backend']}), n={r['n_questions']}",
        f"Conformal target coverage {r['target_coverage']}, q_hat per fold {[round(q, 3) for q in r['q_hat_per_fold']]}, "
        f"candidate recall {pct(r['candidate_recall'])}%, AURC {r['aurc']:.3f}",
        f"Risk control: delta {r['risk_delta']}, confidence bar per fold {[round(b, 3) for b in r['risk_bar_per_fold']]}",
        "",
        "| Method | Coverage (%) | Raw Acc (%) | Selective Acc (%) | 95% CI | Interval IoU* |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in r["rows"].items():
        lo, hi = v["selective_ci"]
        iou = "—" if v["interval_iou"] is None else f"{v['interval_iou']:.3f}"
        lines.append(
            f"| {name} | {pct(v['coverage'])} | {pct(v['raw_acc'])} | {pct(v['selective_acc'])} | [{pct(lo)}, {pct(hi)}] | {iou} |"
        )
    lines.append("")
    lines.append("*IoU is against the interval the question asks about (a proxy; TimeQA has no gold validity span per question).")
    return "\n".join(lines) + "\n"
