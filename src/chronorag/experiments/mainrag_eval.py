"""RQ1-RQ4: reliability of MAIN-RAG's adaptive bar on HotpotQA (report Tables 4.2 and 4.3).

For each question every candidate document gets a draft answer (predictor) and a
judge score r(d). These are cached; thresholds, alpha sweeps and context modes
are then computed from the cache, and final answers are generated per mode.
"""

from __future__ import annotations

import logging
import statistics
from pathlib import Path

from chronorag.config import ChronoRAGConfig
from chronorag.eval.datasets import load_hotpotqa
from chronorag.eval.metrics import auroc, best_over_answers, exact_match_score, f1_score, lenient_accuracy
from chronorag.eval.stats import mcnemar_exact, paired_bootstrap_ci, wilson_score_interval
from chronorag.experiments.common import JsonlCache, pct, progress, write_results
from chronorag.pipeline import ChronoRAGPipeline
from chronorag.types import Example

logger = logging.getLogger(__name__)
GOLD_ROLES = ("gold", "bridge")


def _role_rates(examples: list[Example], judged: dict[str, dict], scorer, alpha: float, statistic: str) -> dict:
    kept = {r: [0, 0] for r in ("gold", "bridge", "hard", "random")}
    n_kept = []
    for ex in examples:
        rec = judged[ex.qid]
        mask, _ = scorer.decide(rec["scores"], alpha=alpha, statistic=statistic)
        n_kept.append(sum(mask))
        for role, k in zip(rec["roles"], mask):
            kept[role][0] += int(k)
            kept[role][1] += 1
            if role == "bridge":  # bridge docs are also gold
                kept["gold"][0] += int(k)
                kept["gold"][1] += 1

    def rate(role: str) -> float:
        k, n = kept[role]
        return k / n if n else float("nan")

    return {
        "gold_kept": rate("gold"),
        "gold_dropped": 1 - rate("gold"),
        "bridge_dropped": 1 - rate("bridge"),
        "hard_kept": rate("hard"),
        "random_kept": rate("random"),
        "avg_docs_kept": statistics.fmean(n_kept),
    }


def run(cfg: ChronoRAGConfig, use_draft: bool = True, pipeline: ChronoRAGPipeline | None = None) -> dict:
    ev = cfg.evaluation
    out_dir = Path(ev.output_dir) / cfg.run_name
    tag = "draft" if use_draft else "nodraft"
    examples = load_hotpotqa(ev.hotpot_path, ev.n_questions, ev.n_distractors, seed=cfg.seed)
    pipe = pipeline or ChronoRAGPipeline(cfg)
    alpha = cfg.scoring.alpha

    # 1. judge every (question, document) pair once
    judge_cache = JsonlCache(out_dir / f"judged_{tag}.jsonl")
    judged: dict[str, dict] = {}
    for ex in progress(examples, len(examples), "judging"):

        def compute(ex=ex) -> dict:
            drafts, scores = pipe.judge_documents(ex.question, ex.documents, use_draft=use_draft)
            return {
                "doc_ids": [d.doc_id for d in ex.documents],
                "roles": [d.metadata["role"] for d in ex.documents],
                "drafts": drafts,
                "scores": scores,
            }

        judged[ex.qid] = judge_cache.get_or_compute(ex.qid, compute)

    # 2. RQ1: scoring quality
    pos = [s for ex in examples for s, r in zip(judged[ex.qid]["scores"], judged[ex.qid]["roles"]) if r in GOLD_ROLES]
    hard = [s for ex in examples for s, r in zip(judged[ex.qid]["scores"], judged[ex.qid]["roles"]) if r == "hard"]
    rand = [s for ex in examples for s, r in zip(judged[ex.qid]["scores"], judged[ex.qid]["roles"]) if r == "random"]
    all_scores = pos + hard + rand
    scoring = {
        "auroc_gold_vs_hard": auroc(pos, hard),
        "auroc_gold_vs_random": auroc(pos, rand),
        "frac_scores_negative": sum(s < 0 for s in all_scores) / max(1, len(all_scores)),
    }

    # 3. RQ2: threshold behaviour + alpha sweep, for both statistics
    retention = {stat: _role_rates(examples, judged, pipe.scorer, alpha, stat) for stat in ("mean_std", "median_mad")}
    sweep = {
        stat: {str(a): _role_rates(examples, judged, pipe.scorer, a, stat) for a in ev.alphas}
        for stat in ("mean_std", "median_mad")
    }

    # 4. RQ3/RQ4: answer accuracy per context mode
    ans_cache = JsonlCache(out_dir / f"answers_{tag}.jsonl")
    modes = ("all", "topk", "mainrag", "robust", "gold")
    correct: dict[str, list[bool]] = {m: [] for m in modes}
    em: dict[str, list[float]] = {m: [] for m in modes}
    f1: dict[str, list[float]] = {m: [] for m in modes}
    for ex in progress(examples, len(examples), "answering"):
        scores = judged[ex.qid]["scores"]
        for mode in modes:
            key = f"{ex.qid}|{mode}|{alpha}"

            def compute(ex=ex, mode=mode, scores=scores) -> dict:
                docs, tau = pipe.select(ex.documents, scores, mode=mode, alpha=alpha)
                return {"answer": pipe.answer(ex.question, docs), "n_docs": len(docs), "tau": tau}

            pred = ans_cache.get_or_compute(key, compute)["answer"]
            correct[mode].append(best_over_answers(lenient_accuracy, pred, ex.answers) > 0)
            em[mode].append(best_over_answers(exact_match_score, pred, ex.answers))
            f1[mode].append(best_over_answers(f1_score, pred, ex.answers))

    n = len(examples)
    accuracy = {}
    for m in modes:
        k = sum(correct[m])
        lo, hi = wilson_score_interval(k, n, ev.confidence_level)
        accuracy[m] = {
            "lenient_acc": k / n,
            "wilson_ci": [lo, hi],
            "em": statistics.fmean(em[m]),
            "f1": statistics.fmean(f1[m]),
        }
    comparisons = {}
    for a_mode, b_mode in (("mainrag", "all"), ("mainrag", "topk"), ("robust", "all"), ("robust", "mainrag")):
        diff, lo, hi = paired_bootstrap_ci(
            [float(x) for x in correct[a_mode]], [float(x) for x in correct[b_mode]], ev.n_bootstrap, seed=cfg.seed
        )
        p, b, c = mcnemar_exact(correct[a_mode], correct[b_mode])
        comparisons[f"{a_mode}_minus_{b_mode}"] = {"diff": diff, "ci": [lo, hi], "mcnemar_p": p, "b": b, "c": c}

    results = {
        "run_name": cfg.run_name,
        "model": cfg.llm.model,
        "backend": cfg.llm.backend,
        "judge_uses_draft": use_draft,
        "n_questions": n,
        "alpha": alpha,
        "scoring": scoring,
        "retention": retention,
        "alpha_sweep": sweep,
        "accuracy": accuracy,
        "comparisons": comparisons,
    }
    write_results(out_dir, f"mainrag_results_{tag}", results, _markdown(results))
    return results


def _markdown(r: dict) -> str:
    s, ret, acc = r["scoring"], r["retention"], r["accuracy"]
    lines = [
        f"# MAIN-RAG reliability on HotpotQA — {r['model']} ({r['backend']}), n={r['n_questions']}, α={r['alpha']}",
        f"Judge uses draft: {r['judge_uses_draft']}",
        "",
        "| Metric | mean/std (MAIN-RAG) | median/MAD (ChronoRAG) |",
        "|---|---|---|",
        f"| AUROC gold vs hard | {s['auroc_gold_vs_hard']:.3f} | (same scores) |",
        f"| AUROC gold vs random | {s['auroc_gold_vs_random']:.3f} | (same scores) |",
    ]
    for key, label in (
        ("gold_kept", "Gold kept (%)"),
        ("bridge_dropped", "Bridge dropped (%)"),
        ("hard_kept", "Hard distractors kept (%)"),
        ("random_kept", "Random distractors kept (%)"),
    ):
        lines.append(f"| {label} | {pct(ret['mean_std'][key])} | {pct(ret['median_mad'][key])} |")
    lines.append(
        f"| Avg docs kept | {ret['mean_std']['avg_docs_kept']:.1f} | {ret['median_mad']['avg_docs_kept']:.1f} |"
    )
    lines += ["", "## Answer accuracy (lenient)", "", "| Context | Acc (%) | 95% Wilson CI | EM | F1 |", "|---|---|---|---|---|"]
    for m, v in acc.items():
        lo, hi = v["wilson_ci"]
        lines.append(f"| {m} | {pct(v['lenient_acc'])} | [{pct(lo)}, {pct(hi)}] | {pct(v['em'])} | {pct(v['f1'])} |")
    lines += ["", "## Paired comparisons", "", "| Comparison | Δ pts | 95% bootstrap CI | McNemar exact p |", "|---|---|---|---|"]
    for name, c in r["comparisons"].items():
        lines.append(
            f"| {name} | {100 * c['diff']:+.1f} | [{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}] | {c['mcnemar_p']:.3f} |"
        )
    lines += ["", "## α sweep (mean/std)", "", "| α | Gold dropped | Bridge dropped | Hard kept |", "|---|---|---|---|"]
    for a, v in r["alpha_sweep"]["mean_std"].items():
        lines.append(f"| {a} | {pct(v['gold_dropped'])} | {pct(v['bridge_dropped'])} | {pct(v['hard_kept'])} |")
    lines += ["", "## α sweep (median/MAD)", "", "| α | Gold dropped | Bridge dropped | Hard kept |", "|---|---|---|---|"]
    for a, v in r["alpha_sweep"]["median_mad"].items():
        lines.append(f"| {a} | {pct(v['gold_dropped'])} | {pct(v['bridge_dropped'])} | {pct(v['hard_kept'])} |")
    return "\n".join(lines) + "\n"
