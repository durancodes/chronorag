"""Command line entry point: ``chronorag <command> --config configs/xxx.yaml [key=value ...]``."""

from __future__ import annotations

import argparse
import json
import logging
import sys

import yaml

from chronorag.config import ChronoRAGConfig


def _parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        if "=" not in p:
            raise SystemExit(f"Override must look like key.sub=value, got {p!r}")
        k, v = p.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="chronorag", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, help_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        p.add_argument("--config", default=None, help="YAML config file")
        p.add_argument("overrides", nargs="*", help="dotted overrides, e.g. llm.model=Qwen/Qwen2.5-7B-Instruct")
        return p

    p = add("mainrag", "RQ1-RQ4: MAIN-RAG threshold reliability on HotpotQA")
    p.add_argument("--no-draft", action="store_true", help="diagnostic mode: judge without draft answers")
    p = add("timeqa", "ChronoRAG temporal evaluation on TimeQA")
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--risk-delta", type=float, default=0.15, help="target selective error for the risk-control row")
    p = add("ask", "Run ChronoRAG on one question over a JSON file of examples")
    p.add_argument("--examples", required=True, help="examples in ChronoRAG JSON format")
    p.add_argument("--qid", default=None)
    add("show-config", "Print the resolved config")

    args = ap.parse_args(argv)
    cfg = ChronoRAGConfig.load(args.config, **_parse_overrides(args.overrides))
    logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.cmd == "show-config":
        yaml.safe_dump(cfg.model_dump(), sys.stdout, sort_keys=False)
    elif args.cmd == "mainrag":
        from chronorag.experiments import mainrag_eval

        r = mainrag_eval.run(cfg, use_draft=not args.no_draft)
        print(mainrag_eval._markdown(r))
    elif args.cmd == "timeqa":
        from chronorag.experiments import timeqa_eval

        r = timeqa_eval.run(cfg, n_folds=args.folds, baselines=not args.no_baselines, risk_delta=args.risk_delta)
        print(timeqa_eval._markdown(r))
    elif args.cmd == "ask":
        from chronorag.eval.datasets import load_examples
        from chronorag.pipeline import ChronoRAGPipeline

        examples = load_examples(args.examples)
        ex = next((e for e in examples if e.qid == args.qid), examples[0]) if args.qid else examples[0]
        tr = ChronoRAGPipeline(cfg).run_example(ex)
        d = tr.decision
        print(f"Q: {ex.question}  (reference time {ex.ref_time})")
        if d.abstained:
            print(f"ABSTAIN: {d.abstain_reason}")
        else:
            iv = d.validity_interval
            print(f"A: {d.answer}  (P={d.confidence:.2f}, valid ~{iv.start:.1f}–{iv.end:.1f})")
        print(f"Gold: {ex.gold_answer}")
        print(f"Kept docs: {d.kept_doc_ids}  tau={d.tau_threshold:.2f}")
        print(f"Change points: {[round(c, 1) for c in tr.posterior.change_points]}")
        if tr.follow_up_query:
            print(f"Follow-up query: {tr.follow_up_query}")
        print(json.dumps({"candidates": tr.posterior.candidates}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
