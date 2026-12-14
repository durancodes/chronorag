import json

from chronorag.config import ChronoRAGConfig
from chronorag.eval.datasets import load_hotpotqa, load_timeqa
from chronorag.experiments import mainrag_eval, timeqa_eval
from chronorag.pipeline import ChronoRAGPipeline


def test_hotpot_candidate_sets(toy_hotpot):
    exs = load_hotpotqa(toy_hotpot, n_questions=3, n_distractors=4, seed=42)
    assert len(exs) == 3
    for ex in exs:
        roles = [d.metadata["role"] for d in ex.documents]
        assert len(ex.documents) == 6  # 2 gold + 4 distractors
        assert roles.count("hard") == 2 and roles.count("random") == 2
        assert sum(r in ("gold", "bridge") for r in roles) == 2
        assert "bridge" in roles  # the founder paragraph does not contain the answer
        assert len({d.doc_id for d in ex.documents}) == 6


def test_timeqa_loader(timeqa_sample):
    exs = load_timeqa(timeqa_sample, n_questions=10)
    assert exs, "sample should load"
    ex = exs[0]
    assert ex.ref_time is not None and ex.gold_interval is not None
    assert ex.gold_answer in ex.candidate_hypotheses
    assert len(ex.documents) > 3


def test_chronorag_pipeline_on_toy_timeline(temporal_example):
    pipe = ChronoRAGPipeline(ChronoRAGConfig())
    tr = pipe.run_example(temporal_example, abstain=False)
    assert tr.decision.answer == "Arlen"
    later = pipe.run(temporal_example.question.replace("2004", "2012"), temporal_example.documents,
                     ["Arlen", "Bexley"], ref_time=2012.5, abstain=False)
    assert later.decision.answer == "Bexley"
    assert tr.posterior.change_points, "should find the Arlen -> Bexley transition"
    assert set(tr.decision.kept_doc_ids) >= {"d0", "d1"}


def test_mainrag_modes(temporal_example):
    pipe = ChronoRAGPipeline(ChronoRAGConfig())
    for mode in ("all", "topk", "mainrag", "robust", "gold"):
        out = pipe.run_mainrag(temporal_example.question, temporal_example.documents, mode=mode)
        assert isinstance(out["answer"], str)
    gold_docs, _ = pipe.select(temporal_example.documents, [0, 0, 0, 0], mode="gold")
    assert [d.doc_id for d in gold_docs] == ["d0", "d1"]


def test_mainrag_experiment_end_to_end(toy_hotpot, tmp_path):
    cfg = ChronoRAGConfig.load(None, **{
        "run_name": "t", "evaluation.output_dir": str(tmp_path), "evaluation.hotpot_path": str(toy_hotpot),
        "evaluation.n_questions": 3, "evaluation.n_distractors": 4, "evaluation.n_bootstrap": 50,
    })
    r = mainrag_eval.run(cfg)
    assert 0 <= r["scoring"]["auroc_gold_vs_hard"] <= 1
    assert set(r["accuracy"]) == {"all", "topk", "mainrag", "robust", "gold"}
    assert (tmp_path / "t" / "mainrag_results_draft.md").exists()
    # resumable: second run reads the cache
    r2 = mainrag_eval.run(cfg)
    assert r2["accuracy"] == r["accuracy"]


def test_timeqa_experiment_end_to_end(timeqa_sample, tmp_path):
    cfg = ChronoRAGConfig.load(None, **{
        "run_name": "t", "evaluation.output_dir": str(tmp_path), "evaluation.timeqa_path": str(timeqa_sample),
        "evaluation.n_questions": 8,
    })
    r = timeqa_eval.run(cfg, n_folds=2)
    rows = r["rows"]
    assert {"all", "topk", "mainrag", "gold", "chronorag_full", "chronorag_conformal", "chronorag_risk_control"} <= set(rows)
    assert rows["chronorag_full"]["coverage"] == 1.0
    assert 0.0 <= rows["chronorag_conformal"]["coverage"] <= 1.0
    json.loads((tmp_path / "t" / "timeqa_results.json").read_text())
