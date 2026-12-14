# ChronoRAG

Code for the final-year project **"ChronoRAG: Evaluating the Reliability of Adaptive Judge
Thresholds in Multi-Agent Filtering RAG"** (Duranjai V, Sampathkumar N; Easwari Engineering College).

The project has two parts:

1. **Reliability study of MAIN-RAG's adaptive bar** `τ_q = μ − ασ` on HotpotQA (RQ1–RQ4):
   does the judge rank gold above distractors (AUROC), what does the bar keep, does any α fix
   it, and what happens when the judge fails.
2. **ChronoRAG**, a temporal QA pipeline that treats facts as time-bounded hypotheses:
   robust median/MAD filtering, a temporal evidence graph, a timeline posterior `P(a | t)`,
   and conformal abstention. Evaluated on TimeQA.

## Architecture

```
            ┌───────────── Input layer ─────────────┐
 question, reference time t, candidate documents, (candidate answers)
            └───────────────────┬───────────────────┘
        ┌──────── Multi-agent filtering layer ─────────┐
        │ PredictorAgent  draft a_d per document        │
        │ JudgeAgent      r(d) = log P(Yes) − log P(No) │
        │ AdaptiveScorer  τ = μ − ασ        (MAIN-RAG)  │
        │                 τ = med − α·1.4826·MAD (ours) │
        └───────────────────────┬──────────────────────┘
        ┌──────── Temporal evidence fusion layer ──────┐
        │ DatedClaimExtractor → TemporalEvidenceGraph   │
        │   (claim, event interval, publication date)   │
        │ TimelinePosteriorEngine  P(a | t), change pts │
        │ Acquisition  max-entropy interval → follow-up │
        │ ConformalTimelineCalibrator  answer / abstain │
        └───────────────────────────────────────────────┘
```

| Module | Contents |
|---|---|
| `chronorag.types` | `TemporalInterval`, `Document`, `Example`, `DatedObservation`, `CandidateHypothesis`, `TimelinePosterior`, `Decision` |
| `chronorag.config` | Pydantic config tree loaded from YAML, with dotted command-line overrides |
| `chronorag.llm` | `LLMBackend` interface, `HuggingFaceBackend` (Qwen2.5-Instruct, 4-bit bitsandbytes, YES/NO logits), `MockBackend` (deterministic, CPU-only, for tests) |
| `chronorag.agents` | `JudgeAgent`, `PredictorAgent`, prompt templates |
| `chronorag.scoring` | `AdaptiveScorer` (mean/std and median/MAD bars, min/max keep, degenerate-score guard) |
| `chronorag.temporal` | interval parsing and IoU, evidence graph, posterior engine, acquisition, conformal calibrator |
| `chronorag.eval` | HotpotQA/TimeQA loaders, EM/F1/lenient accuracy, AUROC, risk-coverage, Wilson, bootstrap, McNemar (exact and χ²) |
| `chronorag.pipeline` | `ChronoRAGPipeline`: MAIN-RAG mode (context modes `all`, `topk`, `mainrag`, `robust`, `gold`) and ChronoRAG mode |
| `chronorag.experiments` | resumable runners for Tables 4.2/4.3 (`mainrag`) and Table 4.4 (`timeqa`) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # core + tests (no GPU needed)
pip install -e ".[hf]"             # + torch, transformers, bitsandbytes for Qwen2.5
pytest                             # 25 tests, runs on the mock backend in < 1 s
```

On an RTX 3050 (6 GB) use 4-bit for 3B/7B. bitsandbytes 4-bit needs CUDA; on CPU/MPS set
`llm.quantize=null`.

## Data

* **HotpotQA** (distractor dev set): download `hotpot_dev_distractor_v1.json` from the
  [HotpotQA site](https://hotpotqa.github.io/) into `data/`.
* **TimeQA**: download `dataset/dev.easy.json` (and `.hard`) from
  [wenhuchen/Time-Sensitive-QA](https://github.com/wenhuchen/Time-Sensitive-QA) into
  `data/timeqa/`. A 20-question sample ships in `data/timeqa/dev.easy.sample.jsonl` for tests.

## Running the experiments

```bash
# Table 4.2/4.3, one run per model size (2,800 judged pairs each, cached in runs/<run_name>/)
chronorag mainrag --config configs/hotpot_qwen1.5b.yaml
chronorag mainrag --config configs/hotpot_qwen3b.yaml
chronorag mainrag --config configs/hotpot_qwen3b.yaml --no-draft     # "3B w/o draft" diagnostic
chronorag mainrag --config configs/hotpot_qwen7b.yaml

# Table 4.4
chronorag timeqa --config configs/timeqa_qwen1.5b.yaml

# one question, verbose
chronorag ask --config configs/default.yaml --examples my_examples.json

# any key can be overridden
chronorag timeqa --config configs/timeqa_qwen1.5b.yaml evaluation.n_questions=20 scoring.alpha=0.25
```

Every runner writes `runs/<run_name>/*.json` and a Markdown table. Judge scores, drafts and
answers are cached per question in JSONL, so an interrupted GPU run resumes where it stopped,
and α sweeps reuse the cached scores without new LLM calls.

## Where this code differs from Appendix 1 of the report

The package follows the report's module layout and class names. These changes fix bugs or
fill gaps in the appendix listing:

1. **Conformal decision.** The appendix calibrates `q̂` on non-conformity `1 − P` but then
   compares `P` (not `1 − P`) to `q̂`, and the pipeline overwrites `q̂` with a fixed 0.40.
   Here `q̂` is a proper split-conformal quantile, the prediction set is
   `{a : 1 − P(a|t) ≤ q̂}`, and the system answers only when that set has exactly one answer.
   Calibration is cross-fitted (K folds) so no question is scored by a calibrator that saw it.
   A second rule, `calibrate_risk`, chooses a confidence bar with selective error ≤ δ
   (Learn-then-Test style binomial test) and is reported as its own row.
2. **McNemar.** The report says "exact test"; the appendix computes the χ² approximation.
   Both are here; the runners report the exact binomial p-value.
3. **Sentence-level dated claims.** The appendix gives each passage a single interval spanning
   every year it mentions, so a passage listing several roles supports all of them at all
   times. The extractor now emits one observation per dated sentence (LLM extraction is
   available with `mode="llm"`).
4. **Claim attribution.** A sentence naming several candidates ("B became mayor after
   defeating A") supports only the earliest-mentioned one by default (`attribution="first"`).
5. **Interval maths.** `start or -inf` style code treated a time of 0 as open-ended; replaced
   with explicit `None` checks. Month-level dates ("May 1997") are parsed as fractional years.
6. **YES/NO scoring.** Verdict probability uses log-sum-exp over the surface forms of YES/NO
   (first sub-token of each), rather than the max over the last sub-token.
7. **Wilson interval** uses the exact normal quantile for any confidence level.
8. **AUROC, HotpotQA/TimeQA loaders, mock backend, experiment runners, CLI and tests** were not
   in the appendix and are new.

### TimeQA protocol notes

* Reference time `t` is parsed from the question ("from May 1997 to May 2001" → midpoint).
* Candidate hypotheses are the answers to sibling questions about the same subject and
  relation (same `idx` stem), so the true answer is always a candidate (candidate recall is
  reported). Set `candidate_hypotheses=[]` to make the predictor propose candidates instead.
* TimeQA has no gold validity interval per question, so "Interval IoU" is measured against the
  interval the question asks about. Treat it as a proxy.

## Mock backend

`MockBackend` imitates the judge with word overlap and the predictor with a crude extractive
rule. It exists so the full pipeline and every runner can be tested without a GPU. **Numbers
produced with it are not results** and must not go in the report.
