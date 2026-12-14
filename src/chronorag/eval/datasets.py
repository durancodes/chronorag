"""Dataset loaders: HotpotQA (distractor setting) and TimeQA.

HotpotQA candidate sets follow the report (Section 4.1): per question, the 2 gold
supporting paragraphs, HotpotQA's own topical (hard) distractors, and random
paragraphs from other questions to fill up to ``n_distractors`` distractors,
shuffled with a fixed seed.

TimeQA examples use the question's time expression as the reference time, and
the answers to sibling questions about the same subject and relation (same
``idx`` stem) as the competing candidate hypotheses.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator

from chronorag.eval.metrics import normalize_answer
from chronorag.temporal.intervals import parse_question_time
from chronorag.types import Document, Example, TemporalInterval


def _read_json_or_jsonl(path: str | Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# --------------------------------------------------------------------------- HotpotQA
def load_hotpotqa(
    path: str | Path,
    n_questions: int = 200,
    n_distractors: int = 12,
    seed: int = 42,
) -> list[Example]:
    raw = _read_json_or_jsonl(path)
    rng = random.Random(seed)
    pool = [(q["_id"], title, " ".join(sents)) for q in raw for title, sents in q["context"]]
    examples: list[Example] = []
    for q in raw[:n_questions]:
        gold_titles = {t for t, _ in q["supporting_facts"]}
        answer_norm = normalize_answer(q["answer"])
        docs: list[Document] = []
        for title, sents in q["context"]:
            text = " ".join(sents)
            if title in gold_titles:
                role = "gold"
                if q.get("type") == "bridge" and answer_norm not in normalize_answer(text):
                    role = "bridge"  # second-hop evidence that does not contain the answer
            else:
                role = "hard"
            docs.append(Document(doc_id="", title=title, text=text, metadata={"role": role}))
        n_hard = sum(d.metadata["role"] == "hard" for d in docs)
        seen_titles = {d.title for d in docs}
        while n_hard < n_distractors:
            qid, title, text = rng.choice(pool)
            if qid == q["_id"] or title in seen_titles:
                continue
            seen_titles.add(title)
            docs.append(Document(doc_id="", title=title, text=text, metadata={"role": "random"}))
            n_hard += 1
        rng.shuffle(docs)
        for i, d in enumerate(docs):
            d.doc_id = f"{q['_id']}_d{i}"
            d.metadata["is_gold"] = d.metadata["role"] in ("gold", "bridge")
        examples.append(
            Example(
                qid=q["_id"],
                question=q["question"],
                gold_answer=q["answer"],
                documents=docs,
                metadata={"type": q.get("type"), "level": q.get("level")},
            )
        )
    return examples


# --------------------------------------------------------------------------- TimeQA
def _stem(idx: str) -> str:
    return idx.rsplit("#", 1)[0] if idx.count("#") >= 2 else idx


def load_timeqa(path: str | Path, n_questions: int = 100, skip_unanswerable: bool = True) -> list[Example]:
    raw = _read_json_or_jsonl(path)
    siblings: dict[str, list[str]] = defaultdict(list)
    for r in raw:
        for t in r.get("targets", []):
            if t and t not in siblings[_stem(r["idx"])]:
                siblings[_stem(r["idx"])].append(t)

    examples: list[Example] = []
    for r in raw:
        targets = [t for t in r.get("targets", []) if t]
        if skip_unanswerable and not targets:
            continue
        q_interval, ref_time = parse_question_time(r["question"])
        paragraphs = r.get("paragraphs") or [{"title": "", "text": r.get("context", "")}]
        docs = []
        for i, p in enumerate(paragraphs):
            text = p.get("text", "").strip()
            if not text:
                continue
            is_gold = any(normalize_answer(t) in normalize_answer(text) for t in targets)
            docs.append(
                Document(
                    doc_id=f"{r['idx']}_p{i}",
                    title=p.get("title", ""),
                    text=text,
                    metadata={"is_gold": is_gold, "role": "gold" if is_gold else "context"},
                )
            )
        examples.append(
            Example(
                qid=r["idx"],
                question=r["question"],
                gold_answer=targets[0] if targets else "",
                gold_aliases=targets[1:],
                gold_interval=q_interval,  # proxy: the interval the question asks about
                ref_time=ref_time,
                candidate_hypotheses=list(siblings[_stem(r["idx"])]),
                documents=docs,
                metadata={"level": r.get("level")},
            )
        )
        if len(examples) >= n_questions:
            break
    return examples


# --------------------------------------------------------------------------- generic
def example_to_dict(ex: Example) -> dict:
    return asdict(ex)


def example_from_dict(d: dict) -> Example:
    def iv(x):
        return TemporalInterval(**x) if x else None

    return Example(
        qid=d["qid"],
        question=d["question"],
        gold_answer=d["gold_answer"],
        gold_aliases=d.get("gold_aliases", []),
        gold_interval=iv(d.get("gold_interval")),
        gold_change_date=d.get("gold_change_date"),
        ref_time=d.get("ref_time"),
        candidate_hypotheses=d.get("candidate_hypotheses", []),
        documents=[Document(**doc) for doc in d.get("documents", [])],
        metadata=d.get("metadata", {}),
    )


def load_examples(path: str | Path) -> list[Example]:
    """Load examples saved in ChronoRAG's own JSON format (see data/toy_temporal.json)."""
    return [example_from_dict(d) for d in _read_json_or_jsonl(path)]


class Dataset:
    """Thin iterable wrapper with a by-name constructor."""

    def __init__(self, examples: Iterable[Example], name: str = "custom") -> None:
        self.examples = list(examples)
        self.name = name

    @classmethod
    def load(cls, name: str, path: str | Path, **kwargs) -> Dataset:
        loaders = {"hotpotqa": load_hotpotqa, "timeqa": load_timeqa, "json": load_examples}
        if name not in loaders:
            raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(loaders)}")
        return cls(loaders[name](path, **kwargs), name=name)

    def __iter__(self) -> Iterator[Example]:
        return iter(self.examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> Example:
        return self.examples[i]
