import json
from pathlib import Path

import pytest

from chronorag.types import Document, Example

ROOT = Path(__file__).resolve().parent.parent


def _para(title: str, *sents: str) -> list:
    return [title, list(sents)]


@pytest.fixture
def toy_hotpot(tmp_path: Path) -> Path:
    """Three fictional HotpotQA-format questions (2 gold + 2 topical distractors each)."""
    rows = []
    for i in range(3):
        rows.append(
            {
                "_id": f"q{i}",
                "type": "bridge",
                "level": "easy",
                "question": f"Which city hosts the Zorvan Institute founded by Mira Tal{i}?",
                "answer": f"Quellport{i}",
                "supporting_facts": [[f"Mira Tal{i}", 0], [f"Zorvan Institute {i}", 0]],
                "context": [
                    _para(f"Mira Tal{i}", f"Mira Tal{i} founded the Zorvan Institute {i} in 1990."),
                    _para(f"Zorvan Institute {i}", f"The Zorvan Institute {i} is hosted in the city of Quellport{i}."),
                    _para(f"Brin Hollow{i}", "Brin Hollow is a village known for orchards."),
                    _para(f"Tal family{i}", f"The Tal family includes artists, not founders of the Zorvan Institute {i}."),
                ],
            }
        )
    path = tmp_path / "hotpot_toy.json"
    path.write_text(json.dumps(rows))
    return path


@pytest.fixture
def timeqa_sample() -> Path:
    return ROOT / "data" / "timeqa" / "dev.easy.sample.jsonl"


@pytest.fixture
def temporal_example() -> Example:
    """Fictional office-holder timeline: Arlen (2001-2008) then Bexley (2009-2016)."""
    docs = [
        Document("d0", "Arlen served as mayor of Tovin from 2001 to 2008 .", "Tovin mayors", metadata={"is_gold": True}),
        Document("d1", "Bexley was mayor of Tovin from 2009 to 2016 after defeating Arlen .", "Tovin mayors", metadata={"is_gold": True}),
        Document("d2", "Tovin is a river port famous for its glass works .", "Tovin"),
        Document("d3", "The glass works of Tovin opened in 1890 .", "Tovin glass"),
    ]
    return Example(
        qid="toy0",
        question="Who was the mayor of Tovin in 2004?",
        gold_answer="Arlen",
        ref_time=2004.5,
        candidate_hypotheses=["Arlen", "Bexley"],
        documents=docs,
    )
