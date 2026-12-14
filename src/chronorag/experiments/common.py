"""Shared helpers for experiment runners: resumable JSONL caches and result writing."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Iterable

logger = logging.getLogger(__name__)


class JsonlCache:
    """Append-only per-key record store, so long GPU runs can be interrupted and resumed."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.records[rec["key"]] = rec

    def __contains__(self, key: str) -> bool:
        return key in self.records

    def get(self, key: str) -> dict | None:
        return self.records.get(key)

    def put(self, key: str, value: dict) -> dict:
        rec = {"key": key, **value}
        self.records[key] = rec
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def get_or_compute(self, key: str, fn: Callable[[], dict]) -> dict:
        if key in self.records:
            return self.records[key]
        return self.put(key, fn())


def progress(items: Iterable[Any], total: int, label: str) -> Iterable[Any]:
    start = time.time()
    for i, item in enumerate(items, 1):
        yield item
        if i == total or i % max(1, total // 20) == 0:
            elapsed = time.time() - start
            logger.info("%s: %d/%d (%.0fs elapsed, ~%.0fs left)", label, i, total, elapsed, elapsed / i * (total - i))


def write_results(out_dir: Path, name: str, results: dict, markdown: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / f"{name}.md").write_text(markdown, encoding="utf-8")
    logger.info("Wrote %s", out_dir / f"{name}.md")


def pct(x: float) -> str:
    return "—" if x != x else f"{100 * x:.1f}"  # NaN-safe
