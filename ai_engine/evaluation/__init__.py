"""Evaluation assets: the fixed Algerian test set used to compare model versions."""

from __future__ import annotations

import json
from importlib import resources

from pydantic import BaseModel


class TestItem(BaseModel):
    __test__ = False  # not a pytest class

    id: str
    category: str
    text: str


def load_testset() -> list[TestItem]:
    """Return the fixed ad test set. Never edit existing items: add new ids instead,
    otherwise scores of different model versions stop being comparable."""
    source = resources.files("ai_engine.evaluation").joinpath("data", "alg_ad_testset.jsonl")
    with source.open(encoding="utf-8") as fh:
        return [TestItem(**json.loads(line)) for line in fh if line.strip()]
