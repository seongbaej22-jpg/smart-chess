"""외부 문항 읽기. 연습용은 그대로 읽히고, 봉인용은 열쇠가 있어야 열린다."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from experiments.search_lab.external import sources
from experiments.search_lab.harness.schema import Contract
from experiments.search_lab.harness_v2 import vault

DATASETS = Path(__file__).parent / "datasets"
MANIFEST = DATASETS / "manifest.json"
KEY_NAME = "SEARCH_LAB_EXTERNAL_KEY"
Split = Literal["practice", "sealed"]
Source = Literal["sts", "lichess"]


class Question(Contract):
    id: str
    source: Source
    theme: str
    origin: str
    fen: str
    move: str  # 문제의 정답 수


def path_of(split: Split) -> Path:
    return DATASETS / ("practice.json" if split == "practice" else "holdout.sealed")


def load(split: Split, key: str | None = None) -> tuple[Question, ...]:
    questions = decode(split, path_of(split).read_text(encoding="utf-8"), key)
    if digest(questions) != json.loads(MANIFEST.read_text(encoding="utf-8"))["sha256"][split]:
        raise ValueError(f"{path_of(split).name}이(가) manifest.json과 다릅니다.")
    return questions


def digest(questions: Sequence[Question]) -> str:
    plain = json.dumps([q.model_dump(mode="json") for q in questions], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(plain.encode()).hexdigest()


def encode(split: Split, questions: Sequence[Question], key: str | None = None) -> str:
    """STS의 국면과 수는 적지 않는다. 읽을 때 원래의 자료에서 채운다."""
    items = [q.model_dump(mode="json", exclude={"fen", "move"} if q.source == "sts" else None) for q in questions]
    text = json.dumps({"questions": items}, ensure_ascii=False, indent=1) + "\n"
    return text if split == "practice" else vault.seal(text, _needed(key))


def decode(split: Split, text: str, key: str | None = None) -> tuple[Question, ...]:
    items = json.loads(text if split == "practice" else vault.unseal(text, _needed(key)))["questions"]
    if any(item["source"] == "sts" for item in items):
        known = sources.sts()
        items = [_filled(item, known) if item["source"] == "sts" else item for item in items]
    return tuple(Question.model_validate(item) for item in items)


def take_key() -> str | None:
    """환경 변수에서 열쇠를 꺼내고 지운다. 뒤이어 불러올 설명 코드에는 열쇠가 남지 않는다."""
    return os.environ.pop(KEY_NAME, None)


def _filled(item: dict[str, str], known: dict[str, sources.Found]) -> dict[str, str]:
    found = known[item["origin"]]
    return {**item, "fen": found.fen, "move": found.move}


def _needed(key: str | None) -> str:
    if not key:
        raise vault.WrongKey(f"봉인된 문항입니다. 환경 변수 {KEY_NAME}에 열쇠를 넣어 주세요.")
    return key
