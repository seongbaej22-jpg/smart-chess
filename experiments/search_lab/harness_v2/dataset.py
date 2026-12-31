"""2판 문제은행 읽기. dev는 그대로 읽히고, validation과 holdout은 열쇠가 있어야 열린다."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from experiments.search_lab.harness.dataset import Case, Category, EngineRecord
from experiments.search_lab.harness_v2 import vault

__all__ = ["Case", "Category", "EngineRecord", "Split", "digest", "load", "take_key"]

DATASETS = Path(__file__).parent / "datasets"
MANIFEST = DATASETS / "manifest.json"
Split = Literal["dev", "validation", "holdout"]
KEY_NAMES: dict[Split, str] = {
    "validation": "SEARCH_LAB_VALIDATION_KEY",
    "holdout": "SEARCH_LAB_HOLDOUT_KEY",
}


def path_of(split: Split) -> Path:
    return DATASETS / (f"{split}.json" if split == "dev" else f"{split}.sealed")


def digest(split: Split) -> str:
    """검증을 마치고 적어 둔 내용의 해시. 문항이 하나라도 바뀌면 달라진다."""
    return str(json.loads(MANIFEST.read_text(encoding="utf-8"))["sha256"][split])


def content_digest(cases: Sequence[Case]) -> str:
    plain = json.dumps([c.model_dump(mode="json") for c in cases], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(plain.encode()).hexdigest()


def load(split: Split, key: str | None = None) -> tuple[Case, ...]:
    """적어 둔 해시와 다르면 읽지 않는다. 고쳐진 문제은행의 점수는 견줄 수 없기 때문이다."""
    cases = decode(split, path_of(split).read_text(encoding="utf-8"), key)
    if content_digest(cases) != digest(split):
        raise ValueError(f"{path_of(split).name}이(가) manifest.json과 다릅니다.")
    return cases


def encode(split: Split, cases: Sequence[Case], key: str | None = None) -> str:
    text = json.dumps({"cases": [c.model_dump(mode="json") for c in cases]}, ensure_ascii=False, indent=1) + "\n"
    return text if split == "dev" else vault.seal(text, _needed(split, key))


def decode(split: Split, text: str, key: str | None = None) -> tuple[Case, ...]:
    plain = text if split == "dev" else vault.unseal(text, _needed(split, key))
    return tuple(Case.model_validate(item) for item in json.loads(plain)["cases"])


def take_key(split: Split) -> str | None:
    """환경 변수에서 열쇠를 꺼내고 지운다. 뒤이어 불러올 전략 코드에는 열쇠가 남지 않는다."""
    name = KEY_NAMES.get(split)
    return os.environ.pop(name, None) if name else None


def _needed(split: Split, key: str | None) -> str:
    if not key:
        raise vault.WrongKey(f"{split}은(는) 봉인되어 있습니다. 환경 변수 {KEY_NAMES[split]}에 열쇠를 넣어 주세요.")
    return key
