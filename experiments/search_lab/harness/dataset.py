"""문제은행의 형식과 읽기. 전략은 이 파일과 datasets/를 보지 않는다."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Literal

from experiments.search_lab.harness.schema import ConsequenceKind, Contract, ExplanationMode

DATASETS = Path(__file__).parent / "datasets"
MANIFEST = DATASETS / "manifest.json"
Split = Literal["dev", "holdout"]


class Category(StrEnum):
    TACTICAL = "tactical_forcing"
    QUIET = "quiet_positional"
    PRESSURE = "complex_pressure"
    TRAP = "deep_trap_abstain"


class EngineRecord(Contract):
    """정답을 검증할 때 Stockfish가 낸 값. 점수는 백이 볼 때의 폰 단위 x100이다."""

    engine: str
    depth: int
    eval_cp: int  # 메이트면 ±(10000 - 남은 수)
    mate_in: int | None
    pv: list[str]
    second_cp: int | None  # 두 번째로 좋은 수의 평가
    shallow_cp: int  # 깊이 6의 평가. 유형 D가 얕게는 보이지 않는지 확인한다
    others: list[list[str]]  # 최선과 0.5폰 안쪽인 다른 갈래
    threat: list[str]  # 불리한 쪽이 한 수 쉬었을 때 유리한 쪽의 수순
    castling_cost: int | None  # 불리한 쪽이 지금 캐슬링하면 최선보다 더 나빠지는 정도(cp)


class Case(Contract):
    id: str
    category: Category
    fen: str
    title: str
    source: str
    expected_mode: ExplanationMode
    favored_side: Literal["white", "black"]
    valid_target_squares: list[str]
    valid_culprit_pieces: list[str]
    expected_consequence_types: list[ConsequenceKind]
    engine: EngineRecord
    rationale: str


def path_of(split: Split) -> Path:
    return DATASETS / f"{split}.json"


def digest(split: Split) -> str:
    """줄바꿈이 바뀌어도(Windows의 git 설정) 같은 값이 나오도록 내용으로 계산한다."""
    data = json.loads(path_of(split).read_text(encoding="utf-8"))
    plain = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(plain.encode()).hexdigest()


def load(split: Split) -> tuple[Case, ...]:
    """저장할 때 적어 둔 해시와 다르면 읽지 않는다. 고쳐진 문제은행의 점수는 견줄 수 없기 때문이다."""
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))["sha256"][split]
    if digest(split) != expected:
        raise ValueError(f"{path_of(split).name}이 manifest.json과 다릅니다. validate_dataset.py로 다시 검증해 주세요.")
    raw = json.loads(path_of(split).read_text(encoding="utf-8"))
    return tuple(Case.model_validate(item) for item in raw["cases"])
