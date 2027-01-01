"""채점기와 주고받는 형식. evals_cause/review/contract.py가 정한 모양을 따른다."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Mistake(Record):
    """복기할 수 하나. 생성기는 이것과 Stockfish만 본다."""

    id: str
    fen: str  # 상대 수를 두기 직전
    theirs: str
    mine: str


class Cell(Record):
    """한 칸의 말과, 판에서 보여 줄 수순(UCI)."""

    text: str
    line: tuple[str, ...] = ()


class Slot(StrEnum):
    IDEA = "idea"  # 수순은 상대 수 뒤에 내가 한 수 쉰 국면에서 시작한다
    MISTAKE = "mistake"  # 내 수를 둔 뒤에서
    ANSWER = "answer"  # 상대 수 뒤에서
    GAIN = "gain"  # 상대 수 뒤에서


class Review(Record):
    """칸을 비우면(None) 그 칸은 모른다고 답한 것이다."""

    best: str | None = None
    idea: Cell | None = None
    mistake: Cell | None = None
    answer: Cell | None = None
    gain: Cell | None = None
