"""구도 설명의 입력과 출력. 설명을 만드는 쪽은 이 파일만 보면 된다."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Position(Frozen):
    """입력. 어느 쪽이 얼마나 좋은지는 알려 주지 않는다."""

    id: str
    fen: str


class Outlook(Frozen):
    """출력. 모르면 text를 비운다. 비우면 0점이고, 없는 일을 말하면 점수를 잃는다."""

    text: str = ""  # 소리 내어 말할 문장들. 칸은 e8처럼, 기물은 룩처럼 적는다
    line: tuple[str, ...] = ()  # 말하면서 보여 줄 수순(UCI). Position의 국면에서 시작한다
