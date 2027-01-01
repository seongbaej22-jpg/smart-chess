"""복기가 어디까지 왔는지 나타내는 값들. 라우터의 입력과 출력에 들어간다."""

from __future__ import annotations

from enum import StrEnum

from app.core.schemas import Schema, UciMove


class ReviewPart(StrEnum):
    """말하는 순서와 같다. '왜?'라고 되물으면 다음 칸으로 간다."""

    IDEA = "idea"  # 상대 수의 아이디어
    MISTAKE = "mistake"  # 내 수가 그것을 어떻게 했나
    ANSWER = "answer"  # 추천 수의 대응
    GAIN = "gain"  # 그래서 내가 얻는 것


PARTS = tuple(ReviewPart)


class ReviewStep(StrEnum):
    START = "start"  # 첫 실수부터
    NEXT = "next"
    PREVIOUS = "previous"
    AGAIN = "again"  # 지금 장면을 처음부터 다시


class ReviewCue(Schema):
    """지금 복기가 어디까지 왔는지. 라우터가 '왜?'의 뜻을 정할 때 쓴다."""

    total: int  # 지금까지 찾은 실수의 수
    active: bool = False  # 실수 장면을 보고 있으면 True
    theirs: UciMove | None = None
    mine: UciMove | None = None
    last: ReviewPart | None = None  # 방금 말한 칸
