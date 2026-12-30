"""유불리의 정도를 나누는 기준. 모든 코드가 이 경계값 하나를 함께 쓴다."""

from __future__ import annotations

from enum import StrEnum

from app.core.schemas import Side

# 폰 하나를 100으로 센 값(cp). 각 값부터 다음 등급이다.
SLIGHT_CP = 40
CLEAR_CP = 120
WINNING_CP = 250


class Severity(StrEnum):
    EQUAL = "equal"  # 비슷함
    SLIGHT = "slight"  # 조금 유리, 약간 편함
    CLEAR = "clear"  # 확실히 유리
    WINNING = "winning"  # 크게 앞섬, 승세


_SYMBOLS = {
    Severity.SLIGHT: ("+=", "=+"),
    Severity.CLEAR: ("±", "∓"),
    Severity.WINNING: ("+-", "-+"),
}


def severity_of(cp: int, mate_in: int | None = None) -> Severity:
    """점수의 부호와 관계없이 차이의 크기만 본다. 강제 메이트는 항상 WINNING이다."""
    size = abs(cp)
    if mate_in is not None or size >= WINNING_CP:
        return Severity.WINNING
    if size >= CLEAR_CP:
        return Severity.CLEAR
    return Severity.SLIGHT if size >= SLIGHT_CP else Severity.EQUAL


def leader_of(white_cp: int, white_mate_in: int | None = None) -> Side | None:
    """유리한 쪽. 비슷한 형세면 None. 점수는 백 관점이다."""
    if severity_of(white_cp, white_mate_in) is Severity.EQUAL:
        return None
    ahead = white_mate_in > 0 if white_mate_in is not None else white_cp > 0
    return Side.WHITE if ahead else Side.BLACK


def symbol_of(white_cp: int, white_mate_in: int | None = None) -> str:
    """체스 기보에서 쓰는 기호. 흑이 유리하면 뒤집은 기호를 쓴다."""
    leader = leader_of(white_cp, white_mate_in)
    if leader is None:
        return "="
    for_white, for_black = _SYMBOLS[severity_of(white_cp, white_mate_in)]
    return for_white if leader is Side.WHITE else for_black
