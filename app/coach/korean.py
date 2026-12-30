"""해설 문장에 쓰는 한국어 도우미."""

from __future__ import annotations

import chess

from app.coach.schemas import MAX_SPEAK_CHARS, MIN_SPEAK_CHARS
from app.core.schemas import PieceKind, Side

KIND_KO: dict[PieceKind, str] = {
    PieceKind.PAWN: "폰",
    PieceKind.KNIGHT: "나이트",
    PieceKind.BISHOP: "비숍",
    PieceKind.ROOK: "룩",
    PieceKind.QUEEN: "퀸",
    PieceKind.KING: "킹",
}
SIDE_KO: dict[Side, str] = {Side.WHITE: "백", Side.BLACK: "흑"}

_NO_FINAL, _RIEUL = 0, 8
# 숫자를 소리 내어 읽을 때의 받침. 삼(ㅁ)과 육(ㄱ)은 다른 받침으로만 구분하면 된다.
_DIGIT_FINAL = {"1": _RIEUL, "2": 0, "3": 16, "4": 0, "5": 0, "6": 1, "7": _RIEUL, "8": _RIEUL}


def josa(word: str, pair: str) -> str:
    """word에 맞는 조사를 붙인다. pair는 '을/를'처럼 받침 있을 때/없을 때 순서로 쓴다."""
    with_final, without_final = pair.split("/")
    last = word[-1]
    final = _DIGIT_FINAL.get(last, 0)
    if "가" <= last <= "힣":
        final = (ord(last) - ord("가")) % 28
    if final == _NO_FINAL or (final == _RIEUL and with_final == "으로"):
        return word + without_final
    return word + with_final


def kind_of(piece_type: chess.PieceType) -> PieceKind:
    return PieceKind(chess.piece_name(piece_type))


def side_of(color: chess.Color) -> Side:
    return Side.WHITE if color == chess.WHITE else Side.BLACK


def other(side: Side) -> Side:
    return Side.BLACK if side is Side.WHITE else Side.WHITE


def fits_beat(text: str) -> bool:
    return MIN_SPEAK_CHARS <= len(text) <= MAX_SPEAK_CHARS


def fit(*variants: str) -> str:
    """Beat 길이에 맞는 첫 문장. 모두 벗어나면 가장 덜 벗어난 것을 쓴다."""

    def excess(text: str) -> int:
        return max(MIN_SPEAK_CHARS - len(text), len(text) - MAX_SPEAK_CHARS, 0)

    return min(variants, key=excess)
