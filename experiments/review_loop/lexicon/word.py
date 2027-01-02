"""용어 사전의 틀. 용어마다 이름, 우리가 쓴 뜻, 그리고 판이나 수순에서 확인하는 방법을 함께 둔다.

확인하는 방법이 없는 말은 이 사전에 넣지 않는다. 그래서 여기 있는 이름은 모두 맞는지 틀리는지를 잴 수 있다.

방법은 다섯 가지다.
- BOARD: 판 하나만 보면 안다. 폰의 모양, 줄, 엔드게임의 종류.
- MOVE: 수 하나를 두기 전과 둔 뒤의 판을 보면 안다. 캐슬링, 폰 브레이크.
- LINE: 수순을 끝까지 따라가야 안다. 전술은 모두 여기 있고, 정말 이득이 날 때만 이름을 붙인다.
- MATE: 메이트가 된 마지막 판을 보면 안다.
- SCORE: 엔진의 평가가 있어야 안다. 추크츠방, 유일수, 보상.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Generic, TypeVar

import chess

from app.coach.korean import josa
from experiments.review_loop.outlook.see import names, side_name
from experiments.review_loop.words import piece

if TYPE_CHECKING:
    from experiments.review_loop.lexicon.line import Line
    from experiments.review_loop.lexicon.openings import Game
    from experiments.review_loop.lexicon.score import Scores


class How(StrEnum):
    BOARD = "판"
    MOVE = "수"
    LINE = "수순"
    MATE = "메이트"
    SCORE = "평가"
    OPENING = "오프닝"


@dataclass(frozen=True)
class Found:
    """판이나 수순에서 참으로 확인된 용어 하나."""

    key: str
    squares: tuple[chess.Square, ...]  # 그 용어의 주인공이 있는 칸
    side: chess.Color | None  # 그 용어를 가진 쪽. 어느 쪽 것도 아니면 None
    why: str = ""  # 이 판에서 그 이름이 맞는 까닭. '…요'로 끝난다
    ply: int = 0  # 수순에서 몇 번째 수의 일인가


In = TypeVar("In")


@dataclass(frozen=True)
class Word(Generic[In]):
    key: str
    name: str
    en: str
    means: str  # 직접 쓴 뜻
    how: How
    look: Callable[[In], Iterable[Found]] = field(compare=False, repr=False)
    also: tuple[str, ...] = ()
    note: str = ""  # 쓰는 사람마다 뜻이 다르면 어느 뜻을 골랐는지


@dataclass(frozen=True)
class Step:
    """수 하나."""

    board: chess.Board
    move: chess.Move

    @property
    def then(self) -> chess.Board:
        after = self.board.copy(stack=False)
        after.push(self.move)
        return after

    @property
    def kind(self) -> chess.PieceType:
        return self.board.piece_type_at(self.move.from_square) or chess.PAWN

    @property
    def side(self) -> chess.Color:
        return self.board.turn


Hit = tuple[Iterable[chess.Square], chess.Color | None, str]  # (칸들, 편, 까닭)

BOARDS: dict[str, Word[chess.Board]] = {}
MOVES: dict[str, Word[Step]] = {}
LINES: dict[str, Word[Line]] = {}
MATES: dict[str, Word[chess.Board]] = {}
SCORES: dict[str, Word[Scores]] = {}
OPENINGS: dict[str, Word[Game]] = {}


def _adder(shelf: dict[str, Word[In]], how: How) -> Callable[..., Callable[[Callable[[In], Iterable[Hit]]], Callable[[In], Iterable[Hit]]]]:
    def add(key: str, name: str, en: str, means: str, *also: str, note: str = "") -> Callable[[Callable[[In], Iterable[Hit]]], Callable[[In], Iterable[Hit]]]:
        def keep(look: Callable[[In], Iterable[Hit]]) -> Callable[[In], Iterable[Hit]]:
            assert key not in shelf, key
            shelf[key] = Word(key, name, en, means, how, lambda seen: [Found(key, tuple(s), side, why) for s, side, why in look(seen)], also, note)
            return look

        return keep

    return add


board_word = _adder(BOARDS, How.BOARD)
move_word = _adder(MOVES, How.MOVE)
line_word = _adder(LINES, How.LINE)
mate_word = _adder(MATES, How.MATE)
score_word = _adder(SCORES, How.SCORE)
opening_word = _adder(OPENINGS, How.OPENING)

BOTH = (chess.WHITE, chess.BLACK)
SLIDERS = (chess.BISHOP, chess.ROOK, chess.QUEEN)


def eul(word: str) -> str:
    return josa(word, "을/를")


def iga(word: str) -> str:
    return josa(word, "이/가")


def eun(word: str) -> str:
    return josa(word, "은/는")


def wa(word: str) -> str:
    return josa(word, "과/와")


def ro(word: str) -> str:
    return josa(word, "으로/로")


def me(side: chess.Color) -> str:
    return side_name(side)


def foe(side: chess.Color) -> str:
    return side_name(not side)


__all__ = ["BOARDS", "BOTH", "LINES", "MATES", "MOVES", "OPENINGS", "SCORES", "SLIDERS", "Found", "Hit", "How", "Step", "Word", "board_word", "eul", "eun", "foe", "iga", "line_word", "mate_word", "me", "move_word", "names", "opening_word", "piece", "ro", "score_word", "wa"]
