"""사전을 쓰는 입구. 이름으로 뜻을 찾고, 판이나 수순에서 맞는 말을 찾고, 어떤 말이 정말 맞는지 되묻는다."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from typing import Any

import chess

from experiments.review_loop.lexicon import (  # noqa: F401  (불러오면 사전이 채워진다)
    endgame,
    line,
    mates,
    moves,
    openings,
    score,
    shape,
)
from experiments.review_loop.lexicon.line import Line
from experiments.review_loop.lexicon.openings import Game
from experiments.review_loop.lexicon.score import Scores
from experiments.review_loop.lexicon.word import (
    BOARDS,
    LINES,
    MATES,
    MOVES,
    OPENINGS,
    SCORES,
    Found,
    Step,
    Word,
)

SHELVES: tuple[Mapping[str, Word[Any]], ...] = (BOARDS, MOVES, LINES, MATES, SCORES, OPENINGS)

Subject = chess.Board | Step | Line | Scores | Game


def _plain(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


@cache
def _index() -> dict[str, tuple[Word[Any], ...]]:
    found: dict[str, tuple[Word[Any], ...]] = {}
    for shelf in SHELVES:
        for w in shelf.values():
            for call in {_plain(x) for x in (w.key, w.name, w.en, *w.also)}:
                found[call] = (*found.get(call, ()), w)
    return found


def look_up(call: str) -> tuple[Word[Any], ...]:
    """이름이나 다른 이름으로 찾은 말. 판에서도 수순에서도 확인하는 말(핀 따위)은 둘이 나온다."""
    return _index().get(_plain(call), ())


def _shelves(subject: Subject) -> tuple[Mapping[str, Word[Any]], ...]:
    if isinstance(subject, chess.Board):
        return (BOARDS, MATES)
    if isinstance(subject, Step):
        return (MOVES,)
    if isinstance(subject, Line):
        return (LINES,)
    return (SCORES,) if isinstance(subject, Scores) else (OPENINGS,)


# 어느 판에나 있어서, 맞다고 해도 알려 주는 것이 없는 말. 뜻을 물으면 답하지만 판을 설명할 때는 대지 않는다.
PLAIN = frozenset(
    ["square", "diagonal", "protection", "pawn", "piece", "line_piece", "connected_pawns", "rank", "file", "flank_pawn", "closed_file", "minor_piece", "major_piece", "rook", "rook_pawn", "knight_pawn", "bishop_pawn", "central_pawn", "colorbound", "bishop", "knight", "queen", "king", "wing", "long_diagonal", "light_dark_square", "flank", "eighth_rank", "center_file", "back_rank", "flight_square", "cover", "pawn_islands", "occupation", "light_square_bishop", "dark_square_bishop", "queenside", "kingside", "center", "expanded_center", "middlegame", "pawn_structure", "king_safety", "legal_move", "win_probability", "evaluation", "centipawn", "accuracy", "perfect_play", "optimal_play", "support_point", "active", "passive", "capture", "king_pawn_opening", "queens_pawn_opening", "double_king_pawn_opening", "opening"]
)


def words_for(subject: Subject, plain: bool = True) -> list[tuple[Word[Any], Found]]:
    """판, 수, 수순, 평가, 오프닝 수순에서 맞다고 확인된 모든 말. plain이 거짓이면 어느 판에나 있는 말은 뺀다."""
    if isinstance(subject, Step) and not subject.board.is_legal(subject.move):
        return [(w, f) for w in (MOVES["illegal_move"],) for f in w.look(subject)]
    return [(w, f) for shelf in _shelves(subject) for w in shelf.values() if plain or w.key not in PLAIN for f in w.look(subject)]


def holds(call: str, subject: Subject) -> list[Found] | None:
    """그 말이 여기서 맞나. 맞으면 확인한 것들, 틀리면 빈 목록, 사전에 없거나 이런 것으로는 확인할 수 없는 말이면 None."""
    known = [w for w in look_up(call) if any(shelf.get(w.key) is w for shelf in _shelves(subject))]
    return [f for w in known for f in w.look(subject)] if known else None


__all__ = ["PLAIN", "SHELVES", "Subject", "holds", "look_up", "words_for"]
