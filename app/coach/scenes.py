"""말과 수순을 판에서 재생할 장면으로 바꾼다. 1층의 복기와 2층의 답이 함께 쓴다."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

import chess

from app.coach.moves import leds, view_move
from app.core.schemas import Beat, Highlight, HighlightTone, MoveAction, UciMove

_SENTENCE = re.compile(r"(?<=[.?!])\s+")


@dataclass(frozen=True)
class Scene:
    """한 국면에서 시작하는 말과 이동의 묶음. 장면이 끝나면 시작한 국면으로 되돌릴 수 있다."""

    beats: tuple[Beat, ...]
    passes: bool = False  # 시작하기 전에 한 수 쉰 것으로 치면 True
    stay: bool = False  # 다음 장면이 끝난 판에서 이어지면 True


def sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE.split(text.strip()) if part]


def beats_of(
    text: str,
    board: chess.Board,
    moves: Sequence[UciMove] = (),
    *,
    user: chess.Color,
    focus: Highlight | None = None,
    first: HighlightTone | None = None,
) -> tuple[Beat, ...]:
    """문장과 수를 차례로 짝짓는다. 수가 더 많으면 말없이 이어 두고, 문장이 더 많으면 멈춘 판에서 말한다.

    상대의 수는 위협 색으로, 내 수는 추천 색으로 켠다. 첫 수의 색은 first로 바꿀 수 있다."""
    board, beats = board.copy(stack=False), []
    lit = focus
    for sentence, uci in zip_longest(sentences(text), moves):
        action = None
        if uci is not None:
            view = view_move(board, uci)
            tone = HighlightTone.GOOD if board.turn == user else HighlightTone.THREAT
            lit = leds(view.squares, first or tone)
            first = None
            action, board = MoveAction(uci=uci), view.after
        beats.append(Beat(speak=sentence or "", board_action=action, highlight=lit))
    return tuple(beats)
