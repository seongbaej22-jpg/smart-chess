"""엔드게임의 정답과 까닭, 오프닝의 이론과 아이디어."""

from __future__ import annotations

import random

import chess
import pytest

from experiments.review_loop.lexicon.openings import Game
from experiments.review_loop.theory.ending import _rank, explain, keys, turned
from experiments.review_loop.theory.opening import deeds, enables, plans
from experiments.review_loop.theory.pawns import TooHard, solve

FACING = "8/8/8/4k3/8/4K3/4P3/8 {} - - 0 1"


def _kinds(fen: str) -> list[str]:
    a = explain(chess.Board(fen))
    assert a is not None
    return [r.kind for r in a.reasons]


@pytest.mark.parametrize(
    ("fen", "winner"),
    [
        (FACING.format("w"), None),
        (FACING.format("b"), True),
        ("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", True),
        ("8/8/8/3pK3/2kP4/8/8/8 w - - 0 1", False),
        ("2k5/8/p1P5/P2K4/8/8/8/8 w - - 0 1", True),
    ],
)
def test_solver_knows_textbook_endings(fen: str, winner: bool | None) -> None:
    v = solve(chess.Board(fen))
    assert v.sure and v.winner is winner


def test_solver_refuses_other_pieces() -> None:
    with pytest.raises(TooHard):
        solve(chess.Board("4k3/8/8/8/8/8/4P3/R3K3 w - - 0 1"))


def test_each_reason_is_named_where_it_decides() -> None:
    assert _kinds(FACING.format("w")) == ["오포지션"]
    assert _kinds(FACING.format("b")) == ["오포지션"]
    assert "오포지션" not in _kinds("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1")
    assert _kinds("8/8/8/P6k/8/8/8/K7 w - - 0 1") == ["통과한 폰의 사각형"]
    assert _kinds("2k5/8/p1P5/P2K4/8/8/8/8 w - - 0 1")[0] == "삼각 이동"


def test_opposition_is_named_only_when_moving_first_hurts() -> None:
    rng, seen = random.Random(11), 0
    while seen < 150:
        wk, bk, p = rng.sample(chess.SQUARES, 3)
        if chess.square_rank(p) in (0, 7):
            continue
        b = chess.Board(None)
        b.set_piece_at(wk, chess.Piece(chess.KING, True))
        b.set_piece_at(bk, chess.Piece(chess.KING, False))
        b.set_piece_at(p, chess.Piece(chess.PAWN, True))
        b.turn = rng.random() < 0.5
        if not b.is_valid() or b.is_game_over():
            continue
        seen += 1
        a = explain(b)
        if a is None or not any(r.kind in ("오포지션", "상호 추크츠방") and "핵심이에요" not in r.text for r in a.reasons):
            continue
        other = turned(b)
        assert other is not None
        assert _rank(solve(other), b.turn) > _rank(solve(b), b.turn), b.fen()


def test_key_squares_match_the_textbook() -> None:
    for file in range(1, 7):
        for rank in range(1, 5):
            found = keys(chess.BB_SQUARES[chess.square(file, rank)], 0, True)
            ahead = (rank + 2,) if rank < 4 else (rank + 1, rank + 2)
            assert {chess.square(f, r) for r in ahead for f in (file - 1, file, file + 1)} <= set(found)


def _last(sans: str) -> tuple[chess.Board, chess.Move, chess.Board]:
    g = Game.of(sans)
    return g.boards[-2], g.moves[-1], g.boards[-1]


def test_a_plan_counts_only_when_the_move_makes_it_possible() -> None:
    b, m, _ = _last("e4 e5 Nf3 Nc6 Bc4 Bc5 c3")
    assert enables(b, m, chess.Move.from_uci("d2d4")) == "d4를 받쳐 줘요"
    b, m, _ = _last("e4 e5 Nf3 Nc6 Bb5")
    assert enables(b, m, chess.Move.from_uci("e1g1")) == "캐슬링할 길을 비워 줘요"
    b, m, _ = _last("e4 c6")
    assert "되잡을" in (enables(b, m, chess.Move.from_uci("d7d5")) or "")
    b, m, _ = _last("e4 a6")
    assert enables(b, m, chess.Move.from_uci("d7d5")) is None


def test_plans_do_not_depend_on_move_order() -> None:
    one, two = _last("Nf3 d5 c4 e6 d4 Nf6 Nc3")[2], _last("d4 d5 c4 e6 Nc3 Nf6 Nf3")[2]
    assert one.epd() == two.epd()
    assert plans(one, True) == plans(two, True) != []


def test_deeds_say_what_the_board_shows() -> None:
    b, m, _ = _last("e4 e5 Nf3 Nc6 Bb5")
    assert deeds(b, m) == ["e5 폰을 지키는 c6 나이트를 노려요"]
    b, m, _ = _last("d4 Nf6 c4 e6 Nc3 Bb4")
    assert deeds(b, m)[0].startswith("c3 나이트를 핀으로 묶어요")
