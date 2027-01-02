from __future__ import annotations

from collections.abc import Iterator

import chess
import pytest

from evals_cause.engine import Engine
from evals_cause.worth import inner
from evals_cause.worth.changes import Reason, changeable, joined
from evals_cause.worth.outer import Judge
from evals_cause.worth.run import spoken

OUTPOST = "r3r1k1/pp3ppp/3p1b2/3NpP2/2q1P3/8/PPP3PP/R3QRK1 b - - 1 17"  # d5 나이트가 가장 큰 까닭인 판


@pytest.fixture(scope="module")
def judge() -> Iterator[Judge]:
    with Engine() as engine:
        yield Judge(engine, OUTPOST, nodes=20_000)


def test_every_change_is_a_legal_board() -> None:
    board = chess.Board(OUTPOST)
    things = changeable(board, chess.WHITE, chess.Move.from_uci("a8c8"))
    assert {"piece:d5", "pawn:d6", "time", "space"} <= set(things)
    assert all(edit.apply(board).is_valid() for thing in things.values() for edit in thing.edits)


def test_extra_move_keeps_the_same_side_to_move() -> None:
    board = chess.Board(OUTPOST)
    after = changeable(board, chess.WHITE, chess.Move.from_uci("a8c8"))["time"].edits[0].apply(board)
    assert after.turn == chess.BLACK
    assert after.piece_at(chess.C8) == chess.Piece(chess.ROOK, chess.BLACK)


def test_joined_changes_both(judge: Judge) -> None:
    view = joined(judge.board, [judge.things["piece:d5"], judge.things["pawn:d6"]], 0)
    assert view is not None
    assert view.piece_at(chess.D5) != chess.Piece(chess.KNIGHT, chess.WHITE)
    assert view.piece_at(chess.D6) != chess.Piece(chess.PAWN, chess.BLACK)


def test_true_reason_beats_empty_reason(judge: Judge) -> None:
    true = judge.grade([Reason(kind="piece", squares=("d5",))])
    empty = judge.grade([Reason(kind="piece", squares=("f1",))])
    assert true.cover > empty.cover
    assert true.guess > 0.8 > empty.guess
    assert true.idle == 0


def test_padding_shows_as_idle(judge: Judge) -> None:
    least = judge.ranked[-1].split(":")
    padded = judge.grade([Reason(kind="piece", squares=("d5",)), Reason(kind=least[0], squares=tuple(least[1:]))])
    assert padded.idle == 0.5
    assert not padded.passes


def test_small_extra_reason_does_not_erase_a_true_one(judge: Judge) -> None:
    small = [n for n in judge.ranked if judge.alone[n] == 0 and not n.startswith("king")]
    assert all(judge.gone(["piece:d5", n]) > 0.3 for n in small)


def test_reason_not_on_the_board_earns_nothing(judge: Judge) -> None:
    graded = judge.grade([Reason(kind="piece", squares=("h4",))])
    assert (graded.unknown, graded.cover, graded.guess) == (1, 0, 0.5)


def test_reader_that_memorised_answers_fails_on_changes() -> None:
    start = chess.Board(OUTPOST)
    after = start.copy(stack=False)
    after.set_piece_at(chess.D2, after.remove_piece_at(chess.D5))
    levels = [inner.Level(fen=OUTPOST, cp=200)]
    changes = [inner.Change(before=OUTPOST, after=after.fen(), kind="piece", cp_before=200, cp_after=-50)]
    learned = inner.grade(lambda board: 2.0, levels, changes, [])
    assert (learned.level, learned.change, learned.total) == (1, 0.5, 0)


def test_reasons_missing_from_the_text_are_dropped() -> None:
    hidden, said, whole = (Reason(kind="piece", squares=("c8",)), Reason(kind="pawn", squares=("e5",)), Reason(kind="time"))
    assert spoken("e5 폰이 좋아요. 서둘러야 해요.", [hidden, said, whole]) == [said, whole]


def test_extra_move_is_not_counted_as_material() -> None:
    assert inner.points(chess.Board()) == 0
