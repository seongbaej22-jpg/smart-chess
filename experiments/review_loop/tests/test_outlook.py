"""구도 설명: 판에서 센 사실이 맞는지, 까닭을 지어내지 않는지."""

from __future__ import annotations

import chess
import pytest

from app.core.schemas import EngineLine
from experiments.review_loop.outlook.measure import Change, Scene, Test, settled
from experiments.review_loop.outlook.see import About, cramped, exits, facts
from experiments.review_loop.outlook.tell import reasons, tell
from experiments.review_loop.outlook.write import START


def _scene(fen: str, good: chess.Color, *tests: Test, pv: tuple[str, ...] = ()) -> Scene:
    line = EngineLine.model_construct(san="", move=pv[0] if pv else "", pv=pv, score_cp=100)
    return Scene(chess.Board(fen), good, 100, (line,), 0.0, tests)


def test_pawn_takes_squares_from_knight() -> None:
    board = chess.Board("4k3/8/5n2/8/4P3/7P/8/4K3 w - - 0 1")
    told = [f.text for f in facts(board, chess.WHITE) if f.about is About.ROOM]
    assert any("g4" in t and "d5" in t and "f6 나이트는" in t for t in told)


def test_pinned_piece_is_not_blamed_on_pawns() -> None:
    board = chess.Board("7k/8/8/3n4/4B3/8/1P6/K6R w - - 0 1")  # h파일의 룩과 상관없는 판
    board.set_board_fen("8/1k6/8/3n4/4B3/8/1P6/K6R")
    told = facts(board, chess.WHITE)
    assert not any(f.about is About.ROOM and "d5 나이트" in f.text for f in told)
    pins = [f.text for f in told if "뒤의 킹" in f.text]
    assert pins and "e4 비숍" in pins[0] and "h1 룩" not in pins[0]


def test_exits_count_the_whole_exchange() -> None:
    board = chess.Board("2b5/1p2k3/4p3/4N3/8/8/8/3R2K1 b - - 0 1")
    assert chess.D7 not in exits(board, chess.C8)  # 킹 하나로는 나이트와 룩을 못 막는다


def test_free_move_waits_until_exchange_ends() -> None:
    board = chess.Board("4k3/8/8/4p3/3P4/4P3/8/4K3 b - - 0 1")
    idle = settled(board, chess.WHITE, ("e5d4", "e3d4", "e8e7", "e1e2"))
    assert idle is not None and idle.turn == chess.BLACK
    assert idle.piece_at(chess.D4) == chess.Piece(chess.PAWN, chess.WHITE)


def test_heavy_advice_needs_both_pieces_to_matter() -> None:
    scene = _scene(chess.STARTING_FEN, chess.WHITE, Test(Change.HEAVY, 1.0), Test(Change.QUEENS, 0.9), Test(Change.ROOKS, -0.3))
    assert [r.test.change for r in reasons(scene, START)] == [Change.QUEENS]


def test_piece_relocation_must_beat_a_free_move() -> None:
    moved = Test(Change.THEIRS, 0.9, chess.B8, chess.C6)
    assert reasons(_scene(chess.STARTING_FEN, chess.WHITE, moved, Test(Change.MOVE, 1.0)), START)[0].test.change is Change.MOVE


def test_room_is_claimed_only_when_counted() -> None:
    free = "r2qk2r/3n1ppp/p3pn2/1pb5/1P6/4PN1P/P2BBPP1/R2Q1RK1 b kq - 0 13"
    assert not cramped(chess.Board(free), chess.WHITE)
    told = tell(_scene(free, chess.WHITE, Test(Change.MINORS, 1.0)), START)
    assert "자리가 모자라서" not in told.text and "나이트와 비숍" in told.text


@pytest.mark.parametrize("fen", ["4k3/8/8/8/8/8/8/4KB2 w - - 0 1"])
def test_silent_without_cause_or_fact(fen: str) -> None:
    assert tell(_scene(fen, chess.WHITE), START).text == ""
