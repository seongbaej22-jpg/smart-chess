"""수 하나가 판에서 하는 일을 바르게 세는지 본다. 국면은 시험 문항이 아니라 손으로 만든 것이다."""

from __future__ import annotations

import chess
import pytest

from experiments.review_loop.deeds import Deed, Does, deeds


@pytest.mark.parametrize(
    ("fen", "move", "does", "words"),
    [
        ("4k3/8/5n2/8/4P3/8/8/4K3 w - - 0 1", "e4e5", Does.CHASE, "f6 나이트"),
        ("q3k3/8/8/3N4/8/8/8/4K3 w - - 0 1", "d5c7", Does.FORK, "e8 킹과 a8 퀸"),
        ("4k3/4n3/8/8/8/8/3K4/R7 w - - 0 1", "a1e1", Does.PIN, "e7 나이트"),
        ("4k3/8/8/8/3p4/8/4K3/8 w - - 0 1", "e2d3", Does.BLOCKADE, "d4 폰"),
        ("4k3/8/8/1P6/8/8/8/4K3 w - - 0 1", "b5b6", Does.RUN, "b6 폰"),
        ("4k3/1q6/8/8/3N4/8/5B2/4K3 w - - 0 1", "f2e3", None, ""),  # e3과 d4, b6은 한 줄이지만 b7 퀸은 그 줄에 없다
        ("4k3/8/1q6/8/3N4/8/3B4/4K3 w - - 0 1", "d2e3", Does.BEHIND, "b6 퀸"),
        ("4k3/8/8/8/2P5/2N5/8/4K3 w - - 0 1", "c3d5", Does.POST, "d5"),
        ("4k3/8/8/8/8/8/3PP3/2B1K3 w - - 0 1", "d2d4", Does.OPEN, "c1 비숍"),
        ("4k3/p6p/8/8/8/8/P6P/R3K3 w - - 0 1", "a1d1", Does.FILE, "d파일"),
        ("4k3/2p5/3p1n2/8/7B/8/5P2/4K3 w - - 0 1", "h4f6", None, ""),  # 되잡지 못하는 기물은 맞바꾸는 것이 아니다
    ],
)
def test_names_what_a_move_does(fen: str, move: str, does: Does | None, words: str) -> None:
    found: dict[Does, Deed] = {d.does: d for d in deeds(chess.Board(fen), move) if d.does is not Does.KING}
    if does is None:
        assert not found
    else:
        assert words in found[does].hurt


def test_a_piece_that_just_hangs_does_nothing() -> None:
    board = chess.Board("4k3/8/5n2/3p4/8/8/8/3QK3 w - - 0 1")
    assert deeds(board, "d1d5") == []  # d5에서 퀸이 그냥 잡힌다


def test_facing_queens_trade_rather_than_chase() -> None:
    board = chess.Board("3qk3/8/8/8/8/8/4P3/Q3K3 w - - 0 1")
    found = {d.does for d in deeds(board, "a1d4")}
    assert Does.CHASE not in found


def test_doubled_pawns_after_a_trade() -> None:
    board = chess.Board("4k3/8/8/8/1b6/2N5/PPP5/4K3 b - - 0 1")
    found = {d.does: d for d in deeds(board, "b4c3")}
    assert "c파일" in found[Does.PAWNS].hurt


def test_a_wanted_move_is_stopped() -> None:
    board = chess.Board("4k3/3p4/8/8/2B5/8/8/4K3 w - - 0 1")
    found = {d.does: d for d in deeds(board, "c4e6", wanted=("d7d6",))}
    assert Does.STOP not in found  # e6 비숍은 d6을 막지 않는다
    block = {d.does: d for d in deeds(chess.Board("4k3/3p4/8/8/8/4N3/8/4K3 w - - 0 1"), "e3d5", wanted=("d7d5",))}
    assert "d7 폰을 d5로 보내는 수" in block[Does.STOP].goal


def test_a_pawn_that_can_still_chase_it_spoils_the_post() -> None:
    board = chess.Board("4k3/2p5/8/8/2P5/2N5/8/4K3 w - - 0 1")
    assert Does.POST not in {d.does for d in deeds(board, "c3d5")}  # c7 폰이 c6으로 나와 쫓을 수 있다


def test_a_pawn_break_opens_the_center_only_when_the_pawns_are_really_traded() -> None:
    board = chess.Board("rnbqkb1r/pp2pppp/2p2n2/8/3PP3/2N5/PPP3PP/R1BQKBNR b KQkq - 2 5")
    traded = deeds(board, "e7e5", line=("e7e5", "d4e5", "d8d1"))
    assert [d.goal for d in traded if d.does is Does.BREAK] == ["내 d4 폰과 맞부딪혀 내 e1 킹이 아직 가운데 있을 때 중앙을 열려고"]
    assert not [d for d in deeds(board, "e7e5", line=("e7e5", "g1f3", "f8b4")) if d.does is Does.BREAK]


def test_offering_a_trade_while_attacking_another_piece_names_both() -> None:
    board = chess.Board("r1b1k1r1/pp2ppBp/2nn2p1/5q2/Q7/5N2/P3B1PP/2R2R1K b q - 1 19")
    assert deeds(board, "f5e4")[0].goal == "내 a4 퀸과 e2 비숍을 한꺼번에 공격하려고"
