"""새 틀의 구도 설명: 약점의 이름이 정의에 맞는지, 잡으면 안 되는 까닭이 판에서 참인지."""

from __future__ import annotations

import chess

from experiments.review_loop.outlook.frame import Weighed, aims, matters, opens, refuted
from experiments.review_loop.outlook.weak import (
    Kind,
    king_weakness,
    pawn_weakness,
    repaired,
    weaknesses,
)
from experiments.review_loop.outlook.write import START


def test_backward_pawn_names_the_hole_in_front() -> None:
    board = chess.Board("4k3/8/3p4/2p1p3/4P3/8/8/4K3 w - - 0 1")
    weak = pawn_weakness(board, chess.D6)
    assert weak is not None and weak.kind is Kind.BACKWARD and weak.hole == chess.D5


def test_pawn_with_a_neighbour_behind_is_not_weak() -> None:
    board = chess.Board("4k3/2p5/3p4/4p3/4P3/8/8/4K3 w - - 0 1")
    assert pawn_weakness(board, chess.D6) is None


def test_isolated_and_doubled() -> None:
    board = chess.Board("4k3/2p5/2p5/8/8/8/PP6/4K3 w - - 0 1")
    weak = pawn_weakness(board, chess.C6)
    assert weak is not None and weak.kind is Kind.ISOLATED and weak.doubled


def test_repair_puts_a_pawn_where_it_can_guard() -> None:
    board = chess.Board("4k3/2p5/1p1p4/3P4/2P5/2P5/8/4K3 b - - 0 1")
    weak = pawn_weakness(board, chess.C4)
    assert weak is not None and weak.kind is Kind.LOOSE and weak.doubled
    assert any(b.piece_at(chess.B3) == chess.Piece(chess.PAWN, chess.WHITE) for b in repaired(board, weak))


def test_king_in_the_middle_is_repaired_by_castling() -> None:
    board = chess.Board("r3k2r/pppq1ppp/8/8/8/8/PPPQ1PPP/2KR3R w kq - 0 1")
    weak = king_weakness(board, chess.BLACK)
    assert weak is not None and weak.kind is Kind.CENTER
    assert {b.king(chess.BLACK) for b in repaired(board, weak)} == {chess.G8, chess.C8}


def test_no_king_weakness_without_attackers() -> None:
    board = chess.Board("4k3/ppp2ppp/8/8/8/8/PPP2PPP/4K3 w - - 0 1")
    assert not weaknesses(board, chess.BLACK)


def test_taking_loses_the_queen_behind() -> None:
    board = chess.Board("4k3/4q3/8/4p3/3P4/8/8/4R1K1 b - - 0 1")
    told = refuted(board, chess.D4)
    assert told is not None and told[1] == chess.E1 and "e1 룩이 e7 퀸을" in told[0]


def test_harmless_capture_is_not_called_refuted() -> None:
    assert refuted(chess.Board("4k3/8/8/4p3/3P4/8/8/4R1K1 b - - 0 1"), chess.D4) is None


def test_file_is_open_only_when_the_line_uses_it() -> None:
    board = chess.Board("4k2r/8/8/6p1/8/5P2/6P1/4K3 b - - 0 1")
    assert opens(board, ("g5g4", "e1e2", "g4f3", "g2f3", "h8g8")) == "백의 f3 폰과 맞바꿔 g파일을 열려고"
    assert opens(board, ("g5g4", "e1e2", "h8h7")) is None


def test_weakness_needs_both_repair_and_aim() -> None:
    board = chess.Board("4k3/2p5/1p1p4/3P4/2P5/2P5/8/4K3 b - - 0 1")
    weak = pawn_weakness(board, chess.C4)
    assert weak is not None
    assert matters(Weighed(weak, 0.9, 0), START)
    assert not matters(Weighed(weak, 0.9, None), START) and not matters(Weighed(weak, 0.1, 0), START)


def test_owner_never_aims_at_own_weakness() -> None:
    board = chess.Board("2b1k3/8/8/8/2P5/8/8/4K3 b - - 0 1")
    weak = pawn_weakness(board, chess.C4)
    assert weak is not None and aims(board, "c8a6", weak)
    board.turn = chess.WHITE
    assert not aims(board, "e1d2", weak)


