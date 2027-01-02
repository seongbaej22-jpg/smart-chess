"""그래서 왜 좋은지: 붙이는 말이 판에서 참일 때만 나오는지."""

from __future__ import annotations

import chess

from experiments.review_loop.outlook.why import because, entry

_LATE = "r3k2r/ppp1qppp/1b1p4/2nPp3/8/2P2B1P/PP1P1PP1/R1BQR1K1 w kq - 1 13"
_HOLE = "r1bq1rk1/5ppp/2p1pn2/p2p4/3P1P2/5N2/PPQN1PPP/R4RK1 b - - 2 12"
_OPEN = "r1bqk2r/pp4pp/2p2p2/2bp1n2/5Q2/1P1PP1P1/PB1N1PBP/R4RK1 w kq - 0 13"


def test_chase_costs_the_castling_move_only_when_the_piece_runs() -> None:
    board, goal = chess.Board(_LATE), "흑의 c5 나이트를 쫓으려고"
    told = because(board, ("d2d4", "c5d7"), goal, late=True)
    assert told is not None and "캐슬링할 한 수를 c5 나이트를" in told
    assert because(board, ("d2d4", "e8g8"), goal, late=True) is None
    assert because(board, ("d2d4", "c5d7"), goal) is None  # 늦은 킹이 까닭인지 재지 않았으면 말하지 않는다


def test_blocked_square_leads_to_the_hole() -> None:
    told = entry(chess.Board(_HOLE), chess.D2, chess.B3)
    assert told is not None and "b3을 거쳐 c5로" in told and "c6 폰도 못 나아가요" in told


def test_square_leading_nowhere_has_no_reason() -> None:
    assert entry(chess.Board("4k3/pppppppp/8/8/8/8/3N4/4K3 b - - 0 1"), chess.D2, chess.B3) is None


def test_opening_the_king_file() -> None:
    line = ("e3e4", "f5e7", "e4d5", "c6d5", "f1e1")
    told = because(chess.Board(_OPEN), line, "흑의 d5 폰과 맞바꿔 e파일을 열려고")
    assert told is not None
    assert "킹이 바로 이 파일에" in told and "f4 퀸이 되잡으면서 체크" in told and "d5 폰은 고립된 폰" in told


def test_lone_guard_is_named() -> None:
    board = chess.Board("4k3/8/3b4/4p3/8/8/5N2/4K3 w - - 0 1")
    told = because(board, ("f2d3",), "흑의 e5 폰을 공격하려고")
    assert told == "지키는 기물이 d6 비숍 하나라서 이제 그 자리를 떠나기 어려워요"


def test_well_guarded_pawn_gets_no_reason() -> None:
    board = chess.Board("4k3/3p4/3b4/4p3/3p4/2n5/5N2/4K3 w - - 0 1")
    board.set_piece_at(chess.F6, chess.Piece(chess.PAWN, chess.BLACK))
    assert because(board, ("f2d3",), "흑의 e5 폰을 공격하려고") is None
