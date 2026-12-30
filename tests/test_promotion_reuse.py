"""대피소에 있는, 이미 잡힌 기물을 승격에 재사용하는지 확인한다."""

from __future__ import annotations

import chess
import pytest

from app.core.schemas import AckStatus, BoardAction, MoveAction, UndoAction
from app.hardware.mock_hw import MockHardware
from app.hardware.motion_planner import PhysicalBoard


@pytest.mark.parametrize(
    ("symbol", "back_rank"),
    [("n", "R1BQKBNR"), ("b", "RN1QKBNR"), ("r", "1NBQKBNR")],
)
async def test_captured_piece_is_reused(symbol: str, back_rank: str) -> None:
    fen = f"8/P3k3/8/8/8/8/8/{back_rank} w - - 0 1"
    board = PhysicalBoard(fen)
    start = board.placement()
    hw = MockHardware(start, time_scale=0)
    await hw.connect()

    promote = MoveAction(uci=f"a7a8{symbol}")
    pawn_out, piece_in = board.plan(promote).command.transfers
    assert (pawn_out.piece, pawn_out.dst[0]) == ("P", "W")
    assert (piece_in.piece, piece_in.dst) == (symbol.upper(), "a8")
    assert start[piece_in.src] == symbol.upper()

    actions: tuple[BoardAction, ...] = (promote, UndoAction())
    for action in actions:
        plan = board.plan(action)
        assert (await hw.execute(plan.command)).status is AckStatus.OK
        board.commit(plan)
        assert hw.placement == board.placement()
    assert (board.fen, hw.placement) == (chess.Board(fen).fen(), start)
