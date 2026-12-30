from __future__ import annotations

import random

import chess
import pytest

from app.core.schemas import (
    AckStatus,
    BoardAction,
    MotionCommand,
    MoveAction,
    PieceTransfer,
    SensorEvent,
    UndoAction,
)
from app.hardware.base import HardwareError
from app.hardware.mock_hw import MockHardware
from app.hardware.motion_planner import MotionPlanningError, PhysicalBoard


def _route(board: PhysicalBoard, uci: str) -> list[tuple[str, str, str]]:
    plan = board.plan(MoveAction(uci=uci))
    return [(t.piece, t.src, t.dst) for t in plan.command.transfers]


@pytest.mark.parametrize(
    ("fen", "uci", "expected"),
    [
        (chess.STARTING_FEN, "e2e4", [("P", "e2", "e4")]),
        ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5",
         [("p", "d5", "B15"), ("P", "e4", "d5")]),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6",
         [("p", "d5", "B15"), ("P", "e5", "d6")]),
        ("r3k3/8/8/8/8/8/8/4K2R w Kq - 0 1", "e1g1",
         [("K", "e1", "g1"), ("R", "h1", "f1")]),
        ("r3k3/8/8/8/8/8/8/4K2R b Kq - 0 1", "e8c8",
         [("k", "e8", "c8"), ("r", "a8", "d8")]),
    ],
)
def test_moves_become_physical_transfers(
    fen: str, uci: str, expected: list[tuple[str, str, str]]
) -> None:
    assert _route(PhysicalBoard(fen), uci) == expected


def test_capture_promotion_swaps_pawn_for_spare_queen() -> None:
    board = PhysicalBoard("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    route = _route(board, "a7b8q")
    assert [(p, s[0], d[0]) for p, s, d in route] == [
        ("n", "b", "B"), ("P", "a", "W"), ("Q", "W", "b"),
    ]


@pytest.mark.parametrize(
    ("fen", "uci"),
    [
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),  # 앙파상
        ("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1", "d4e3"),  # 흑 앙파상
        ("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1"),  # 캐슬링
        ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"),  # 잡으면서 승격
    ],
)
async def test_special_moves_round_trip_on_the_board(fen: str, uci: str) -> None:
    board = PhysicalBoard(fen)
    start = board.placement()
    hw = MockHardware(start, time_scale=0)
    await hw.connect()
    actions: tuple[BoardAction, ...] = (MoveAction(uci=uci), UndoAction())
    for action in actions:
        plan = board.plan(action)
        ack = await hw.execute(plan.command)
        assert ack.status is AckStatus.OK, ack.error
        board.commit(plan)
        assert hw.placement == board.placement()
    assert (board.fen, hw.placement) == (chess.Board(fen).fen(), start)


def test_unavailable_promotion_piece_is_rejected() -> None:
    board = PhysicalBoard("4k3/P7/8/8/8/8/8/RNB1KBNR w - - 0 1")
    with pytest.raises(MotionPlanningError):
        board.plan(MoveAction(uci="a7a8n"))


def test_impossible_piece_set_is_rejected() -> None:
    with pytest.raises(MotionPlanningError):
        PhysicalBoard("4k3/8/8/8/8/8/8/QQQ1K3 w - - 0 1")


def test_plan_does_not_mutate_and_stale_plan_is_rejected(board: PhysicalBoard) -> None:
    first, second = (board.plan(MoveAction(uci=u)) for u in ("e2e4", "d2d4"))
    assert board.fen == chess.STARTING_FEN
    board.commit(first)
    with pytest.raises(RuntimeError):
        board.commit(second)


@pytest.mark.parametrize("uci", ["e2e5", "e7e5", "e1g1"])
def test_illegal_moves_are_rejected(board: PhysicalBoard, uci: str) -> None:
    with pytest.raises(MotionPlanningError):
        board.plan(MoveAction(uci=uci))


@pytest.mark.parametrize(
    ("turn", "uci"), [("w", "e1h1"), ("w", "e1a1"), ("b", "e8h8"), ("b", "e8a8")]
)
def test_chess960_castling_notation_is_rejected(turn: str, uci: str) -> None:
    """킹을 자기 룩 위로 옮기는 계획이 만들어지면 안 된다."""
    board = PhysicalBoard(f"r3k2r/8/8/8/8/8/8/R3K2R {turn} KQkq - 0 1")
    with pytest.raises(MotionPlanningError):
        board.plan(MoveAction(uci=uci))


@pytest.mark.parametrize("seed", range(20))
async def test_random_games_stay_in_sync_and_fully_undo(seed: int) -> None:
    """무작위 대국에서 논리 보드와 가상 판이 매 수 일치하고, 끝까지 되돌릴 수 있다."""
    rng = random.Random(seed)
    board = PhysicalBoard()
    start = board.placement()
    hw = MockHardware(start, time_scale=0)
    await hw.connect()

    async def play(action: BoardAction) -> None:
        plan = board.plan(action)
        ack = await hw.execute(plan.command)
        assert ack.status is AckStatus.OK, ack.error
        board.commit(plan)
        assert hw.placement == board.placement()

    for _ in range(200):
        # 여분 기물이 없는 승격은 물리적으로 둘 수 없으므로 건너뛴다.
        moves = list(board.board().legal_moves)
        rng.shuffle(moves)
        for move in moves:
            action = MoveAction(uci=move.uci())
            try:
                board.plan(action)
            except MotionPlanningError:
                assert move.promotion is not None
                continue
            await play(action)
            break
        else:
            break

    await play(UndoAction(count=board.ply))
    assert board.fen == chess.STARTING_FEN
    assert hw.placement == start


async def test_mock_refuses_wrong_piece_and_blocked_square(hardware: MockHardware) -> None:
    for piece, dst in (("Q", "e4"), ("P", "e1")):
        command = MotionCommand(
            transfers=(PieceTransfer(piece=piece, src="e2", dst=dst),)
        )
        ack = await hardware.execute(command)
        assert (ack.status, ack.completed_transfers) == (AckStatus.FAILED, 0)


async def test_mock_sensors_and_rfid(hardware: MockHardware) -> None:
    seen: list[SensorEvent] = []
    hardware.set_sensor_listener(seen.append)
    hardware.human_place("e4", hardware.human_lift("e2"))
    assert [(e.square, e.occupied) for e in seen] == [("e2", False), ("e4", True)]
    assert await hardware.read_piece("e4") == "P"
    assert "e2" not in await hardware.read_occupancy()


async def test_emergency_stop_blocks_until_homed(hardware: MockHardware) -> None:
    command = MotionCommand(transfers=(PieceTransfer(piece="P", src="e2", dst="e4"),))
    await hardware.emergency_stop()
    assert (await hardware.execute(command)).status is AckStatus.FAILED
    await hardware.home()
    assert (await hardware.execute(command)).status is AckStatus.OK


async def test_disconnected_mock_raises(board: PhysicalBoard) -> None:
    with pytest.raises(HardwareError):
        await MockHardware(board.placement()).read_occupancy()
