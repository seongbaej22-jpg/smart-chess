"""ESP32 없이 동작하는 가상 체스판.

위층의 버그를 잡을 수 있도록 실제 판처럼 엄격하게 동작한다. 출발 칸의 기물이 명령과
다르거나 도착 칸이 차 있으면 이동을 거부하고 FAILED ACK를 돌려준다.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping

from app.core.schemas import (
    AckStatus,
    HardwareAck,
    Highlight,
    Location,
    MotionCommand,
    PieceSymbol,
    PieceTransfer,
    Square,
)
from app.hardware.base import HardwareError, HardwareInterface


class MockHardware(HardwareInterface):
    def __init__(
        self,
        placement: Mapping[Location, PieceSymbol],
        *,
        squares_per_second: float = 4.0,
        grip_seconds: float = 0.3,
        time_scale: float = 1.0,
    ) -> None:
        """time_scale=0이면 지연 없이 즉시 실행한다(테스트용)."""
        super().__init__()
        self._placement = dict(placement)
        self._speed = squares_per_second
        self._grip_seconds = grip_seconds
        self._time_scale = time_scale
        self._lock = asyncio.Lock()
        self._connected = False
        self._halted = False
        self._head: Location = "a1"
        self._fail_after: int | None = None
        self.highlight: Highlight | None = None
        self.commands: list[MotionCommand] = []

    @property
    def halted(self) -> bool:
        return self._halted

    @property
    def placement(self) -> dict[Location, PieceSymbol]:
        return dict(self._placement)

    async def connect(self) -> None:
        self._connected = True

    async def close(self) -> None:
        self._connected = False

    async def home(self) -> None:
        self._require_connection()
        self._halted = False
        self._head = "a1"

    async def execute(self, command: MotionCommand) -> HardwareAck:
        self._require_connection()
        async with self._lock:
            self.commands.append(command)
            for done, transfer in enumerate(command.transfers):
                if self._fail_after == done:
                    self._fail_after = None
                    return self._failed(command, done, "주입된 고장")
                await self._travel(transfer)
                if error := self._check(transfer):
                    return self._failed(command, done, error)
                self._apply(transfer)
            return HardwareAck(
                command_id=command.command_id,
                status=AckStatus.OK,
                completed_transfers=len(command.transfers),
            )

    async def emergency_stop(self) -> None:
        self._halted = True

    async def set_highlight(self, highlight: Highlight | None) -> None:
        self._require_connection()
        self.highlight = highlight

    async def read_occupancy(self) -> frozenset[Square]:
        self._require_connection()
        return frozenset(loc for loc in self._placement if _is_square(loc))

    async def read_piece(self, location: Location) -> PieceSymbol | None:
        self._require_connection()
        self._head = location
        return self._placement.get(location)

    # --- 시뮬레이션 전용 ---

    def fail_next_command(self, after_transfers: int = 0) -> None:
        """다음 명령을 지정한 횟수만큼 옮긴 뒤 실패시킨다."""
        self._fail_after = after_transfers

    def human_lift(self, square: Square) -> PieceSymbol:
        if square not in self._placement:
            raise ValueError(f"{square}에 기물이 없습니다")
        piece = self._placement.pop(square)
        self._emit_sensor(square, False)
        return piece

    def human_place(self, square: Square, piece: PieceSymbol) -> None:
        if square in self._placement:
            raise ValueError(f"{square}에 이미 기물이 있습니다")
        self._placement[square] = piece
        self._emit_sensor(square, True)

    # --- 내부 구현 ---

    def _require_connection(self) -> None:
        if not self._connected:
            raise HardwareError("하드웨어가 연결되지 않았습니다")

    async def _travel(self, transfer: PieceTransfer) -> None:
        distance = math.dist(_xy(self._head), _xy(transfer.src)) + math.dist(
            _xy(transfer.src), _xy(transfer.dst)
        )
        seconds = distance / self._speed + 2 * self._grip_seconds
        await asyncio.sleep(seconds * self._time_scale)

    def _check(self, transfer: PieceTransfer) -> str | None:
        if self._halted:
            return "비상정지 상태입니다"
        actual = self._placement.get(transfer.src)
        if actual != transfer.piece:
            return f"{transfer.src}: {transfer.piece} 예상, 실제 {actual}"
        if transfer.dst in self._placement:
            return f"{transfer.dst}가 비어 있지 않습니다"
        return None

    def _apply(self, transfer: PieceTransfer) -> None:
        self._placement[transfer.dst] = self._placement.pop(transfer.src)
        self._head = transfer.dst
        if _is_square(transfer.src):
            self._emit_sensor(transfer.src, False)
        if _is_square(transfer.dst):
            self._emit_sensor(transfer.dst, True)

    @staticmethod
    def _failed(command: MotionCommand, done: int, error: str) -> HardwareAck:
        return HardwareAck(
            command_id=command.command_id,
            status=AckStatus.FAILED,
            completed_transfers=done,
            error=error,
        )


def _is_square(location: Location) -> bool:
    return location[0].islower()


def _xy(location: Location) -> tuple[float, float]:
    """칸 단위 좌표. 보관 슬롯은 판 좌우에 두 줄씩 있다고 가정한다."""
    if _is_square(location):
        return float(ord(location[0]) - ord("a")), float(int(location[1]) - 1)
    column, row = divmod(int(location[1:]), 8)
    x = -2 - column if location[0] == "W" else 9 + column
    return float(x), float(row)
